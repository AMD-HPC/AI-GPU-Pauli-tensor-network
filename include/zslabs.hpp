#pragma once
/*
 * zslabs.hpp — a cubic NX*NY*NZ lattice split into k z-slabs, one slab per card.
 *
 * The 3D analog of strips.hpp (read that file first). Because the site index
 *   s = z*NX*NY + y*NX + x   has z slowest, a z-slab is a CONTIGUOUS block of sites,
 * exactly as a 2D row-strip is. The whole split maps one-to-one; the differences are:
 *
 *   2D strip (strips.hpp)                 3D z-slab (here)
 *   cut = one row c (odd), NX bonds       cut = one z-plane zc (odd), NX*NY bonds
 *   shared row on both strips             shared z-plane on both slabs
 *   cut colour = 3 (Y-odd)                cut colour = 5 (Z-odd)
 *   colours 0,1,2 internal per strip      colours 0,1,2,3,4 internal per slab
 *   per-column copy/permute               per-(x,y) copy/permute, NX*NY plane sites
 *   in-plane sync: NX-1 row H-bonds       shared-plane X+Y mesh sync (the one new piece)
 *   exchange_norm/exchange_ct over NX     SAME code, over NX*NY cut edges
 *
 * The cut is still single edges: each cut bond is one Z-edge zc->zc+1 (one site above,
 * one below), handled by exactly the per-edge stub/ghost/exchange machinery of strips.hpp;
 * the plane is just NX*NY independent single-edge cuts. What grows from a line to a sheet
 * is the SHARED PLANE's own internal X+Y mesh, kept consistent in forward/reverse copy.
 *
 * Ghost plane => gates internal: each slab carries NX*NY ghost sites + stub bonds carrying
 * the neighbour slab's Lambda, so every gate except the cut-plane Z-bond runs on one card.
 * The cut-plane Z-bond needs both real endpoint tensors, so the shared plane is staged onto
 * one card (forward_copy), colour 5 fires there, then it is staged back (reverse_copy).
 *
 * Per-slab grid = the NX*NY*H cube from gen_cubic_header.py, built with z_offset = its global
 * z0 so Z-bonds colour by GLOBAL z parity (cut bond -> colour 5). Cut planes must be odd.
 *
 * One step, for all slabs and all cuts:
 *     inject Lambda into the stubs of the slabs above the cuts
 *     colours 0,1,2,3,4 on every slab (parallel)       plane zc is evolved ABOVE
 *     forward copy of plane zc: above -> below, Lambda(boff0) -> below
 *     colour 5 on every slab (parallel)                 plane zc is evolved BELOW (cut Z-bonds)
 *     reverse copy of plane zc: below -> above, Lambda(cut) -> above
 *     site kick, ghost refresh
 *     n(v,t): norm BP, one sweep per slab then exchange at every cut, to convergence
 *     C(t):   centre-aware BP, same loop; product over slabs (each site/bond once)
 *
 * Ownership (for C(t) and n(v,t)): a cut plane belongs to the slab above.
 */
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include "permute_gpu.hpp"
#include "heavyhex_physics.hpp"
#include "workspace.hpp"
#include "gate.hpp"
#include "measures.hpp"
#include "trotter.hpp"
#include "trotter_2gpu.hpp"
#include "types.hpp"

namespace zslab {

static inline double now_ms() {
    auto t = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t.time_since_epoch()).count();
}

struct SlabCut;

/* What the generated program says about one slab. make_grid(chi, z_offset) builds the
 * NX*NY*H sub-cube with z_offset = the slab's global z0 (global Z-bond parity). */
struct SlabSpec {
    int z0;                                                // first global z-layer of the slab
    int nz;                                                // number of z-layers (cut planes included)
    std::function<std::shared_ptr<Grid>(int chi_max, int z_offset)> make_grid;
    PtmFn ptm;                                             // bond PTM by LOCAL bond id
    int*  perturb_local;                                   // where ptm reads the perturbed local bond (-1: none)
};

/* One slab on one card. */
struct Slab {
    int index = 0, card = 0;
    int z0 = 0, nz = 0, nx = 0, ny = 0;
    int n_real_sites = 0, n_real_bonds = 0;
    int nxb = 0, nyb = 0;                                  // X-bond and Y-bond counts of the real cube
    std::shared_ptr<Grid>            grid;
    std::unique_ptr<Workspace>       ws;
    rocblas_handle                   handle = nullptr;
    std::unique_ptr<GateOps>         gops;
    std::unique_ptr<Measures>        meas;
    std::unique_ptr<HeavyHexState>   state;
    std::unique_ptr<TrotterColorCtx> ctx;
    PtmFn                            ptm = nullptr;
    std::vector<int>                 centers;              // local site ids of the centres in this slab
    SlabCut* above = nullptr;                              // cut at z0 (this slab is "below" there)
    SlabCut* below = nullptr;                              // cut at the last plane (this slab is "above" there)
    std::vector<Scalar*>             ctv;                  // chi-vectors of the centre-aware BP
    std::vector<float>               nid, nloc, f;         // n(v,t) of the current step
    int last_plane() const { return z0 + nz - 1; }        // global z of the last plane
    int ct_center() const { return centers.empty() ? -1 : centers[0]; }
};

/* One cut: global z-plane `zplane`, between slab `up` (above) and slab `lo` (below).
 * Each cut edge is a single Z-bond zplane->zplane+1 (one per plane site p = y*NX+x).
 * boff0 = Z-bond zplane-1 -> zplane held by `up`; boff1 = cut Z-bond zplane -> zplane+1 held by `lo`. */
struct SlabCut {
    int zplane = 0, nplane = 0;                            // NX*NY cut edges
    Slab* up = nullptr; Slab* lo = nullptr;
    // local ids in up's grid (base + plane index p = y*NX + x)
    int up_site0 = 0, up_boff0 = 0, up_stub0 = 0, up_ghost0 = 0;
    // local ids in lo's grid (its plane z=0: sites 0..nplane-1)
    int lo_boff1 = 0, lo_stub0 = 0, lo_ghost0 = 0;
    // shared-plane internal X+Y mesh: pairs (local bond id in up, local bond id in lo) to keep in sync
    std::vector<std::pair<int,int>> mesh;
    std::vector<Scalar*> lam_up, lam_lo;                   // Lambda for the stubs of up / lo (chi_max^2 each)
    std::vector<int>     chi_up, chi_lo;                   // their current bond dimensions
    std::vector<int>     alloc_up, alloc_lo;               // allocated dimension of the stubs (1 outside the lightcone)
    Scalar* scratch_up = nullptr;                          // one plane-site tensor, on up's card
};

static inline void use(const Slab& s) { HIP_CHECK(hipSetDevice(s.card)); }

static inline void card_copy(void* dst, int dcard, const void* src, int scard, size_t bytes) {
    if (dcard == scard) HIP_CHECK(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice));
    else                HIP_CHECK(hipMemcpyPeer(dst, dcard, src, scard, bytes));
}

template <typename F>
static inline void for_all_slabs(std::vector<std::unique_ptr<Slab>>& slabs, F fn) {
    std::vector<std::thread> th;
    for (auto& sp : slabs) th.emplace_back([&fn, s = sp.get()]() { use(*s); fn(*s); });
    for (auto& t : th) t.join();
}

static inline size_t site_elems(const Grid& g, int sid) {
    size_t sz = D;
    for (int k = 0; k < MAX_DEGREE; k++) {
        int bid = g.sites[sid].bond_id[k];
        if (bid >= 0) sz *= (size_t)g.bonds[bid].chi;
    }
    return sz;
}

/* ── Stubs and ghost sites (geometry-agnostic: a contiguous run of `n` sites) ─────────
 * Adds, for every plane site, a ghost site and a stub bond from the site (site0+p) to it. */
static inline void add_stubs(Grid& g, int site0, int n, int chi_max, int& stub0, int& ghost0) {
    stub0  = g.n_bonds;
    ghost0 = g.n_sites;
    for (int p = 0; p < n; p++) {
        Site ghost{};
        ghost.id = ghost0 + p; ghost.degree = 0;
        for (int d = 0; d < MAX_DEGREE; d++)
            ghost.bond_id[d] = ghost.neighbor_id[d] = ghost.bond_local[d] = -1;
        g.sites.push_back(ghost);
        g.n_sites++;

        int s = site0 + p, slot = -1;
        for (int d = 0; d < MAX_DEGREE; d++)
            if (g.sites[s].bond_id[d] < 0) { slot = d; break; }

        Bond b{};
        b.id = stub0 + p; b.site_a = s; b.site_b = ghost0 + p;
        b.dir_a = slot; b.dir_b = 0; b.chi = 1; b.chi_alloc = chi_max;
        g.bonds.push_back(b);

        Site& real = g.sites[s];
        real.bond_id[slot] = b.id; real.bond_local[slot] = real.degree;
        real.neighbor_id[slot] = ghost0 + p; real.degree++;

        Site& gs = g.sites[ghost0 + p];
        gs.bond_id[0] = b.id; gs.bond_local[0] = 0; gs.neighbor_id[0] = s; gs.degree = 1;
    }
    g.n_bonds += n;
}

static inline void alloc_lambda(std::vector<Scalar*>& lam, std::vector<int>& chi, int n, int chi_max) {
    lam.assign(n, nullptr); chi.assign(n, 1);
    const size_t msz = (size_t)chi_max * chi_max * sizeof(Scalar);
    for (int p = 0; p < n; p++) {
        HIP_CHECK(hipMalloc(&lam[p], msz));
        HIP_CHECK(hipMemset(lam[p], 0, msz));
        Scalar one = 1;
        HIP_CHECK(hipMemcpy(lam[p], &one, sizeof(Scalar), hipMemcpyHostToDevice));
    }
}

/* ── Lambda → stub messages (both directions of each stub) ───────────────────── */
static inline void inject_up(SlabCut& c) {
    Slab& s = *c.up; use(s);
    for (int p = 0; p < c.nplane; p++) {
        int sid = c.up_stub0 + p, chi = c.chi_up[p];
        size_t sz = (size_t)chi * chi * sizeof(Scalar);
        s.grid->bonds[sid].chi = chi;
        HIP_CHECK(hipMemcpy(s.state->messages[2*sid],   c.lam_up[p], sz, hipMemcpyDeviceToDevice));
        HIP_CHECK(hipMemcpy(s.state->messages[2*sid+1], c.lam_up[p], sz, hipMemcpyDeviceToDevice));
    }
}
static inline void inject_lo(SlabCut& c) {
    Slab& s = *c.lo; use(s);
    for (int p = 0; p < c.nplane; p++) {
        int sid = c.lo_stub0 + p, chi = c.chi_lo[p];
        size_t sz = (size_t)chi * chi * sizeof(Scalar);
        s.grid->bonds[sid].chi = chi;
        HIP_CHECK(hipMemcpy(s.state->messages[2*sid],   c.lam_lo[p], sz, hipMemcpyDeviceToDevice));
        HIP_CHECK(hipMemcpy(s.state->messages[2*sid+1], c.lam_lo[p], sz, hipMemcpyDeviceToDevice));
    }
}

/* ── Forward copy: plane zc, above → below (after colours 0..4) ───────────────────── */
static inline void forward_copy(SlabCut& c) {
    Slab& up = *c.up; Slab& lo = *c.lo;
    Grid& gu = *up.grid; Grid& gl = *lo.grid;
    // shared-plane internal X+Y mesh: below gets above's chi (min with its allocation)
    for (auto& m : c.mesh)
        gl.bonds[m.second].chi = std::min(gu.bonds[m.first].chi, gl.bonds[m.second].chi_alloc);
    use(up); HIP_CHECK(hipDeviceSynchronize());
    for (int p = 0; p < c.nplane; p++) {
        int s0 = c.up_site0 + p, s1 = p;
        size_t sz = site_elems(gu, s0);
        if (gu.bonds[c.up_stub0 + p].chi <= 1) {
            card_copy(lo.state->psi[s1], lo.card, up.state->psi[s0], up.card, sz * sizeof(Scalar));
            continue;
        }
        const Site& sv = gu.sites[s0];
        int chis[MAX_DEGREE+1]; int deg = 0;
        for (int d = 0; d < MAX_DEGREE; d++)
            if (sv.bond_id[d] >= 0) chis[deg++] = gu.bonds[sv.bond_id[d]].chi;
        chis[deg] = D;
        int slot_b = -1, slot_st = -1;
        for (int d = 0; d < MAX_DEGREE; d++) {
            if (sv.bond_id[d] == c.up_boff0 + p) slot_b  = d;
            if (sv.bond_id[d] == c.up_stub0 + p) slot_st = d;
        }
        int ndim = deg + 1; int perm[MAX_DEGREE+1];
        for (int i = 0; i < ndim; i++) perm[i] = i;
        std::swap(perm[slot_b], perm[slot_st]);
        use(up);
        gpu_tensor_permute(up.state->psi[s0], c.scratch_up, chis, perm, ndim, (int)sz);
        card_copy(lo.state->psi[s1], lo.card, c.scratch_up, up.card, sz * sizeof(Scalar));
    }
    // Lambda of boff0 (message from above into plane zc) → stubs of the slab below.
    for (int p = 0; p < c.nplane; p++) {
        int b = c.up_boff0 + p, chi = gu.bonds[b].chi;
        card_copy(c.lam_lo[p], lo.card, up.state->messages[2*b], up.card, (size_t)chi * chi * sizeof(Scalar));
        c.chi_lo[p] = chi;
    }
    inject_lo(c);
    HIP_CHECK(hipDeviceSynchronize());
}

/* ── Reverse copy: plane zc, below → above (after colour 5) ─────────────────────── */
static inline void reverse_copy(SlabCut& c) {
    Slab& up = *c.up; Slab& lo = *c.lo;
    Grid& gu = *up.grid; Grid& gl = *lo.grid;
    for (auto& m : c.mesh)
        gu.bonds[m.first].chi = std::min(gl.bonds[m.second].chi, gu.bonds[m.first].chi_alloc);
    use(lo); HIP_CHECK(hipDeviceSynchronize());
    for (int p = 0; p < c.nplane; p++) {
        int s1 = p, s0 = c.up_site0 + p;
        size_t sz = site_elems(gl, s1);
        const Site& sv = gl.sites[s1];
        int chis[MAX_DEGREE+1]; int deg = 0;
        for (int d = 0; d < MAX_DEGREE; d++)
            if (sv.bond_id[d] >= 0) chis[deg++] = gl.bonds[sv.bond_id[d]].chi;
        chis[deg] = D;
        int slot_b = -1, slot_st = -1;
        for (int d = 0; d < MAX_DEGREE; d++) {
            if (sv.bond_id[d] == c.lo_boff1 + p) slot_b  = d;
            if (sv.bond_id[d] == c.lo_stub0 + p) slot_st = d;
        }
        int ndim = deg + 1; int perm[MAX_DEGREE+1];
        for (int i = 0; i < ndim; i++) perm[i] = i;
        std::swap(perm[slot_b], perm[slot_st]);
        use(up);
        card_copy(c.scratch_up, up.card, lo.state->psi[s1], lo.card, sz * sizeof(Scalar));
        gpu_tensor_permute(c.scratch_up, up.state->psi[s0], chis, perm, ndim, (int)sz);
    }
    // Lambda of the cut bonds (message from below into plane zc) → stubs of the slab above.
    for (int p = 0; p < c.nplane; p++) {
        int b = c.lo_boff1 + p, chi = gl.bonds[b].chi;
        card_copy(c.lam_up[p], up.card, lo.state->messages[2*b+1], lo.card, (size_t)chi * chi * sizeof(Scalar));
        c.chi_up[p] = chi;
    }
    inject_up(c);
    HIP_CHECK(hipDeviceSynchronize());
}

/* ── Ghost sites: tensor = diagonal of Lambda in the I component (after the kick) ── */
static inline void refresh_ghosts_side(Slab& s, int ghost0, const std::vector<Scalar*>& lam,
                                       const std::vector<int>& chis, const std::vector<int>& alloc,
                                       int n, int chi_max) {
    std::vector<Scalar> lam_h((size_t)chi_max * chi_max), psi_h((size_t)chi_max * D, 0);
    use(s);
    for (int p = 0; p < n; p++) {
        int chi = chis[p];
        HIP_CHECK(hipMemcpy(lam_h.data(), lam[p], (size_t)chi * chi * sizeof(Scalar), hipMemcpyDeviceToHost));
        std::fill(psi_h.begin(), psi_h.end(), (Scalar)0);
        for (int i = 0; i < chi; i++) psi_h[(size_t)i * D + 0] = lam_h[(size_t)i * chi + i];
        HIP_CHECK(hipMemset(s.state->psi[ghost0 + p], 0, (size_t)alloc[p] * D * sizeof(Scalar)));
        HIP_CHECK(hipMemcpy(s.state->psi[ghost0 + p], psi_h.data(), (size_t)chi * D * sizeof(Scalar), hipMemcpyHostToDevice));
    }
}
static inline void refresh_ghosts(SlabCut& c, int chi_max) {
    refresh_ghosts_side(*c.up, c.up_ghost0, c.lam_up, c.chi_up, c.alloc_up, c.nplane, chi_max);
    refresh_ghosts_side(*c.lo, c.lo_ghost0, c.lam_lo, c.chi_lo, c.alloc_lo, c.nplane, chi_max);
}
static inline void zero_ghosts(SlabCut& c) {
    use(*c.up);
    for (int p = 0; p < c.nplane; p++)
        HIP_CHECK(hipMemset(c.up->state->psi[c.up_ghost0 + p], 0, (size_t)c.alloc_up[p] * D * sizeof(Scalar)));
    use(*c.lo);
    for (int p = 0; p < c.nplane; p++)
        HIP_CHECK(hipMemset(c.lo->state->psi[c.lo_ghost0 + p], 0, (size_t)c.alloc_lo[p] * D * sizeof(Scalar)));
}
static inline void freeze_stubs(SlabCut& c, bool frozen) {
    for (int p = 0; p < c.nplane; p++) {
        c.up->grid->bonds[c.up_stub0 + p].chi_alloc = frozen ? 1 : c.alloc_up[p];
        c.lo->grid->bonds[c.lo_stub0 + p].chi_alloc = frozen ? 1 : c.alloc_lo[p];
    }
}

/* ── Exchange at a cut, norm BP (for n(v,t)); chi x chi messages, per cut edge ───── */
static inline void exchange_norm(SlabCut& c) {
    Slab& up = *c.up; Slab& lo = *c.lo;
    for (int p = 0; p < c.nplane; p++) {
        int b1 = c.lo_boff1 + p, b0 = c.up_boff0 + p;
        int chi_cut = lo.grid->bonds[b1].chi, chi_b0 = up.grid->bonds[b0].chi;
        if (chi_cut > 1) {
            use(lo);
            Scalar* ptr = lo.meas->norm_bp_msg_ptr(b1, 1);
            if (ptr) {
                size_t sz = (size_t)chi_cut * chi_cut * sizeof(Scalar);
                use(up);
                Scalar* d; HIP_CHECK(hipMalloc(&d, sz));
                card_copy(d, up.card, ptr, lo.card, sz);
                up.meas->set_norm_bp_msg(c.up_stub0 + p, 1, d, chi_cut);
                HIP_CHECK(hipFree(d));
            }
        }
        if (chi_b0 > 1) {
            use(up);
            Scalar* ptr = up.meas->norm_bp_msg_ptr(b0, 0);
            if (ptr) {
                size_t sz = (size_t)chi_b0 * chi_b0 * sizeof(Scalar);
                use(lo);
                Scalar* d; HIP_CHECK(hipMalloc(&d, sz));
                card_copy(d, lo.card, ptr, up.card, sz);
                lo.meas->set_norm_bp_msg(c.lo_stub0 + p, 1, d, chi_b0);
                HIP_CHECK(hipFree(d));
            }
        }
    }
}

/* ── Exchange at a cut, centre-aware BP (for C(t)); chi-vectors, per cut edge ────── */
static inline void exchange_ct(SlabCut& c, int step) {
    Slab& up = *c.up; Slab& lo = *c.lo;
    for (int p = 0; p < c.nplane; p++) {
        int b1 = c.lo_boff1 + p, b0 = c.up_boff0 + p;
        int chi_cut = lo.grid->bonds[b1].chi, chi_b0 = up.grid->bonds[b0].chi;
        use(up);
        card_copy(up.ctv[2*(c.up_stub0 + p) + 1], up.card, lo.ctv[2*b1 + 1], lo.card, (size_t)chi_cut * sizeof(Scalar));
        use(lo);
        card_copy(lo.ctv[2*(c.lo_stub0 + p) + 1], lo.card, up.ctv[2*b0], up.card, (size_t)chi_b0 * sizeof(Scalar));
    }
}

/* ── Exact PTM of one bond with coupling J (for --perturb-bond); same as strips.hpp ─ */
static inline std::vector<float> perturbed_ptm(float J, float eps) {
    const float th = J * eps, cn = cosf(th), sn = sinf(th), cn2 = cn*cn;
    const float hs = 0.5f * sinf(2.0f*th), hv = sn*sn;
    std::vector<float> p(256, 0.0f);
    p[ 0*16+ 0] = 1.0f; p[ 5*16+ 5] = 1.0f; p[10*16+10] = 1.0f; p[15*16+15] = 1.0f;
    p[ 1*16+ 1] =  cn;  p[ 1*16+11] =  sn;  p[11*16+11] =  cn;  p[11*16+ 1] = -sn;
    p[ 2*16+ 2] =  cn;  p[ 2*16+ 7] = -sn;  p[ 7*16+ 7] =  cn;  p[ 7*16+ 2] =  sn;
    p[ 4*16+ 4] =  cn;  p[ 4*16+14] =  sn;  p[14*16+14] =  cn;  p[14*16+ 4] = -sn;
    p[ 8*16+ 8] =  cn;  p[ 8*16+13] = -sn;  p[13*16+13] =  cn;  p[13*16+ 8] =  sn;
    const int gb[4] = {3, 6, 9, 12};
    for (int i = 0; i < 4; i++) p[gb[i]*16+gb[i]] = cn2;
    p[ 3*16+ 6] =  hs;  p[ 6*16+ 3] = -hs;  p[ 3*16+ 9] = -hs;  p[ 9*16+ 3] =  hs;
    p[ 6*16+12] =  hs;  p[12*16+ 6] = -hs;  p[ 9*16+12] = -hs;  p[12*16+ 9] =  hs;
    p[ 3*16+12] =  hv;  p[12*16+ 3] =  hv;  p[ 6*16+ 9] =  hv;  p[ 9*16+ 6] =  hv;
    return p;
}
inline std::vector<float>& perturb_ptm_storage() { static std::vector<float> v; return v; }

/* ── Everything the generated program passes to run_zslab ────────────────────── */
struct ZSlabProgram {
    std::string tag;                 // e.g. "cubic5x5x6_k2"
    int nx = 0, ny = 0, nz = 0;      // the whole cube
    float eps = 0.1f;                // Trotter epsilon of the PTM tables
    const float* site_ptm = nullptr; // 4x4 site kick
    std::vector<SlabSpec> slabs;     // low z to high z; consecutive slabs share one plane
};

static inline int run_zslab(const ZSlabProgram& P, int argc, char** argv) {
    int   chi_max = (argc > 1) ? atoi(argv[1]) : 100;
    int   n_steps = (argc > 2) ? atoi(argv[2]) : 40;
    float cutoff  = (argc > 3) ? atof(argv[3]) : 1e-3f;
    const int NX = P.nx, NY = P.ny, NZ = P.nz, K = (int)P.slabs.size();
    const int NXY = NX * NY;
    std::vector<int> centers_full;
    int   perturb_bond = -1; float perturb_J = 0.8f;
    std::string perturb_ptm_file;
    bool  do_ct = true, do_nvt = true;
    int   bp_il_arg = -1;
    std::vector<int> cards(K);
    for (int i = 0; i < K; i++) cards[i] = i;

    for (int i = 4; i < argc; i++) {
        std::string a = argv[i];
        if (a.substr(0,6) == "--svd=")      { setenv("CPPSIM_SVD", a.c_str()+6, 1); continue; }
        if (a.substr(0,5) == "--qr=")       { setenv("CPPSIM_QR",  a.c_str()+5, 1); continue; }
        if (a.substr(0,10) == "--streams=") { setenv("CPPSIM_STREAMS", a.c_str()+10, 1); continue; }
        if (a.substr(0,14) == "--observables=") {
            std::string v = a.substr(14);
            if      (v == "ct")   { do_ct = true;  do_nvt = false; }
            else if (v == "nvt")  { do_ct = false; do_nvt = true;  }
            else if (v == "both") { do_ct = true;  do_nvt = true;  }
            else { fprintf(stderr, "unknown --observables=%s (use both, ct or nvt)\n", v.c_str()); return 1; }
            continue;
        }
        if (a.substr(0,8) == "--bp-il=")  { bp_il_arg = atoi(argv[i]+8); continue; }
        if (a.substr(0,9) == "--bp-max=") { continue; }
        if (a.substr(0,8) == "--cards=") {
            const char* pp = argv[i]+8; int k = 0;
            while (*pp && k < K) { cards[k++] = atoi(pp); while (*pp && *pp != ',') pp++; if (*pp == ',') pp++; }
            if (k != K) { fprintf(stderr, "--cards needs %d entries\n", K); return 1; }
            continue;
        }
        if (a.substr(0,9) == "--center=") {
            centers_full.clear();
            const char* pp = argv[i]+9;
            while (*pp) { centers_full.push_back(atoi(pp) - 1); while (*pp && *pp != ',') pp++; if (*pp == ',') pp++; }
            continue;
        }
        if (a.substr(0,15) == "--perturb-bond=") {
            const char* pp = argv[i]+15; perturb_bond = atoi(pp);
            const char* comma = strchr(pp, ','); if (comma) perturb_J = atof(comma+1);
            continue;
        }
        if (a.substr(0,14) == "--perturb-ptm=") { perturb_ptm_file = a.substr(14); continue; }
        fprintf(stderr, "unknown option %s\n", a.c_str()); return 1;
    }
    // Default centre: the auto source of the 1-GPU cube = first degree-6 site = (1,1,1).
    if (centers_full.empty()) centers_full.push_back(1*NXY + 1*NX + 1);

    printf("[zslab %s] %dx%dx%d cube, %d slabs, chi=%d  n_steps=%d  cutoff=%.0e  centers=%zu  observables=%s%s\n",
           P.tag.c_str(), NX, NY, NZ, K, chi_max, n_steps, (double)cutoff, centers_full.size(),
           do_ct ? "C(t) " : "", do_nvt ? "n(v,t)" : "");

    // ── Perturbed bond: global bond id -> local bond id of every slab that holds it ──
    //   global order: X bonds [(NX-1)*NY*NZ], then Y [NX*(NY-1)*NZ], then Z [NX*NY*(NZ-1)],
    //   each ordered (z,y,x). A slab of depth H uses the same ordering with its own H.
    for (int i = 0; i < K; i++) if (P.slabs[i].perturb_local) *P.slabs[i].perturb_local = -1;
    if (perturb_bond >= 0) {
        const int GXB = (NX-1)*NY*NZ, GYB = NX*(NY-1)*NZ;
        auto axis_zyx = [](int id, int per_z, int& z, int& rest){ z = id / per_z; rest = id % per_z; };
        for (int i = 0; i < K; i++) {
            const SlabSpec& sp = P.slabs[i];
            int H = sp.nz, z0 = sp.z0, local = -1;
            int lXB = (NX-1)*NY*H, lYB = NX*(NY-1)*H;
            if (perturb_bond < GXB) {                       // X bond
                int z, r; axis_zyx(perturb_bond, (NX-1)*NY, z, r);
                if (z >= z0 && z <= z0 + H - 1) local = (z - z0)*(NX-1)*NY + r;
            } else if (perturb_bond < GXB + GYB) {          // Y bond
                int z, r; axis_zyx(perturb_bond - GXB, NX*(NY-1), z, r);
                if (z >= z0 && z <= z0 + H - 1) local = lXB + (z - z0)*NX*(NY-1) + r;
            } else {                                        // Z bond z -> z+1
                int z, r; axis_zyx(perturb_bond - GXB - GYB, NXY, z, r);
                if (z >= z0 && z <= z0 + H - 2) local = lXB + lYB + (z - z0)*NXY + r;
            }
            if (sp.perturb_local) *sp.perturb_local = local;
            printf("[zslab] perturb bond %d (J=%.3f): slab %d local bond %d\n", perturb_bond, perturb_J, i, local);
        }
        perturb_ptm_storage() = perturbed_ptm(perturb_J, P.eps);
        if (!perturb_ptm_file.empty()) {
            FILE* f = fopen(perturb_ptm_file.c_str(), "r");
            int got = 0;
            if (f) { for (; got < 256 && fscanf(f, "%f", &perturb_ptm_storage()[got]) == 1; got++) {} fclose(f); }
            if (got != 256) { fprintf(stderr, "--perturb-ptm=%s: need 256 numbers, read %d\n", perturb_ptm_file.c_str(), got); return 1; }
            printf("[zslab] perturbed bond gate read from %s\n", perturb_ptm_file.c_str());
        }
    }

    // ── Slabs ─────────────────────────────────────────────────────────────────
    std::vector<std::unique_ptr<Slab>> slabs;
    for (int i = 0; i < K; i++) {
        auto s = std::make_unique<Slab>();
        s->index = i; s->card = cards[i];
        s->z0 = P.slabs[i].z0; s->nz = P.slabs[i].nz; s->nx = NX; s->ny = NY; s->ptm = P.slabs[i].ptm;
        s->nxb = (NX-1)*NY*s->nz; s->nyb = NX*(NY-1)*s->nz;
        use(*s);
        s->grid = P.slabs[i].make_grid(chi_max, s->z0);     // z_offset = global z0
        s->n_real_sites = s->grid->n_sites; s->n_real_bonds = s->grid->n_bonds;
        slabs.push_back(std::move(s));
    }
    // ── Cuts: the shared plane of two consecutive slabs ───────────────────────
    std::vector<std::unique_ptr<SlabCut>> cuts;
    for (int i = 0; i + 1 < K; i++) {
        Slab& up = *slabs[i]; Slab& lo = *slabs[i+1];
        if (up.last_plane() != lo.z0 || lo.z0 % 2 == 0) {
            fprintf(stderr, "slabs %d and %d must share one odd z-plane (got z %d..%d and %d..%d)\n",
                    i, i+1, up.z0, up.last_plane(), lo.z0, lo.last_plane());
            return 1;
        }
        auto c = std::make_unique<SlabCut>();
        c->zplane = lo.z0; c->nplane = NXY; c->up = &up; c->lo = &lo;
        c->up_site0 = (up.nz - 1) * NXY;                    // first site of up's last plane
        c->up_boff0 = up.nxb + up.nyb + (up.nz - 2) * NXY;  // up's last Z-bond layer (zc-1 -> zc)
        c->lo_boff1 = lo.nxb + lo.nyb;                      // lo's first Z-bond layer (zc -> zc+1 = cut)
        // shared-plane internal X+Y mesh: match up's last plane (local z=Ha-1) to lo's plane z=0
        int Ha = up.nz, Hb = lo.nz;
        for (int y = 0; y < NY; y++)
            for (int x = 0; x < NX - 1; x++) {              // X bonds of the plane
                int a = (Ha-1)*NY*(NX-1) + y*(NX-1) + x;
                int b =        0        + y*(NX-1) + x;
                c->mesh.emplace_back(a, b);
            }
        for (int y = 0; y < NY - 1; y++)
            for (int x = 0; x < NX; x++) {                 // Y bonds of the plane
                int a = up.nxb + (Ha-1)*NX*(NY-1) + y*NX + x;
                int b = lo.nxb +        0          + y*NX + x;
                c->mesh.emplace_back(a, b);
            }
        up.below = c.get(); lo.above = c.get();
        cuts.push_back(std::move(c));
    }
    // Stubs: first the top plane of each slab (it is "above" its upper cut), then the bottom.
    for (auto& sp : slabs) {
        Slab& s = *sp; use(s);
        if (s.below) {
            add_stubs(*s.grid, s.below->up_site0, NXY, chi_max, s.below->up_stub0, s.below->up_ghost0);
            s.grid->colors.push_back({});                  // stub colour class (never fired)
            for (int p = 0; p < NXY; p++) {
                Bond& b = s.grid->bonds[s.below->up_stub0 + p];
                Gate gc; gc.bond_id = b.id; gc.site_a = b.site_a; gc.site_b = b.site_b;
                gc.dir_a_to_b = b.dir_a; gc.dir_b_to_a = b.dir_b;
                s.grid->colors.back().push_back(gc);
            }
        }
        if (s.above) add_stubs(*s.grid, 0, NXY, chi_max, s.above->lo_stub0, s.above->lo_ghost0);

        if (s.below) { s.below->alloc_up.resize(NXY);
            for (int p = 0; p < NXY; p++) s.below->alloc_up[p] = s.grid->bonds[s.below->up_stub0 + p].chi_alloc; }
        if (s.above) { s.above->alloc_lo.resize(NXY);
            for (int p = 0; p < NXY; p++) s.above->alloc_lo[p] = s.grid->bonds[s.above->lo_stub0 + p].chi_alloc; }

        s.ws = std::make_unique<Workspace>(chi_max, MAX_DEGREE);
        s.ws->alloc_trotter_buffers(s.grid->n_bonds);
        RB_CHECK((rocblas_create_handle)(&s.handle));
        s.gops = std::make_unique<GateOps>(s.handle);
        s.meas = std::make_unique<Measures>(s.handle, *s.ws);

        for (int g : centers_full) {
            int z = g / NXY, y = (g / NX) % NY, x = g % NX;
            if (z >= s.z0 && z <= s.last_plane()) s.centers.push_back((z - s.z0)*NXY + y*NX + x);
        }
        s.state = std::make_unique<HeavyHexState>(*s.grid);
        s.state->init_heisenberg(*s.grid, s.centers);
        s.ctx = std::make_unique<TrotterColorCtx>(*s.grid, chi_max);
        s.nid.assign(s.grid->n_sites, 0.f); s.nloc.assign(s.grid->n_sites, 0.f); s.f.assign(s.grid->n_sites, 0.f);
        printf("[zslab] slab %d: card %d, z %d-%d (%d sites, %d bonds + %d stubs), %zu centre(s)\n",
               s.index, s.card, s.z0, s.last_plane(), s.n_real_sites, s.n_real_bonds,
               s.grid->n_bonds - s.n_real_bonds, s.centers.size());
    }
    for (auto& cp : cuts) {
        SlabCut& c = *cp;
        use(*c.up);
        alloc_lambda(c.lam_up, c.chi_up, NXY, chi_max);
        // plane-site tensor is up to degree 6 (4 in-plane + boff0 + stub): D * chi_max^6
        size_t scr = (size_t)D;
        int deg_max = 0;
        for (int p = 0; p < NXY; p++) deg_max = std::max(deg_max, (int)c.up->grid->sites[c.up_site0 + p].degree);
        for (int d = 0; d < deg_max; d++) scr *= (size_t)chi_max;
        HIP_CHECK(hipMalloc(&c.scratch_up, scr * sizeof(Scalar)));
        use(*c.lo);
        alloc_lambda(c.lam_lo, c.chi_lo, NXY, chi_max);
        printf("[zslab] cut at z-plane %d: slab %d above, slab %d below (%zu mesh bonds, scratch deg %d)\n",
               c.zplane, c.up->index, c.lo->index, c.mesh.size(), deg_max);
    }

    // ── Steps ──────────────────────────────────────────────────────────────────
    for (int step = 1; step <= n_steps; step++) {
        const double t0 = now_ms();
        float C_nl_val = 0.f;

        for (auto& c : cuts) inject_up(*c);

        // Colours 0,1,2,3,4: every slab at once. The cut Z-bonds are colour 5.
        for_all_slabs(slabs, [&](Slab& s) {
            for (int col = 0; col < 5; col++)
                do_trotter_one_color(*s.ctx, col, s.state->psi, s.state->messages, *s.grid,
                                     s.ptm, nullptr, *s.gops, *s.ws, chi_max, cutoff);
        });
        for (auto& c : cuts) forward_copy(*c);

        // Colour 5: fires the cut Z-bonds, on the slabs below the cuts.
        for_all_slabs(slabs, [&](Slab& s) {
            do_trotter_one_color(*s.ctx, 5, s.state->psi, s.state->messages, *s.grid,
                                 s.ptm, nullptr, *s.gops, *s.ws, chi_max, cutoff);
        });
        for (auto& c : cuts) reverse_copy(*c);

        // Site kick on every site of every slab.
        for_all_slabs(slabs, [&](Slab& s) {
            size_t tmp_sz = 0;
            for (auto& site : s.grid->sites) tmp_sz = std::max(tmp_sz, site_elems(*s.grid, site.id));
            Scalar* tmp; HIP_CHECK(hipMalloc(&tmp, tmp_sz * sizeof(Scalar)));
            for (auto& site : s.grid->sites)
                s.gops->apply_unary_gate(s.state->psi[site.id], site, *s.grid, P.site_ptm, tmp);
            HIP_CHECK(hipFree(tmp));
        });
        for (auto& c : cuts) refresh_ghosts(*c, chi_max);
        const double tm_gates = now_ms();

        for (auto& c : cuts) { inject_up(*c); inject_lo(*c); }
        int chi_actual = 1;
        for (auto& s : slabs) for (auto& b : s->grid->bonds) chi_actual = std::max(chi_actual, b.chi);
        double tm_il, tm_ct;

        // ── n(v,t): norm BP. Warm-up per slab, then sweep + exchange to convergence ──
        int ct_iter = 0; float ct_delta = 1e30f;
        if (do_nvt) slabs[0]->meas->nv_step() = step;
        if (do_nvt) for_all_slabs(slabs, [&](Slab& s) { s.meas->bp_converge_norm(*s.grid, s.state->psi, 20); });
        for (auto& c : cuts) freeze_stubs(*c, true);
        {
            const float bp_tol    = (bp_il_arg >= 0) ? -1.f : 1e-5f;
            const int   bp_max_il = (bp_il_arg >= 0) ? bp_il_arg : 200;
            float delta = 1e30f; int n_iter = 0;
            while (do_nvt && n_iter < bp_max_il && delta > bp_tol) {
                for (auto& c : cuts) exchange_norm(*c);
                std::vector<float> d(K, 1e30f);
                for_all_slabs(slabs, [&](Slab& s) { d[s.index] = s.meas->bp_norm_sweep_once(*s.grid, s.state->psi); });
                delta = 0.f; for (float x : d) delta = std::max(delta, x);
                n_iter++;
            }
            printf("[bp_interleaved] iter=%d  delta=%.2e\n", n_iter, (double)delta);
            tm_il = tm_ct = now_ms();
        }
        // ── C(t): centre-aware BP, same loop ────────────────────────────────────
        {
            for (auto& s : slabs) { use(*s); s->ctv = s->meas->alloc_ct_bp_v(*s->grid, s->state->messages, chi_max); }
            while (do_ct && ct_iter < 200 && ct_delta > 1e-5f) {
                for (auto& c : cuts) exchange_ct(*c, step);
                std::vector<float> d(K, 1e30f);
                for_all_slabs(slabs, [&](Slab& s) {
                    d[s.index] = s.meas->ct_bp_sweep(*s.grid, s.state->psi, s.state->messages, s.ctv, s.ct_center()); });
                ct_delta = 0.f; for (float x : d) ct_delta = std::max(ct_delta, x);
                ct_iter++;
            }
            printf("[ct_bp] iter=%d  delta=%.2e\n", ct_iter, (double)ct_delta);
            tm_ct = now_ms();
        }
        for (auto& c : cuts) freeze_stubs(*c, false);

        printf("STEP %d  chi %d  bp1 %d/%.2e  t %.2f\n", step, chi_actual,
               ct_iter, (double)(ct_iter > 0 ? ct_delta : 0.f),
               ((tm_gates - t0) + (tm_ct - tm_il)) / 1000.0);

        // ── C(t) product: every real site and bond once; a cut plane belongs to the slab above ──
        if (do_ct) {
            bool valid = true; double log_ct = 0.0, sign = 1.0;
            std::vector<decltype(slabs[0]->meas->partial_log_ct(*slabs[0]->grid, slabs[0]->state->psi, 0, {}, {}, nullptr))> part(K);
            for_all_slabs(slabs, [&](Slab& s) {
                // Ownership: the cut plane (first NXY sites + its in-plane X+Y mesh bonds) belongs
                // to the slab ABOVE. A slab with an `above` cut excludes those; the cut Z-bonds
                // (boff1, held here) are kept. Each site and bond is then counted exactly once.
                std::vector<bool> is(s.grid->n_sites, false), ib(s.grid->n_bonds, true);
                for (int i = (s.above ? NXY : 0); i < s.n_real_sites; i++) is[i] = true;
                for (int i = s.n_real_bonds; i < (int)s.grid->n_bonds; i++) ib[i] = false;  // stubs out
                if (s.above) for (auto& m : s.above->mesh) ib[m.second] = false;             // in-plane -> above
                part[s.index] = s.meas->partial_log_ct(*s.grid, s.state->psi, s.ct_center(), is, ib, &s.ctv);
            });
            printf("PLOGCT %d", step);
            for (auto& sp : slabs) {
                Slab& s = *sp; const auto& p = part[s.index];
                valid = valid && p.valid; log_ct += p.log_mag; sign *= p.sign;
                printf("  gpu%d sign %+.0f log %.7e valid %d", s.index, p.sign, p.log_mag, (int)p.valid);
            }
            printf("\n");
            if (valid) C_nl_val = (float)(sign * std::exp(log_ct));
        }
        for (auto& s : slabs) { use(*s); s->meas->free_ct_bp_v(s->ctv); }

        for (auto& c : cuts) zero_ghosts(*c);

        // ── n(v,t) profile ──────────────────────────────────────────────────────
        if (do_nvt) {
            for_all_slabs(slabs, [&](Slab& s) {
                s.meas->compute_pauli_profile(*s.grid, s.state->psi, s.nid.data(),
                                              /*skip_bp_converge=*/K > 1, s.nloc.data(), s.f.data());
            });
            printf("PAULI_NL %d", step);
            for (auto& sp : slabs) {
                Slab& s = *sp; const float w = (float)s.nz / (float)NZ;
                for (int i = (s.above ? NXY : 0); i < s.n_real_sites; i++) printf(" %.7f", s.nid[i] * w);
            }
            printf("\nPAULI_NLOC %d", step);
            for (auto& sp : slabs) {
                Slab& s = *sp;
                for (int i = (s.above ? NXY : 0); i < s.n_real_sites; i++) printf(" %.7e", s.nloc[i]);
            }
            printf("\n");
        }
        {
            const double tm_end = now_ms();
            printf("TIME %d  gates %.2f  ct_bp %.2f  total %.2f\n",
                   step, (tm_gates - t0) / 1000.0, (tm_ct - tm_il) / 1000.0, (tm_end - t0) / 1000.0);
            int cmin = 1 << 30, cmax = 0, nb = 0; double csum = 0.0, c4sum = 0.0;
            for (auto& s : slabs) for (const auto& bd : s->grid->bonds) {
                cmin = std::min(cmin, bd.chi); cmax = std::max(cmax, bd.chi);
                csum += bd.chi; c4sum += std::pow((double)bd.chi, 4.0); nb++;
            }
            printf("CHISTAT %d  min %d  mean %.2f  max %d  rms4 %.2f  bonds %d\n",
                   step, cmin, csum / nb, cmax, std::pow(c4sum / nb, 0.25), nb);
        }
        if (do_ct) printf("C_NL %d %+.6f\n", step, (double)C_nl_val);
        fflush(stdout);
    }
    return 0;
}

} // namespace zslab
