#pragma once
/*
 * strips.hpp — a rectangular lattice split into k horizontal strips, one strip per card.
 *
 * Layout-independent part of the split programs. The generated program
 * (scripts/gen_rect_split.py → examples/main_split_rect{NY}x{NX}_k{K}.cpp) only fills a
 * table of strips and calls run_split(). With two strips this does, step by step, what
 * the hand-written two-card program (main_pauli_sweep_2gpu_rect*.cpp) does.
 *
 * ── The picture ─────────────────────────────────────────────────────────────────
 *
 *   A cut is a lattice row c (odd) stored on BOTH sides: it is the last row of the
 *   strip above and row 0 of the strip below.
 *
 *        strip above:   rows ... c-1, c      + stub bonds below row c  → ghost sites
 *        strip below:   rows c, c+1, ...     + stub bonds above row c  → ghost sites
 *
 *   Bonds a side does not hold are replaced by stub bonds to ghost sites, and their
 *   weights (Lambda) come from the other side:
 *        above: stubs stand for the cut bonds  c → c+1  (colour 3, held below: "boff1")
 *        below: stubs stand for the bonds    c-1 → c    (colour 2, held above: "boff0")
 *
 *   One step, for all strips and all cuts:
 *        inject Lambda into the stubs of the strips above the cuts
 *        colours 0,1,2 on every strip (parallel)       row c is evolved ABOVE
 *        forward copy of row c: above → below, Lambda(boff0) → below
 *        colour 3 on every strip (parallel)            row c is evolved BELOW
 *        reverse copy of row c: below → above, Lambda(cut) → above
 *        site kick, ghost refresh
 *        n(v,t): norm BP, one sweep per strip then exchange at every cut, to convergence
 *        C(t):   centre-aware BP, same loop; product over strips (each site/bond once)
 *
 *   A middle strip plays "below" at its top cut and "above" at its bottom cut.
 *   All cut rows are odd, so every cut is at the same moment of the step.
 *
 * Ownership (for C(t) and n(v,t)): a cut row belongs to the strip above.
 *
 * Cards: Strip::card is the physical device. Several strips may share a card
 * (--cards=0,0,0) for debugging; colour lanes (--streams) need one card per strip.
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

namespace split {

static inline double now_ms() {
    auto t = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t.time_since_epoch()).count();
}

struct Cut;

/* What the generated program says about one strip. */
struct StripSpec {
    int row0;                                              // first lattice row of the strip
    int ny;                                                // number of rows (cut rows included)
    std::function<std::shared_ptr<Grid>(int chi_max, int row0)> make_grid;
    PtmFn ptm;                                             // bond PTM by LOCAL bond id
    int*  perturb_local;                                   // where ptm reads the perturbed local bond (-1: none)
};

/* One strip on one card. */
struct Strip {
    int index = 0, card = 0;
    int row0 = 0, ny = 0, nx = 0;
    int n_real_sites = 0, n_real_bonds = 0, n_h = 0;       // without ghosts / stubs; n_h = horizontal bonds
    std::shared_ptr<Grid>            grid;
    std::unique_ptr<Workspace>       ws;
    rocblas_handle                   handle = nullptr;
    std::unique_ptr<GateOps>         gops;
    std::unique_ptr<Measures>        meas;
    std::unique_ptr<HeavyHexState>   state;
    std::unique_ptr<TrotterColorCtx> ctx;
    PtmFn                            ptm = nullptr;
    std::vector<int>                 centers;              // local site ids of the centres in this strip
    Cut* above = nullptr;                                  // cut at row0 (this strip is "below" there)
    Cut* below = nullptr;                                  // cut at the last row (this strip is "above" there)
    std::vector<Scalar*>             ctv;                  // chi-vectors of the centre-aware BP
    std::vector<float>               nid, nloc, f;         // n(v,t) of the current step
    int last_row() const { return row0 + ny - 1; }
    int ct_center() const { return centers.empty() ? -1 : centers[0]; }
};

/* One cut: lattice row `row`, between strip `up` (above) and strip `lo` (below).
 * Names follow the two-card program: boff0 = bonds row-1 → row held by `up`;
 * boff1 = bonds row → row+1 held by `lo` (the cut bonds). */
struct Cut {
    int row = 0, nx = 0;
    Strip* up = nullptr; Strip* lo = nullptr;
    // local ids in up's grid
    int up_site0 = 0, up_h0 = 0, up_boff0 = 0, up_stub0 = 0, up_ghost0 = 0;
    // local ids in lo's grid (its row 0: sites 0.., H bonds 0..)
    int lo_boff1 = 0, lo_stub0 = 0, lo_ghost0 = 0;
    std::vector<Scalar*> lam_up, lam_lo;                   // Lambda for the stubs of up / lo (chi_max^2 each)
    std::vector<int>     chi_up, chi_lo;                   // their current bond dimensions
    std::vector<int>     alloc_up, alloc_lo;               // allocated dimension of the stubs (1 outside the lightcone)
    Scalar* scratch_up = nullptr;                          // one site tensor, on up's card
};

static inline void use(const Strip& s) { HIP_CHECK(hipSetDevice(s.card)); }

static inline void card_copy(void* dst, int dcard, const void* src, int scard, size_t bytes) {
    if (dcard == scard) HIP_CHECK(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice));
    else                HIP_CHECK(hipMemcpyPeer(dst, dcard, src, scard, bytes));
}

/* fn(strip) on every strip at once, one host thread per strip. */
template <typename F>
static inline void for_all_strips(std::vector<std::unique_ptr<Strip>>& strips, F fn) {
    std::vector<std::thread> th;
    for (auto& sp : strips) th.emplace_back([&fn, s = sp.get()]() { use(*s); fn(*s); });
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

/* ── Stubs and ghost sites ────────────────────────────────────────────────────
 * Adds, for every column, a ghost site and a stub bond from the site (site0+col) to it.
 * The stub takes the first free direction of the site and becomes its last tensor mode. */
static inline void add_stubs(Grid& g, int site0, int nx, int chi_max, int& stub0, int& ghost0) {
    stub0  = g.n_bonds;
    ghost0 = g.n_sites;
    for (int col = 0; col < nx; col++) {
        Site ghost{};
        ghost.id = ghost0 + col; ghost.degree = 0;
        for (int d = 0; d < MAX_DEGREE; d++)
            ghost.bond_id[d] = ghost.neighbor_id[d] = ghost.bond_local[d] = -1;
        g.sites.push_back(ghost);
        g.n_sites++;

        int s = site0 + col, slot = -1;
        for (int d = 0; d < MAX_DEGREE; d++)
            if (g.sites[s].bond_id[d] < 0) { slot = d; break; }

        Bond b{};
        b.id = stub0 + col; b.site_a = s; b.site_b = ghost0 + col;
        b.dir_a = slot; b.dir_b = 0; b.chi = 1; b.chi_alloc = chi_max;
        g.bonds.push_back(b);

        Site& real = g.sites[s];
        real.bond_id[slot] = b.id; real.bond_local[slot] = real.degree;
        real.neighbor_id[slot] = ghost0 + col; real.degree++;

        Site& gs = g.sites[ghost0 + col];
        gs.bond_id[0] = b.id; gs.bond_local[0] = 0; gs.neighbor_id[0] = s; gs.degree = 1;
    }
    g.n_bonds += nx;
}

static inline void alloc_lambda(std::vector<Scalar*>& lam, std::vector<int>& chi, int nx, int chi_max) {
    lam.assign(nx, nullptr); chi.assign(nx, 1);
    const size_t msz = (size_t)chi_max * chi_max * sizeof(Scalar);
    for (int col = 0; col < nx; col++) {
        HIP_CHECK(hipMalloc(&lam[col], msz));
        HIP_CHECK(hipMemset(lam[col], 0, msz));
        Scalar one = 1;
        HIP_CHECK(hipMemcpy(lam[col], &one, sizeof(Scalar), hipMemcpyHostToDevice));
    }
}

/* ── Lambda → stub messages (both directions of each stub) ───────────────────── */
static inline void inject_up(Cut& c) {          // stubs of the strip above
    Strip& s = *c.up; use(s);
    for (int col = 0; col < c.nx; col++) {
        int sid = c.up_stub0 + col, chi = c.chi_up[col];
        size_t sz = (size_t)chi * chi * sizeof(Scalar);
        s.grid->bonds[sid].chi = chi;
        HIP_CHECK(hipMemcpy(s.state->messages[2*sid],   c.lam_up[col], sz, hipMemcpyDeviceToDevice));
        HIP_CHECK(hipMemcpy(s.state->messages[2*sid+1], c.lam_up[col], sz, hipMemcpyDeviceToDevice));
    }
}
static inline void inject_lo(Cut& c) {          // stubs of the strip below
    Strip& s = *c.lo; use(s);
    for (int col = 0; col < c.nx; col++) {
        int sid = c.lo_stub0 + col, chi = c.chi_lo[col];
        size_t sz = (size_t)chi * chi * sizeof(Scalar);
        s.grid->bonds[sid].chi = chi;
        HIP_CHECK(hipMemcpy(s.state->messages[2*sid],   c.lam_lo[col], sz, hipMemcpyDeviceToDevice));
        HIP_CHECK(hipMemcpy(s.state->messages[2*sid+1], c.lam_lo[col], sz, hipMemcpyDeviceToDevice));
    }
}

/* ── Forward copy: row c, above → below (after colours 0..2) ─────────────────────
 * The two sides store the cut-row tensor with their last two bond modes in opposite
 * order (above: [.., boff0, stub]; below: [.., boff1, stub]), so the tensor is
 * transposed on the way once the stub carries a real bond dimension. Tensors are always
 * copied, also when all bonds have chi = 1 (sign fix of 2026-11-29). */
static inline void forward_copy(Cut& c) {
    Strip& up = *c.up; Strip& lo = *c.lo;
    Grid& gu = *up.grid; Grid& gl = *lo.grid;
    for (int k = 0; k < c.nx - 1; k++)
        gl.bonds[k].chi = std::min(gu.bonds[c.up_h0 + k].chi, gl.bonds[k].chi_alloc);
    use(up); HIP_CHECK(hipDeviceSynchronize());
    for (int col = 0; col < c.nx; col++) {
        int s0 = c.up_site0 + col, s1 = col;
        size_t sz = site_elems(gu, s0);
        if (gu.bonds[c.up_stub0 + col].chi <= 1) {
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
            if (sv.bond_id[d] == c.up_boff0 + col) slot_b  = d;
            if (sv.bond_id[d] == c.up_stub0 + col) slot_st = d;
        }
        int ndim = deg + 1; int perm[MAX_DEGREE+1];
        for (int i = 0; i < ndim; i++) perm[i] = i;
        std::swap(perm[slot_b], perm[slot_st]);
        use(up);
        gpu_tensor_permute(up.state->psi[s0], c.scratch_up, chis, perm, ndim, (int)sz);
        card_copy(lo.state->psi[s1], lo.card, c.scratch_up, up.card, sz * sizeof(Scalar));
    }
    // Lambda of boff0 (message from above into row c) → stubs of the strip below.
    for (int col = 0; col < c.nx; col++) {
        int b = c.up_boff0 + col, chi = gu.bonds[b].chi;
        card_copy(c.lam_lo[col], lo.card, up.state->messages[2*b], up.card, (size_t)chi * chi * sizeof(Scalar));
        c.chi_lo[col] = chi;
    }
    inject_lo(c);
    HIP_CHECK(hipDeviceSynchronize());
}

/* ── Reverse copy: row c, below → above (after colour 3) ─────────────────────── */
static inline void reverse_copy(Cut& c) {
    Strip& up = *c.up; Strip& lo = *c.lo;
    Grid& gu = *up.grid; Grid& gl = *lo.grid;
    for (int k = 0; k < c.nx - 1; k++)
        gu.bonds[c.up_h0 + k].chi = std::min(gl.bonds[k].chi, gu.bonds[c.up_h0 + k].chi_alloc);
    use(lo); HIP_CHECK(hipDeviceSynchronize());
    for (int col = 0; col < c.nx; col++) {
        int s1 = col, s0 = c.up_site0 + col;
        size_t sz = site_elems(gl, s1);
        const Site& sv = gl.sites[s1];
        int chis[MAX_DEGREE+1]; int deg = 0;
        for (int d = 0; d < MAX_DEGREE; d++)
            if (sv.bond_id[d] >= 0) chis[deg++] = gl.bonds[sv.bond_id[d]].chi;
        chis[deg] = D;
        int slot_b = -1, slot_st = -1;
        for (int d = 0; d < MAX_DEGREE; d++) {
            if (sv.bond_id[d] == c.lo_boff1 + col) slot_b  = d;
            if (sv.bond_id[d] == c.lo_stub0 + col) slot_st = d;
        }
        int ndim = deg + 1; int perm[MAX_DEGREE+1];
        for (int i = 0; i < ndim; i++) perm[i] = i;
        std::swap(perm[slot_b], perm[slot_st]);
        use(up);
        card_copy(c.scratch_up, up.card, lo.state->psi[s1], lo.card, sz * sizeof(Scalar));
        gpu_tensor_permute(c.scratch_up, up.state->psi[s0], chis, perm, ndim, (int)sz);
    }
    // Lambda of the cut bonds (message from below into row c) → stubs of the strip above.
    for (int col = 0; col < c.nx; col++) {
        int b = c.lo_boff1 + col, chi = gl.bonds[b].chi;
        card_copy(c.lam_up[col], up.card, lo.state->messages[2*b+1], lo.card, (size_t)chi * chi * sizeof(Scalar));
        c.chi_up[col] = chi;
    }
    inject_up(c);
    HIP_CHECK(hipDeviceSynchronize());
}

/* ── Ghost sites: tensor = diagonal of Lambda in the I component (after the kick) ── */
static inline void refresh_ghosts_side(Strip& s, int ghost0, const std::vector<Scalar*>& lam,
                                       const std::vector<int>& chis, const std::vector<int>& alloc,
                                       int nx, int chi_max) {
    std::vector<Scalar> lam_h((size_t)chi_max * chi_max), psi_h((size_t)chi_max * D, 0);
    use(s);
    for (int col = 0; col < nx; col++) {
        int chi = chis[col];
        HIP_CHECK(hipMemcpy(lam_h.data(), lam[col], (size_t)chi * chi * sizeof(Scalar), hipMemcpyDeviceToHost));
        std::fill(psi_h.begin(), psi_h.end(), (Scalar)0);
        for (int i = 0; i < chi; i++) psi_h[(size_t)i * D + 0] = lam_h[(size_t)i * chi + i];
        HIP_CHECK(hipMemset(s.state->psi[ghost0 + col], 0, (size_t)alloc[col] * D * sizeof(Scalar)));
        HIP_CHECK(hipMemcpy(s.state->psi[ghost0 + col], psi_h.data(), (size_t)chi * D * sizeof(Scalar), hipMemcpyHostToDevice));
    }
}
static inline void refresh_ghosts(Cut& c, int chi_max) {
    refresh_ghosts_side(*c.up, c.up_ghost0, c.lam_up, c.chi_up, c.alloc_up, c.nx, chi_max);
    refresh_ghosts_side(*c.lo, c.lo_ghost0, c.lam_lo, c.chi_lo, c.alloc_lo, c.nx, chi_max);
}
static inline void zero_ghosts(Cut& c) {
    use(*c.up);
    for (int col = 0; col < c.nx; col++)
        HIP_CHECK(hipMemset(c.up->state->psi[c.up_ghost0 + col], 0, (size_t)c.alloc_up[col] * D * sizeof(Scalar)));
    use(*c.lo);
    for (int col = 0; col < c.nx; col++)
        HIP_CHECK(hipMemset(c.lo->state->psi[c.lo_ghost0 + col], 0, (size_t)c.alloc_lo[col] * D * sizeof(Scalar)));
}
/* During the BPs the stubs are frozen (chi_alloc = 1): they are not updated by a sweep,
 * so the messages received from the other side are kept. Afterwards each stub gets back
 * the dimension it was allocated with. */
static inline void freeze_stubs(Cut& c, bool frozen) {
    for (int col = 0; col < c.nx; col++) {
        c.up->grid->bonds[c.up_stub0 + col].chi_alloc = frozen ? 1 : c.alloc_up[col];
        c.lo->grid->bonds[c.lo_stub0 + col].chi_alloc = frozen ? 1 : c.alloc_lo[col];
    }
}

/* ── Exchange at a cut, norm BP (for n(v,t)) ─────────────────────────────────────
 *   below, cut bond, message row c+1 → c    → above, stub, message ghost → row c
 *   above, boff0,    message row c-1 → c    → below, stub, message ghost → row c */
static inline void exchange_norm(Cut& c) {
    Strip& up = *c.up; Strip& lo = *c.lo;
    for (int col = 0; col < c.nx; col++) {
        int b1 = c.lo_boff1 + col, b0 = c.up_boff0 + col;
        int chi_cut = lo.grid->bonds[b1].chi, chi_b0 = up.grid->bonds[b0].chi;
        if (chi_cut > 1) {
            use(lo);
            Scalar* p = lo.meas->norm_bp_msg_ptr(b1, 1);
            if (p) {
                size_t sz = (size_t)chi_cut * chi_cut * sizeof(Scalar);
                use(up);
                Scalar* d; HIP_CHECK(hipMalloc(&d, sz));
                card_copy(d, up.card, p, lo.card, sz);
                up.meas->set_norm_bp_msg(c.up_stub0 + col, 1, d, chi_cut);
                HIP_CHECK(hipFree(d));
            }
        }
        if (chi_b0 > 1) {
            use(up);
            Scalar* p = up.meas->norm_bp_msg_ptr(b0, 0);
            if (p) {
                size_t sz = (size_t)chi_b0 * chi_b0 * sizeof(Scalar);
                use(lo);
                Scalar* d; HIP_CHECK(hipMalloc(&d, sz));
                card_copy(d, lo.card, p, up.card, sz);
                lo.meas->set_norm_bp_msg(c.lo_stub0 + col, 1, d, chi_b0);
                HIP_CHECK(hipFree(d));
            }
        }
    }
}

/* ── Exchange at a cut, centre-aware BP (for C(t)); same two messages, chi-vectors ── */
static inline void exchange_ct(Cut& c, int step) {
    Strip& up = *c.up; Strip& lo = *c.lo;
    for (int col = 0; col < c.nx; col++) {
        int b1 = c.lo_boff1 + col, b0 = c.up_boff0 + col;
        int chi_cut = lo.grid->bonds[b1].chi, chi_b0 = up.grid->bonds[b0].chi;
        if (chi_cut != up.grid->bonds[c.up_stub0 + col].chi || chi_b0 != lo.grid->bonds[c.lo_stub0 + col].chi)
            fprintf(stderr, "[ct_bp] step %d cut row %d col %d: stub chi mismatch (cut %d vs stub %d; boff0 %d vs stub %d)\n",
                    step, c.row, col, chi_cut, up.grid->bonds[c.up_stub0 + col].chi,
                    chi_b0, lo.grid->bonds[c.lo_stub0 + col].chi);
        use(up);
        card_copy(up.ctv[2*(c.up_stub0 + col) + 1], up.card, lo.ctv[2*b1 + 1], lo.card, (size_t)chi_cut * sizeof(Scalar));
        use(lo);
        card_copy(lo.ctv[2*(c.lo_stub0 + col) + 1], lo.card, up.ctv[2*b0], up.card, (size_t)chi_b0 * sizeof(Scalar));
    }
}

/* ── Exact PTM of one bond with coupling J (for --perturb-bond) ──────────────── */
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
/* The perturbed PTM, shared by the per-strip PTM functions of the generated program. */
inline std::vector<float>& perturb_ptm_storage() { static std::vector<float> v; return v; }
/* --gate-ptm=FILE: one gate for every bond, in place of the generated table. */
inline std::vector<float>& gate_ptm_storage() { static std::vector<float> v; return v; }
static inline const float* gate_ptm_all(int) { return gate_ptm_storage().data(); }

/* ── Everything the generated program passes to run_split ────────────────────── */
struct SplitProgram {
    std::string tag;                 // e.g. "rect21x11_k3"
    int nx = 0, ny = 0;              // the whole lattice
    float eps = 0.1f;                // Trotter epsilon of the PTM tables
    const float* site_ptm = nullptr; // 4×4 site kick
    std::vector<StripSpec> strips;   // top to bottom; consecutive strips share one row
};

static inline int run_split(const SplitProgram& P, int argc, char** argv) {
    int   chi_max = (argc > 1) ? atoi(argv[1]) : 100;
    int   n_steps = (argc > 2) ? atoi(argv[2]) : 40;
    float cutoff  = (argc > 3) ? atof(argv[3]) : 1e-3f;
    const int NX = P.nx, NY = P.ny, K = (int)P.strips.size();
    std::vector<int> centers_full;
    int   perturb_bond = -1; float perturb_J = 0.8f;
    std::string perturb_ptm_file;                          // 256 numbers: the gate of the perturbed bond, table layout
    std::string gate_ptm_file;                             // 256 numbers: the gate of every bond
    bool  do_ct = true, do_nvt = true;
    int   bp_il_arg = -1;
    float v_hop = -1.f;                                    // lightcone allocation (off by default)
    int   rung_period = 1;                                 // keep the vertical bonds of every K-th column only
    bool  brick = false;                                   // brick wall: a hexagonal lattice drawn on the square one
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
        if (a.substr(0,8) == "--v_hop=")  { v_hop = atof(argv[i]+8); continue; }
        if (a.substr(0,8) == "--rungs=")  { rung_period = atoi(argv[i]+8); continue; }
        if (a == "--brick")               { brick = true; continue; }
        if (a.substr(0,9) == "--bp-max=") { continue; }   // accepted for script compatibility; not used
        if (a.substr(0,8) == "--cards=") {
            const char* p = argv[i]+8; int k = 0;
            while (*p && k < K) { cards[k++] = atoi(p); while (*p && *p != ',') p++; if (*p == ',') p++; }
            if (k != K) { fprintf(stderr, "--cards needs %d entries\n", K); return 1; }
            continue;
        }
        if (a.substr(0,9) == "--center=") {
            centers_full.clear();
            const char* p = argv[i]+9;
            while (*p) { centers_full.push_back(atoi(p) - 1); while (*p && *p != ',') p++; if (*p == ',') p++; }
            continue;
        }
        if (a.substr(0,15) == "--perturb-bond=") {
            const char* p = argv[i]+15; perturb_bond = atoi(p);
            const char* comma = strchr(p, ','); if (comma) perturb_J = atof(comma+1);
            continue;
        }
        if (a.substr(0,14) == "--perturb-ptm=") { perturb_ptm_file = a.substr(14); continue; }
        if (a.substr(0,11) == "--gate-ptm=")    { gate_ptm_file = a.substr(11); continue; }
        fprintf(stderr, "unknown option %s\n", a.c_str()); return 1;
    }
    if (centers_full.empty()) centers_full.push_back((NY/2) * NX + NX/2);
    if (v_hop > 0.f && do_ct) {
        printf("[split] --v_hop: C(t) is switched off (its BP is not written for a partial allocation)\n");
        do_ct = false;
    }
    // Lightcone: a site is inside if it is within (int)(v_hop*n_steps) hops of a centre,
    // counted on the whole lattice, so a cone crosses the cuts.
    const int lc_radius = (v_hop > 0.f) ? (int)(v_hop * n_steps) : -1;
    auto in_cone = [&](int r, int c) {
        if (lc_radius < 0) return true;
        for (int g : centers_full) if (std::abs(r - g / NX) + std::abs(c - g % NX) <= lc_radius) return true;
        return false;
    };

    printf("[split %s] %dx%d lattice, %d strips, chi=%d  n_steps=%d  cutoff=%.0e  centers=%zu  observables=%s%s\n",
           P.tag.c_str(), NY, NX, K, chi_max, n_steps, (double)cutoff, centers_full.size(),
           do_ct ? "C(t) " : "", do_nvt ? "n(v,t)" : "");

    // ── Perturbed bond: lattice bond id → local bond id of every strip that holds it ──
    //   lattice: H bonds r·(NX−1)+c, then V bonds NY·(NX−1) + r·NX + c (r → r+1)
    for (int i = 0; i < K; i++) if (P.strips[i].perturb_local) *P.strips[i].perturb_local = -1;
    if (perturb_bond >= 0) {
        const int NH = NY * (NX - 1);
        for (int i = 0; i < K; i++) {
            const StripSpec& sp = P.strips[i];
            int local = -1;
            if (perturb_bond < NH) {
                int r = perturb_bond / (NX-1), c = perturb_bond % (NX-1);
                if (r >= sp.row0 && r <= sp.row0 + sp.ny - 1) local = (r - sp.row0) * (NX-1) + c;
            } else {
                int bv = perturb_bond - NH, r = bv / NX, c = bv % NX;
                if (r >= sp.row0 && r <= sp.row0 + sp.ny - 2) local = sp.ny * (NX-1) + (r - sp.row0) * NX + c;
            }
            if (sp.perturb_local) *sp.perturb_local = local;
            printf("[split] perturb bond %d (J=%.3f): strip %d local bond %d\n", perturb_bond, perturb_J, i, local);
        }
        perturb_ptm_storage() = perturbed_ptm(perturb_J, P.eps);
        if (!perturb_ptm_file.empty()) {
            FILE* f = fopen(perturb_ptm_file.c_str(), "r");
            int got = 0;
            if (f) { for (; got < 256 && fscanf(f, "%f", &perturb_ptm_storage()[got]) == 1; got++) {} fclose(f); }
            if (got != 256) { fprintf(stderr, "--perturb-ptm=%s: need 256 numbers, read %d\n", perturb_ptm_file.c_str(), got); return 1; }
            printf("[split] perturbed bond gate read from %s\n", perturb_ptm_file.c_str());
        }
    }

    if (!gate_ptm_file.empty()) {
        gate_ptm_storage().assign(256, 0.f);
        FILE* f = fopen(gate_ptm_file.c_str(), "r");
        int got = 0;
        if (f) { for (; got < 256 && fscanf(f, "%f", &gate_ptm_storage()[got]) == 1; got++) {} fclose(f); }
        if (got != 256) { fprintf(stderr, "--gate-ptm=%s: need 256 numbers, read %d\n", gate_ptm_file.c_str(), got); return 1; }
        printf("[split] every bond uses the gate read from %s\n", gate_ptm_file.c_str());
    }

    // ── Strips ───────────────────────────────────────────────────────────────
    std::vector<std::unique_ptr<Strip>> strips;
    for (int i = 0; i < K; i++) {
        auto s = std::make_unique<Strip>();
        s->index = i; s->card = cards[i];
        s->row0 = P.strips[i].row0; s->ny = P.strips[i].ny; s->nx = NX; s->ptm = P.strips[i].ptm;
        if (!gate_ptm_file.empty()) s->ptm = gate_ptm_all;
        use(*s);
        s->grid = P.strips[i].make_grid(chi_max, s->row0);
        s->n_real_sites = s->grid->n_sites; s->n_real_bonds = s->grid->n_bonds;
        s->n_h = s->ny * (NX - 1);
        strips.push_back(std::move(s));
    }
    // ── Cuts: the shared row of two consecutive strips ───────────────────────
    std::vector<std::unique_ptr<Cut>> cuts;
    for (int i = 0; i + 1 < K; i++) {
        Strip& up = *strips[i]; Strip& lo = *strips[i+1];
        if (up.last_row() != lo.row0 || lo.row0 % 2 == 0) {
            fprintf(stderr, "strips %d and %d must share one odd row (got rows %d..%d and %d..%d)\n",
                    i, i+1, up.row0, up.last_row(), lo.row0, lo.last_row());
            return 1;
        }
        auto c = std::make_unique<Cut>();
        c->row = lo.row0; c->nx = NX; c->up = &up; c->lo = &lo;
        c->up_site0 = (up.ny - 1) * NX;
        c->up_h0    = (up.ny - 1) * (NX - 1);
        c->up_boff0 = up.n_h + (up.ny - 2) * NX;
        c->lo_boff1 = lo.n_h;
        up.below = c.get(); lo.above = c.get();
        cuts.push_back(std::move(c));
    }
    // Stubs: first the bottom of each strip (it is "above" its lower cut), then the top.
    for (auto& sp : strips) {
        Strip& s = *sp; use(s);
        if (s.below) {
            add_stubs(*s.grid, s.below->up_site0, NX, chi_max, s.below->up_stub0, s.below->up_ghost0);
            // The stub bonds as one more colour class (never fired; kept as in the two-card program).
            s.grid->colors.push_back({});
            for (int col = 0; col < NX; col++) {
                Bond& b = s.grid->bonds[s.below->up_stub0 + col];
                Gate gc; gc.bond_id = b.id; gc.site_a = b.site_a; gc.site_b = b.site_b;
                gc.dir_a_to_b = b.dir_a; gc.dir_b_to_a = b.dir_b;
                s.grid->colors.back().push_back(gc);
            }
        }
        if (s.above) add_stubs(*s.grid, 0, NX, chi_max, s.above->lo_stub0, s.above->lo_ghost0);

        // Lightcone allocation, same rule as Grid::apply_lightcone: a bond keeps chi_max if
        // either end is inside a cone. A ghost stands for the site of the neighbouring strip,
        // so a stub gets the allocation of the bond it stands for.
        if (lc_radius >= 0) {
            auto inside = [&](int sid) {
                if (sid < s.n_real_sites) return in_cone(s.row0 + sid / NX, sid % NX);
                if (s.below && sid >= s.below->up_ghost0 && sid < s.below->up_ghost0 + NX)
                    return in_cone(s.last_row() + 1, sid - s.below->up_ghost0);
                return in_cone(s.row0 - 1, sid - s.above->lo_ghost0);
            };
            int n_full = 0;
            for (auto& b : s.grid->bonds) {
                b.chi_alloc = (inside(b.site_a) || inside(b.site_b)) ? chi_max : 1;
                n_full += (b.chi_alloc > 1);
            }
            printf("[split] strip %d: lightcone v_hop=%.3f radius %d: %d of %d bonds allocated\n",
                   s.index, (double)v_hop, lc_radius, n_full, s.grid->n_bonds);
        }
        // --rungs=K: a lattice with longer loops. The vertical bonds of the columns that are
        // not multiples of K are switched off (dimension 1, never fired, skipped by the BPs),
        // so the shortest loop has 2K+2 bonds. One strip only.
        if (rung_period > 1 && K == 1) {
            int n_off = 0;
            for (int b = s.n_h; b < s.n_real_bonds; b++)
                if (((b - s.n_h) % NX) % rung_period != 0) { s.grid->bonds[b].chi_alloc = 1; n_off++; }
            printf("[split] --rungs=%d: %d vertical bonds switched off, shortest loop %d bonds\n",
                   rung_period, n_off, 2 * rung_period + 2);
        }
        // --brick: the vertical bond (r,c)-(r+1,c) is kept only when r+c is even. Every site
        // then has its two horizontal bonds and one vertical bond, alternately up and down:
        // the hexagonal lattice in its brick-wall drawing, shortest loop 6 bonds. One strip only.
        if (brick && K == 1) {
            int n_off = 0;
            for (int b = s.n_h; b < s.n_real_bonds; b++) {
                int r = (b - s.n_h) / NX, c = (b - s.n_h) % NX;
                if ((r + c) % 2 != 0) { s.grid->bonds[b].chi_alloc = 1; n_off++; }
            }
            printf("[split] --brick: %d vertical bonds switched off, hexagonal lattice, shortest loop 6 bonds\n", n_off);
        }
        if (s.below) { s.below->alloc_up.resize(NX);
            for (int col = 0; col < NX; col++) s.below->alloc_up[col] = s.grid->bonds[s.below->up_stub0 + col].chi_alloc; }
        if (s.above) { s.above->alloc_lo.resize(NX);
            for (int col = 0; col < NX; col++) s.above->alloc_lo[col] = s.grid->bonds[s.above->lo_stub0 + col].chi_alloc; }

        s.ws = std::make_unique<Workspace>(chi_max, MAX_DEGREE);
        s.ws->alloc_trotter_buffers(s.grid->n_bonds);
        RB_CHECK((rocblas_create_handle)(&s.handle));
        s.gops = std::make_unique<GateOps>(s.handle);
        s.meas = std::make_unique<Measures>(s.handle, *s.ws);

        for (int g : centers_full) {
            int r = g / NX, cc = g % NX;
            if (r >= s.row0 && r <= s.last_row()) s.centers.push_back((r - s.row0) * NX + cc);
        }
        s.state = std::make_unique<HeavyHexState>(*s.grid);
        s.state->init_heisenberg(*s.grid, s.centers);
        s.ctx = std::make_unique<TrotterColorCtx>(*s.grid, chi_max);
        s.nid.assign(s.grid->n_sites, 0.f); s.nloc.assign(s.grid->n_sites, 0.f); s.f.assign(s.grid->n_sites, 0.f);
        printf("[split] strip %d: card %d, rows %d-%d (%d sites, %d bonds + %d stubs), %zu centre(s)\n",
               s.index, s.card, s.row0, s.last_row(), s.n_real_sites, s.n_real_bonds,
               s.grid->n_bonds - s.n_real_bonds, s.centers.size());
    }
    for (auto& cp : cuts) {
        Cut& c = *cp;
        use(*c.up);
        alloc_lambda(c.lam_up, c.chi_up, NX, chi_max);
        HIP_CHECK(hipMalloc(&c.scratch_up, (size_t)D * chi_max * chi_max * chi_max * chi_max * sizeof(Scalar)));
        use(*c.lo);
        alloc_lambda(c.lam_lo, c.chi_lo, NX, chi_max);
        printf("[split] cut at row %d: strip %d above, strip %d below\n", c.row, c.up->index, c.lo->index);
    }

    // Tensor dump for exact contractions offline (one strip only). Per call: tensors_<t><tag>.txt
    // (site, degree, then bond id and dimension of each tensor mode in storage order; the Pauli
    // index is the last mode; "B id a b chi" per bond; "L id v1 v2 ..." = diagonal of the stored
    // bond message from site a) and psi_<t><tag>.bin (the tensors one after the other,
    // column-major, in the program's Scalar type).
    auto dump_tensors = [&](int step, const char* tag) {
        const char* dd = getenv("NV_DUMP_DIR");
        if (!dd || K != 1) return;
        int s0 = 1, s1 = n_steps;
        if (const char* r = getenv("NV_DUMP_STEPS")) sscanf(r, "%d-%d", &s0, &s1);
        if (step < s0 || step > s1) return;
        Strip& s = *strips[0]; use(s);
        char fn[1024];
        snprintf(fn, sizeof fn, "%s/tensors_%d%s.txt", dd, step, tag); FILE* ft = fopen(fn, "w");
        snprintf(fn, sizeof fn, "%s/psi_%d%s.bin", dd, step, tag);     FILE* fb = fopen(fn, "wb");
        if (ft && fb) {
            fprintf(ft, "# step %d  sites %d  nx %d  ny %d  D %d  bytes_per_number %zu\n",
                    step, s.n_real_sites, NX, NY, D, sizeof(Scalar));
            std::vector<Scalar> h;
            for (int v = 0; v < s.n_real_sites; v++) {
                const Site& sv = s.grid->sites[v];
                std::vector<std::pair<int,int>> modes(sv.degree);
                for (int d = 0; d < MAX_DEGREE; d++)
                    if (sv.bond_id[d] >= 0) modes[sv.bond_local[d]] = {sv.bond_id[d], s.grid->bonds[sv.bond_id[d]].chi};
                size_t n = D; for (auto& m : modes) n *= (size_t)m.second;
                h.resize(n);
                HIP_CHECK(hipMemcpy(h.data(), s.state->psi[v], n * sizeof(Scalar), hipMemcpyDeviceToHost));
                fprintf(ft, "%d %d", v, sv.degree);
                for (auto& m : modes) fprintf(ft, " %d %d", m.first, m.second);
                fprintf(ft, "\n");
                fwrite(h.data(), sizeof(Scalar), n, fb);
            }
            fprintf(ft, "# bonds: id site_a site_b chi\n");
            for (int b = 0; b < s.n_real_bonds; b++)
                fprintf(ft, "B %d %d %d %d\n", b, s.grid->bonds[b].site_a, s.grid->bonds[b].site_b, s.grid->bonds[b].chi);
            for (int b = 0; b < s.n_real_bonds; b++) {
                const Bond& bd = s.grid->bonds[b];
                const Scalar* m = s.state->messages[bd.msg_from_a()];
                if (!m) continue;
                std::vector<Scalar> hm((size_t)bd.chi * bd.chi);
                HIP_CHECK(hipMemcpy(hm.data(), m, hm.size() * sizeof(Scalar), hipMemcpyDeviceToHost));
                fprintf(ft, "L %d", b);
                for (int k = 0; k < bd.chi; k++) fprintf(ft, " %.9e", (double)hm[(size_t)k * (bd.chi + 1)]);
                fprintf(ft, "\n");
            }
        }
        if (ft) fclose(ft);
        if (fb) fclose(fb);
    };
    static const bool dump_classes = getenv("NV_DUMP_CLASSES") != nullptr;
    static const bool gate_log = getenv("NV_GATE_LOG") != nullptr;

    // ── Steps ────────────────────────────────────────────────────────────────
    for (int step = 1; step <= n_steps; step++) {
        const double t0 = now_ms();
        float C_nl_val = 0.f;

        for (auto& c : cuts) inject_up(*c);

        // NV_GATE_FULL=1 (CF, 23 Dec 2026): before each colour, the norm BP is converged on the
        // current tensors and its messages replace the bond weights as the gates' environment
        // (full chi x chi with NV_FULL, the diagonal BP otherwise). One strip only.
        // NOTES/NOTES_20261223_cf_bp_gauge.md §6.
        static const bool gate_full = GateOps::gate_full_env();
        if (gate_full && K != 1) { fprintf(stderr, "NV_GATE_FULL needs one strip (K=1)\n"); exit(1); }
        auto norm_env_to_gates = [&](Strip& s) {
            if (!gate_full) return;
            s.meas->bp_converge_norm(*s.grid, s.state->psi, 200);
            for (auto& bond : s.grid->bonds) {
                if (bond.chi_alloc == 1) continue;
                for (int d = 0; d < 2; d++) {
                    int idx = (d == 0) ? bond.msg_from_a() : bond.msg_from_b();
                    if (s.meas->norm_bp_msg_chi[idx] != bond.chi) continue;   // keep the bond weights
                    HIP_CHECK(hipMemcpy(s.state->messages[idx], s.meas->norm_bp_msg[idx],
                        (size_t)bond.chi * bond.chi * sizeof(Scalar), hipMemcpyDeviceToDevice));
                }
            }
        };

        // Colours 0, 1, 2: every strip at once. The cut bonds are colour 3.
        for_all_strips(strips, [&](Strip& s) {
            for (int col = 0; col < 3; col++) {
                norm_env_to_gates(s);
                if (gate_log) printf("[class] step %d colour %d\n", step, col);
                do_trotter_one_color(*s.ctx, col, s.state->psi, s.state->messages, *s.grid,
                                     s.ptm, nullptr, *s.gops, *s.ws, chi_max, cutoff);
                if (dump_classes && K == 1) { char tg[16]; snprintf(tg, sizeof tg, "_c%d", col); dump_tensors(step, tg); }
            }
        });
        for (auto& c : cuts) forward_copy(*c);

        // Colour 3: fires the cut bonds, on the strips below the cuts.
        if (gate_log) printf("[class] step %d colour 3\n", step);
        for_all_strips(strips, [&](Strip& s) {
            norm_env_to_gates(s);
            do_trotter_one_color(*s.ctx, 3, s.state->psi, s.state->messages, *s.grid,
                                 s.ptm, nullptr, *s.gops, *s.ws, chi_max, cutoff);
        });
        for (auto& c : cuts) reverse_copy(*c);
        if (dump_classes) dump_tensors(step, "_c3");

        // Site kick on every site of every strip.
        for_all_strips(strips, [&](Strip& s) {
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
        for (auto& s : strips) for (auto& b : s->grid->bonds) chi_actual = std::max(chi_actual, b.chi);
        const double tm_diag = now_ms();
        double tm_il = tm_diag, tm_ct = tm_diag;

        // ── n(v,t): norm BP. Warm-up per strip, then sweep + exchange to convergence ──
        int ct_iter = 0; float ct_delta = 1e30f;
        if (do_nvt) strips[0]->meas->nv_step() = step;   // static: which norm BP this step uses (NV_FULL_FROM)
        if (do_nvt) for_all_strips(strips, [&](Strip& s) { s.meas->bp_converge_norm(*s.grid, s.state->psi, 20); });
        for (auto& c : cuts) freeze_stubs(*c, true);
        {
            const float bp_tol    = (bp_il_arg >= 0) ? -1.f : 1e-5f;
            const int   bp_max_il = (bp_il_arg >= 0) ? bp_il_arg : 200;
            float delta = 1e30f; int n_iter = 0;
            while (do_nvt && n_iter < bp_max_il && delta > bp_tol) {
                for (auto& c : cuts) exchange_norm(*c);
                std::vector<float> d(K, 1e30f);
                for_all_strips(strips, [&](Strip& s) { d[s.index] = s.meas->bp_norm_sweep_once(*s.grid, s.state->psi); });
                delta = 0.f; for (float x : d) delta = std::max(delta, x);
                n_iter++;
            }
            printf("[bp_interleaved] iter=%d  delta=%.2e\n", n_iter, (double)delta);
            tm_il = tm_ct = now_ms();
        }
        // ── C(t): centre-aware BP (Z at the centre, I elsewhere), same loop ─────────
        {
            for (auto& s : strips) { use(*s); s->ctv = s->meas->alloc_ct_bp_v(*s->grid, s->state->messages, chi_max); }
            while (do_ct && ct_iter < 200 && ct_delta > 1e-5f) {
                for (auto& c : cuts) exchange_ct(*c, step);
                std::vector<float> d(K, 1e30f);
                for_all_strips(strips, [&](Strip& s) {
                    d[s.index] = s.meas->ct_bp_sweep(*s.grid, s.state->psi, s.state->messages, s.ctv, s.ct_center()); });
                ct_delta = 0.f; for (float x : d) ct_delta = std::max(ct_delta, x);
                ct_iter++;
            }
            printf("[ct_bp] iter=%d  delta=%.2e\n", ct_iter, (double)ct_delta);
            tm_ct = now_ms();
        }
        for (auto& c : cuts) freeze_stubs(*c, false);

        printf("STEP %d  chi %d  bp0 %d/%.2e  bp1 %d/%.2e  t %.2f\n", step, chi_actual,
               ct_iter, (double)(ct_iter > 0 ? ct_delta : 0.f), ct_iter, (double)(ct_iter > 0 ? ct_delta : 0.f),
               ((tm_gates - t0) + (tm_ct - tm_il)) / 1000.0);

        // ── C(t) product: every real site and bond once; a cut row belongs to the strip above ──
        if (do_ct) {
            bool valid = true; double log_ct = 0.0, sign = 1.0;
            std::vector<decltype(strips[0]->meas->partial_log_ct(*strips[0]->grid, strips[0]->state->psi, 0, {}, {}, nullptr))> part(K);
            for_all_strips(strips, [&](Strip& s) {
                std::vector<bool> is(s.grid->n_sites, false), ib(s.grid->n_bonds, false);
                for (int i = (s.above ? NX : 0);     i < s.n_real_sites; i++) is[i] = true;
                for (int i = (s.above ? NX - 1 : 0); i < s.n_real_bonds; i++) ib[i] = true;
                part[s.index] = s.meas->partial_log_ct(*s.grid, s.state->psi, s.ct_center(), is, ib, &s.ctv);
            });
            printf("PLOGCT %d", step);
            for (auto& sp : strips) {
                Strip& s = *sp; const auto& p = part[s.index];
                valid = valid && p.valid; log_ct += p.log_mag; sign *= p.sign;
                printf("  gpu%d sign %+.0f log %.7e valid %d", s.index, p.sign, p.log_mag, (int)p.valid);
            }
            printf("\n");
            if (valid) C_nl_val = (float)(sign * std::exp(log_ct));
        }
        for (auto& s : strips) { use(*s); s->meas->free_ct_bp_v(s->ctv); }

        // Ghost sites must not contribute to the profile.
        for (auto& c : cuts) zero_ghosts(*c);
        const double tm_ctprod = now_ms();

        // ── n(v,t) profile (the norm messages are converged and exchanged) ──────────
        if (do_nvt) {
            for_all_strips(strips, [&](Strip& s) {
                s.meas->compute_pauli_profile(*s.grid, s.state->psi, s.nid.data(),
                                              /*skip_bp_converge=*/K > 1, s.nloc.data(), s.f.data());
            });
            // Share: each strip normalizes over its own rows; weight = its rows / all rows.
            printf("PAULI_NL %d", step);
            for (auto& sp : strips) {
                Strip& s = *sp; const float w = (float)s.ny / (float)NY;
                for (int i = (s.above ? NX : 0); i < s.n_real_sites; i++) printf(" %.7f", s.nid[i] * w);
            }
            printf("\nPAULI_NLOC %d", step);
            for (auto& sp : strips) {
                Strip& s = *sp;
                for (int i = (s.above ? NX : 0); i < s.n_real_sites; i++) printf(" %.7e", s.nloc[i]);
            }
            printf("\nFMEAN %d", step);
            for (auto& sp : strips) {
                Strip& s = *sp;
                double own = 0.0, row0 = 0.0;
                for (int i = (s.above ? NX : 0); i < s.n_real_sites; i++) own += s.f[i];
                printf("%s gpu%d %.7e", s.index ? " " : "", s.index, own / (s.n_real_sites - (s.above ? NX : 0)));
                if (s.above) {
                    for (int i = 0; i < NX; i++) row0 += s.f[i];
                    printf("  gpu%d_all %.7e", s.index, (own + row0) / s.n_real_sites);
                }
            }
            printf("\n");
        }
        // NV_DUMP_DIR=dir NV_DUMP_STEPS=a-b: write the site tensors of steps a..b (one strip only),
        // for exact contractions offline; see dump_tensors above. NV_DUMP_CLASSES=1 also writes
        // them after every colour class (tensors_<t>_c<k>.txt), before the kick.
        dump_tensors(step, "");
        {
            const double tm_end = now_ms();
            printf("TIME %d  gates %.2f  bp_diag %.2f  bp_il %.2f  ct_bp %.2f  ct_prod %.2f  profile %.2f  total %.2f\n",
                   step, (tm_gates - t0) / 1000.0, (tm_diag - tm_gates) / 1000.0,
                   (tm_il - tm_diag) / 1000.0, (tm_ct - tm_il) / 1000.0,
                   (tm_ctprod - tm_ct) / 1000.0, (tm_end - tm_ctprod) / 1000.0, (tm_end - t0) / 1000.0);
            int cmin = 1 << 30, cmax = 0, nb = 0; double csum = 0.0, c4sum = 0.0;
            for (auto& s : strips) for (const auto& bd : s->grid->bonds) {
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

} // namespace split
