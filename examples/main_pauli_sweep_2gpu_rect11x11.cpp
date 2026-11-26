/*
 * main_pauli_sweep_2gpu_rect11x11.cpp — 2-GPU split of 11×11 simulation.
 *
 * Splits the 11×11 grid horizontally at the row 5/6 boundary:
 *   GPU 0: rows 0-5  (FlatRect6x11Grid, v_row_offset=0, 66 sites)
 *   GPU 1: rows 5-10 (FlatRect6x11Grid, v_row_offset=5, 66 sites)
 *
 * Row 5 is shared: GPU0 owns it; GPU1 holds it as local row 0 (ghost).
 * Cut bond = global row5→6 = GPU1 local bond 60-70.
 * With v_row_offset=5, GPU1 local row0→row1 bond has global parity (0+5)%2=1
 * → Color 3.  So the cut bond fires in Phase 2 (Color 3) on GPU1.  ✓
 *
 * Bond layout (FlatRect6x11Grid, NX=11, NY=6):
 *   H bonds  0-59:  bond(r,c) = r*10+c   (6 rows × 10 bonds)
 *   V bonds 60-114: bond(r,c) = 60+r*11+c (5 row-pairs × 11 bonds)
 *   boff0 = 104  (GPU0 local row4→row5: 60+4*11)  Color 2
 *   boff1 =  60  (GPU1 local row0→row1: 60+0*11)  Color 3 = cut bond
 *
 * Per-step flow:
 *   Phase 1 (parallel): GPU0 Colors 0,1,2 | GPU1 Colors 0,1,2
 *     Cut bond is Color 3 → not fired in Phase 1 ✓
 *   Forward sync: GPU0 psi[row5] → GPU1 psi[row0]
 *   Phase 2 (parallel): GPU0 Color 3 | GPU1 Color 3 (fires cut bond)
 *   Reverse sync: GPU1 psi[row0] → GPU0 psi[row5]
 *   Site kick (parallel)
 *   BP: GPU0 then GPU1 (sequential; center-side-first extension TODO)
 *   Measurement: GPU0 rows 0-5 (66 sites, 6/11), GPU1 rows 6-10 (55 sites, 5/11)
 *   PAULI_NL: 66 + 55 = 121 values ✓
 *
 * Usage:
 *   ./main_pauli_sweep_2gpu_rect11x11 [chi_max] [n_steps] [cutoff] \
 *       [--center=N] [--perturb-bond=B,J] [--bp-max=N] [--gpu0_only]
 *   chi_max default: 100   n_steps default: 40   cutoff default: 1e-3
 *
 * Validation:
 *   Single-GPU reference: ./main_pauli_sweep_rect11x11 100 40 1e-3 --center=61 --state=NL
 *   2-GPU:                ./main_pauli_sweep_2gpu_rect11x11 100 40 1e-3 --center=61
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <memory>
#include <thread>
#include <chrono>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

// 6×11 grid — used for both GPU0 (v_row_offset=0) and GPU1 (v_row_offset=5)
#include "rect_6x11.hpp"
#include "rect_6x11_ideal_kick_eps010_data.hpp"
#include "permute_gpu.hpp"

#include "heavyhex_physics.hpp"
#include "workspace.hpp"
#include "gate.hpp"
#include "measures.hpp"
#include "trotter.hpp"
#include "trotter_2gpu.hpp"
#include "types.hpp"

#ifndef HIP_CHECK
#define HIP_CHECK(cmd) do { \
    hipError_t e=(cmd); \
    if(e!=hipSuccess){fprintf(stderr,"HIP %s at %s:%d\n", \
        hipGetErrorString(e),__FILE__,__LINE__);exit(1);} \
} while(0)
#endif

// PSI layout bridge: GPU0 uses [H_l,H_r,boff0,cut_stub], GPU1 uses [H_l,H_r,boff1_cut,boff0_stub].
// Swapping dims 2↔3 converts between the two layouts.
// Needed in forward and reverse syncs when chi2 > 1 AND chi3 > 1 (otherwise flat array identical).
// PSI layout is col-major (Fortran order): dim0 (slot0) varies fastest, sigma slowest.
// flat = i0 + c0*i1 + c0*c1*i2 + c0*c1*c2*i3 + c0*c1*c2*c3*s
// Swap dims 2↔3 (degree-4 sites): src[d0,d1,d2,d3,sigma] → dst[d0,d1,d3,d2,sigma]
static void swap_psi_dims23(const Scalar* src, Scalar* dst,
                             int c0, int c1, int c2, int c3) {
    for (int s = 0; s < D; s++)
      for (int i3 = 0; i3 < c3; i3++)
        for (int i2 = 0; i2 < c2; i2++)
          for (int i1 = 0; i1 < c1; i1++)
            for (int i0 = 0; i0 < c0; i0++) {
                size_t sf = i0 + c0*(i1 + (size_t)c1*(i2 + c2*(i3 + (size_t)c3*s)));
                size_t df = i0 + c0*(i1 + (size_t)c1*(i3 + c3*(i2 + (size_t)c2*s)));
                dst[df] = src[sf];
            }
}
// Swap dims 1↔2 (degree-3 sites, boundary columns): src[d0,d1,d2,sigma] → dst[d0,d2,d1,sigma]
static void swap_psi_dims12(const Scalar* src, Scalar* dst,
                             int c0, int c1, int c2) {
    for (int s = 0; s < D; s++)
      for (int i2 = 0; i2 < c2; i2++)
        for (int i1 = 0; i1 < c1; i1++)
          for (int i0 = 0; i0 < c0; i0++) {
              size_t sf = i0 + c0*(i1 + (size_t)c1*(i2 + (size_t)c2*s));
              size_t df = i0 + c0*(i2 + (size_t)c2*(i1 + (size_t)c1*s));
              dst[df] = src[sf];
          }
}

static double now_ms() {
    auto t = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double,std::milli>(
        t.time_since_epoch()).count();
}

// ── Perturbed bond PTM storage ────────────────────────────────────────────────
static std::vector<float> s_perturb_ptm;
static int s_perturb_bond_local0 = -1;  // local bond id in rect_6x11 on GPU0
static int s_perturb_bond_local1 = -1;  // local bond id in rect_6x11 on GPU1

static const float* ptm_gpu0(int b) {
    if (b == s_perturb_bond_local0 && !s_perturb_ptm.empty())
        return s_perturb_ptm.data();
    if (b >= RECT_6X11_N_BONDS) return RECT_6X11_IDEAL_KICK_EPS010[0]; // stub/ghost bonds
    return RECT_6X11_IDEAL_KICK_EPS010[b];
}
static const float* ptm_gpu1(int b) {
    if (b == s_perturb_bond_local1 && !s_perturb_ptm.empty())
        return s_perturb_ptm.data();
    if (b >= RECT_6X11_N_BONDS) return RECT_6X11_IDEAL_KICK_EPS010[0]; // stub/ghost bonds
    return RECT_6X11_IDEAL_KICK_EPS010[b];
}

int main(int argc, char** argv) {
    int   chi_max = (argc > 1) ? atoi(argv[1]) : 100;
    int   n_steps = (argc > 2) ? atoi(argv[2]) : 40;
    float cutoff  = (argc > 3) ? atof(argv[3]) : 1e-3f;
    int   center  = 60;    // 0-based, default = site 60 (11×11 row 5, col 5)
    std::vector<int> centers11;
    int   perturb_bond11 = -1;
    float perturb_J      = 0.8f;
    bool  gpu0_only      = false;
    int   bp_max_arg     = 100;
    int   bp_il_arg      = -1;   // -1 = converge to tolerance; >=0 = exact N interleaved iters

    for (int i = 4; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--gpu0_only") { gpu0_only = true; continue; }
        if (a.substr(0,9) == "--bp-max=") { bp_max_arg = atoi(argv[i]+9); continue; }
        if (a.substr(0,8) == "--bp-il=") { bp_il_arg  = atoi(argv[i]+8); continue; }
        if (a.substr(0,9) == "--center=") {
            centers11.clear();
            char* p = argv[i]+9;
            while (*p) {
                centers11.push_back(atoi(p) - 1);  // 1-based→0-based
                while (*p && *p != ',') p++;
                if (*p == ',') p++;
            }
            center = centers11[0];
        }
        if (a.substr(0,15) == "--perturb-bond=") {
            char* p = argv[i]+15;
            perturb_bond11 = atoi(p);
            char* comma = strchr(p, ',');
            if (comma) perturb_J = atof(comma+1);
        }
    }

    // Build perturbed PTM if requested
    if (perturb_bond11 >= 0) {
        // 11×11 bond layout: 110 H (0-109) + 110 V (110-219)
        // GPU0 rect_6x11 (rows 0-5): H r*10+c, V 60+r*11+c
        // GPU1 rect_6x11 (rows 5-10): H (r-5)*10+c, V 60+(r-5)*11+c
        if (perturb_bond11 < 110) {           // H bond
            int r11 = perturb_bond11 / 10;
            int c11 = perturb_bond11 % 10;
            if (r11 <= 5) s_perturb_bond_local0 = r11*10 + c11;
            if (r11 >= 5) s_perturb_bond_local1 = (r11-5)*10 + c11;
        } else {                               // V bond
            int bv = perturb_bond11 - 110;
            int rv = bv / 11;
            int cv = bv % 11;
            if (rv <= 4) s_perturb_bond_local0 = 60 + rv*11 + cv;
            if (rv >= 5) s_perturb_bond_local1 = 60 + (rv-5)*11 + cv;
        }

        // Build exact PTM for perturbed J: exp(-i*J_pert*eps*(XX+YY+ZZ))
        const float eps = 0.10f;
        const float th  = perturb_J * eps;
        const float cn  = cosf(th), sn = sinf(th);
        const float cn2 = cn*cn;
        const float hs  = 0.5f * sinf(2.0f*th);
        const float hv  = sn*sn;

        s_perturb_ptm.assign(256, 0.0f);

        // Fixed diagonal (II, XX, YY, ZZ)
        s_perturb_ptm[ 0*16+ 0] = 1.0f;
        s_perturb_ptm[ 5*16+ 5] = 1.0f;
        s_perturb_ptm[10*16+10] = 1.0f;
        s_perturb_ptm[15*16+15] = 1.0f;

        // Group A: cos(th) diagonal, ±sin(th) off-diagonal pairs
        s_perturb_ptm[ 1*16+ 1] =  cn;  s_perturb_ptm[ 1*16+11] =  sn;
        s_perturb_ptm[11*16+11] =  cn;  s_perturb_ptm[11*16+ 1] = -sn;
        s_perturb_ptm[ 2*16+ 2] =  cn;  s_perturb_ptm[ 2*16+ 7] = -sn;
        s_perturb_ptm[ 7*16+ 7] =  cn;  s_perturb_ptm[ 7*16+ 2] =  sn;
        s_perturb_ptm[ 4*16+ 4] =  cn;  s_perturb_ptm[ 4*16+14] =  sn;
        s_perturb_ptm[14*16+14] =  cn;  s_perturb_ptm[14*16+ 4] = -sn;
        s_perturb_ptm[ 8*16+ 8] =  cn;  s_perturb_ptm[ 8*16+13] = -sn;
        s_perturb_ptm[13*16+13] =  cn;  s_perturb_ptm[13*16+ 8] =  sn;

        // Group B: 4×4 block {3,6,9,12}
        const int gb[4] = {3, 6, 9, 12};
        for (int i=0; i<4; i++) s_perturb_ptm[gb[i]*16+gb[i]] = cn2;
        s_perturb_ptm[ 3*16+ 6] =  hs;  s_perturb_ptm[ 6*16+ 3] = -hs;
        s_perturb_ptm[ 3*16+ 9] = -hs;  s_perturb_ptm[ 9*16+ 3] =  hs;
        s_perturb_ptm[ 6*16+12] =  hs;  s_perturb_ptm[12*16+ 6] = -hs;
        s_perturb_ptm[ 9*16+12] = -hs;  s_perturb_ptm[12*16+ 9] =  hs;
        s_perturb_ptm[ 3*16+12] =  hv;  s_perturb_ptm[12*16+ 3] =  hv;
        s_perturb_ptm[ 6*16+ 9] =  hv;  s_perturb_ptm[ 9*16+ 6] =  hv;

        printf("[2GPU-11x11] Perturb bond %d (11x11) → GPU0 local=%d  GPU1 local=%d  J_pert=%.3f\n",
               perturb_bond11, s_perturb_bond_local0, s_perturb_bond_local1, perturb_J);
    }

    printf("[2GPU-11x11] chi=%d  n_steps=%d  cutoff=%.0e  centers=%zu\n",
           chi_max, n_steps, (double)cutoff, centers11.size());

    // ── GPU 0 setup ───────────────────────────────────────────────────────────
    // GPU0: 11×11 rows 0-5 (row 5 owned by GPU0)
    HIP_CHECK(hipSetDevice(0));
    auto grid0 = std::make_unique<FlatRect6x11Grid>(chi_max, 0);

    // Add cut bond stub bonds (115-125) to GPU0's row5 sites.
    // Row5 becomes degree-4 — same as interior sites, which already have chi^4×D allocation.
    // chi_alloc=chi_max: full chi×chi Lambda_cut messages, correct 4-leg PSI for row5.
    // ghost row6: 11 degree-1 sites whose PSI encodes Lambda_cut.
    // bp_update_norm from ghost gives Lambda_cut^2 → correct BP boundary without re-injection.
    const int STUB0_BASE  = grid0->n_bonds;   // = 115
    const int GHOST0_BASE = grid0->n_sites;   // = 66  (first of 11 ghost sites)
    {
        // 11 ghost sites (one per column) for ghost row6.
        // Each is degree-1: connected only to its stub bond pointing down to real row5.
        // Ghost PSI = Lambda_cut encoded → warm-up BP converges to correct fixed point.
        for (int col = 0; col < RECT_6X11_NX; col++) {
            Site ghost{};
            ghost.id     = GHOST0_BASE + col;
            ghost.degree = 0;
            for (int d = 0; d < MAX_DEGREE; d++)
                ghost.bond_id[d] = ghost.neighbor_id[d] = ghost.bond_local[d] = -1;
            grid0->sites.push_back(ghost);
            grid0->n_sites++;

            int s = 5*RECT_6X11_NX + col;  // real row5 site
            int slot_row5 = -1;
            for (int d = 0; d < MAX_DEGREE; d++)
                if (grid0->sites[s].bond_id[d] < 0) { slot_row5 = d; break; }

            Bond b{};
            b.id        = STUB0_BASE + col;
            b.site_a    = s;
            b.site_b    = GHOST0_BASE + col;
            b.dir_a     = slot_row5;
            b.dir_b     = 0;        // ghost's only bond slot
            b.chi       = 1;
            b.chi_alloc = chi_max;
            grid0->bonds.push_back(b);

            Site& row5 = grid0->sites[s];
            row5.bond_id[slot_row5]     = b.id;
            row5.bond_local[slot_row5]  = row5.degree;
            row5.neighbor_id[slot_row5] = GHOST0_BASE + col;
            row5.degree++;

            Site& gs = grid0->sites[GHOST0_BASE + col];
            gs.bond_id[0]     = b.id;
            gs.bond_local[0]  = 0;
            gs.neighbor_id[0] = s;
            gs.degree         = 1;
        }
        grid0->n_bonds += RECT_6X11_NX;
        printf("[2GPU-11x11] GPU0: added %d ghost row6 sites (GHOST0_BASE=%d) → row5 is 4-leg\n",
               RECT_6X11_NX, GHOST0_BASE);
    }
    // Color 4: cut bond gates (row5 × ghost_row6) — fired on GPU0 BEFORE forward sync.
    // This gives GPU0 the correct 4-leg Gamma(row5) without needing a reverse PSI sync.
    // Ghost PSI encodes Lambda_boff1_prev (Vidal gauge boundary — exact at step 1, good approximation after).
    grid0->colors.push_back({});
    for (int col = 0; col < RECT_6X11_NX; col++) {
        Bond& b = grid0->bonds[STUB0_BASE + col];
        Gate gc;
        gc.bond_id    = b.id;
        gc.site_a     = b.site_a;   // row5[col]
        gc.site_b     = b.site_b;   // ghost[col]
        gc.dir_a_to_b = b.dir_a;
        gc.dir_b_to_a = b.dir_b;
        grid0->colors[4].push_back(gc);
    }

    auto ws0   = std::make_unique<Workspace>(chi_max, MAX_DEGREE);
    ws0->alloc_trotter_buffers(grid0->n_bonds);
    rocblas_handle handle0; rocblas_create_handle(&handle0);
    GateOps gops0(handle0);
    auto meas0 = std::make_unique<Measures>(handle0, *ws0);

    // Split centers: GPU0 = rows 0-5, GPU1 = rows 5-10 (row 5 goes to both).
    if (centers11.empty()) centers11.push_back(center);
    std::vector<int> centers0, centers1;
    for (int s : centers11) {
        int r = s / 11, c = s % 11;
        if (r <= 5) centers0.push_back(r*11 + c);        // GPU0 local
        if (r >= 5) centers1.push_back((r-5)*11 + c);    // GPU1 local (row 5 → local row 0)
    }
    // Default BP centers when no center falls in that domain
    int center0 = centers0.empty() ? (2*11 + 5) : centers0[0];
    int center1 = centers1.empty() ? (0*11 + 5) : centers1[0];
    printf("[2GPU-11x11] GPU0: %zu centers (rows 0-5)  GPU1: %zu centers (rows 5-10)\n",
           centers0.size(), centers1.size());

    // ── GPU 1 setup ───────────────────────────────────────────────────────────
    // GPU1: 11×11 rows 5-10 (FlatRect6x11Grid with v_row_offset=5).
    // Local row 0 = global row 5 (ghost, owned by GPU0).
    // Local bond 60-70 (row0→1) = global row5→6 cut bond, Color 3 ✓
    HIP_CHECK(hipSetDevice(1));
    auto grid1 = std::make_unique<FlatRect6x11Grid>(chi_max, 5);

    // ghost row-above-row0: 11 degree-1 sites whose PSI encodes Lambda_boff0.
    // Symmetric to GPU0: bp_update_norm from ghost gives Lambda_boff0^2 → correct BP boundary.
    const int STUB1_BASE  = grid1->n_bonds;   // = 115
    const int GHOST1_BASE = grid1->n_sites;   // = 66  (first of 11 ghost sites)
    {
        // 11 ghost sites (one per column) for the row above GPU1's local row0.
        // Each is degree-1: connected only to its stub bond pointing down to local row0.
        // Ghost PSI = Lambda_boff0 encoded → warm-up BP converges to correct fixed point.
        for (int col = 0; col < RECT_6X11_NX; col++) {
            Site ghost{};
            ghost.id     = GHOST1_BASE + col;
            ghost.degree = 0;
            for (int d = 0; d < MAX_DEGREE; d++)
                ghost.bond_id[d] = ghost.neighbor_id[d] = ghost.bond_local[d] = -1;
            grid1->sites.push_back(ghost);
            grid1->n_sites++;

            int s = 0*RECT_6X11_NX + col;  // local row0 site
            int slot_row0 = -1;
            for (int d = 0; d < MAX_DEGREE; d++)
                if (grid1->sites[s].bond_id[d] < 0) { slot_row0 = d; break; }

            Bond b{};
            b.id        = STUB1_BASE + col;
            b.site_a    = s;
            b.site_b    = GHOST1_BASE + col;
            b.dir_a     = slot_row0;
            b.dir_b     = 0;        // ghost's only bond slot
            b.chi       = 1;
            b.chi_alloc = chi_max;
            grid1->bonds.push_back(b);

            Site& row0 = grid1->sites[s];
            row0.bond_id[slot_row0]     = b.id;
            row0.bond_local[slot_row0]  = row0.degree;
            row0.neighbor_id[slot_row0] = GHOST1_BASE + col;
            row0.degree++;

            Site& gs = grid1->sites[GHOST1_BASE + col];
            gs.bond_id[0]     = b.id;
            gs.bond_local[0]  = 0;
            gs.neighbor_id[0] = s;
            gs.degree         = 1;
        }
        grid1->n_bonds += RECT_6X11_NX;
        printf("[2GPU-11x11] GPU1: added %d ghost sites (GHOST1_BASE=%d) → local row0 is 4-leg\n",
               RECT_6X11_NX, GHOST1_BASE);
    }

    auto ws1   = std::make_unique<Workspace>(chi_max, MAX_DEGREE);
    ws1->alloc_trotter_buffers(grid1->n_bonds);
    rocblas_handle handle1; rocblas_create_handle(&handle1);
    GateOps gops1(handle1);
    auto meas1 = std::make_unique<Measures>(handle1, *ws1);
    printf("[2GPU-11x11] GPU1: 6×11 rows 5-10, v_row_offset=5, cut bond at boff1=60 (Color 3)\n");

    // ── P2P scratch buffers for slot-swap during forward/reverse sync ─────────
    // Size: largest possible PSI for one row5 site = D × chi_max^(MAX_DEGREE).
    // Allocated once, reused every step, eliminates D2H→CPU transpose→H2D.
    const size_t psi_scratch_elems = (size_t)D * chi_max * chi_max * chi_max * chi_max;
    Scalar* scratch0 = nullptr;  // on GPU0: holds swapped PSI before writing to GPU0
    Scalar* scratch1 = nullptr;  // on GPU1: holds swapped PSI before writing to GPU1
    if (!gpu0_only) {
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipMalloc(&scratch0, psi_scratch_elems * sizeof(Scalar)));
        HIP_CHECK(hipSetDevice(1));
        HIP_CHECK(hipMalloc(&scratch1, psi_scratch_elems * sizeof(Scalar)));
        printf("[2GPU-11x11] P2P scratch: %.1f MB each GPU\n",
               psi_scratch_elems * sizeof(Scalar) / 1e6);
    }

    if (gpu0_only) {
        HIP_CHECK(hipSetDevice(1));
        for (auto& b : grid1->bonds) b.chi_alloc = 1;
        printf("[2GPU-11x11] --gpu0_only: GPU1 chi_alloc=1\n");
    }

    // ── Allocate states ───────────────────────────────────────────────────────
    HIP_CHECK(hipSetDevice(0));
    auto state0 = std::make_unique<HeavyHexState>(static_cast<Grid&>(*grid0));
    state0->init_heisenberg(static_cast<Grid&>(*grid0), centers0);

    HIP_CHECK(hipSetDevice(1));
    auto state1 = std::make_unique<HeavyHexState>(static_cast<Grid&>(*grid1));
    state1->init_heisenberg(static_cast<Grid&>(*grid1), centers1);

    // ── TrotterColorCtx ───────────────────────────────────────────────────────
    HIP_CHECK(hipSetDevice(0));
    auto ctx0 = std::make_unique<TrotterColorCtx>(*grid0, chi_max);
    HIP_CHECK(hipSetDevice(1));
    auto ctx1 = std::make_unique<TrotterColorCtx>(*grid1, chi_max);

    const float* site_ptm = RECT_6X11_IDEAL_KICK_EPS010_SITE_PTM;
    const int bp_max = bp_max_arg;

    // ── Lambda storage for boundary injection ─────────────────────────────────
    // Full chi×chi Lambda messages stored on each GPU's device memory.
    // GPU0 stubs (STUB0): hold Lambda_cut from GPU1 boff1 (cut bond).
    //   Injected before Color 2 (env for boff0 gate) and after reverse sync (env for BP).
    //   After BP, dummy-site update produces identity from GPU1 side → re-inject.
    // GPU1 stubs (STUB1): hold Lambda_boff0 from GPU0 boff0 (Color 2 bond).
    //   Injected in forward sync before Color 3 (env for cut bond gate).
    HIP_CHECK(hipSetDevice(0));
    Scalar* lambda_cut_buf[RECT_6X11_NX];
    std::vector<int> chi_cut_stored(11, 1);
    {
        const size_t msz = (size_t)chi_max * chi_max * sizeof(Scalar);
        for (int col = 0; col < RECT_6X11_NX; col++) {
            HIP_CHECK(hipMalloc(&lambda_cut_buf[col], msz));
            HIP_CHECK(hipMemset(lambda_cut_buf[col], 0, msz));
            Scalar one = 1.0f;
            HIP_CHECK(hipMemcpy(lambda_cut_buf[col], &one, sizeof(Scalar), hipMemcpyHostToDevice));
        }
    }

    HIP_CHECK(hipSetDevice(1));
    Scalar* lambda_boff0_buf[RECT_6X11_NX];
    std::vector<int> chi_boff0_buf_stored(11, 1);
    {
        const size_t msz = (size_t)chi_max * chi_max * sizeof(Scalar);
        for (int col = 0; col < RECT_6X11_NX; col++) {
            HIP_CHECK(hipMalloc(&lambda_boff0_buf[col], msz));
            HIP_CHECK(hipMemset(lambda_boff0_buf[col], 0, msz));
            Scalar one = 1.0f;
            HIP_CHECK(hipMemcpy(lambda_boff0_buf[col], &one, sizeof(Scalar), hipMemcpyHostToDevice));
        }
    }

    // Helper: inject Lambda_cut_buf → GPU0 stub messages (device=0 must be set)
    auto inject_lambda_cut = [&]() {
        for (int col = 0; col < RECT_6X11_NX; col++) {
            int sid = STUB0_BASE + col;
            int chi = chi_cut_stored[col];
            size_t sz = (size_t)chi * chi * sizeof(Scalar);
            grid0->bonds[sid].chi = chi;
            HIP_CHECK(hipMemcpy(state0->messages[2*sid],   lambda_cut_buf[col],
                                sz, hipMemcpyDeviceToDevice));
            HIP_CHECK(hipMemcpy(state0->messages[2*sid+1], lambda_cut_buf[col],
                                sz, hipMemcpyDeviceToDevice));
        }
    };

    // Helper: inject Lambda_boff0_buf → GPU1 stub messages (device=1 must be set)
    auto inject_lambda_boff0 = [&]() {
        for (int col = 0; col < RECT_6X11_NX; col++) {
            int sid = STUB1_BASE + col;
            int chi = chi_boff0_buf_stored[col];
            size_t sz = (size_t)chi * chi * sizeof(Scalar);
            grid1->bonds[sid].chi = chi;
            HIP_CHECK(hipMemcpy(state1->messages[2*sid],   lambda_boff0_buf[col],
                                sz, hipMemcpyDeviceToDevice));
            HIP_CHECK(hipMemcpy(state1->messages[2*sid+1], lambda_boff0_buf[col],
                                sz, hipMemcpyDeviceToDevice));
        }
    };

    // ── Simulation loop ───────────────────────────────────────────────────────
    for (int step = 1; step <= n_steps; step++) {
        double t0 = now_ms();

        // chi-based psi size (actual chi, not chi_alloc — avoids copying garbage)
        auto chi_sz = [&](const Grid& g, int sid) -> size_t {
            size_t sz = D;
            for (int k = 0; k < MAX_DEGREE; k++) {
                int bid = g.sites[sid].bond_id[k];
                if (bid >= 0) sz *= (size_t)g.bonds[bid].chi;
            }
            return sz;
        };

        // ── Inject Lambda_cut_{N-1} into GPU0 stubs before Color 2 fires ────
        // absorb_env for row5 in Color 2 (boff0 gate) uses frozen_msg snapshot
        // at do_trotter_one_color start → injection must precede Phase 1.
        // chi_alloc=1: stubs are 1-float messages; dominant eigenvalue of Lambda_cut.
        HIP_CHECK(hipSetDevice(0));
        inject_lambda_cut();

        // ── Phase 1: Colors 0, 1, 2 on GPU0+GPU1 (parallel) ─────────────────
        // Cut bond (GPU1 boff1=60-70) is Color 3 → NOT fired here ✓
        {
            std::thread t0_([&](){
                HIP_CHECK(hipSetDevice(0));
                rocblas_handle h; rocblas_create_handle(&h);
                GateOps g(h);
                for (int c = 0; c < 3; c++)
                    do_trotter_one_color(*ctx0, c, state0->psi, state0->messages,
                        static_cast<Grid&>(*grid0), ptm_gpu0, nullptr, g, *ws0,
                        chi_max, cutoff);
                rocblas_destroy_handle(h);
            });
            if (!gpu0_only) {
                std::thread t1_([&](){
                    HIP_CHECK(hipSetDevice(1));
                    rocblas_handle h; rocblas_create_handle(&h);
                    GateOps g(h);
                    for (int c = 0; c < 3; c++)
                        do_trotter_one_color(*ctx1, c, state1->psi, state1->messages,
                            static_cast<Grid&>(*grid1), ptm_gpu1, nullptr, g, *ws1,
                            chi_max, cutoff);
                    rocblas_destroy_handle(h);
                });
                t1_.join();
            }
            t0_.join();
        }

        // ── Forward sync: GPU0 row5 → GPU1 row0 ──────────────────────────────
        // GPU1 needs the post-Phase1 row5 state before its Color 3 cut bond gate fires.
        // GPU0's Color 4 (cut bond with ghost) also uses this same pre-Color4 row5 PSI —
        // both Color 4 on GPU0 and Color 3 on GPU1 start from the same forward-synced state,
        // run in parallel, and produce independent results (GPU0 keeps its own Gamma(row5)).
        if (!gpu0_only) {
            // Chi sync: GPU1 ghost row H bonds from GPU0 row5 H bonds
            for (int c = 0; c < 10; c++)
                grid1->bonds[0*10+c].chi = std::min(grid0->bonds[5*10+c].chi,
                                                     grid1->bonds[0*10+c].chi_alloc);
            // Note: chi_boff1 (cut bond) is intentionally NOT synced from chi_boff0 here.
            // Forward-syncing chi_boff1=chi_boff0 would update GPU1 row-1..5 chi metadata
            // without updating their psi data, causing garbage reads in the gate for
            // no-crossing cases when the wavefront reaches row5 at steps 2+.
            HIP_CHECK(hipDeviceSynchronize());
            // PSI copy: GPU0 row5 → GPU1 local row0 (chi-based, direct P2P).
            // GPU0 layout [H_l,H_r,boff0,cut_stub] and GPU1 [H_l,H_r,boff1_cut,boff0_stub]
            // differ in slots 2↔3, but chi_cut_stub=1 at forward-sync time (inject_lambda_cut
            // set it to chi_cut_stored which starts at 1; Color 2 doesn't update stub chi),
            // GPU0 layout [Hl,Hr,boff0,stub=boff1_prev] and GPU1 [Hl,Hr,boff1_cut,boff0_stub]
            // differ in the boff0↔stub slots when stub chi > 1 (step 2+).
            // Find the boff0 and stub slot indices per column (varies for boundary cols
            // that are degree-3 and lack one H bond), then apply the col-major swap.
            {
                for (int col = 0; col < RECT_6X11_NX; col++) {
                    int s0 = 5*11 + col;
                    int s1 = 0*11 + col;
                    size_t sz = chi_sz(*grid0, s0);
                    if (sz <= (size_t)D) continue;

                    int chi_stub = grid0->bonds[STUB0_BASE+col].chi;
                    if (chi_stub <= 1) {
                        HIP_CHECK(hipMemcpyPeer(state1->psi[s1], 1, state0->psi[s0], 0, sz*sizeof(Scalar)));
                        continue;
                    }

                    // P2P swap: GPU transpose on GPU0, then P2P copy to GPU1 (no host hop).
                    const Site& sv0 = grid0->sites[s0];
                    int chis0[MAX_DEGREE+1]; int deg0=0;
                    for (int d=0; d<MAX_DEGREE; d++)
                        if (sv0.bond_id[d]>=0) chis0[deg0++]=grid0->bonds[sv0.bond_id[d]].chi;
                    chis0[deg0] = D;
                    int slot_b0=-1, slot_st=-1;
                    for (int d=0; d<MAX_DEGREE; d++) {
                        if (sv0.bond_id[d]==104+col)        slot_b0=d;
                        if (sv0.bond_id[d]==STUB0_BASE+col) slot_st=d;
                    }
                    int ndim0 = deg0+1;
                    int perm0[MAX_DEGREE+1];
                    for (int i=0; i<ndim0; i++) perm0[i]=i;
                    std::swap(perm0[slot_b0], perm0[slot_st]);
                    HIP_CHECK(hipSetDevice(0));
                    gpu_tensor_permute(state0->psi[s0], scratch0, chis0, perm0, ndim0, (int)sz);
                    HIP_CHECK(hipMemcpyPeer(state1->psi[s1], 1, scratch0, 0, sz*sizeof(Scalar)));
                }
            }

            // Inject Lambda_boff0 into GPU1 stubs: gives Color 3 the full UP environment.
            // GPU0 boff0 msg_from_a (row4→row5) = Lambda_boff0 after Color 2.
            // Peer-copy full chi×chi message to GPU1 lambda_boff0_buf, then inject.
            for (int col = 0; col < RECT_6X11_NX; col++) {
                int boff0_id = 104 + col;
                int chi_b = grid0->bonds[boff0_id].chi;
                size_t sz  = (size_t)chi_b * chi_b * sizeof(Scalar);
                HIP_CHECK(hipMemcpyPeer(lambda_boff0_buf[col], 1,
                                        state0->messages[2*boff0_id], 0, sz));
                chi_boff0_buf_stored[col] = chi_b;
            }
            HIP_CHECK(hipSetDevice(1));
            inject_lambda_boff0();

            HIP_CHECK(hipDeviceSynchronize());
        }

        // ── Phase 2: Color 3 on GPU0+GPU1 (parallel) ─────────────────────────
        // GPU0: bonds 71-81 (global row1→2), 93-103 (global row3→4) — interior
        // GPU1: bonds 60-70 (cut bond, global row5→6) + 82-92 + 104-114
        {
            std::thread t0_([&](){
                HIP_CHECK(hipSetDevice(0));
                rocblas_handle h; rocblas_create_handle(&h);
                GateOps g(h);
                do_trotter_one_color(*ctx0, 3, state0->psi, state0->messages,
                    static_cast<Grid&>(*grid0), ptm_gpu0, nullptr, g, *ws0,
                    chi_max, cutoff);
                rocblas_destroy_handle(h);
            });
            if (!gpu0_only) {
                std::thread t1_([&](){
                    HIP_CHECK(hipSetDevice(1));
                    rocblas_handle h; rocblas_create_handle(&h);
                    GateOps g(h);
                    do_trotter_one_color(*ctx1, 3, state1->psi, state1->messages,
                        static_cast<Grid&>(*grid1), ptm_gpu1, nullptr, g, *ws1,
                        chi_max, cutoff);
                    rocblas_destroy_handle(h);
                });
                t1_.join();
            }
            t0_.join();
        }

        // ── Reverse sync: GPU1 row0 → GPU0 row5 ──────────────────────────────
        // After the cut bond gate on GPU1, row5 psi has been updated.
        // Copy back so GPU0 has the correct post-gate state for GPU1-domain centers.
        if (!gpu0_only) {
            // Chi sync: GPU0 row5 H bonds from GPU1 ghost row H bonds
            for (int c = 0; c < 10; c++)
                grid0->bonds[5*10+c].chi = std::min(grid1->bonds[0*10+c].chi,
                                                     grid0->bonds[5*10+c].chi_alloc);
            HIP_CHECK(hipDeviceSynchronize());
            // PSI copy: GPU1 local row0 → GPU0 row5 with slot-2/3 swap.
            // GPU1 layout: [Hl, Hr, boff1_new, boff0_stub]  (slot2=boff1, slot3=boff0)
            // GPU0 layout: [Hl, Hr, boff0,     stub      ]  (slot2=boff0, slot3=boff1)
            // Swapping dims 2↔3 corrects the ordering so GPU0 measurement sees the right indices.
            {
                for (int col = 0; col < RECT_6X11_NX; col++) {
                    int s1 = 0*11 + col;
                    int s0 = 5*11 + col;
                    size_t sz = chi_sz(*grid1, s1);
                    if (sz <= (size_t)D) continue;

                    // P2P swap: GPU1 PSI[s1] → GPU0 PSI[s0] with col-major slot swap.
                    // 1) P2P copy GPU1→scratch0 on GPU0 (no host hop).
                    // 2) gpu_tensor_permute on GPU0 to swap the boff1↔boff0 slots.
                    const Site& sv1 = grid1->sites[s1];
                    int chis1[MAX_DEGREE+1]; int deg1=0;
                    for (int d=0; d<MAX_DEGREE; d++)
                        if (sv1.bond_id[d]>=0) chis1[deg1++]=grid1->bonds[sv1.bond_id[d]].chi;
                    chis1[deg1] = D;  // sigma is last dimension
                    int slot_b1=-1, slot_bs=-1;
                    for (int d=0; d<MAX_DEGREE; d++) {
                        if (sv1.bond_id[d]==60+col)         slot_b1=d;
                        if (sv1.bond_id[d]==STUB1_BASE+col) slot_bs=d;
                    }
                    // perm: swap slot_b1 ↔ slot_bs, keep others fixed, sigma last
                    int ndim1 = deg1+1;
                    int perm1[MAX_DEGREE+1];
                    for (int i=0; i<ndim1; i++) perm1[i]=i;
                    std::swap(perm1[slot_b1], perm1[slot_bs]);

                    HIP_CHECK(hipSetDevice(0));
                    HIP_CHECK(hipMemcpyPeer(scratch0, 0, state1->psi[s1], 1, sz*sizeof(Scalar)));
                    gpu_tensor_permute(scratch0, state0->psi[s0], chis1, perm1, ndim1, (int)sz);
                }
            }

            // Update lambda_cut_buf from GPU1 boff1 msg_from_b (row6→row5 = Lambda_cut_N).
            // Full chi×chi message peer-copied to GPU0 lambda_cut_buf, then injected.
            // After injection, GPU0 stubs have Lambda_cut_N for BP and measurement.
            // (BP dummy-site update overwrites msg_from_b with identity → re-inject after BP.)
            HIP_CHECK(hipSetDevice(1));
            for (int col = 0; col < RECT_6X11_NX; col++) {
                int boff1_id = 60 + col;
                int chi_c = grid1->bonds[boff1_id].chi;
                size_t sz  = (size_t)chi_c * chi_c * sizeof(Scalar);
                HIP_CHECK(hipMemcpyPeer(lambda_cut_buf[col], 0,
                                        state1->messages[2*boff1_id+1], 1, sz));
                chi_cut_stored[col] = chi_c;
            }
            HIP_CHECK(hipSetDevice(0));
            inject_lambda_cut();

            HIP_CHECK(hipDeviceSynchronize());
        }

        // ── Site kick (parallel) ──────────────────────────────────────────────
        {
            auto do_kick = [&](int gpu, Grid& grid,
                               std::vector<Scalar*>& psi, GateOps& gops) {
                HIP_CHECK(hipSetDevice(gpu));
                size_t tmp_sz = 0;
                for (auto& site : grid.sites) {
                    int vol = D;
                    for (int d = 0; d < MAX_DEGREE; d++)
                        if (site.bond_id[d] >= 0)
                            vol *= grid.bonds[site.bond_id[d]].chi;
                    tmp_sz = std::max(tmp_sz, (size_t)vol);
                }
                Scalar* tmp;
                HIP_CHECK(hipMalloc(&tmp, tmp_sz * sizeof(Scalar)));
                for (auto& site : grid.sites)
                    gops.apply_unary_gate(psi[site.id], site, grid, site_ptm, tmp);
                HIP_CHECK(hipFree(tmp));
            };
            std::thread tk0([&](){ do_kick(0, *grid0, state0->psi, gops0); });
            if (!gpu0_only) {
                std::thread tk1([&](){ do_kick(1, *grid1, state1->psi, gops1); });
                tk1.join();
            }
            tk0.join();
        }

        // ── Ghost PSI update ──────────────────────────────────────────────────
        // Site kick may corrupt ghost PSI → re-encode Lambda from lambda_cut_buf.
        // Ghost PSI[ghost_col][i*D+0] = Lambda_diag[i] (from chi×chi message diagonal).
        // bp_update_norm from ghost gives Lambda^2 → correct BP boundary.
        if (!gpu0_only) {
            std::vector<Scalar> lam_h(chi_max * chi_max);
            std::vector<Scalar> psi_h(chi_max * D, 0.f);

            HIP_CHECK(hipSetDevice(0));
            for (int col = 0; col < RECT_6X11_NX; col++) {
                int chi = chi_cut_stored[col];
                HIP_CHECK(hipMemcpy(lam_h.data(), lambda_cut_buf[col],
                                    (size_t)chi * chi * sizeof(Scalar), hipMemcpyDeviceToHost));
                std::fill(psi_h.begin(), psi_h.end(), 0.f);
                for (int i = 0; i < chi; i++)
                    psi_h[i * D + 0] = lam_h[i * chi + i];
                HIP_CHECK(hipMemset(state0->psi[GHOST0_BASE + col], 0,
                                    (size_t)chi_max * D * sizeof(Scalar)));
                HIP_CHECK(hipMemcpy(state0->psi[GHOST0_BASE + col], psi_h.data(),
                                    (size_t)chi * D * sizeof(Scalar), hipMemcpyHostToDevice));
            }

            HIP_CHECK(hipSetDevice(1));
            for (int col = 0; col < RECT_6X11_NX; col++) {
                int chi = chi_boff0_buf_stored[col];
                HIP_CHECK(hipMemcpy(lam_h.data(), lambda_boff0_buf[col],
                                    (size_t)chi * chi * sizeof(Scalar), hipMemcpyDeviceToHost));
                std::fill(psi_h.begin(), psi_h.end(), 0.f);
                for (int i = 0; i < chi; i++)
                    psi_h[i * D + 0] = lam_h[i * chi + i];
                HIP_CHECK(hipMemset(state1->psi[GHOST1_BASE + col], 0,
                                    (size_t)chi_max * D * sizeof(Scalar)));
                HIP_CHECK(hipMemcpy(state1->psi[GHOST1_BASE + col], psi_h.data(),
                                    (size_t)chi * D * sizeof(Scalar), hipMemcpyHostToDevice));
            }
        }

        // ── BP ────────────────────────────────────────────────────────────────
        int bp0_sweeps = 0, bp1_sweeps = 0;
        float bp0_delta = 0.f, bp1_delta = 0.f;
        {
            HIP_CHECK(hipSetDevice(0));
            rocblas_handle h0; rocblas_create_handle(&h0);
            Measures m0(h0, *ws0);
            m0.autocorrelation_with_bp(*grid0, state0->psi, state0->messages,
                center0, bp_max, nullptr, nullptr,
                &bp0_sweeps, &bp0_delta, nullptr, nullptr);
            rocblas_destroy_handle(h0);
        }
        if (!gpu0_only) {
            HIP_CHECK(hipSetDevice(1));
            rocblas_handle h1; rocblas_create_handle(&h1);
            Measures m1(h1, *ws1);
            m1.autocorrelation_with_bp(*grid1, state1->psi, state1->messages,
                center1, bp_max, nullptr, nullptr,
                &bp1_sweeps, &bp1_delta, nullptr, nullptr);
            rocblas_destroy_handle(h1);
        }

        // Re-inject after Trotter BP: autocorrelation_with_bp may update state->messages
        // for stub bonds. Restore Lambda_cut / Lambda_boff0 so stubs have correct Trotter env.
        if (!gpu0_only) {
            HIP_CHECK(hipSetDevice(0));
            inject_lambda_cut();
            HIP_CHECK(hipSetDevice(1));
            inject_lambda_boff0();
        }

        int chi_actual = 1;
        for (auto& b : grid0->bonds) chi_actual = std::max(chi_actual, b.chi);
        if (!gpu0_only)
            for (auto& b : grid1->bonds) chi_actual = std::max(chi_actual, b.chi);

        double t = (now_ms() - t0) / 1000.0;
        printf("STEP %d  chi %d  bp0 %d/%.2e  bp1 %d/%.2e  t %.2f\n",
               step, chi_actual,
               bp0_sweeps, (double)bp0_delta,
               bp1_sweeps, (double)bp1_delta, t);

        // ── Pauli weights ─────────────────────────────────────────────────────
        // Output layout:
        //   GPU0: rows 0-5 (sites 0-65, 66 values), correction n=6/11
        //   GPU1: rows 6-10 (local sites 11-65, 55 values), correction n=6/11
        //   Total: 66 + 55 = 121 ✓.  Row5 measured by GPU0 (after reverse sync).
        //
        // Ghost sites (GHOST0_BASE..+10, GHOST1_BASE..+10) are not output.
        // Ghost PSI = Lambda encoded → norm_bp_msg from ghost = Lambda^2 ← correct boundary.
        std::vector<float> nid0(grid0->n_sites, 0.f);
        std::vector<float> nid1(grid1->n_sites, 0.f);

        // ── Interleaved distributed BP measurement ───────────────────────────────────
        // Ghost PSI (set above) encodes Lambda at the boundary → warm-up BP converges to
        // the correct fixed point (Lambda^2 from ghost, not identity from dummy).
        // Interleaved loop then propagates cross-domain information for step 2+ accuracy.
        //
        // Stubs frozen at chi_alloc=1 during interleaved loop so set_norm_bp_msg injections
        // are preserved; ghost PSI provides the correct initial boundary during warm-up.

        // Warm-up: ghost PSI active (chi_alloc=chi_max) → BP converges from correct boundary.
        HIP_CHECK(hipSetDevice(0));
        meas0->bp_converge_norm(*grid0, state0->psi, 20);
        if (!gpu0_only) {
            HIP_CHECK(hipSetDevice(1));
            meas1->bp_converge_norm(*grid1, state1->psi, 20);

            // Freeze stubs so interleaved set_norm_bp_msg injections are preserved each sweep
            HIP_CHECK(hipSetDevice(0));
            for (int col=0; col<RECT_6X11_NX; col++) grid0->bonds[STUB0_BASE+col].chi_alloc = 1;
            HIP_CHECK(hipSetDevice(1));
            for (int col=0; col<RECT_6X11_NX; col++) grid1->bonds[STUB1_BASE+col].chi_alloc = 1;

            // ── Interleaved loop ──────────────────────────────────────────────────
            const float bp_tol = (bp_il_arg >= 0) ? -1.f : 1e-5f;  // -1 → never converge early
            const int   bp_max = (bp_il_arg >= 0) ? bp_il_arg : 200;
            // Initialize prev to zeros → first delta = magnitude of initial messages → non-zero
            std::vector<std::vector<Scalar>> prev_cut(RECT_6X11_NX), prev_b0(RECT_6X11_NX);
            for (int col=0; col<RECT_6X11_NX; col++) {
                int chi_cut = grid1->bonds[60+col].chi;
                int chi_b0  = grid0->bonds[104+col].chi;
                if (chi_cut > 1) prev_cut[col].assign(chi_cut*chi_cut, 0.f);
                if (chi_b0  > 1) prev_b0[col].assign(chi_b0*chi_b0, 0.f);
            }
            float delta = 1e30f;
            int n_iter = 0;

            // Protocol: SYNC FIRST → SWEEP → repeat.
            // Each sync injects actual GPU1 boff1 BP messages into GPU0 stubs (and vice versa),
            // propagating cross-domain information 1 hop per iteration.
            while (n_iter < bp_max && delta > bp_tol) {

                // Step 1: sync 22 boundary messages FIRST
                float boundary_delta = 0.f;
                for (int col = 0; col < RECT_6X11_NX; col++) {
                    int boff1_id = 60 + col;
                    int boff0_id = 104 + col;
                    int chi_cut  = grid1->bonds[boff1_id].chi;
                    int chi_b0   = grid0->bonds[boff0_id].chi;

                    // GPU1 boff1 msg_from_b → GPU0 stub msg_from_b
                    if (chi_cut > 1) {
                        HIP_CHECK(hipSetDevice(1));
                        Scalar* p1 = meas1->norm_bp_msg_ptr(boff1_id, 1);
                        if (p1) {
                            size_t sz = (size_t)chi_cut*chi_cut*sizeof(Scalar);
                            std::vector<Scalar> cur(chi_cut*chi_cut);
                            HIP_CHECK(hipMemcpy(cur.data(), p1, sz, hipMemcpyDeviceToHost));
                            if (!prev_cut[col].empty() && (int)prev_cut[col].size()==chi_cut*chi_cut)
                                for (int k=0; k<chi_cut*chi_cut; k++)
                                    boundary_delta = std::max(boundary_delta, std::abs(cur[k]-prev_cut[col][k]));
                            prev_cut[col] = cur;
                            HIP_CHECK(hipSetDevice(0));
                            Scalar* d; HIP_CHECK(hipMalloc(&d, sz));
                            HIP_CHECK(hipMemcpy(d, cur.data(), sz, hipMemcpyHostToDevice));
                            meas0->set_norm_bp_msg(STUB0_BASE+col, 1, d, chi_cut);
                            HIP_CHECK(hipFree(d));
                        }
                    }
                    // GPU0 boff0 msg_from_a → GPU1 stub msg_from_b
                    if (chi_b0 > 1) {
                        HIP_CHECK(hipSetDevice(0));
                        Scalar* p0 = meas0->norm_bp_msg_ptr(boff0_id, 0);
                        if (p0) {
                            size_t sz = (size_t)chi_b0*chi_b0*sizeof(Scalar);
                            std::vector<Scalar> cur(chi_b0*chi_b0);
                            HIP_CHECK(hipMemcpy(cur.data(), p0, sz, hipMemcpyDeviceToHost));
                            if (!prev_b0[col].empty() && (int)prev_b0[col].size()==chi_b0*chi_b0)
                                for (int k=0; k<chi_b0*chi_b0; k++)
                                    boundary_delta = std::max(boundary_delta, std::abs(cur[k]-prev_b0[col][k]));
                            prev_b0[col] = cur;
                            HIP_CHECK(hipSetDevice(1));
                            Scalar* d; HIP_CHECK(hipMalloc(&d, sz));
                            HIP_CHECK(hipMemcpy(d, cur.data(), sz, hipMemcpyHostToDevice));
                            meas1->set_norm_bp_msg(STUB1_BASE+col, 1, d, chi_b0);
                            HIP_CHECK(hipFree(d));
                        }
                    }
                }
                // Step 2: one sweep on each GPU in parallel AFTER the sync.
                // Now each GPU sees the correct cross-domain boundary and can propagate it.
                // Return value = max change across ALL bonds → primary convergence criterion.
                float d0 = 1e30f, d1 = 1e30f;
                {
                    std::thread t0_bp([&](){
                        HIP_CHECK(hipSetDevice(0));
                        d0 = meas0->bp_norm_sweep_once(*grid0, state0->psi);
                    });
                    std::thread t1_bp([&](){
                        HIP_CHECK(hipSetDevice(1));
                        d1 = meas1->bp_norm_sweep_once(*grid1, state1->psi);
                    });
                    t0_bp.join(); t1_bp.join();
                }
                delta = std::max(d0, d1);
                n_iter++;
            }
            printf("[bp_interleaved] iter=%d  delta=%.2e\n", n_iter, (double)delta);

            // Restore chi_alloc for Trotter gates next step
            HIP_CHECK(hipSetDevice(0));
            for (int col=0; col<RECT_6X11_NX; col++) grid0->bonds[STUB0_BASE+col].chi_alloc = chi_max;
            HIP_CHECK(hipSetDevice(1));
            for (int col=0; col<RECT_6X11_NX; col++) grid1->bonds[STUB1_BASE+col].chi_alloc = chi_max;
        }

        // Zero ghost PSI before measurement: ghost sites must NOT contribute to total_w.
        // compute_pauli_profile sums vertex_scalars over all sites → ghost PSI=0 gives vs=0.
        // norm_bp_msg for stub bonds is already set via set_norm_bp_msg (independent of PSI).
        if (!gpu0_only) {
            HIP_CHECK(hipSetDevice(0));
            for (int col = 0; col < RECT_6X11_NX; col++)
                HIP_CHECK(hipMemset(state0->psi[GHOST0_BASE+col], 0,
                                    (size_t)chi_max * D * sizeof(Scalar)));
            HIP_CHECK(hipSetDevice(1));
            for (int col = 0; col < RECT_6X11_NX; col++)
                HIP_CHECK(hipMemset(state1->psi[GHOST1_BASE+col], 0,
                                    (size_t)chi_max * D * sizeof(Scalar)));
        }

        // Measure: skip bp_converge_norm (norm_bp_msg is already converged + exchanged)
        HIP_CHECK(hipSetDevice(0));
        meas0->compute_pauli_profile(*grid0, state0->psi, nid0.data(),
                                     /*skip_bp_converge=*/!gpu0_only);
        if (!gpu0_only) {
            HIP_CHECK(hipSetDevice(1));
            meas1->compute_pauli_profile(*grid1, state1->psi, nid1.data(),
                                         /*skip_bp_converge=*/true);
        }

        // Both GPUs have RECT_6X11_NY-row BP domains. Total rows = 2*NY-1 (shared boundary).
        // BP normalization = domain_rows / total_rows (same for both GPUs).
        static constexpr int TOTAL_NY = 2 * RECT_6X11_NY - 1;  // = 11 for 6×11 grids
        const float n_bp = (float)RECT_6X11_NY / (float)TOTAL_NY;
        const float n0 = n_bp;
        const float n1 = n_bp;
        printf("PAULI_NL %d", step);
        for (int i = 0; i < RECT_6X11_N_SITES; i++) printf(" %.7f", nid0[i] * n0);
        if (!gpu0_only)
            for (int i = RECT_6X11_NX; i < RECT_6X11_N_SITES; i++) printf(" %.7f", nid1[i] * n1);
        printf("\n");

    }

    return 0;
}
