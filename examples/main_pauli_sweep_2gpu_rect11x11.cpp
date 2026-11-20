/*
 * main_pauli_sweep_2gpu_rect11x11.cpp — 3-GPU split of 11×11 simulation.
 *
 * Splits the 11×11 grid horizontally at row 5:
 *   GPU 0: rows 0-5  (6×11 = 66 sites, row 5 owned by GPU 0)
 *   GPU 1: rows 5-10 (6×11 = 66 sites, row 5 = ghost owned by GPU 0)
 *   GPU 2: 4×11 boundary slice BP (11×11 rows 4-7, 44 sites)
 *
 * Both GPUs run all Trotter colors independently (no per-color P2P).
 * After each cycle: slice BP on GPU2 corrects boundary messages.
 *
 * Bond layout (rect_6x11, NX=11, NY=6):
 *   H bonds 0-59:   bond(r,c)=r*10+c   (6 rows × 10 bonds)
 *   V bonds 60-114: bond(r,c)=60+r*11+c (5 row-pairs × 11 bonds)
 *   boff0 = 104  (GPU0 row4→row5 vert: 60 + 4*11)
 *   boff1 = 60   (GPU1 row0→row1 vert: 60 + 0*11)
 *
 * Bond layout (rect_4x11, NX=11, NY=4):
 *   H bonds 0-39:   bond(r,c)=r*10+c
 *   V bonds 40-72:  bond(r,c)=40+r*11+c
 *   boff2 = 51   (slice row1→row2 vert: 40 + 1*11)
 *
 * Usage:
 *   ./main_pauli_sweep_2gpu_rect11x11 [chi_max] [n_steps] [cutoff] \
 *       [--center=N] [--perturb-bond=B,J] [--bp-max=N] [--gpu0_only]
 *   chi_max default: 100   n_steps default: 40   cutoff default: 1e-3
 *
 * Validation:
 *   Single-GPU reference: ./main_pauli_sweep_rect11x11 100 40 1e-3 --center=61 --state=NL
 *   3-GPU:                ./main_pauli_sweep_2gpu_rect11x11 100 40 1e-3 --center=61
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

// 6×11 grid (GPU0 and GPU1)
#include "rect_6x11.hpp"
#include "rect_6x11_ideal_kick_eps010_data.hpp"

// 4×11 boundary slice (GPU2 BP) — rename conflicting inline to avoid redefinition
#define heavy_hex_3x3_ideal_kick_eps010_ptm heavy_hex_3x3_ideal_kick_eps010_ptm_4x11
#include "rect_4x11.hpp"
#include "rect_4x11_ideal_kick_eps010_data.hpp"
#undef heavy_hex_3x3_ideal_kick_eps010_ptm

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
    return RECT_6X11_IDEAL_KICK_EPS010[b];
}
static const float* ptm_gpu1(int b) {
    if (b == s_perturb_bond_local1 && !s_perturb_ptm.empty())
        return s_perturb_ptm.data();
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

    for (int i = 4; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--gpu0_only") { gpu0_only = true; continue; }
        if (a.substr(0,9) == "--bp-max=") { bp_max_arg = atoi(argv[i]+9); continue; }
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
        // rect_6x11 bond layout: 60 H (0-59) + 55 V (60-114)
        //   GPU0: H rows 0-4 same, H row 5 same; V rows 0-4 same (60+r*11+c)
        //   GPU1: H rows 5-10 → local (r-5)*10+c; V rows 5-9 → 60+(r-5)*11+c
        if (perturb_bond11 < 110) {           // H bond
            int r11 = perturb_bond11 / 10;
            int c11 = perturb_bond11 % 10;
            if (r11 < 5)      s_perturb_bond_local0 = r11*10 + c11;
            else              s_perturb_bond_local1 = (r11-5)*10 + c11;
        } else {                               // V bond
            int bv = perturb_bond11 - 110;
            int rv = bv / 11;
            int cv = bv % 11;
            if (rv < 5)       s_perturb_bond_local0 = 60 + rv*11 + cv;
            else              s_perturb_bond_local1 = 60 + (rv-5)*11 + cv;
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

        printf("[3GPU-11x11] Perturb bond %d (11x11) → GPU0 local=%d  GPU1 local=%d  J_pert=%.3f\n",
               perturb_bond11, s_perturb_bond_local0, s_perturb_bond_local1, perturb_J);
    }

    printf("[3GPU-11x11] chi=%d  n_steps=%d  cutoff=%.0e  centers=%zu\n",
           chi_max, n_steps, (double)cutoff, centers11.size());

    // ── GPU 0 setup ───────────────────────────────────────────────────────────
    // GPU0: 11×11 rows 0-5 (row 5 owned by GPU0, local row 5 = 11×11 row 5)
    HIP_CHECK(hipSetDevice(0));
    auto grid0 = std::make_unique<FlatRect6x11Grid>(chi_max);
    auto ws0   = std::make_unique<Workspace>(chi_max, MAX_DEGREE);
    ws0->alloc_trotter_buffers(grid0->n_bonds);
    rocblas_handle handle0; rocblas_create_handle(&handle0);
    GateOps gops0(handle0);
    auto meas0 = std::make_unique<Measures>(handle0, *ws0);

    // Split centers: GPU0 = rows 0-5, GPU1 = rows 5-10 (row 5 is shared boundary)
    // Row 5 goes to BOTH GPUs so n(v,t) spreads symmetrically into both halves.
    if (centers11.empty()) centers11.push_back(center);
    std::vector<int> centers0, centers1;
    for (int s : centers11) {
        int r = s / 11, c = s % 11;
        if (r < 5) {
            centers0.push_back(r*11 + c);              // rows 0-4: GPU0 only
        } else if (r == 5) {
            centers0.push_back(r*11 + c);              // row 5: GPU0 local site (same coords)
            centers1.push_back((r-5)*11 + c);          // row 5: GPU1 ghost row local site
        } else if (r < 11) {
            centers1.push_back((r-5)*11 + c);          // rows 6-10: GPU1 only
        }
    }
    int center0 = centers0.empty() ? 2*11+5 : centers0[0];
    printf("[3GPU-11x11] GPU0: %zu centers (rows 0-5)  GPU1: %zu centers (rows 5-10)\n",
           centers0.size(), centers1.size());

    // ── GPU 1 setup ───────────────────────────────────────────────────────────
    // GPU1: 11×11 rows 5-10 (local row 0 = ghost of GPU0 row 5)
    HIP_CHECK(hipSetDevice(1));
    auto grid1 = std::make_unique<FlatRect6x11Grid>(chi_max);
    auto ws1   = std::make_unique<Workspace>(chi_max, MAX_DEGREE);
    ws1->alloc_trotter_buffers(grid1->n_bonds);
    rocblas_handle handle1; rocblas_create_handle(&handle1);
    GateOps gops1(handle1);
    auto meas1 = std::make_unique<Measures>(handle1, *ws1);

    int center1 = centers1.empty() ? 0 : centers1[0];

    // ── GPU 2 setup: 4×11 boundary slice BP ──────────────────────────────────
    // Slice straddles the split at row 5:
    //   slice row 0 = GPU0 row 4 = 11×11 row 4
    //   slice row 1 = GPU0 row 5 = 11×11 row 5  (= GPU1 ghost row 0)
    //   slice row 2 = GPU1 row 1 = 11×11 row 6
    //   slice row 3 = GPU1 row 2 = 11×11 row 7
    HIP_CHECK(hipSetDevice(2));
    auto grid2  = std::make_unique<FlatRect4x11Grid>(chi_max);
    auto ws2    = std::make_unique<Workspace>(chi_max, MAX_DEGREE);

    if (gpu0_only) {
        HIP_CHECK(hipSetDevice(1));
        for (auto& b : grid1->bonds) b.chi_alloc = 1;
        HIP_CHECK(hipSetDevice(2));
        for (auto& b : grid2->bonds) b.chi_alloc = 1;
        printf("[3GPU-11x11] --gpu0_only: GPU1+GPU2 chi_alloc=1\n");
    }

    rocblas_handle handle2; rocblas_create_handle(&handle2);
    auto meas2  = std::make_unique<Measures>(handle2, *ws2);
    auto state2 = std::make_unique<HeavyHexState>(static_cast<Grid&>(*grid2));
    int center2 = 1*11 + 5;  // slice row 1, col 5 = 16
    state2->init_heisenberg(static_cast<Grid&>(*grid2), std::vector<int>{});
    printf("[3GPU-11x11] GPU2: 4×11 boundary slice BP (11×11 rows 4-7)\n");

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

    // ── Bond offset constants ─────────────────────────────────────────────────
    // boff0: GPU0 row4→row5 vert bond 0:  60 + 4*11 = 104
    // boff1: GPU1 row0→row1 vert bond 0:  60 + 0*11 = 60
    // boff2: slice row1→row2 vert bond 0: 40 + 1*11 = 51
    const int boff0 = 104;
    const int boff1 = 60;
    const int boff2 = 51;

    // ── Simulation loop ───────────────────────────────────────────────────────
    for (int step = 1; step <= n_steps; step++) {
        double t0 = now_ms();

        // ── Parallel Trotter: GPU0 and GPU1 fully independent ────────────────
        {
            auto run_trotter = [&](int gpu, FlatRect6x11Grid& grid,
                                   HeavyHexState& state, TrotterColorCtx& ctx,
                                   Workspace& ws, PtmFn ptm) {
                HIP_CHECK(hipSetDevice(gpu));
                rocblas_handle h; rocblas_create_handle(&h);
                GateOps gops(h);
                for (int c = 0; c < (int)grid.colors.size(); c++) {
                    do_trotter_one_color(ctx, c, state.psi, state.messages,
                        static_cast<Grid&>(grid), ptm, nullptr, gops, ws,
                        chi_max, cutoff);
                }
                rocblas_destroy_handle(h);
            };

            std::thread t0_([&](){ run_trotter(0, *grid0, *state0, *ctx0, *ws0, ptm_gpu0); });
            if (!gpu0_only) {
                std::thread t1_([&](){ run_trotter(1, *grid1, *state1, *ctx1, *ws1, ptm_gpu1); });
                t1_.join();
            }
            t0_.join();
        }

        // Site kick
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

        // ── BP: 4×11 boundary slice on GPU2 ──────────────────────────────────
        int bp0_sweeps = 0, bp1_sweeps = 0, bp2_sweeps = 0;
        float bp0_delta = 0.f, bp1_delta = 0.f, bp2_delta = 0.f;

        auto psi_size = [&](const Grid& g, int site_id) -> size_t {
            size_t sz = (size_t)D;
            for (int k = 0; k < MAX_DEGREE; k++) {
                int bid = g.sites[site_id].bond_id[k];
                if (bid >= 0) sz *= g.bonds[bid].chi_alloc;
            }
            return sz;
        };

        // Step 1: copy boundary psi to GPU2 slice
        // slice row 0 ← GPU0 row 4  (GPU0 sites 4*11+col = 44+col)
        // slice row 1 ← GPU0 row 5  (GPU0 sites 5*11+col = 55+col)
        for (int row = 0; row < 2; row++) {
            for (int col = 0; col < 11; col++) {
                int s0 = (row + 4) * 11 + col;
                int s2 = row * 11 + col;
                size_t sz = std::min(psi_size(*grid0, s0), psi_size(*grid2, s2));
                if (sz > (size_t)D)
                    HIP_CHECK(hipMemcpyPeer(state2->psi[s2], 2, state0->psi[s0], 0, sz*sizeof(Scalar)));
            }
        }
        // slice row 2 ← GPU1 row 1  (GPU1 sites 1*11+col = 11+col)
        // slice row 3 ← GPU1 row 2  (GPU1 sites 2*11+col = 22+col)
        for (int row = 0; row < 2; row++) {
            for (int col = 0; col < 11; col++) {
                int s1 = (row + 1) * 11 + col;
                int s2 = (row + 2) * 11 + col;
                size_t sz = std::min(psi_size(*grid1, s1), psi_size(*grid2, s2));
                if (sz > (size_t)D)
                    HIP_CHECK(hipMemcpyPeer(state2->psi[s2], 2, state1->psi[s1], 1, sz*sizeof(Scalar)));
            }
        }
        // Sync chi values: use grid0 chi for the slice bonds (approximate)
        for (int b = 0; b < (int)std::min(grid0->n_bonds, grid2->n_bonds); b++)
            grid2->bonds[b].chi = std::min(grid0->bonds[b].chi, grid2->bonds[b].chi_alloc);
        HIP_CHECK(hipDeviceSynchronize());

        // Step 2: BP on slice (GPU2)
        if (!gpu0_only) {
            HIP_CHECK(hipSetDevice(2));
            meas2->autocorrelation_with_bp(*grid2, state2->psi, state2->messages,
                center2, bp_max, nullptr, nullptr, &bp2_sweeps, &bp2_delta, nullptr, nullptr);
        }

        // Step 3: inject slice boundary messages → GPU0 and GPU1
        // Boundary: slice row1↔row2 (boff2=51), GPU0 row4↔row5 (boff0=104), GPU1 row0↔row1 (boff1=60)
        {
            for (int col = 0; col < 11; col++) {
                const Bond& b2 = grid2->bonds[boff2 + col];
                const Bond& b0 = grid0->bonds[boff0 + col];
                const Bond& b1 = grid1->bonds[boff1 + col];
                if (b2.chi > 1) {
                    size_t sz = (size_t)b2.chi * b2.chi * sizeof(Scalar);
                    HIP_CHECK(hipMemcpyPeer(state0->messages[b0.msg_from_b()], 0,
                                            state2->messages[b2.msg_from_b()], 2, sz));
                    HIP_CHECK(hipMemcpyPeer(state1->messages[b1.msg_from_a()], 1,
                                            state2->messages[b2.msg_from_a()], 2, sz));
                }
            }
            HIP_CHECK(hipDeviceSynchronize());
        }

        // Step 4: local BP on GPU0 and GPU1 (parallel)
        {
            std::thread tbp0([&](){
                HIP_CHECK(hipSetDevice(0));
                rocblas_handle h; rocblas_create_handle(&h);
                Measures m(h, *ws0);
                m.autocorrelation_with_bp(*grid0, state0->psi, state0->messages,
                    center0, bp_max, nullptr, nullptr, &bp0_sweeps, &bp0_delta,
                    nullptr, nullptr);
                rocblas_destroy_handle(h);
            });
            if (gpu0_only) {
                tbp0.join();
            } else {
                std::thread tbp1([&](){
                    HIP_CHECK(hipSetDevice(1));
                    rocblas_handle h; rocblas_create_handle(&h);
                    Measures m(h, *ws1);
                    m.autocorrelation_with_bp(*grid1, state1->psi, state1->messages,
                        center1 >= 0 ? center1 : 0, bp_max,
                        nullptr, nullptr, &bp1_sweeps, &bp1_delta, nullptr, nullptr);
                    rocblas_destroy_handle(h);
                });
                tbp0.join(); tbp1.join();
            }
        }

        int chi_actual = 1;
        for (auto& b : grid0->bonds) chi_actual = std::max(chi_actual, b.chi);
        for (auto& b : grid1->bonds) chi_actual = std::max(chi_actual, b.chi);

        double t = (now_ms() - t0) / 1000.0;
        printf("STEP %d  chi %d  bp2 %d/%.2e  bp0 %d/%.2e  bp1 %d/%.2e  t %.2f\n",
               step, chi_actual, bp2_sweeps, (double)bp2_delta,
               bp0_sweeps, (double)bp0_delta,
               bp1_sweeps, (double)bp1_delta, t);

        // ── Pauli weights — merge both halves ─────────────────────────────────
        std::vector<float> nid0(grid0->n_sites, 0.f);
        std::vector<float> nid1(grid1->n_sites, 0.f);

        HIP_CHECK(hipSetDevice(0));
        meas0->compute_pauli_profile(*grid0, state0->psi, nid0.data());
        HIP_CHECK(hipSetDevice(1));
        meas1->compute_pauli_profile(*grid1, state1->psi, nid1.data());

        // Output: 121 sites (11×11).
        // GPU0: local sites 0-65 → 11×11 rows 0-5 (all 66 sites)
        // GPU1: local sites 11-65 → 11×11 rows 6-10 (skip ghost row 0, local sites 0-10)
        // Norm: each GPU covers 6/11 of the full grid.
        const float norm = (float)RECT_6X11_NY / 11.0f;  // 6/11
        printf("PAULI_NL %d", step);
        for (int i = 0; i < grid0->n_sites; i++) printf(" %.7f", nid0[i] * norm);
        for (int i = 11; i < grid1->n_sites; i++) printf(" %.7f", nid1[i] * norm);
        printf("\n");
    }

    return 0;
}
