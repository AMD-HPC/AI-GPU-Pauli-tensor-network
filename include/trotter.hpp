#pragma once
/*
 * trotter.hpp — Topology-agnostic single Trotter step.
 *
 * Works for any Grid subclass: heavy-hex, rectangular 2D, 1D chain,
 * honeycomb, or any graph whose bonds are colored into independent sets.
 *
 * Algorithm (same for all topologies):
 *   For each color class c = 0 .. n_colors-1:
 *     1. Snapshot current messages → frozen_msg
 *     2. Apply bond PTMs to all gates in color c (independent → parallel)
 *     3. Commit updated messages for color c
 *   Apply site kick PTM once per site.
 *
 * Parameters:
 *   state     — HeavyHexState (psi tensors + messages on GPU)
 *   grid      — any Grid subclass (colors, bonds, sites all in base class)
 *   bond_ptm  — function pointer: bond_id → const float* (16×16 PTM, 256 floats)
 *               Use nullptr for noiseless ideal gates (must provide nl_ptm_buf instead)
 *   nl_ptm    — contiguous buffer [n_bonds × 256] for noiseless PTMs (if bond_ptm==nullptr)
 *   site_ptm  — site kick PTM [16 floats], applied once per site after bond gates
 *               Use nullptr to skip the kick
 *   ws, gate_ops, chi_max, cutoff — standard simulation parameters
 *
 * Usage:
 *   // Noiseless (function pointer)
 *   do_trotter(state, grid, [](int b){return IDEAL[b];}, nullptr,
 *              SITE_PTM, ws, gate_ops, chi_max, cutoff);
 *
 *   // Noiseless (contiguous buffer)
 *   do_trotter(state, grid, nullptr, nl_ptm_buf.data(),
 *              SITE_PTM, ws, gate_ops, chi_max, cutoff);
 *
 *   // Noisy (function pointer, same kick as noiseless)
 *   do_trotter(state, grid, [](int b){return NOISY[b];}, nullptr,
 *              SITE_PTM, ws, gate_ops, chi_max, cutoff);
 */

#include "grid.hpp"
#include "gate.hpp"
#include "workspace.hpp"
#include "lanes.hpp"
#include "types.hpp"
#include <vector>
#include <hip/hip_runtime.h>

#ifndef HIP_CHECK
#define HIP_CHECK(cmd) do { \
    hipError_t e=(cmd); \
    if(e!=hipSuccess){fprintf(stderr,"HIP %s at %s:%d\n", \
        hipGetErrorString(e),__FILE__,__LINE__);exit(1);} \
} while(0)
#endif

// Function pointer type: bond_id → 16×16 PTM (256 floats, col-major)
using PtmFn = const float*(*)(int);

// ── do_trotter ────────────────────────────────────────────────────────────────
inline void do_trotter(
    std::vector<Scalar*>&       psi,          // site tensors [n_sites], on GPU
    std::vector<Scalar*>&       messages,     // bond messages chi×chi [2*n_bonds]
    Grid&                       grid,         // topology (colors, bonds, sites)
    PtmFn                       bond_ptm,     // f(bond_id)→PTM  (or nullptr)
    const float*                nl_ptm,       // contiguous PTM buffer (or nullptr)
    const float*                site_ptm,     // kick PTM [16] (or nullptr=no kick)
    Workspace&                  ws,
    GateOps&                    gate_ops,
    int                         chi_max,
    float                       cutoff,
    LayerMetrics*               lm=nullptr,
    std::vector<Scalar*>*       messages_v=nullptr)  // chi-vector messages (optional)
{
    const int n_colors = (int)grid.colors.size();
    const int n_bonds  = grid.n_bonds;
    const int nm       = 2 * n_bonds;

    // Use pre-allocated Trotter buffers if available — eliminates the
    // hipMalloc/hipFree that previously fired every step and caused VRAM
    // spikes exactly when chi first saturated at chi_max, corrupting results.
    // Call ws.alloc_trotter_buffers(n_bonds) once at startup to activate.
    // Falls back to dynamic allocation if not pre-allocated.
    bool using_preallocated = (!ws.trotter_frozen_msg.empty() &&
                               (int)ws.trotter_frozen_msg.size() == nm);
    std::vector<Scalar*> frozen_msg_dyn, new_msg_dyn;
    std::vector<Scalar*>& frozen_msg = using_preallocated
                                       ? ws.trotter_frozen_msg : frozen_msg_dyn;
    std::vector<Scalar*>& new_msg    = using_preallocated
                                       ? ws.trotter_new_msg    : new_msg_dyn;
    std::vector<int> frozen_chi(n_bonds);

    // Chi-vector snapshot of messages_v for pseudo_sqrt — O(chi) vs O(chi²).
    // When messages_v is provided, freeze it here so apply_binary_gate can
    // read the correctly Vidal-normalized lam[k] directly, bypassing the
    // chi×chi extract_diagonal path that was causing ||cv||>1 gauge drift.
    std::vector<Scalar*> frozen_msg_v(nm, nullptr);
    bool have_msg_v = (messages_v != nullptr);

    if (!using_preallocated) {
        size_t alloc = (size_t)chi_max * chi_max * sizeof(Scalar);
        frozen_msg_dyn.assign(nm, nullptr);
        new_msg_dyn.assign(nm, nullptr);
        for (auto& bond : grid.bonds) for (int d = 0; d < 2; d++) {
            int idx = (d==0) ? bond.msg_from_a() : bond.msg_from_b();
            HIP_CHECK(hipMalloc(&frozen_msg_dyn[idx], alloc));
            HIP_CHECK(hipMalloc(&new_msg_dyn[idx],    alloc));
        }
    }
    // Allocate frozen chi-vector snapshots (freed at end of this call)
    if (have_msg_v) {
        for (auto& bond : grid.bonds) for (int d = 0; d < 2; d++) {
            int idx = (d==0) ? bond.msg_from_a() : bond.msg_from_b();
            size_t sz_v = (size_t)bond.chi_alloc * sizeof(Scalar);
            HIP_CHECK(hipMalloc(&frozen_msg_v[idx], sz_v));
        }
    }

    // ── Color loop ────────────────────────────────────────────────────────────
    // Order of the colour classes: 0,1,2,... unless CPPSIM_COLOR_ORDER gives another
    // (one digit per class, e.g. 2301). The order is part of the model: see NOTES_20261207.
    std::vector<int> color_order(n_colors);
    for (int i = 0; i < n_colors; i++) color_order[i] = i;
    if (const char* e = getenv("CPPSIM_COLOR_ORDER")) {
        if ((int)strlen(e) == n_colors) {
            std::vector<int> o(n_colors); std::vector<bool> seen(n_colors, false); bool ok = true;
            for (int i = 0; i < n_colors; i++) {
                o[i] = e[i] - '0';
                if (o[i] < 0 || o[i] >= n_colors || seen[o[i]]) { ok = false; break; }
                seen[o[i]] = true;
            }
            if (ok) color_order = o;
            else fprintf(stderr, "CPPSIM_COLOR_ORDER=%s is not a permutation of the %d classes: ignored\n", e, n_colors);
        }
    }
    for (int ci = 0; ci < n_colors; ci++) {
        const int c = color_order[ci];

        // Snapshot messages (chi×chi) and messages_v (chi-vector)
        for (auto& b : grid.bonds) frozen_chi[b.id] = b.chi;
        for (auto& bond : grid.bonds) {
            int chi = bond.chi;
            size_t sz = (size_t)chi * chi * sizeof(Scalar);
            for (int d = 0; d < 2; d++) {
                int idx = (d==0) ? bond.msg_from_a() : bond.msg_from_b();
                HIP_CHECK(hipMemcpy(frozen_msg[idx], messages[idx],
                    sz, hipMemcpyDeviceToDevice));
                HIP_CHECK(hipMemcpy(new_msg[idx], messages[idx],
                    sz, hipMemcpyDeviceToDevice));
                // Freeze chi-vector snapshot for pseudo_sqrt
                if (have_msg_v && (*messages_v)[idx]) {
                    HIP_CHECK(hipMemcpy(frozen_msg_v[idx], (*messages_v)[idx],
                        (size_t)chi*sizeof(Scalar), hipMemcpyDeviceToDevice));
                }
            }
        }

        // Apply bond gates for this color class.
        // Skip bonds where chi_alloc=1: both endpoints outside lightcone,
        // tensors are identity and need no update. Saves gate operations.
        //
        // NOTE: chi_alloc uses the OR rule (grid.hpp apply_lightcone):
        //   chi_alloc = chi_max if EITHER endpoint is inside lightcone, else 1.
        // This means bonds at the lightcone boundary (one endpoint inside,
        // one outside) are NOT skipped — the gate fires on both tensors.
        // The outside endpoint picks up tiny weight from the gate application.
        // This weight is typically below the Trotter cutoff and gets truncated
        // back to chi=1 by the SVD, making n(v,t)=0 for the outside site in
        // compute_pauli_profile (which uses bond.chi, not chi_alloc).
        //
        // Consequence for tomography: n(v,t) is causally consistent (sites
        // outside the lightcone show zero) but the gate itself fires on them.
        // The cutoff enforces causal locality, not the lightcone mask.
        // Sites just outside the lightcone may show tiny nonzero n(v,t) if
        // their singular values exceed the cutoff — a Trotter artifact, not
        // physical propagation. Detection threshold should be >= cutoff (1e-3).
        const int n_lanes = lanes_requested();
        if (n_lanes > 1) {
            // Colour streams: the gates of this colour on n_lanes lanes at once (lanes.hpp).
            auto& lanes = lanes_for_current_device(n_lanes, chi_max, gate_ops);
            using GateT = typename std::remove_reference<decltype(grid.colors[c])>::type::value_type;
            apply_color_gates_lanes<GateT>(grid.colors[c], lanes, n_lanes, lm,
                [&](const GateT& gate, GateLane& ln) {
                    if (grid.bonds[gate.bond_id].chi_alloc == 1) return;
                    const float* G = bond_ptm ? bond_ptm(gate.bond_id)
                                               : nl_ptm + gate.bond_id * 256;
                    ln.ops->apply_binary_gate(
                        psi[gate.site_a], psi[gate.site_b],
                        gate, grid,
                        new_msg, frozen_msg, frozen_chi,
                        G, *ln.ws, chi_max, cutoff, &ln.lm, messages_v,
                        have_msg_v ? &frozen_msg_v : nullptr);
                });
        } else
        for (auto& gate : grid.colors[c]) {
            if (grid.bonds[gate.bond_id].chi_alloc == 1) continue;
            const float* G = bond_ptm ? bond_ptm(gate.bond_id)
                                       : nl_ptm + gate.bond_id * 256;
            // Debug: print psi operands and chi for bond (3↔4) and (4↔5)
            // site indices are 0-based internally; sites 3,4,5 → internal 2,3,4
            gate_ops.apply_binary_gate(
                psi[gate.site_a], psi[gate.site_b],
                gate, grid,
                new_msg, frozen_msg, frozen_chi,
                G, ws, chi_max, cutoff, lm, messages_v,
                have_msg_v ? &frozen_msg_v : nullptr);
        }

        // Commit updated messages — skip outside-lightcone bonds
        for (auto& gate : grid.colors[c]) {
            const Bond& bond = grid.bonds[gate.bond_id];
            int chi = bond.chi;
            if (bond.chi_alloc == 1) continue;
            size_t sz = (size_t)chi * chi * sizeof(Scalar);
            for (int d = 0; d < 2; d++) {
                int idx = (d==0) ? bond.msg_from_a() : bond.msg_from_b();
                HIP_CHECK(hipMemcpy(messages[idx], new_msg[idx],
                    sz, hipMemcpyDeviceToDevice));
            }
        }
    }

    // Only free if we dynamically allocated
    if (!using_preallocated) {
        for (auto p : frozen_msg_dyn) if (p) HIP_CHECK(hipFree(p));
        for (auto p : new_msg_dyn)    if (p) HIP_CHECK(hipFree(p));
    }
    // Always free frozen_msg_v (dynamically allocated above)
    if (have_msg_v) {
        for (auto p : frozen_msg_v) if (p) HIP_CHECK(hipFree(p));
    }

    // ── Site kick ─────────────────────────────────────────────────────────────
    if (site_ptm) {
        size_t tmp_sz = 0;
        for (auto& site : grid.sites) {
            int vol = D;
            for (int d = 0; d < MAX_DEGREE; d++)
                if (site.bond_id[d] >= 0)
                    vol *= grid.bonds[site.bond_id[d]].chi;
            tmp_sz = std::max(tmp_sz, (size_t)vol);
        }
        Scalar* tmp; HIP_CHECK(hipMalloc(&tmp, tmp_sz * sizeof(Scalar)));
        for (auto& site : grid.sites) {
            gate_ops.apply_unary_gate(psi[site.id], site, grid, site_ptm, tmp);
        }
        HIP_CHECK(hipFree(tmp));
    }
}

// ── Convenience overload for HeavyHexState ────────────────────────────────────
// HeavyHexState has psi and messages as members — pass them directly.
#ifdef HEAVYHEX_PHYSICS_HPP   // only if heavyhex_physics.hpp included first
inline void do_trotter(
    HeavyHexState&  state,
    const Grid&     grid,
    PtmFn           bond_ptm,
    const float*    nl_ptm,
    const float*    site_ptm,
    Workspace&      ws,
    GateOps&        gate_ops,
    int             chi_max,
    float           cutoff)
{
    do_trotter(state.psi, state.messages, grid,
               bond_ptm, nl_ptm, site_ptm,
               ws, gate_ops, chi_max, cutoff);
}
#endif
