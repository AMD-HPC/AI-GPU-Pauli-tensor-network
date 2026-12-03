#pragma once
/*
 * lanes.hpp — colour streams ("lanes") for the gates of one colour on one grid.
 *
 * The bonds of one colour never share a site, and every gate of a colour reads the
 * frozen messages/bond dimensions and writes only its own two site tensors and its
 * own bond. So the gates of a colour can run at the same time. A lane is what one
 * concurrent chain of gates needs for itself:
 *
 *     lane = { hipStream, rocBLAS handle bound to it, GateOps, Workspace }
 *
 * The state tensors, the messages and the grid are shared by all lanes.
 *
 * apply_color_gates_lanes() splits the gates of a colour over S lanes (gate k goes to
 * lane k mod S), runs each lane on its own host thread, and waits for all of them:
 * that wait is the only synchronization point. S = 1 is not handled here; callers
 * keep their plain loop for it, so the default path is unchanged.
 *
 * The number of lanes comes from the environment variable CPPSIM_STREAMS (programs
 * set it from --streams=S); default 1. Lanes are created on first use, per physical
 * device, and live until the program exits.
 */
#include "gate.hpp"
#include "grid.hpp"
#include "types.hpp"
#include "workspace.hpp"
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

struct GateLane {
    hipStream_t                stream = nullptr;
    rocblas_handle             handle = nullptr;
    std::unique_ptr<GateOps>   ops;
    std::unique_ptr<Workspace> ws;
    LayerMetrics               lm;
};

inline int lanes_requested() {
    static int s = [] {
        const char* e = getenv("CPPSIM_STREAMS");
        int v = e ? atoi(e) : 1;
        if (v < 1) v = 1;
        if (v > 1) printf("[lanes] colour streams per grid: %d\n", v);
        return v;
    }();
    return s;
}

/* Lanes of the current physical device (created on first use). `proto` supplies the
 * algorithm choices (QR and SVD modes, regularization) that every lane must share. */
inline std::vector<std::unique_ptr<GateLane>>& lanes_for_current_device(
    int n_lanes, int chi_max, const GateOps& proto)
{
    static std::mutex mu;
    static std::map<int, std::vector<std::unique_ptr<GateLane>>> by_device;
    int dev = 0;
    HIP_CHECK(hipGetDevice(&dev));
    std::lock_guard<std::mutex> lk(mu);
    auto& v = by_device[dev];
    while ((int)v.size() < n_lanes) {
        auto ln = std::make_unique<GateLane>();
        HIP_CHECK(hipStreamCreate(&ln->stream));
        RB_CHECK((rocblas_create_handle)(&ln->handle));   // parentheses: bypass any wrapper macro
        RB_CHECK(rocblas_set_stream(ln->handle, ln->stream));
        ln->ops = std::make_unique<GateOps>(ln->handle);
        ln->ops->qr_mode        = proto.qr_mode;
        ln->ops->svd_mode       = proto.svd_mode;
        ln->ops->CHOL_DIAG_REG  = proto.CHOL_DIAG_REG;
        ln->ops->CHOL64_REL_REG = proto.CHOL64_REL_REG;
        ln->ws = std::make_unique<Workspace>(chi_max);
        v.push_back(std::move(ln));
    }
    return v;
}

/* Run fn(gate, lane) for every gate of the colour, gate k on lane k mod S, one host
 * thread per lane; returns when all gates are done. Metrics of the lanes are merged
 * into lm. */
template <typename GateT>
inline void apply_color_gates_lanes(
    const std::vector<GateT>& gates,
    std::vector<std::unique_ptr<GateLane>>& lanes, int n_lanes,
    LayerMetrics* lm,
    const std::function<void(const GateT&, GateLane&)>& fn)
{
    int dev = 0;
    HIP_CHECK(hipGetDevice(&dev));
    std::vector<std::thread> th;
    th.reserve(n_lanes);
    for (int s = 0; s < n_lanes; s++) {
        lanes[s]->lm = LayerMetrics{};
        th.emplace_back([&, s]() {
            HIP_CHECK((hipSetDevice)(dev));   // physical device of the caller
            GateLane& ln = *lanes[s];
            for (size_t k = s; k < gates.size(); k += n_lanes) fn(gates[k], ln);
            HIP_CHECK(hipStreamSynchronize(ln.stream));
        });
    }
    for (auto& t : th) t.join();
    if (lm) {
        for (int s = 0; s < n_lanes; s++) {
            const LayerMetrics& a = lanes[s]->lm;
            lm->gate_err       = std::max(lm->gate_err, a.gate_err);
            lm->Se_over_logchi = std::max(lm->Se_over_logchi, a.Se_over_logchi);
            lm->gap            = std::min(lm->gap, a.gap);
            lm->n_gates       += a.n_gates;
        }
    }
}
