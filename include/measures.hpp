#pragma once
/*
 * measures.hpp
 *
 * ═══════════════════════════════════════════════════════════════════
 * WHAT THIS FILE DOES — READ THIS FIRST
 * ═══════════════════════════════════════════════════════════════════
 *
 * We want to measure physical quantities from the tensor network
 * state O(t) — specifically the autocorrelation function:
 *
 *   C(t) = inner(ψ(t), ψ0)
 *
 * where ψ0 is the initial state (Z at center, I elsewhere) and
 * inner(ψ, ψ0) contracts the physical index d at each site:
 *   center site: picks d=3 (Z-component)
 *   other sites: picks d=0 (I-component)
 *
 * The denominator is 1 by normalization of Pauli operators:
 *   inner(ψ(0), ψ(0)) = inner(Z, Z) = Tr(Z²) = 1.
 *
 * C(t=0) = 1 by construction.
 * C(t→∞) → 0 as the operator spreads and loses memory of Z.
 *
 * ═══════════════════════════════════════════════════════════════════
 * WHY WE NEED BP (BELIEF PROPAGATION) FOR THE TRACE
 * ═══════════════════════════════════════════════════════════════════
 *
 * Exact trace: Tr(O) = Σ_{all bond indices} ∏_v ψ_v[b1,b2,...,d,d]
 * This is exponentially expensive — 2^n_bonds tensor contractions.
 *
 * BP approximation: factorise the trace using the BP messages
 * (which we already maintain during the simulation for the gates).
 * The BP messages encode the "environment" seen by each site.
 *
 * The Bethe approximation gives:
 *
 *   Tr(O) ≈ Z_BP = (∏_v vertex_scalar(v)) / (∏_e edge_scalar(e))
 *
 * where:
 *   vertex_scalar(v) = local contribution from site v
 *                    = Tr_local(ψ_v · incoming_messages · O_v)
 *   edge_scalar(e)   = correction term for each bond
 *                    = Tr(message(e))  [prevents double-counting]
 *
 * This is exact for tree graphs and a good approximation for 2D.
 * Julia uses exactly this: partitionfunction(bp_cache) = exp(freenergy)
 *
 * ═══════════════════════════════════════════════════════════════════
 * HOW vertex_scalar(v) IS COMPUTED
 * ═══════════════════════════════════════════════════════════════════
 *
 * For a site v with tensor ψ_v of shape [chi_UP, chi_DOWN, chi_LEFT, D]:
 *
 * Step 1: Start with ψ_v
 *
 * Step 2: For each bond direction d (UP, DOWN, LEFT, ...):
 *   Absorb the BP message msg_d[chi×chi] into the bond index:
 *   ψ_v[..., b_d, ...] → Σ_{b'} ψ_v[...,b',,...] × msg_d[b',b_d]
 *   This is a mode-n product (one GEMM per bond).
 *
 * Step 3: Contract physical index with operator O[D×D]:
 *   ψ_v[..., d] → Σ_{d'} ψ_v[...,d'] × O[d',d]
 *   For O=I: no change (identity)
 *   For O=Z: flips sign of d=1 component
 *
 * Step 4: Sum all remaining elements → scalar
 *   This is the local trace: Σ_{all indices} ψ_contracted[...]
 *
 * ═══════════════════════════════════════════════════════════════════
 * HOW edge_scalar(e) IS COMPUTED
 * ═══════════════════════════════════════════════════════════════════
 *
 * Each BP message msg_e[chi×chi] is counted once in each adjacent
 * vertex_scalar, so it's double-counted. We divide by edge_scalar(e)
 * to correct for this:
 *
 *   edge_scalar(e) = Tr(msg_e) = Σ_i msg_e[i,i]
 *
 * This is just the trace of the message matrix.
 *
 * ═══════════════════════════════════════════════════════════════════
 * MEMORY LAYOUT
 * ═══════════════════════════════════════════════════════════════════
 *
 * - Messages: msg[bond_id] → float* on GPU, shape [chi×chi] col-major
 * - Site tensors: psi[site_id] → float* on GPU, shape [chi_b0,...,D]
 * - Operators: O[D×D] col-major host vector, uploaded per call
 * - Scratch: reuses workspace.cv1 and workspace.cv2 (no new allocations)
 */

#include "types.hpp"
#include "scalar_blas.hpp"
#include "tensor.hpp"
#include "grid.hpp"
#include "workspace.hpp"
#include "lanes.hpp"
#include <atomic>
#include <thread>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>
#include <cmath>
#include <vector>
#include <cstdio>
#include <cassert>
#include <numeric>
#include <limits>
#include <chrono>

/* ── write_diagonal_message ─────────────────────────────────────────────────
 * Writes a chi×chi diagonal matrix from src[chi] (already normalized by
 * inv_sum) into dst[chi×chi], zeroing all off-diagonal entries.
 * Must run on the same HIP stream as the rocBLAS handle to preserve
 * ordering with the sgemv calls that produced d_mu (src). */
__global__ void write_diagonal_message(const Scalar* src, Scalar* dst,
                                        int chi, Scalar inv_sum) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chi * chi) return;
    int row = idx % chi;
    int col = idx / chi;
    dst[idx] = (row == col) ? src[row] * inv_sum : 0.f;
}

/* ── upcast_f2d ──────────────────────────────────────────────────────────────
 * Upcasts float→double element-wise on GPU. Used to feed f32 psi/messages
 * into the f64 BP path without changing any storage format. */
__global__ void upcast_f2d(const Scalar* __restrict__ src,
                            double*      __restrict__ dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = (double)src[idx];
}

/* =========================================================
 * Measurement operators in Pauli basis (D=4)
 *
 * Pauli basis: ψ_v = [a_I, a_X, a_Y, a_Z]
 *
 * We measure C(t) = inner(ψ(t), ψ0) matching Julia's:
 *   tr_ψtψ0 = inner(ψ, ψ0; alg="bp")   # ψ0=Z at center, I elsewhere
 *
 * In Julia's BilinearForm, inner(ψ, ϕ) contracts ψ_v[d]*ϕ_v[d]
 * at each site (summing over physical index d).
 *
 * For ϕ = ψ0 (Z at center=[0,0,0,1], I elsewhere=[1,0,0,0]):
 *   center: ψ_center[3]  (Z-component)
 *   others: ψ_v[0]       (I-component)
 *
 * Implemented as diagonal selector matrices:
 *   I selector: diag(1,0,0,0) → picks a_I = ψ[0]  (non-center sites)
 *   Z selector: diag(0,0,0,1) → picks a_Z = ψ[3]  (center site)
 *
 * C(0) = 1 by normalization of Pauli operators (hardcoded in main.cpp).
 * ========================================================= */
struct Operators {
    // I_selector: picks a_I = ψ[0] component (I-component of Pauli expansion)
    // Matches Julia's inner(ψ, id_state) where id_state = [1,0,0,0] at each site.
    // inner(ψ,ϕ) contracts ψ[d]*ϕ[d] — for ϕ=[1,0,0,0] that selects ψ[0] only.
    static std::vector<Scalar> I() {
        std::vector<Scalar> m(D*D, 0.f);
        m[0+D*0] = 1.f;  // only picks index 0 (I-component)
        return m;
    }
    // Z_selector: picks a_Z = ψ[3] component
    // Matches Julia's inner(ψ, ψ0) where ψ0 center = [0,0,0,1].
    static std::vector<Scalar> Z() {
        std::vector<Scalar> m(D*D, 0.f);
        m[3+D*3] = 1.f;  // Z is index 3 in {I,X,Y,Z}
        return m;
    }
    // X_selector: picks a_X = ψ[1] component
    static std::vector<Scalar> X() {
        std::vector<Scalar> m(D*D, 0.f);
        m[1+D*1] = 1.f;
        return m;
    }
    // Y_selector: picks a_Y = ψ[2] component
    static std::vector<Scalar> Y() {
        std::vector<Scalar> m(D*D, 0.f);
        m[2+D*2] = 1.f;
        return m;
    }
    // rho_selector for ρ_v = (I + s·Z)/2
    // In Pauli basis vector form: [1, 0, 0, s] (normalization absorbed)
    // s=+1 for |0>, s=-1 for |1>
    static std::vector<Scalar> rho(int spin) {  // spin = +1 or -1
        std::vector<Scalar> m(D*D, 0.f);
        m[0+D*0] = 1.f;           // I component
        m[3+D*3] = 1.f * spin;    // Z component with sign
        return m;
    }
    // Trace: full D×D identity — sums ALL Pauli components.
    // Used in autocorrelation_with_bp to compute per-site Frobenius
    // vertex_scalars for rescaling (brings psi tensors to O(1) numerically).
    static std::vector<Scalar> Trace() {
        std::vector<Scalar> m(D*D, 0.f);
        for (int d=0; d<D; d++) m[d+D*d] = 1.f;
        return m;
    }
};

/* =========================================================
 * mode_n_scale
 *
 * Scales one index of a tensor by a chi-vector (diagonal message).
 * Equivalent to mode_n_contract with a diagonal matrix, but O(chi×volume)
 * instead of O(chi²×volume) — exact for diagonal messages, no SGEMM.
 *
 * Given tensor `in` with shape [s0,...,s_{mode}=chi,...,s_{n-1}]
 * and vector `scale` of length chi:
 *   out[i0,...,k,...,i_{n-1}] = in[i0,...,k,...,i_{n-1}] × scale[k]
 *
 * in-place: out may alias in.
 * ========================================================= */
__global__ void mode_n_scale_kernel(
    const Scalar* __restrict__ in,
    const Scalar* __restrict__ scale,  // chi-vector (float32)
    Scalar*                    out,
    int L,    // product of dims before mode
    int chi,  // size of scaled mode
    int R)    // product of dims after mode
{
    // Memory layout matches rocBLAS col-major strided-batched:
    // R batches of [L × chi] col-major matrices.
    // Element at batch r, row l, col k: index = r*(L*chi) + k*L + l
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * chi * R;
    if (idx >= total) return;
    int l =  idx % L;
    int k = (idx / L) % chi;
    int r =  idx / (L * chi);
    int pos = r * (L * chi) + k * L + l;
    out[pos] = in[pos] * scale[k];
}

// Float64 version: scale float64 tensor mode by float32 chi-vector
__global__ void mode_n_scale_d_kernel(
    const double* __restrict__ in,
    const Scalar* __restrict__ scale,  // chi-vector (Scalar, upcast to double)
    double*                    out,
    int L, int chi, int R)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * chi * R;
    if (idx >= total) return;
    int l =  idx % L;
    int k = (idx / L) % chi;
    int r =  idx / (L * chi);
    int pos = r * (L * chi) + k * L + l;
    out[pos] = in[pos] * (double)scale[k];
}

static void mode_n_scale(
    const Scalar* in, const int* shape, int ndim,
    const Scalar* scale, int chi, int mode,
    Scalar* out)
{
    int L=1, R=1;
    for (int i=0;      i<mode;  i++) L *= shape[i];
    for (int i=mode+1; i<ndim;  i++) R *= shape[i];
    int total = L * chi * R;
    int blocks = (total + 255) / 256;
    mode_n_scale_kernel<<<blocks, 256>>>(in, scale, out, L, chi, R);
}

/* =========================================================
 * mode_n_contract
 *
 * Contracts one index of a tensor with a matrix E.
 *
 * Given tensor `in` with shape [s0, s1, ..., s_{mode}, ..., s_{n-1}]
 * and matrix E of shape [chi_out × chi_in]:
 *
 *   out[i0,...,j,...,i_{n-1}] = Σ_k in[i0,...,k,...,i_{n-1}] × E[j,k]
 *
 * where the sum is over index k at position `mode`.
 *
 * Implementation:
 *   L = product of dimensions before `mode`   (left block size)
 *   K = shape[mode]                            (contracted dimension)
 *   R = product of dimensions after `mode`     (right block size)
 *
 *   The tensor is viewed as R slices of [L × K] matrices.
 *   For each slice r: out_slice[L×chi_out] = in_slice[L×K] · E^T[K×chi_out]
 *   This is one GEMM call per right-slice.
 *
 * For our case: messages are chi×chi (square), so chi_in == chi_out.
 * For operators: chi_in == chi_out == D.
 * ========================================================= */
static void mode_n_contract(
    rocblas_handle handle,
    const Scalar* in,
    const int* shape, int ndim,  // current tensor shape
    const Scalar* E,              // matrix [chi_out × chi_in] col-major
    int chi_in, int chi_out,      // dimensions of E
    int mode,                     // which tensor index to contract
    Scalar* out)                  // result (same shape except shape[mode]=chi_out)
{
    // Compute left and right block sizes
    int L=1, R=1;
    for (int i=0;      i<mode;  i++) L *= shape[i];
    for (int i=mode+1; i<ndim;  i++) R *= shape[i];

    Scalar alpha=1, beta=0;
    // Batched GEMM: R slices of [L×chi_in] × E^T, E shared (stride=0).
    // No explicit sync — default-stream ops are ordered; D2H copies below will wait.
    RB_CHECK(sblas::gemm_strided_batched(handle,
        rocblas_operation_none,
        rocblas_operation_transpose,
        L, chi_out, chi_in,
        &alpha,
        in,  L,       (rocblas_stride)(L * chi_in),
        E,   chi_out, (rocblas_stride)(0),
        &beta,
        out, L,       (rocblas_stride)(L * chi_out),
        R));
}

/* ── mode_n_contract_d ───────────────────────────────────────────────────────
 * Double-precision version of mode_n_contract — identical logic, rocblas_d* calls. */
static void mode_n_contract_d(
    rocblas_handle handle,
    const double* in,
    const int* shape, int ndim,
    const double* E,
    int chi_in, int chi_out,
    int mode,
    double* out)
{
    int L=1, R=1;
    for (int i=0;      i<mode;  i++) L *= shape[i];
    for (int i=mode+1; i<ndim;  i++) R *= shape[i];
    double alpha=1.0, beta=0.0;
    RB_CHECK(rocblas_dgemm_strided_batched(handle,
        rocblas_operation_none,
        rocblas_operation_transpose,
        L, chi_out, chi_in,
        &alpha,
        in,  L,       (rocblas_stride)(L * chi_in),
        E,   chi_out, (rocblas_stride)(0),
        &beta,
        out, L,       (rocblas_stride)(L * chi_out),
        R));
}

/* =========================================================
 * edge_scalar
 *
 * Computes Tr(message) = Σ_i msg[i,i] for a chi×chi message.
 *
 * Purpose: the denominator in the Bethe approximation.
 * Each bond message is absorbed into BOTH adjacent vertex_scalars,
 * so it gets counted twice. Dividing by edge_scalar corrects this.
 *
 * At chi=1: message is a scalar, Tr = just that scalar value.
 * At chi=50: message is 50×50, Tr = sum of diagonal = 50 numbers.
 *
 * This is done on host (messages are small: chi² floats).
 * ========================================================= */
static Scalar edge_scalar(const Scalar* msg, int chi) {
    std::vector<Scalar> h(chi*chi);
    HIP_CHECK(hipMemcpy(h.data(), msg, chi*chi*sizeof(Scalar),
                        hipMemcpyDeviceToHost));
    Scalar tr = 0.f;
    for (int i=0; i<chi; i++) tr += h[i + i*chi];  // diagonal elements only
    return tr;
}

/* =========================================================
 * vertex_scalar
 *
 * Local contribution of one site to the BP partition function.
 *
 * Conceptually: "what does site v contribute to the trace,
 * given the environment described by its incoming BP messages?"
 *
 * For site v with tensor ψ_v[chi_b0, chi_b1, ..., D]:
 *
 *   vertex_scalar(v) = Σ_{all indices} (ψ_v · msg_b0 · msg_b1 · ... · O)
 *
 * where each msg_bd is contracted along the bond dimension bd,
 * and O is contracted along the physical index D.
 *
 * Algorithm (ping-pong between two scratch buffers):
 *
 *   cur = ψ_v                          [chi_b0, chi_b1, ..., D]
 *   for each bond d:
 *     next = cur contracted with msg_d  [same shape — msg is square]
 *     swap(cur, next)
 *   next = cur contracted with O        [same shape — O is D×D]
 *   sum all elements of next → scalar
 *
 * Ping-pong means we alternate writing to scratch_a and scratch_b.
 * No allocation needed — both buffers pre-exist in workspace.
 *
 * Example for corner site (2 bonds, chi=50, D=2):
 *   ψ_v shape: [50, 50, 2]  (DOWN, RIGHT, physical)
 *   After msg_DOWN:  [50, 50, 2]  (still same shape)
 *   After msg_RIGHT: [50, 50, 2]
 *   After O:         [50, 50, 2]
 *   Sum all 5000 elements → one number
 * ========================================================= */
static Scalar vertex_scalar(
    rocblas_handle handle,
    const Site& site,
    const Scalar* psi,                       // site tensor on GPU
    const Grid& grid,
    const std::vector<Scalar*>& messages,    // messages[bond_id] on GPU
    const Scalar* O_gpu,                     // operator [D×D] on GPU
    Scalar* scratch_a,                       // pre-allocated scratch buffer A
    Scalar* scratch_b,                       // pre-allocated scratch buffer B
    bool full_bp = false)                    // true = norm-message quadratic form
{
    std::vector<int> shape;
    for (int d=0; d<MAX_DEGREE; d++)
        if (site.bond_id[d] >= 0)
            shape.push_back(grid.bonds[site.bond_id[d]].chi);
    shape.push_back(D);
    int ndim = (int)shape.size();

    int total = D;
    for (int d=0; d<MAX_DEGREE; d++)
        if (site.bond_id[d] >= 0)
            total *= grid.bonds[site.bond_id[d]].chi;

    HIP_CHECK(hipMemcpy(scratch_a, psi,
        total*sizeof(Scalar), hipMemcpyDeviceToDevice));

    Scalar* cur  = scratch_a;
    Scalar* next = scratch_b;
    std::vector<int> cur_shape = shape;

    // Full chi×chi mode: contract physical FIRST so T_sel is saved before
    // the message ping-pong overwrites both scratch buffers.
    // T_sel[bonds] = ψ_v contracted with O (physical selector, d→1).
    // We save it to host; after message contractions T_eff is on device
    // and we return dot(T_sel, T_eff) — the quadratic Bethe vertex form.
    std::vector<Scalar> T_sel_host;
    if (full_bp) {
        int last_mode = (int)cur_shape.size() - 1;
        mode_n_contract(handle, cur,
            cur_shape.data(), (int)cur_shape.size(),
            O_gpu, D, D, last_mode, next);
        std::swap(cur, next);
        int n_tsel = 1; for (auto s : cur_shape) n_tsel *= s;
        T_sel_host.resize(n_tsel);
        HIP_CHECK(hipMemcpy(T_sel_host.data(), cur,
            n_tsel*sizeof(Scalar), hipMemcpyDeviceToHost));
    }

    // Contract all incoming bond messages (both modes).
    for (int d=0; d<MAX_DEGREE; d++) {
        if (site.bond_id[d] < 0) continue;
        int local_idx = site.bond_local[d];
        int bond_id   = site.bond_id[d];
        const Bond& b = grid.bonds[bond_id];
        int chi       = b.chi;
        mode_n_contract(handle, cur,
            cur_shape.data(), (int)cur_shape.size(),
            messages[b.msg_incoming(site.id)], chi, chi,
            local_idx, next);
        std::swap(cur, next);
    }

    // Diagonal mode: contract physical LAST, then sum linearly.
    if (!full_bp) {
        int last_mode = (int)cur_shape.size() - 1;
        mode_n_contract(handle, cur,
            cur_shape.data(), (int)cur_shape.size(),
            O_gpu, D, D, last_mode, next);
        std::swap(cur, next);
    }

    int remaining = 1;
    for (auto s : cur_shape) remaining *= s;
    std::vector<Scalar> h(remaining);
    HIP_CHECK(hipMemcpy(h.data(), cur,
        remaining*sizeof(Scalar), hipMemcpyDeviceToHost));

    double sd = 0.0;
    if (full_bp) {
        // Quadratic form: dot(T_sel, M_gram · T_sel).
        // T_sel has O applied (physical selected); T_eff = Gram-messages · T_sel.
        for (int i=0; i<remaining; i++)
            sd += (double)T_sel_host[i] * (double)h[i];
    } else {
        for (auto x : h) sd += (double)x;
    }
    Scalar s = (Scalar)sd;
    if (!std::isfinite(s)) {
        for(int i=0;i<remaining;i++)
            if(!std::isfinite(h[i])){
                printf("[DBG vertex_scalar] NaN at site%d element[%d]=%.6g (total=%d)\n",
                       site.id, i, h[i], remaining);
                break;
            }
    }
    return s;
}

/* =========================================================
 * vertex_scalar_d
 *
 * Double-precision version of vertex_scalar (diagonal mode only).
 * Upcasts psi (float) and each bond message (float) to double before
 * contracting, accumulates in double, returns double.
 * O_gpu_d must be a D×D double matrix already on GPU.
 * dbl_a/dbl_b are pre-allocated double scratch (≥ m_max*n_max doubles).
 * dbl_msg is scratch for upcasting one message at a time (≥ chi_max² doubles).
 * ========================================================= */
static double vertex_scalar_d(
    rocblas_handle handle,
    const Site& site,
    const Scalar* psi,
    const Grid& grid,
    const std::vector<Scalar*>& messages,
    const double* O_gpu_d,
    double* dbl_a,
    double* dbl_b,
    double* dbl_msg)
{
    std::vector<int> shape;
    for (int d=0; d<MAX_DEGREE; d++)
        if (site.bond_id[d] >= 0)
            shape.push_back(grid.bonds[site.bond_id[d]].chi);
    shape.push_back(D);
    int ndim = (int)shape.size();

    int total = D;
    for (int d=0; d<MAX_DEGREE; d++)
        if (site.bond_id[d] >= 0)
            total *= grid.bonds[site.bond_id[d]].chi;

    hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);

    // Upcast psi (float→double) into dbl_a
    int rblocks = (total + 255) / 256;
    upcast_f2d<<<rblocks, 256, 0, rbstream>>>(psi, dbl_a, total);

    double* cur  = dbl_a;
    double* next = dbl_b;
    std::vector<int> cur_shape = shape;

    // Contract all incoming bond messages (upcast each to double)
    for (int d=0; d<MAX_DEGREE; d++) {
        if (site.bond_id[d] < 0) continue;
        int local_idx = site.bond_local[d];
        int bond_id   = site.bond_id[d];
        const Bond& b = grid.bonds[bond_id];
        int chi       = b.chi;
        int msg_blocks = (chi*chi + 255) / 256;
        upcast_f2d<<<msg_blocks, 256, 0, rbstream>>>(
            messages[b.msg_incoming(site.id)], dbl_msg, chi*chi);
        mode_n_contract_d(handle, cur, cur_shape.data(), ndim,
                          dbl_msg, chi, chi, local_idx, next);
        std::swap(cur, next);
    }

    // Contract physical with O (D×D double), then sum linearly
    {
        int last_mode = (int)cur_shape.size() - 1;
        mode_n_contract_d(handle, cur, cur_shape.data(), ndim,
                          O_gpu_d, D, D, last_mode, next);
        std::swap(cur, next);
    }

    int remaining = 1;
    for (auto s : cur_shape) remaining *= s;
    std::vector<double> h(remaining);
    HIP_CHECK(hipMemcpy(h.data(), cur, remaining*sizeof(double), hipMemcpyDeviceToHost));

    double sd = 0.0;
    for (auto x : h) sd += x;
    if (!std::isfinite(sd)) {
        for (int i=0; i<remaining; i++)
            if (!std::isfinite(h[i])) {
                printf("[DBG vertex_scalar_d] NaN at site%d element[%d]=%.6g\n",
                       site.id, i, h[i]);
                break;
            }
    }
    return sd;
}

/* =========================================================
 * vertex_scalar_diag
 *
 * Vertex scalar using chi-vector (diagonal) messages.
 * Replaces mode_n_contract(chi×chi) with mode_n_scale(chi-vector):
 *   - No SGEMM: O(chi×volume) per bond instead of O(chi²×volume)
 *   - No float32 precision loss from chi×chi matrix multiply
 *   - Upcasts psi to float64, scales with float32 chi-vectors,
 *     accumulates sum in float64
 *
 * messages_v: chi-vector per bond direction (diagonal of Vidal message)
 * ========================================================= */
/* One-pass version of the vertex scalar (2026-12-04).
 *
 * The reference routine below upcasts the whole site tensor (4·chi^4 doubles), makes one
 * full pass per bond to scale it, multiplies by the D×D selector, copies all 4·chi^4
 * doubles to the host and sums them there (768 MB per site at chi=70). The result is
 *
 *     vs = sum_p w[p] · sum_{a,b,c,d} psi[a,b,c,d,p] · m0[a]·m1[b]·m2[c]·m3[d]
 *
 * with w[p] = sum_j O[j,p] (column sums of the selector; a single 1 for I and for Z).
 * This kernel computes that sum directly from psi: one thread per chunk of VS_CHUNK
 * consecutive elements of a physical slice, summed in double in a fixed order; the
 * partial sums (one double per chunk) go to the host, which adds them in order.
 * Deterministic; no scratch tensors; reads only the slices with w[p] != 0.
 * CT_PROD_REF=1 selects the reference routine (for comparison). */
#ifndef VS_CHUNK
#define VS_CHUNK 64
#endif
/* Diagonal environment of a site: for each of the (up to MAX_DEGREE) bond modes its size
 * c[j], the message m[j] (nullptr = factor 1) and the stride ms[j] between consecutive
 * message entries: 1 for a chi-vector, chi+1 for the diagonal of a chi×chi matrix. */
struct DiagEnv {
    const Scalar* m[MAX_DEGREE];
    int c[MAX_DEGREE];
    int ms[MAX_DEGREE];
};
__global__ void vs_diag_partial_kernel(
    const Scalar* __restrict__ slice,           // psi[..., p]: n = c0·c1·...·c5 elements
    DiagEnv e, long long n, double w, double* partial, int accumulate,
    int sq)                                     // 1: use psi^2 (norm network)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long beg = t * VS_CHUNK;
    if (beg >= n) return;
    long long end = beg + VS_CHUNK; if (end > n) end = n;
    int i0 = (int)(beg % e.c[0]); long long q = beg / e.c[0];
    int i1 = (int)(q % e.c[1]); q /= e.c[1];
    int i2 = (int)(q % e.c[2]); q /= e.c[2];
    int i3 = (int)(q % e.c[3]); q /= e.c[3];
    int i4 = (int)(q % e.c[4]); int i5 = (int)(q / e.c[4]);
    double acc = 0.0;
    for (long long i = beg; i < end; i++) {
        double v = (double)slice[i];
        if (sq) v *= v;
        if (e.m[0]) v *= (double)e.m[0][(long long)i0 * e.ms[0]];
        if (e.m[1]) v *= (double)e.m[1][(long long)i1 * e.ms[1]];
        if (e.m[2]) v *= (double)e.m[2][(long long)i2 * e.ms[2]];
        if (e.m[3]) v *= (double)e.m[3][(long long)i3 * e.ms[3]];
        if (e.m[4]) v *= (double)e.m[4][(long long)i4 * e.ms[4]];
        if (e.m[5]) v *= (double)e.m[5][(long long)i5 * e.ms[5]];
        acc += v;
        if (++i0 == e.c[0]) { i0 = 0;
          if (++i1 == e.c[1]) { i1 = 0;
            if (++i2 == e.c[2]) { i2 = 0;
              if (++i3 == e.c[3]) { i3 = 0;
                if (++i4 == e.c[4]) { i4 = 0; ++i5; }
              }
            }
          }
        }
    }
    if (accumulate) partial[t] += w * acc; else partial[t] = w * acc;
}

static double vertex_scalar_diag_ref(
    rocblas_handle handle, const Site& site, const Scalar* psi, const Grid& grid,
    const std::vector<Scalar*>& messages_v, const double* O_gpu_d, double* dbl_a, double* dbl_b);

static double vertex_scalar_diag(
    rocblas_handle handle,
    const Site& site,
    const Scalar* psi,
    const Grid& grid,
    const std::vector<Scalar*>& messages_v,  // chi-vectors (Scalar)
    const double* O_gpu_d,                    // D×D operator in float64
    double* dbl_a,                            // float64 scratch (>= total doubles)
    double* dbl_b)                            // float64 scratch (>= total doubles)
{
    static const bool use_ref = getenv("CT_PROD_REF") != nullptr;
    if (use_ref) return vertex_scalar_diag_ref(handle, site, psi, grid, messages_v, O_gpu_d, dbl_a, dbl_b);

    DiagEnv e{{}, {1,1,1,1,1,1}, {1,1,1,1,1,1}};
    for (int d = 0; d < MAX_DEGREE; d++) {
        if (site.bond_id[d] < 0) continue;
        const Bond& b = grid.bonds[site.bond_id[d]];
        const int li = site.bond_local[d];
        e.c[li] = b.chi;
        if (b.chi_alloc == 1) continue;            // outside lightcone: identity message
        e.m[li] = messages_v[b.msg_incoming(site.id)];   // may be nullptr: factor 1
    }
    const long long n = (long long)e.c[0]*e.c[1]*e.c[2]*e.c[3]*e.c[4]*e.c[5];
    const long long nchunk = (n + VS_CHUNK - 1) / VS_CHUNK;

    hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);
    // Column sums of the selector (host copy of a D×D matrix: 128 bytes).
    double O_h[D * D];
    HIP_CHECK(hipStreamSynchronize(rbstream));
    HIP_CHECK(hipMemcpy(O_h, O_gpu_d, D * D * sizeof(double), hipMemcpyDeviceToHost));
    const unsigned blocks = (unsigned)((nchunk + 255) / 256);
    int launched = 0;
    for (int p = 0; p < D; p++) {
        double w = 0.0;
        for (int j = 0; j < D; j++) w += O_h[j + D * p];
        if (w == 0.0) continue;
        vs_diag_partial_kernel<<<blocks, 256, 0, rbstream>>>(
            psi + (size_t)p * n, e, n, w, dbl_a, launched, 0);
        launched = 1;
    }
    if (!launched) return 0.0;
    HIP_CHECK(hipStreamSynchronize(rbstream));
    std::vector<double> h((size_t)nchunk);
    HIP_CHECK(hipMemcpy(h.data(), dbl_a, (size_t)nchunk * sizeof(double), hipMemcpyDeviceToHost));
    double sd = 0.0;
    for (double x : h) sd += x;
    (void)dbl_b;
    return sd;
}

/* Reference implementation (the one used until 2026-12-04): full double-precision copy,
 * one scaling pass per bond, selector by DGEMM, sum on the host. */
static double vertex_scalar_diag_ref(
    rocblas_handle handle,
    const Site& site,
    const Scalar* psi,
    const Grid& grid,
    const std::vector<Scalar*>& messages_v,  // chi-vectors (Scalar)
    const double* O_gpu_d,                    // D×D operator in float64
    double* dbl_a,                            // float64 scratch (>= total doubles)
    double* dbl_b)                            // float64 scratch (>= total doubles)
{
    std::vector<int> shape;
    for (int d=0; d<MAX_DEGREE; d++)
        if (site.bond_id[d] >= 0)
            shape.push_back(grid.bonds[site.bond_id[d]].chi);
    shape.push_back(D);
    int ndim = (int)shape.size();
    int total = D;
    for (int d=0; d<MAX_DEGREE; d++)
        if (site.bond_id[d] >= 0)
            total *= grid.bonds[site.bond_id[d]].chi;

    hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);

    // Upcast psi (float32 → float64) into dbl_a
    { int blocks=(total+255)/256;
      upcast_f2d<<<blocks,256,0,rbstream>>>(psi, dbl_a, total); }

    double* cur  = dbl_a;
    double* next = dbl_b;
    std::vector<int> cur_shape = shape;

    // Scale each bond mode by its chi-vector using GPU kernel mode_n_scale_d_kernel.
    // Skip bonds outside lightcone (chi_alloc=1) — their messages_v are nullptr.
    for (int d=0; d<MAX_DEGREE; d++) {
        if (site.bond_id[d] < 0) continue;
        int local_idx = site.bond_local[d];
        const Bond& b = grid.bonds[site.bond_id[d]];
        if (b.chi_alloc == 1) continue;  // outside lightcone: identity message, skip
        int chi       = b.chi;
        int msg_idx   = b.msg_incoming(site.id);
        if (!messages_v[msg_idx]) continue;  // safety check

        int L=1, R=1;
        for(int i=0;      i<local_idx; i++) L *= cur_shape[i];
        for(int i=local_idx+1; i<ndim; i++) R *= cur_shape[i];
        int kern_total = L * chi * R;
        int blocks = (kern_total + 255) / 256;
        mode_n_scale_d_kernel<<<blocks, 256, 0, rbstream>>>(
            cur, messages_v[msg_idx], next, L, chi, R);
        std::swap(cur, next);
    }

    // Contract physical mode (last) with O using float64 DGEMM
    // cur shape: [... × D] → result shape: [... × D]
    // Use mode_n_contract_d with O_gpu_d
    {
        int last_mode = ndim - 1;
        mode_n_contract_d(handle, cur, cur_shape.data(), ndim,
                          O_gpu_d, D, D, last_mode, next);
        std::swap(cur, next);
    }

    // Sum all remaining elements in float64
    int remaining = 1; for(auto s:cur_shape) remaining *= s;
    std::vector<double> h(remaining);
    HIP_CHECK(hipMemcpy(h.data(), cur, remaining*sizeof(double), hipMemcpyDeviceToHost));
    double sd = 0.0;
    for(auto x : h) sd += x;
    return sd;
}

/* =========================================================
 * bp_partitionfunction
 *
 * Computes the Bethe approximation to Tr(O . psi):
 *   Z = (product_v vertex_scalar(v)) / (product_e edge_scalar(e))
 *
 * Arguments:
 *   grid        - lattice structure (sites, bonds)
 *   psi         - site tensors on GPU (indexed by site_id)
 *   messages    - BP messages on GPU (indexed by bond_id)
 *   O_local     - operator applied at center_site (host vector [D x D])
 *   center_site — site where O_local is applied; -1 means I everywhere
 *   scratch_a/b — pre-allocated GPU scratch buffers (from workspace)
 *
 * Notes:
 *   - O=I at all sites gives the norm Tr(ψ) (used for debug / norm_sqr)
 *   - O=Z at center gives inner(ψ, ψ0) = C(t) directly
 *
 *   - We use direct product (not log-sum) to correctly handle zeros.
 *     Zero numerator means the observable is exactly zero.
 *   - For large grids where overflow is a concern, switch to log-sum
 *     with explicit zero detection.
 * ========================================================= */
static Scalar bp_partitionfunction(
    rocblas_handle handle,
    const Grid& grid,
    const std::vector<Scalar*>& psi,
    const std::vector<Scalar*>& messages,
    const std::vector<Scalar>& O_local,
    int center_site,
    Scalar* scratch_a,
    Scalar* scratch_b,
    bool full_bp = false,
    double* dbl_a  = nullptr,   // float64 scratch (≥ m_max*n_max doubles)
    double* dbl_b  = nullptr,   // float64 scratch
    double* dbl_msg= nullptr,   // float64 scratch (≥ chi_max² doubles)
    const std::vector<Scalar*>* messages_v_pf = nullptr)  // chi-vectors for vertex_scalar_diag
{
    // Upload identity and measurement operator to GPU in float64.
    // vertex_scalar_d requires double operators to avoid float32 overflow
    // when contracting chi=400 tensors (vertex values can be O(1e±10)).
    std::vector<Scalar> I_op = Operators::I();
    // Scalar operators (float_bp / non-diag fallback path uses vertex_scalar)
    Scalar *d_I, *d_O;
    HIP_CHECK(hipMalloc(&d_I, D*D*sizeof(Scalar)));
    HIP_CHECK(hipMalloc(&d_O, D*D*sizeof(Scalar)));
    HIP_CHECK(hipMemcpy(d_I, I_op.data(),    D*D*sizeof(Scalar), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_O, O_local.data(), D*D*sizeof(Scalar), hipMemcpyHostToDevice));

    // Float64 operators for vertex_scalar_d
    double *d_I_d = nullptr, *d_O_d = nullptr;
    bool use_f64 = (dbl_a && dbl_b && dbl_msg && !full_bp);
    if (use_f64) {
        HIP_CHECK(hipMalloc(&d_I_d, D*D*sizeof(double)));
        HIP_CHECK(hipMalloc(&d_O_d, D*D*sizeof(double)));
        std::vector<double> I_op_d(I_op.begin(), I_op.end());
        std::vector<double> O_op_d(O_local.begin(), O_local.end());
        HIP_CHECK(hipMemcpy(d_I_d, I_op_d.data(), D*D*sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_O_d, O_op_d.data(), D*D*sizeof(double), hipMemcpyHostToDevice));
    }

    // Numerator: log-sum of vertex scalars.
    // Priority: vertex_scalar_diag (chi-vector, no SGEMM, exact for diagonal messages)
    // Fallback: vertex_scalar_d (float64 SGEMM), then vertex_scalar (float32)
    double log_num = 0.0;
    double sign_num = 1.0;
    bool use_diag = (messages_v_pf != nullptr && !full_bp);
    for (auto& site : grid.sites) {
        double vs_d;
        if (use_diag) {
            const double* op_d = (site.id == center_site) ? d_O_d : d_I_d;
            vs_d = vertex_scalar_diag(handle, site, psi[site.id],
                                      grid, *messages_v_pf,
                                      op_d, dbl_a, dbl_b);
        } else if (use_f64) {
            const double* op_d = (site.id == center_site) ? d_O_d : d_I_d;
            vs_d = vertex_scalar_d(handle, site, psi[site.id],
                                   grid, messages, op_d,
                                   dbl_a, dbl_b, dbl_msg);
        } else {
            const Scalar* op = (site.id == center_site) ? d_O : d_I;
            vs_d = (double)vertex_scalar(handle, site, psi[site.id],
                                         grid, messages, op,
                                         scratch_a, scratch_b, full_bp);
        }
        if (!std::isfinite(vs_d)) {
            if (use_f64) { HIP_CHECK(hipFree(d_I_d)); HIP_CHECK(hipFree(d_O_d)); }
            HIP_CHECK(hipFree(d_I)); HIP_CHECK(hipFree(d_O));
            return std::numeric_limits<Scalar>::quiet_NaN();
        }
        if (vs_d == 0.0) { sign_num = 0.0; break; }
        sign_num *= (vs_d > 0.0 ? 1.0 : -1.0);
        log_num  += std::log(std::abs(vs_d));
    }

    // Bethe edge correction in log-space.
    // Ze = Σ_i μ_{a→b}[i] * μ_{b→a}[i]. After BP sweeps on a signed
    // observable, messages can have negative elements, making Ze < 0.
    // We must track sign_den = Π_e sign(Ze) separately; ignoring it
    // (old: skip Ze < 0) silently flips the sign of C(t).
    double log_den  = 0.0;
    double sign_den = 1.0;
    for (auto& bond : grid.bonds) {
        if (bond.chi_alloc == 1) continue;  // outside lightcone: trivial message, contributes 0 to log Z
        int chi  = bond.chi;
        // Bethe edge scalar: Ze = <μ_a, μ_b>_F = Σ_{i,j} μ_a[i,j]*μ_b[i,j].
        double ze = 0.0;
        if (use_diag) {
            // Vidal gauge: messages are diagonal → Ze = Σ_i v_a[i]*v_b[i].
            std::vector<Scalar> va(chi), vb(chi);
            HIP_CHECK(hipMemcpy(va.data(), (*messages_v_pf)[bond.msg_from_a()],
                chi*sizeof(Scalar), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(vb.data(), (*messages_v_pf)[bond.msg_from_b()],
                chi*sizeof(Scalar), hipMemcpyDeviceToHost));
            for(int i=0; i<chi; i++) ze += (double)va[i] * vb[i];
        } else {
            // Full chi×chi Frobenius dot (full_bp path).
            int chi2 = chi * chi;
            std::vector<Scalar> ma(chi2), mb(chi2);
            HIP_CHECK(hipMemcpy(ma.data(), messages[bond.msg_from_a()],
                chi2*sizeof(Scalar), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(mb.data(), messages[bond.msg_from_b()],
                chi2*sizeof(Scalar), hipMemcpyDeviceToHost));
            for(int k=0; k<chi2; k++) ze += (double)ma[k] * mb[k];
        }
        if(std::abs(ze) > 1e-30) {
            sign_den *= (ze > 0 ? 1.0 : -1.0);
            log_den  += std::log(std::abs(ze));
        }
    }

    if (use_f64) { HIP_CHECK(hipFree(d_I_d)); HIP_CHECK(hipFree(d_O_d)); }
    HIP_CHECK(hipFree(d_I));
    HIP_CHECK(hipFree(d_O));

    if (sign_num == 0.0) return 0.f;
    Scalar result = (Scalar)(sign_num * sign_den * std::exp(log_num - log_den));
    return result;
}

/* ── normalize_and_delta ─────────────────────────────────────────────────────
 * Normalizes new BP message, computes max |new−old| on-device, writes result.
 * d_s must be filled by rocblas_sdot (device pointer mode) before launch.
 * alpha=1.0: standard update (no damping). alpha<1: new = (1-α)·old + α·normalized.
 * atomicMax trick: valid for non-negative floats (IEEE 754 bit-order ≡ int). */
__global__ void normalize_and_delta(
    const Scalar* __restrict__ d_mu,    // new unnormalized diagonal [chi]
    const Scalar* __restrict__ old_msg, // old message [chi×chi] col-major
    Scalar*                    new_msg, // output message [chi×chi] (may alias old_msg)
    const Scalar* __restrict__ d_s,     // Σ d_mu — written by dot
    float*                     d_delta, // running max delta (float, atomicMax int trick)
    int chi,
    float alpha)                         // damping factor ∈ (0,1]; 1.0 = no damping
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chi * chi) return;
    int row = idx % chi;
    int col = idx / chi;
    // Degenerate message (zero norm, e.g. a pure-identity region far from the
    // operator): it carries no information. Fall back to the uniform 1/chi message
    // (same value as init) instead of a hard zero, which would cascade to neighbours.
    const bool degenerate = !(fabs((double)*d_s) > 1e-12);
    Scalar inv_s = degenerate ? (Scalar)1 : (Scalar)1 / *d_s;
    if (row == col) {
        Scalar normalized = degenerate ? (Scalar)1 / (Scalar)chi : d_mu[row] * inv_s;
        Scalar old_val    = old_msg[idx];
        Scalar new_val    = (alpha >= 1.f) ? normalized
                                           : (((Scalar)1 - alpha) * old_val + (Scalar)alpha * normalized);
        float  diff       = (float)fabs((double)(new_val - old_val));
        atomicMax(reinterpret_cast<int*>(d_delta), __float_as_int(diff));
        new_msg[idx] = new_val;
    } else {
        new_msg[idx] = (Scalar)0;
    }
}

/* ── One-pass BP message (2026-12-04) ─────────────────────────────────────
 * Unnormalized outgoing message of a site along mode `kmode`, diagonal (chi-vector) BP:
 *
 *     mu[k] = sum over the other bond indices of  psi[.., k, .., p] · prod_other m_j[i_j]
 *
 * p = the physical component picked by the selector. The reference path copies the whole
 * site tensor (4·chi^4), makes one full pass per neighbour bond, a GEMM for the selector
 * and one or two GEMV, all in Scalar precision. Here: one pass over the slice p only,
 * products and sums in double. bp_msg_partial_kernel: one thread per (k, chunk of
 * BPM_CHUNK other-index combinations); bp_msg_reduce_kernel: one thread per k adds its
 * chunks in order. Deterministic. CT_BP_REF=1 selects the reference path. */
#ifndef BPM_CHUNK
#define BPM_CHUNK 64
#endif
__global__ void bp_msg_partial_kernel(
    const Scalar* __restrict__ slice,   // first physical slice to use
    DiagEnv e, int kmode, long long n_other,
    long long n_slice, int np,          // np consecutive physical slices are summed
    int sq,                             // 1: use psi^2 (norm BP)
    double* partial)
{
    const int* cs = e.c;
    long long st[MAX_DEGREE]; st[0] = 1; for (int j = 1; j < MAX_DEGREE; j++) st[j] = st[j-1] * cs[j-1];
    int om[MAX_DEGREE-1]; { int q = 0; for (int j = 0; j < MAX_DEGREE; j++) if (j != kmode) om[q++] = j; }
    const int chi_k = cs[kmode];
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int k = (int)(t % chi_k);
    long long chunk = t / chi_k;
    long long beg = chunk * BPM_CHUNK;
    if (beg >= n_other) return;
    long long end = beg + BPM_CHUNK; if (end > n_other) end = n_other;
    int i0 = (int)(beg % cs[om[0]]); long long q = beg / cs[om[0]];
    int i1 = (int)(q % cs[om[1]]); q /= cs[om[1]];
    int i2 = (int)(q % cs[om[2]]); q /= cs[om[2]];
    int i3 = (int)(q % cs[om[3]]); int i4 = (int)(q / cs[om[3]]);
    const long long base = (long long)k * st[kmode];
    double acc = 0.0;
    for (long long o = beg; o < end; o++) {
        const long long idx = base + i0 * st[om[0]] + i1 * st[om[1]] + i2 * st[om[2]]
                                   + i3 * st[om[3]] + i4 * st[om[4]];
        double v = 0.0;
        for (int pp = 0; pp < np; pp++) {
            double x = (double)slice[idx + pp * n_slice];
            v += sq ? x * x : x;
        }
        if (e.m[om[0]]) v *= (double)e.m[om[0]][(long long)i0 * e.ms[om[0]]];
        if (e.m[om[1]]) v *= (double)e.m[om[1]][(long long)i1 * e.ms[om[1]]];
        if (e.m[om[2]]) v *= (double)e.m[om[2]][(long long)i2 * e.ms[om[2]]];
        if (e.m[om[3]]) v *= (double)e.m[om[3]][(long long)i3 * e.ms[om[3]]];
        if (e.m[om[4]]) v *= (double)e.m[om[4]][(long long)i4 * e.ms[om[4]]];
        acc += v;
        if (++i0 == cs[om[0]]) { i0 = 0;
          if (++i1 == cs[om[1]]) { i1 = 0;
            if (++i2 == cs[om[2]]) { i2 = 0;
              if (++i3 == cs[om[3]]) { i3 = 0; ++i4; }
            }
          }
        }
    }
    partial[k + (long long)chi_k * chunk] = acc;
}
__global__ void bp_msg_reduce_kernel(const double* __restrict__ partial, int chi_k,
                                     long long nchunk, Scalar* mu)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= chi_k) return;
    double acc = 0.0;
    for (long long c = 0; c < nchunk; c++) acc += partial[k + (long long)chi_k * c];
    mu[k] = (Scalar)acc;
}

/* ── normalize_and_delta_v ───────────────────────────────────────────────────
 * Chi-vector counterpart of normalize_and_delta (Vidal gauge). Writes the
 * normalized diagonal directly as a chi-vector — no chi×chi matrix, no
 * off-diagonal zeroing, no extract_diagonal round-trip. O(chi) not O(chi²). */
__global__ void normalize_and_delta_v(
    const Scalar* __restrict__ d_mu,    // new unnormalized diagonal [chi]
    const Scalar* __restrict__ old_v,   // old chi-vector [chi]
    Scalar*                    new_v,   // output chi-vector [chi] (may alias old_v)
    const Scalar* __restrict__ d_s,     // Σ d_mu — written by dot
    float*                     d_delta, // running max delta (float, atomicMax int trick)
    int chi,
    float alpha)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= chi) return;
    // Degenerate message (zero norm): fall back to uniform 1/chi instead of a
    // hard zero, which would cascade through a pure-identity region.
    const bool degenerate = !(fabs((double)*d_s) > 1e-12);
    Scalar inv_s = degenerate ? (Scalar)1 : (Scalar)1 / *d_s;
    Scalar normalized = degenerate ? (Scalar)1 / (Scalar)chi : d_mu[i] * inv_s;
    Scalar old_val    = old_v[i];
    Scalar new_val    = (alpha >= 1.f) ? normalized
                                       : (((Scalar)1 - alpha) * old_val + (Scalar)alpha * normalized);
    float  diff       = (float)fabs((double)(new_val - old_val));
    atomicMax(reinterpret_cast<int*>(d_delta), __float_as_int(diff));
    new_v[i] = new_val;
}

/* ── square_elements ─────────────────────────────────────────────────────────
 * Elementwise square: out[i] = in[i]². Used by norm BP to pre-process ψ so
 * the subsequent linear env contraction sums ψ² over all physical components. */
__global__ void square_elements(const Scalar* __restrict__ in, Scalar* out, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) { Scalar v = in[idx]; out[idx] = v * v; }
}

/* ── reshape_for_bp ──────────────────────────────────────────────────────────
 * Transposes cur[L, chi, R] (col-major, leading dim L) into
 * A[chi, L*R] (col-major, leading dim chi).
 * Used by the full chi×chi BP path before sgemm(A, Aᵀ).
 * Element mapping: cur[l + L*c + L*chi*r] → A[c + chi*(l + L*r)] */
__global__ void reshape_for_bp(
    const Scalar* __restrict__ cur,  // [L × chi × R] col-major
    Scalar*                    A,    // [chi × L*R]   col-major  (output)
    int L, int chi, int R)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * chi * R) return;
    int l =  idx % L;
    int c = (idx / L) % chi;
    int r =  idx / (L * chi);
    A[c + chi * (l + L * r)] = cur[l + L * c + L * chi * r];
}

/* ── normalize_and_delta_full ────────────────────────────────────────────────
 * Full chi×chi variant: normalizes d_M[chi×chi] by trace (d_s), computes
 * max|new−old| over ALL chi² elements, writes result to new_msg.
 * d_s must contain trace(d_M) = Σ_i d_M[i + chi*i] before launch. */
__global__ void normalize_and_delta_full(
    const Scalar* __restrict__ d_M,     // new unnormalized message [chi×chi]
    const Scalar* __restrict__ old_msg, // old message [chi×chi] col-major
    Scalar*                    new_msg, // output message [chi×chi] (may alias old_msg)
    const Scalar* __restrict__ d_s,     // trace(d_M) — written by dot
    float*                     d_delta, // running max delta (float, atomicMax int trick)
    int chi)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chi * chi) return;
    Scalar inv_s = (fabs((double)*d_s) > 1e-12) ? (Scalar)1 / *d_s : (Scalar)1;
    Scalar new_val = d_M[idx] * inv_s;
    float  diff    = (float)fabs((double)(new_val - old_msg[idx]));
    atomicMax(reinterpret_cast<int*>(d_delta), __float_as_int(diff));
    new_msg[idx] = new_val;
}

/* ── normalize_and_delta_d ───────────────────────────────────────────────────
 * Double-precision reduction → normalize d_mu_d (double), write float message.
 * Convergence delta is tracked in float (sufficient for the stopping criterion). */
__global__ void normalize_and_delta_d(
    const double* __restrict__ d_mu,    // new unnormalized diagonal [chi] doubles
    const float*  __restrict__ old_msg, // old message [chi×chi] col-major float
    float*                     new_msg, // output message [chi×chi] float (may alias old)
    const double* __restrict__ d_s,     // Σ d_mu — written by rocblas_ddot
    float*                     d_delta, // running max delta (atomicMax, float trick)
    int chi)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chi * chi) return;
    int row = idx % chi;
    int col = idx / chi;
    double inv_s = (fabs(*d_s) > 1e-12) ? 1.0 / *d_s : 1.0;
    if (row == col) {
        float new_val = (float)(d_mu[row] * inv_s);
        float old_val = old_msg[idx];
        float diff    = fabsf(new_val - old_val);
        atomicMax(reinterpret_cast<int*>(d_delta), __float_as_int(diff));
        new_msg[idx]  = new_val;
    } else {
        new_msg[idx] = 0.f;
    }
}

/* ── BpResult ────────────────────────────────────────────────────────────────
 * Return value of bp_converge: sweep count + final max-delta.
 * Distinguishes hard layers (sweeps==n_sweeps, delta>>tol) from easy ones. */
struct BpResult { int sweeps; float delta; };

/* =========================================================
 * Measures — public measurement interface
 *
 * Usage:
 *   Measures meas(handle, workspace);
 *
 *   // After each Trotter layer:
 *   Scalar C = meas.autocorrelation(grid, psi, messages, center_site);
 *   printf("C(t) = %f\n", C);
 *
 * All methods reuse workspace.cv1 and workspace.cv2 as scratch.
 * No GPU allocations during measurement — safe to call every layer.
 * ========================================================= */
struct Measures {
    rocblas_handle handle;
    Workspace& ws;
    GateOps gate_ops;
    bool    full_bp   = false;  // false=diagonal (default), true=full chi×chi (wrong for bilinear form)
    bool    damped_bp = false;  // true=damped diagonal BP (--bp=damped)
    float   bp_alpha  = 1.0f;  // damping factor α ∈ (0,1]; 1.0=no damping (--alpha=)
    const int* initial_state_ = nullptr;  // per-site initial state: +1=|0>, -1=|1>, nullptr=all |0>

    // Norm BP messages — chi-vector (same layout as C(t) diagonal messages).
    // Populated by bp_converge_norm; used by compute_norm.
    std::vector<Scalar*> norm_bp_msg;
    std::vector<int>     norm_bp_msg_chi;  // allocated chi per slot for realloc detection

    Scalar* d_sel_full    = nullptr; // [D] ones — sums ALL physical components (norm BP)
    Scalar* d_psi_sq      = nullptr; // scratch for ψ² in compute_norm; sized chi_max^4*D
    Scalar* d_ones        = nullptr;  // GPU ones vector for GEMV reductions in bp_update
    Scalar* d_sel_I       = nullptr;  // [1×D] selector for I-component (d=0)
    Scalar* d_sel_Z       = nullptr;  // [1×D] selector for Z-component (d=3)
    Scalar* d_sel_rho_p   = nullptr;  // [1×D] = [1,0,0,+1] for spin=+1 (|0>)
    Scalar* d_sel_rho_m   = nullptr;  // [1×D] = [1,0,0,-1] for spin=-1 (|1>)
    Scalar* d_mu    = nullptr;  // GPU output buffer for reduced message (chi_max floats)
    Scalar* d_M     = nullptr;  // GPU scratch for full chi×chi message (chi_max² floats)
    Scalar* d_s     = nullptr;  // 1 Scalar on GPU — dot result (Σ d_mu or trace(M))
    float*  d_delta = nullptr;  // 1 float on GPU — running max delta per sweep (always float)

    // ── f64 diagonal BP buffers ───────────────────────────────────────────
    double* dbl_a    = nullptr; // double scratch A — size m_max*n_max doubles
    double* dbl_b    = nullptr; // double scratch B (ping-pong partner of dbl_a)
    double* dbl_msg  = nullptr; // chi_max² doubles — upcast one message at a time
    double* d_mu_d   = nullptr; // chi_max doubles — diagonal reduction result
    double* d_s_d    = nullptr; // 1 double — ddot result for normalization
    double* d_ones_d = nullptr; // m_max doubles of 1.0 — for dgemv reductions
    double* d_sel_I_d = nullptr;// [D] doubles — I selector (d=0)
    double* d_sel_Z_d = nullptr;// [D] doubles — Z selector (d=3)
    double* d_O_d    = nullptr; // D×D double — measurement operator upload slot
    double* d_I_d    = nullptr; // D×D double — identity operator (pre-loaded)

    Measures(rocblas_handle h, Workspace& ws_) : handle(h), ws(ws_), gate_ops(h) {
        // ones vector: max size = m_max = chi_max^3 (for GEMV over L or R_other)
        HIP_CHECK(hipMalloc(&d_ones, (size_t)ws.m_max * sizeof(Scalar)));
        std::vector<Scalar> ones(ws.m_max, 1.f);
        HIP_CHECK(hipMemcpy(d_ones, ones.data(), ws.m_max*sizeof(Scalar), hipMemcpyHostToDevice));

        // Physical-dim selectors [1×D] col-major: E[0 + 1*d] = 1 at d_sel
        std::vector<Scalar> sel(D, 0.f);
        HIP_CHECK(hipMalloc(&d_sel_I, D*sizeof(Scalar)));
        HIP_CHECK(hipMalloc(&d_sel_Z, D*sizeof(Scalar)));
        sel[0] = 1.f;
        HIP_CHECK(hipMemcpy(d_sel_I, sel.data(), D*sizeof(Scalar), hipMemcpyHostToDevice));
        sel[0] = 0.f; sel[3] = 1.f;
        HIP_CHECK(hipMemcpy(d_sel_Z, sel.data(), D*sizeof(Scalar), hipMemcpyHostToDevice));

        HIP_CHECK(hipMalloc(&d_sel_full, D*sizeof(Scalar)));
        std::vector<Scalar> ones_D(D, 1.f);
        HIP_CHECK(hipMemcpy(d_sel_full, ones_D.data(), D*sizeof(Scalar), hipMemcpyHostToDevice));

        // ρ selectors for inner_op_state: [1,0,0,±1]
        HIP_CHECK(hipMalloc(&d_sel_rho_p, D*sizeof(Scalar)));
        HIP_CHECK(hipMalloc(&d_sel_rho_m, D*sizeof(Scalar)));
        std::vector<Scalar> rho_p = {1.f, 0.f, 0.f, +1.f};
        std::vector<Scalar> rho_m = {1.f, 0.f, 0.f, -1.f};
        HIP_CHECK(hipMemcpy(d_sel_rho_p, rho_p.data(), D*sizeof(Scalar), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sel_rho_m, rho_m.data(), D*sizeof(Scalar), hipMemcpyHostToDevice));

        // d_psi_sq: worst-case site at chi_max: chi_max^max_degree * D elements
        // Use ws.max_degree (not MAX_DEGREE=4) for heavy-hex and other degree-3 lattices
        {
            size_t psi_sq_sz = (size_t)D;
            for (int i = 0; i < ws.max_degree; i++) psi_sq_sz *= (size_t)ws.chi_max;
            HIP_CHECK(hipMalloc(&d_psi_sq, psi_sq_sz * sizeof(Scalar)));
        }

        HIP_CHECK(hipMalloc(&d_mu,    (size_t)ws.chi_max * sizeof(Scalar)));
        HIP_CHECK(hipMalloc(&d_M,     (size_t)ws.chi_max * ws.chi_max * sizeof(Scalar)));
        HIP_CHECK(hipMalloc(&d_s,     sizeof(Scalar)));
        HIP_CHECK(hipMalloc(&d_delta, sizeof(float)));

        // ── f64 diagonal BP buffers ───────────────────────────────────────
        size_t dbl_large = (size_t)ws.m_max * ws.n_max * sizeof(double);
        HIP_CHECK(hipMalloc(&dbl_a,   dbl_large));
        HIP_CHECK(hipMalloc(&dbl_b,   dbl_large));
        HIP_CHECK(hipMalloc(&dbl_msg, (size_t)ws.chi_max * ws.chi_max * sizeof(double)));
        HIP_CHECK(hipMalloc(&d_mu_d,  (size_t)ws.chi_max * sizeof(double)));
        HIP_CHECK(hipMalloc(&d_s_d,   sizeof(double)));
        HIP_CHECK(hipMalloc(&d_ones_d,(size_t)ws.m_max * sizeof(double)));
        std::vector<double> ones_d(ws.m_max, 1.0);
        HIP_CHECK(hipMemcpy(d_ones_d, ones_d.data(),
            ws.m_max*sizeof(double), hipMemcpyHostToDevice));

        std::vector<double> dsel_d(D, 0.0);
        HIP_CHECK(hipMalloc(&d_sel_I_d, D*sizeof(double)));
        HIP_CHECK(hipMalloc(&d_sel_Z_d, D*sizeof(double)));
        dsel_d[0] = 1.0;
        HIP_CHECK(hipMemcpy(d_sel_I_d, dsel_d.data(), D*sizeof(double), hipMemcpyHostToDevice));
        dsel_d[0] = 0.0; dsel_d[3] = 1.0;
        HIP_CHECK(hipMemcpy(d_sel_Z_d, dsel_d.data(), D*sizeof(double), hipMemcpyHostToDevice));

        HIP_CHECK(hipMalloc(&d_O_d, D*D*sizeof(double)));
        HIP_CHECK(hipMalloc(&d_I_d, D*D*sizeof(double)));
        std::vector<double> I_op_d(D*D, 0.0);
        for (int i=0; i<D; i++) I_op_d[i+D*i] = 1.0;
        HIP_CHECK(hipMemcpy(d_I_d, I_op_d.data(), D*D*sizeof(double), hipMemcpyHostToDevice));

        printf("[Measures] f64 BP scratch: %.1f MB (chi_max=%d)\n",
               2*dbl_large/1e6, ws.chi_max);
    }

    ~Measures() {
        if (d_ones)  HIP_CHECK(hipFree(d_ones));
        if (d_sel_I)     HIP_CHECK(hipFree(d_sel_I));
        if (d_sel_Z)     HIP_CHECK(hipFree(d_sel_Z));
        if (d_sel_rho_p) HIP_CHECK(hipFree(d_sel_rho_p));
        if (d_sel_rho_m) HIP_CHECK(hipFree(d_sel_rho_m));
        if (d_mu)    HIP_CHECK(hipFree(d_mu));
        if (d_M)     HIP_CHECK(hipFree(d_M));
        if (d_s)     HIP_CHECK(hipFree(d_s));
        if (d_delta) HIP_CHECK(hipFree(d_delta));
        if (dbl_a)    HIP_CHECK(hipFree(dbl_a));
        if (dbl_b)    HIP_CHECK(hipFree(dbl_b));
        if (dbl_msg)  HIP_CHECK(hipFree(dbl_msg));
        if (d_mu_d)   HIP_CHECK(hipFree(d_mu_d));
        if (d_s_d)    HIP_CHECK(hipFree(d_s_d));
        if (d_ones_d) HIP_CHECK(hipFree(d_ones_d));
        if (d_sel_I_d) HIP_CHECK(hipFree(d_sel_I_d));
        if (d_sel_Z_d) HIP_CHECK(hipFree(d_sel_Z_d));
        if (d_O_d)      HIP_CHECK(hipFree(d_O_d));
        if (d_I_d)      HIP_CHECK(hipFree(d_I_d));
        if (d_sel_full) HIP_CHECK(hipFree(d_sel_full));
        if (d_psi_sq)   HIP_CHECK(hipFree(d_psi_sq));
        for (auto p : norm_bp_msg)  if (p) HIP_CHECK(hipFree(p));
    }

    /* ── bp_partitionfunction_d ──────────────────────────────────────
     * Double-precision Bethe partition function (diagonal mode only).
     * Psi and messages are still stored as float; vertex_scalar_d upcasts
     * each on-the-fly. Edge scalars are already accumulated in double.
     * Returns double so callers can downcast only at the final step. */
    double bp_partitionfunction_d(
        const Grid& grid,
        const std::vector<Scalar*>& psi,
        const std::vector<Scalar*>& messages,
        const std::vector<Scalar>& O_local,
        int center_site)
    {
        // Upload O operator (float→double) into d_O_d
        std::vector<double> O_op_d(D*D);
        for (int i=0; i<D*D; i++) O_op_d[i] = (double)O_local[i];
        HIP_CHECK(hipMemcpy(d_O_d, O_op_d.data(), D*D*sizeof(double), hipMemcpyHostToDevice));
        // d_I_d is pre-loaded as identity in the constructor

        double log_num  = 0.0;
        double sign_num = 1.0;
        for (auto& site : grid.sites) {
            const double* op = (site.id == center_site) ? d_O_d : d_I_d;
            double vs = vertex_scalar_d(handle, site, psi[site.id],
                                        grid, messages, op,
                                        dbl_a, dbl_b, dbl_msg);
            if (!std::isfinite(vs)) return std::numeric_limits<double>::quiet_NaN();
            if (vs == 0.0) { sign_num = 0.0; break; }
            sign_num *= (vs > 0.0 ? 1.0 : -1.0);
            log_num  += std::log(std::abs(vs));
        }

        // Edge corrections — messages are float, accumulated in double
        double log_den  = 0.0;
        double sign_den = 1.0;
        for (auto& bond : grid.bonds) {
            if (bond.chi_alloc == 1) continue;  // outside lightcone: trivial, log Z contribution = 0
            int chi  = bond.chi;
            int chi2 = chi * chi;
            std::vector<Scalar> ma(chi2), mb(chi2);
            HIP_CHECK(hipMemcpy(ma.data(), messages[bond.msg_from_a()],
                chi2*sizeof(Scalar), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(mb.data(), messages[bond.msg_from_b()],
                chi2*sizeof(Scalar), hipMemcpyDeviceToHost));
            double ze = 0.0;
            for (int k=0; k<chi2; k++) ze += (double)ma[k] * (double)mb[k];
            if (std::abs(ze) > 1e-30) {
                sign_den *= (ze > 0 ? 1.0 : -1.0);
                log_den  += std::log(std::abs(ze));
            }
        }

        if (sign_num == 0.0) return 0.0;
        return sign_num * sign_den * std::exp(log_num - log_den);
    }

    /* ── bp_update ───────────────────────────────────────────────────
     * One sweep of BP updates for the bilinear form inner(ψ, ψ0).
     *
     * Julia's BP runs on the double-layer network ψ⊗ψ0, where the
     * physical index D is contracted at each site with ψ0_v[d]:
     *   - center site: ψ0 = Z = [0,0,0,1] → select d=3
     *   - all others:  ψ0 = I = [1,0,0,0] → select d=0
     *
     * Summing all d components mixes I/X/Y/Z and corrupts convergence
     * (gives 0.091 instead of 0.922). Selecting the correct d component
     * makes messages consistent with the specific measurement.
     *
     * Updated message from src→dst:
     *   μ[i_dst] ∝ Σ_{j≠i_dst} [Π_k μ_{k→src}[j_k]] * ψ_src[j0,..,i_dst,..,d_sel]
     */
    /* bp_update — fully GPU reduction, D2H only chi floats per message.
     *
     * After contracting all non-cut neighbor bonds on GPU, we select the
     * d_sel physical component with a [1×D] GEMM (contracts D→1), then
     * reduce the remaining [L × chi_cut × R_other] tensor to chi_cut values
     * using two rocBLAS sgemv calls (sum over L, then over R_other).
     * Only chi floats cross PCIe instead of the old 100MB tensor copy.
     */
    float bp_update(const Grid& grid,
                    const std::vector<Scalar*>& psi,
                    std::vector<Scalar*>& messages,
                    int center_site,
                    float alpha = 1.0f,
                    std::vector<Scalar*>* messages_v = nullptr)  // chi-vector output
    {
        Scalar one=1, zero=0;
        hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);

        // Reset per-sweep max delta to 0.0f (IEEE: all-zero bytes).
        HIP_CHECK(hipMemsetAsync(d_delta, 0, sizeof(float), rbstream));

        for(auto& bond : grid.bonds){
            // Skip outside-lightcone bonds (chi_alloc=1): trivial identity messages,
            // no information to propagate, convergence immediate.
            if (bond.chi_alloc == 1) continue;
            int chi = bond.chi;
            for(int dir=0; dir<2; dir++){
                int src_id  = (dir==0) ? bond.site_a : bond.site_b;
                int src_dir = (dir==0) ? bond.dir_a  : bond.dir_b;
                const Site& src = grid.sites[src_id];

                std::vector<int> shape;
                for(int d=0;d<MAX_DEGREE;d++)
                    if(src.bond_id[d]>=0)
                        shape.push_back(grid.bonds[src.bond_id[d]].chi);
                shape.push_back(D);
                int ndim=(int)shape.size();
                int total=1; for(auto s:shape) total*=s;

                // One-pass path (see bp_msg_partial_kernel): diagonal BP with a chi-vector on
                // every neighbour bond and on the outgoing bond.
                static const bool bp_ref = getenv("CT_BP_REF") != nullptr;
                if (!bp_ref && !full_bp && messages_v) {
                    DiagEnv e{{}, {1,1,1,1,1,1}, {1,1,1,1,1,1}};
                    int* cdim = e.c;
                    bool ok = true;
                    for (int d = 0; d < MAX_DEGREE; d++) {
                        if (src.bond_id[d] < 0) continue;
                        const Bond& eb = grid.bonds[src.bond_id[d]];
                        const int li = src.bond_local[d];
                        cdim[li] = eb.chi;
                        if (d == src_dir) continue;
                        e.m[li] = (*messages_v)[eb.msg_incoming(src_id)];
                        if (!e.m[li]) ok = false;
                    }
                    const int out_idx = (dir==0) ? bond.msg_from_a() : bond.msg_from_b();
                    if (ok && (*messages_v)[out_idx]) {
                        const int kmode = src.bond_local[src_dir];
                        const long long n_slice = (long long)cdim[0]*cdim[1]*cdim[2]*cdim[3]*cdim[4]*cdim[5];
                        const long long n_other = n_slice / chi;
                        const long long nchunk  = (n_other + BPM_CHUNK - 1) / BPM_CHUNK;
                        const int p_sel = (src_id == center_site) ? D - 1 : 0;   // Z : I
                        double* partial = reinterpret_cast<double*>(ws.cv1);    // chi·nchunk doubles
                        const unsigned pb = (unsigned)(((long long)chi * nchunk + 255) / 256);
                        bp_msg_partial_kernel<<<pb, 256, 0, rbstream>>>(
                            psi[src_id] + (size_t)p_sel * n_slice,
                            e, kmode, n_other, n_slice, 1, 0, partial);
                        bp_msg_reduce_kernel<<<(chi + 255) / 256, 256, 0, rbstream>>>(
                            partial, chi, nchunk, d_mu);
                        RB_CHECK(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_device));
                        RB_CHECK(sblas::dot(handle, chi, d_mu, 1, d_ones, 1, d_s));
                        RB_CHECK(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));
                        normalize_and_delta_v<<<(chi + 255) / 256, 256, 0, rbstream>>>(
                            d_mu, (*messages_v)[out_idx], (*messages_v)[out_idx],
                            d_s, d_delta, chi, alpha);
                        continue;
                    }
                }

                HIP_CHECK(hipMemcpy(ws.cv1,psi[src_id],
                    total*sizeof(Scalar),hipMemcpyDeviceToDevice));
                Scalar* cur=ws.cv1, *nxt=ws.cv2;

                // Contract all non-cut neighbor bonds on GPU.
                // Use mode_n_scale (chi-vector) when messages_v available — O(chi×vol)
                // instead of mode_n_contract chi×chi SGEMM O(chi²×vol). Exact for
                // diagonal messages; no precision loss from chi×chi matrix multiply.
                for(int d=0;d<MAX_DEGREE;d++){
                    if(src.bond_id[d]<0 || d==src_dir) continue;
                    int li=src.bond_local[d];
                    const Bond& eb=grid.bonds[src.bond_id[d]];
                    int bchi=eb.chi;
                    int msg_idx = eb.msg_incoming(src_id);
                    if(messages_v && (*messages_v)[msg_idx]) {
                        // Fast diagonal path: scale mode li by chi-vector
                        mode_n_scale(cur, shape.data(), ndim,
                                     (*messages_v)[msg_idx], bchi, li, nxt);
                    } else {
                        // Fallback: full chi×chi contraction
                        mode_n_contract(handle,cur,shape.data(),ndim,
                                       messages[msg_idx],bchi,bchi,li,nxt);
                    }
                    std::swap(cur,nxt);
                }

                int src_local = src.bond_local[src_dir];
                int L=1; for(int d=0;d<src_local;d++) L*=shape[d];
                int R_full=1; for(int d=src_local+1;d<ndim;d++) R_full*=shape[d];
                int R_other = R_full / D;

                int msg_idx = (dir==0) ? bond.msg_from_a() : bond.msg_from_b();
                int blocks  = (chi*chi + 255) / 256;

                if (!full_bp) {
                    // ── Diagonal path: select one physical component, reduce to chi vector ──
                    const Scalar* sel = (src_id == center_site) ? d_sel_Z : d_sel_I;
                    mode_n_contract(handle, cur, shape.data(), ndim,
                                    sel, D, 1, ndim-1, nxt);
                    // nxt[L, chi, R_other] — physical dim collapsed to 1.
                    if(L == 1){
                        RB_CHECK(sblas::gemv(handle, rocblas_operation_none,
                            chi, R_other, &one, nxt, chi, d_ones, 1, &zero, d_mu, 1));
                    } else if(R_other == 1){
                        RB_CHECK(sblas::gemv(handle, rocblas_operation_transpose,
                            L, chi, &one, nxt, L, d_ones, 1, &zero, d_mu, 1));
                    } else {
                        RB_CHECK(sblas::gemv(handle, rocblas_operation_transpose,
                            L, chi*R_other, &one, nxt, L, d_ones, 1, &zero, cur, 1));
                        RB_CHECK(sblas::gemv(handle, rocblas_operation_none,
                            chi, R_other, &one, cur, chi, d_ones, 1, &zero, d_mu, 1));
                    }
                    RB_CHECK(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_device));
                    RB_CHECK(sblas::dot(handle, chi, d_mu, 1, d_ones, 1, d_s));
                    RB_CHECK(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));
                    if (messages_v && (*messages_v)[msg_idx]) {
                        // Vidal gauge: write the chi-vector directly (O(chi)).
                        int vblocks = (chi + 255) / 256;
                        normalize_and_delta_v<<<vblocks, 256, 0, rbstream>>>(
                            d_mu, (*messages_v)[msg_idx], (*messages_v)[msg_idx],
                            d_s, d_delta, chi, alpha);
                    } else {
                        // Fallback: chi×chi diagonal write (no messages_v caller).
                        normalize_and_delta<<<blocks, 256, 0, rbstream>>>(
                            d_mu, messages[msg_idx], messages[msg_idx], d_s, d_delta, chi, alpha);
                    }
                } else {
                    // ── Full chi×chi bilinear-form path ───────────────────────────────
                    // Select the correct physical component first (same d_sel as
                    // diagonal path), then compute M = A_sel · A_sel^T.
                    // This gives the Gram matrix of the selected Pauli component:
                    //   M[i,j] = Σ_{L,R} ψ[L,i,R,d_sel] * ψ[L,j,R,d_sel]
                    // which is the natural chi×chi message for the bilinear form
                    // inner(ψ, ψ0) — consistent with the quadratic vertex formula.
                    const Scalar* sel = (src_id == center_site) ? d_sel_Z : d_sel_I;
                    mode_n_contract(handle, cur, shape.data(), ndim,
                                    sel, D, 1, ndim-1, nxt);
                    // nxt[L, chi, R_other] — physical dim collapsed to 1.
                    Scalar* A_buf = (nxt == ws.cv1) ? ws.cv2 : ws.cv1;
                    int LR_other = L * R_other;
                    int total_sel = L * chi * R_other;
                    int rblocks = (total_sel + 255) / 256;
                    reshape_for_bp<<<rblocks, 256, 0, rbstream>>>(nxt, A_buf, L, chi, R_other);
                    RB_CHECK(sblas::gemm(handle,
                        rocblas_operation_none, rocblas_operation_transpose,
                        chi, chi, LR_other,
                        &one,  A_buf, chi,
                               A_buf, chi,
                        &zero, d_M,   chi));
                    RB_CHECK(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_device));
                    RB_CHECK(sblas::dot(handle, chi, d_M, chi+1, d_ones, 1, d_s));
                    RB_CHECK(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));
                    normalize_and_delta_full<<<blocks, 256, 0, rbstream>>>(
                        d_M, messages[msg_idx], messages[msg_idx], d_s, d_delta, chi);
                }
            }
        }

        // D2H one float per sweep for convergence check.
        float max_change;
        HIP_CHECK(hipMemcpy(&max_change, d_delta, sizeof(float), hipMemcpyDeviceToHost));
        return max_change;
    }

    /* ── bp_update_with_rho ──────────────────────────────────────────
     * Same as bp_update but uses per-site ρ selector instead of d_sel_I.
     * Used by inner_op_state to run BP on the bilinear form ⟨ψ(t)|ρ⟩.
     * rho_spins[v]: +1 → [1,0,0,+1], -1 → [1,0,0,-1], center → Z=[0,0,0,1]
     */
    float bp_update_with_rho(const Grid& grid,
                             const std::vector<Scalar*>& psi,
                             std::vector<Scalar*>& messages,
                             int center_site,
                             const int* rho_spins,
                             float alpha = 1.0f)
    {
        Scalar one=1, zero=0;
        hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);
        HIP_CHECK(hipMemsetAsync(d_delta, 0, sizeof(float), rbstream));

        for (auto& bond : grid.bonds) {
            if (bond.chi_alloc == 1) continue;  // skip outside-lightcone bonds
            int chi = bond.chi;
            for (int dir = 0; dir < 2; dir++) {
                int src_id  = (dir==0) ? bond.site_a : bond.site_b;
                int src_dir = (dir==0) ? bond.dir_a  : bond.dir_b;
                const Site& src = grid.sites[src_id];

                std::vector<int> shape;
                for (int d = 0; d < MAX_DEGREE; d++)
                    if (src.bond_id[d] >= 0)
                        shape.push_back(grid.bonds[src.bond_id[d]].chi);
                shape.push_back(D);
                int ndim = (int)shape.size();
                int total = 1; for (auto s : shape) total *= s;

                HIP_CHECK(hipMemcpy(ws.cv1, psi[src_id],
                    total*sizeof(Scalar), hipMemcpyDeviceToDevice));
                Scalar* cur = ws.cv1, *nxt = ws.cv2;

                // Contract all non-cut neighbor bonds
                for (int d = 0; d < MAX_DEGREE; d++) {
                    if (src.bond_id[d] < 0 || d == src_dir) continue;
                    int li = src.bond_local[d];
                    const Bond& eb = grid.bonds[src.bond_id[d]];
                    int bchi = eb.chi;
                    mode_n_contract(handle, cur, shape.data(), ndim,
                                   messages[eb.msg_incoming(src_id)],
                                   bchi, bchi, li, nxt);
                    std::swap(cur, nxt);
                }

                // Select physical component with ρ selector per site
                const Scalar* sel;
                if (src_id == center_site)         sel = d_sel_Z;
                else if (rho_spins[src_id] >= 0)   sel = d_sel_rho_p;
                else                               sel = d_sel_rho_m;

                mode_n_contract(handle, cur, shape.data(), ndim,
                                sel, D, 1, ndim-1, nxt);

                int src_local = src.bond_local[src_dir];
                int L = 1; for (int d = 0; d < src_local; d++) L *= shape[d];
                int R_full = 1; for (int d = src_local+1; d < ndim; d++) R_full *= shape[d];
                int R_other = R_full / D;

                int msg_idx = (dir==0) ? bond.msg_from_a() : bond.msg_from_b();
                int blocks  = (chi*chi + 255) / 256;

                if (L == 1) {
                    RB_CHECK(sblas::gemv(handle, rocblas_operation_none,
                        chi, R_other, &one, nxt, chi, d_ones, 1, &zero, d_mu, 1));
                } else if (R_other == 1) {
                    RB_CHECK(sblas::gemv(handle, rocblas_operation_transpose,
                        L, chi, &one, nxt, L, d_ones, 1, &zero, d_mu, 1));
                } else {
                    RB_CHECK(sblas::gemv(handle, rocblas_operation_transpose,
                        L, chi*R_other, &one, nxt, L, d_ones, 1, &zero, cur, 1));
                    RB_CHECK(sblas::gemv(handle, rocblas_operation_none,
                        chi, R_other, &one, cur, chi, d_ones, 1, &zero, d_mu, 1));
                }
                RB_CHECK(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_device));
                RB_CHECK(sblas::dot(handle, chi, d_mu, 1, d_ones, 1, d_s));
                RB_CHECK(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));
                normalize_and_delta<<<blocks, 256, 0, rbstream>>>(
                    d_mu, messages[msg_idx], messages[msg_idx], d_s, d_delta, chi, alpha);
            }
        }

        HIP_CHECK(hipStreamSynchronize(rbstream));
        float delta_h = 0.f;
        HIP_CHECK(hipMemcpy(&delta_h, d_delta, sizeof(float), hipMemcpyDeviceToHost));
        return delta_h;
    }

    BpResult bp_converge_with_rho(const Grid& grid,
                                  const std::vector<Scalar*>& psi,
                                  std::vector<Scalar*>& messages,
                                  int center_site,
                                  const int* rho_spins,
                                  int n_sweeps = 100,
                                  float tol = 1e-5f)
    {
        float last_delta = 1e30f;
        for (int i = 0; i < n_sweeps; i++) {
            last_delta = bp_update_with_rho(grid, psi, messages, center_site, rho_spins);
            if (last_delta < tol) return {i+1, last_delta};
        }
        return {n_sweeps, last_delta};
    }

    BpResult bp_converge(const Grid& grid,
                         const std::vector<Scalar*>& psi,
                         std::vector<Scalar*>& messages,
                         int n_sweeps, int center_site,
                         float tol=1e-5f,
                         float alpha=1.0f,
                         std::vector<Scalar*>* messages_v=nullptr)
    {
        float last_delta = 1e30f;
        int i = 0;
        for(; i<n_sweeps; i++){
            // Forward messages_v so the sweep reads neighbors via mode_n_scale
            // (diagonal / Vidal gauge). bp_update also keeps chi×chi messages
            // in sync, so this is a validation hybrid: diagonal read, both written.
            last_delta = bp_update(grid,psi,messages,center_site,alpha,messages_v);
            if(last_delta < tol) { i++; break; }
        }
        return {i, last_delta};
    }

    /* ── bp_update_norm ─────────────────────────────────────────────────
     * One sweep of norm BP: produces chi-vector messages for Tr(O†O).
     *
     * Key difference from bp_update: ψ is squared elementwise before
     * the env contraction, and ALL D physical components are summed
     * (no center_site, no d_sel_Z/I). This makes messages self-consistent
     * for the quadratic form Σ_{d,L,R} ψ[L,i,R,d]² × env rather than the
     * bilinear form inner(ψ, ψ₀) computed by bp_update.
     */
    float bp_update_norm(const Grid& grid,
                         const std::vector<Scalar*>& psi,
                         std::vector<Scalar*>& messages)
    {
        if (nv_full()) return bp_update_norm_full(grid, psi, messages);
        Scalar one=1, zero=0;
        hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);
        HIP_CHECK(hipMemsetAsync(d_delta, 0, sizeof(float), rbstream));

        for (auto& bond : grid.bonds) {
            if (bond.chi_alloc == 1) continue;  // skip outside-lightcone bonds
            int chi = bond.chi;
            for (int dir = 0; dir < 2; dir++) {
                int src_id  = (dir==0) ? bond.site_a : bond.site_b;
                int src_dir = (dir==0) ? bond.dir_a  : bond.dir_b;
                const Site& src = grid.sites[src_id];

                std::vector<int> shape;
                for (int d = 0; d < MAX_DEGREE; d++)
                    if (src.bond_id[d] >= 0)
                        shape.push_back(grid.bonds[src.bond_id[d]].chi);
                shape.push_back(D);
                int ndim  = (int)shape.size();
                int total = 1; for (auto s : shape) total *= s;

                // One-pass path (bp_msg_partial_kernel with psi^2, all D physical slices, the
                // diagonals of the chi×chi norm messages). NV_REF=1 selects the reference path.
                static const bool nv_ref = getenv("NV_REF") != nullptr;
                if (!nv_ref) {
                    DiagEnv e{{}, {1,1,1,1,1,1}, {1,1,1,1,1,1}};
                    bool ok = true;
                    for (int d = 0; d < MAX_DEGREE; d++) {
                        if (src.bond_id[d] < 0) continue;
                        const Bond& eb = grid.bonds[src.bond_id[d]];
                        const int li = src.bond_local[d];
                        e.c[li] = eb.chi;
                        if (d == src_dir) continue;
                        e.m[li]  = messages[eb.msg_incoming(src_id)];
                        e.ms[li] = eb.chi + 1;                       // diagonal of chi×chi
                        if (!e.m[li]) ok = false;
                    }
                    const int out_idx = (dir==0) ? bond.msg_from_a() : bond.msg_from_b();
                    if (ok && messages[out_idx]) {
                        const int kmode = src.bond_local[src_dir];
                        const long long n_slice = (long long)e.c[0]*e.c[1]*e.c[2]*e.c[3]*e.c[4]*e.c[5];
                        const long long n_other = n_slice / chi;
                        const long long nchunk  = (n_other + BPM_CHUNK - 1) / BPM_CHUNK;
                        double* partial = reinterpret_cast<double*>(ws.cv1);
                        const unsigned pb = (unsigned)(((long long)chi * nchunk + 255) / 256);
                        bp_msg_partial_kernel<<<pb, 256, 0, rbstream>>>(
                            psi[src_id], e, kmode, n_other, n_slice, D, 1, partial);
                        bp_msg_reduce_kernel<<<(chi + 255) / 256, 256, 0, rbstream>>>(
                            partial, chi, nchunk, d_mu);
                        RB_CHECK(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_device));
                        RB_CHECK(sblas::dot(handle, chi, d_mu, 1, d_ones, 1, d_s));
                        RB_CHECK(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));
                        normalize_and_delta<<<(chi*chi + 255) / 256, 256, 0, rbstream>>>(
                            d_mu, messages[out_idx], messages[out_idx], d_s, d_delta, chi, nv_damp());
                        continue;
                    }
                }

                // Square ψ elementwise into cv1 — turns linear env sum into ψ²-weighted sum
                int sq_blocks = (total + 255) / 256;
                square_elements<<<sq_blocks, 256, 0, rbstream>>>(psi[src_id], ws.cv1, total);
                Scalar* cur = ws.cv1, *nxt = ws.cv2;

                // Contract all non-cut neighbor bonds with squared ψ
                for (int d = 0; d < MAX_DEGREE; d++) {
                    if (src.bond_id[d] < 0 || d == src_dir) continue;
                    int li = src.bond_local[d];
                    const Bond& eb = grid.bonds[src.bond_id[d]];
                    int bchi = eb.chi;
                    mode_n_contract(handle, cur, shape.data(), ndim,
                                    messages[eb.msg_incoming(src_id)],
                                    bchi, bchi, li, nxt);
                    std::swap(cur, nxt);
                }

                // Sum ALL D physical components using d_sel_full ([1,1,1,1] · ψ²_env)
                mode_n_contract(handle, cur, shape.data(), ndim,
                                d_sel_full, D, 1, ndim-1, nxt);

                int src_local = src.bond_local[src_dir];
                int L       = 1; for (int d = 0; d < src_local; d++) L *= shape[d];
                int R_full  = 1; for (int d = src_local+1; d < ndim; d++) R_full *= shape[d];
                int R_other = R_full / D;

                int msg_idx = (dir==0) ? bond.msg_from_a() : bond.msg_from_b();
                int blocks  = (chi*chi + 255) / 256;

                if (L == 1) {
                    RB_CHECK(sblas::gemv(handle, rocblas_operation_none,
                        chi, R_other, &one, nxt, chi, d_ones, 1, &zero, d_mu, 1));
                } else if (R_other == 1) {
                    RB_CHECK(sblas::gemv(handle, rocblas_operation_transpose,
                        L, chi, &one, nxt, L, d_ones, 1, &zero, d_mu, 1));
                } else {
                    RB_CHECK(sblas::gemv(handle, rocblas_operation_transpose,
                        L, chi*R_other, &one, nxt, L, d_ones, 1, &zero, cur, 1));
                    RB_CHECK(sblas::gemv(handle, rocblas_operation_none,
                        chi, R_other, &one, cur, chi, d_ones, 1, &zero, d_mu, 1));
                }

                RB_CHECK(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_device));
                RB_CHECK(sblas::dot(handle, chi, d_mu, 1, d_ones, 1, d_s));
                RB_CHECK(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));
                normalize_and_delta<<<blocks, 256, 0, rbstream>>>(
                    d_mu, messages[msg_idx], messages[msg_idx], d_s, d_delta, chi, nv_damp());
            }
        }

        float max_change;
        HIP_CHECK(hipMemcpy(&max_change, d_delta, sizeof(float), hipMemcpyDeviceToHost));
        return max_change;
    }

    /* ── Norm BP on the double layer (NV_FULL=1) ─────────────────────────────────
     * The default norm BP squares psi entrywise and keeps only the diagonal of each message.
     * That is the true sum of squared coefficients only when the cross terms between the two
     * copies of the network vanish (a tree in the canonical gauge). On a lattice with loops it
     * is an approximation that fails after some steps (NOTES_20261210_exact_ladder_reference.md).
     * Here every message is the full chi x chi matrix of the double-layer network:
     *
     *   M_out[i,i'] ~ sum_p sum psi[i,j,k,l;p] psi[i',j',k',l';p] M_a[j,j'] M_b[k,k'] M_c[l,l']
     *
     * computed as X = psi with the incoming matrices contracted on the other bonds, then
     * M_out = X(i | rest) · psi(i' | rest)^T. Cost per message about chi times the diagonal one. */
    /* NV_FULL=1: matrix messages from the first step. NV_FULL_FROM=N: the diagonal BP (squared
     * network) for steps 1..N-1 and matrix messages from step N on; at the switch the diagonal
     * messages are the starting point of the matrix BP (they are stored as chi x chi already).
     * The program sets nv_step() at every step; a program that does not set it gets NV_FULL
     * as before. */
    static int& nv_step() { static int s = 1 << 30; return s; }
    static bool nv_full() {
        static const int from = [] {
            const char* e = getenv("NV_FULL_FROM");
            int v = e ? atoi(e) : (getenv("NV_FULL") != nullptr ? 1 : -1);
            if (v == 1) printf("[norm BP] double layer, matrix messages (NV_FULL)\n");
            else if (v > 1) printf("[norm BP] squared network up to step %d, matrix messages from step %d (NV_FULL_FROM)\n", v - 1, v);
            return v; }();
        // NV_FULL_TO=M: back to the diagonal BP after step M (it restarts from the diagonal of
        // the matrix messages). For tests of alternating the two.
        static const int to = [] { const char* e = getenv("NV_FULL_TO"); int v = e ? atoi(e) : (1 << 30);
                                   if (e) printf("[norm BP] squared network again after step %d (NV_FULL_TO)\n", v); return v; }();
        return from >= 1 && nv_step() >= from && nv_step() <= to;
    }

    /* One matrix message: the message that site src sends along `bond` (direction dir).
     * Everything it needs for itself is passed in, so that several can run at once on
     * different streams: handle h (bound to stream st), tensor scratch c1, c2, q1, q2, and the
     * small buffers dM [chi x chi], ds [1], ddelta [1]. Reads the messages into src from its
     * other bonds, writes messages[out_idx] only. */
    void bp_one_message_full(const Grid& grid, const std::vector<Scalar*>& psi,
                             std::vector<Scalar*>& messages, const Bond& bond, int dir,
                             rocblas_handle h, hipStream_t st,
                             Scalar* c1, Scalar* c2, Scalar* q1, Scalar* q2,
                             Scalar* dM, Scalar* ds, float* ddelta)
    {
        Scalar one=1, zero=0;
        const int chi = bond.chi;
        const int src_id  = (dir==0) ? bond.site_a : bond.site_b;
        const int src_dir = (dir==0) ? bond.dir_a  : bond.dir_b;
        const Site& src = grid.sites[src_id];
        const int out_idx = (dir==0) ? bond.msg_from_a() : bond.msg_from_b();
        if (!messages[out_idx]) return;

        std::vector<int> shape;
        for (int d = 0; d < MAX_DEGREE; d++)
            if (src.bond_id[d] >= 0) shape.push_back(grid.bonds[src.bond_id[d]].chi);
        shape.push_back(D);
        const int ndim = (int)shape.size();

        // X = psi with the incoming messages contracted on every bond but the cut one.
        const Scalar* cur = psi[src_id];
        Scalar* bufs[2] = { c1, c2 }; int nb = 0;
        for (int d = 0; d < MAX_DEGREE; d++) {
            if (src.bond_id[d] < 0 || d == src_dir) continue;
            const Bond& eb = grid.bonds[src.bond_id[d]];
            const Scalar* m = messages[eb.msg_incoming(src_id)];
            if (!m) return;
            if (eb.chi == 1) continue;                    // a 1x1 message is a factor, removed by the trace
            mode_n_contract(h, cur, shape.data(), ndim, m, eb.chi, eb.chi, src.bond_local[d], bufs[nb]);
            cur = bufs[nb]; nb ^= 1;
        }

        // Matricise X and psi with the cut bond as rows: [chi x L*R].
        const int k = src.bond_local[src_dir];
        int L = 1; for (int d = 0; d < k; d++) L *= shape[d];
        int R = 1; for (int d = k+1; d < ndim; d++) R *= shape[d];
        const int blocks_t = (L * chi * R + 255) / 256;
        reshape_for_bp<<<blocks_t, 256, 0, st>>>(cur,         q1, L, chi, R);
        reshape_for_bp<<<blocks_t, 256, 0, st>>>(psi[src_id], q2, L, chi, R);
        RB_CHECK(sblas::gemm(h, rocblas_operation_none, rocblas_operation_transpose,
                             chi, chi, L * R, &one, q1, chi, q2, chi, &zero, dM, chi));
        RB_CHECK(rocblas_set_pointer_mode(h, rocblas_pointer_mode_device));
        RB_CHECK(sblas::dot(h, chi, dM, chi+1, d_ones, 1, ds));   // trace
        RB_CHECK(rocblas_set_pointer_mode(h, rocblas_pointer_mode_host));
        normalize_and_delta_full<<<(chi*chi + 255) / 256, 256, 0, st>>>(
            dM, messages[out_idx], messages[out_idx], ds, ddelta, chi);
    }

    /* NV_STREAMS=S (default 1): the matrix messages of a round on S concurrent streams. The
     * sites are split in two classes such that every bond joins the two; a message sent by a site
     * reads only messages sent by sites of the other class, so the messages of one class are
     * independent and run at once, then those of the other class. The order of the updates in
     * a round differs from the one-stream order (bond by bond); the fixed points are the same. */
    static int nv_streams() {
        static const int s = [] { const char* e = getenv("NV_STREAMS"); int v = e ? atoi(e) : 1;
                                  if (v < 1) v = 1;
                                  if (v > 1) printf("[norm BP] matrix messages on %d streams (NV_STREAMS)\n", v);
                                  return v; }();
        return s;
    }
    std::vector<Scalar*> lane_M, lane_s;      // per stream: [chi_max^2], [1]
    std::vector<float*>  lane_delta;          // per stream: [1]

    float bp_update_norm_full_lanes(const Grid& grid,
                                    const std::vector<Scalar*>& psi,
                                    std::vector<Scalar*>& messages, int n_lanes,
                                    const std::vector<char>& cls_of)
    {
        auto& lanes = lanes_for_current_device(n_lanes, ws.chi_max, gate_ops);
        while ((int)lane_M.size() < n_lanes) {
            Scalar* m = nullptr; Scalar* sc = nullptr; float* dl = nullptr;
            HIP_CHECK(hipMalloc(&m,  (size_t)ws.chi_max * ws.chi_max * sizeof(Scalar)));
            HIP_CHECK(hipMalloc(&sc, sizeof(Scalar)));
            HIP_CHECK(hipMalloc(&dl, sizeof(float)));
            lane_M.push_back(m); lane_s.push_back(sc); lane_delta.push_back(dl);
        }
        for (int s = 0; s < n_lanes; s++) HIP_CHECK(hipMemset(lane_delta[s], 0, sizeof(float)));

        // The messages of each class, as (bond index, direction).
        std::vector<std::pair<int,int>> jobs[2];
        for (int b = 0; b < (int)grid.bonds.size(); b++) {
            const Bond& bond = grid.bonds[b];
            if (bond.chi_alloc == 1) continue;
            for (int dir = 0; dir < 2; dir++) {
                jobs[(int)cls_of[(dir==0) ? bond.site_a : bond.site_b]].push_back({b, dir});
            }
        }
        int dev = 0;
        HIP_CHECK(hipGetDevice(&dev));
        for (int cls = 0; cls < 2; cls++) {
            const auto& J = jobs[cls];
            std::vector<std::thread> th;
            th.reserve(n_lanes);
            // The messages do not cost the same (it depends on which modes are contracted), so
            // the streams take them from a common counter instead of a fixed share each.
            std::atomic<size_t> next{0};
            for (int s = 0; s < n_lanes; s++) {
                th.emplace_back([&, s]() {
                    HIP_CHECK((hipSetDevice)(dev));
                    GateLane& ln = *lanes[s];
                    for (size_t k = next.fetch_add(1); k < J.size(); k = next.fetch_add(1))
                        bp_one_message_full(grid, psi, messages, grid.bonds[J[k].first], J[k].second,
                                            ln.handle, ln.stream, ln.ws->cv1, ln.ws->cv2, ln.ws->Q1, ln.ws->Q2,
                                            lane_M[s], lane_s[s], lane_delta[s]);
                    HIP_CHECK(hipStreamSynchronize(ln.stream));
                });
            }
            for (auto& t : th) t.join();
        }
        float max_change = 0.f;
        for (int s = 0; s < n_lanes; s++) {
            float c = 0.f;
            HIP_CHECK(hipMemcpy(&c, lane_delta[s], sizeof(float), hipMemcpyDeviceToHost));
            max_change = std::max(max_change, c);
        }
        return max_change;
    }

    float bp_update_norm_full(const Grid& grid,
                              const std::vector<Scalar*>& psi,
                              std::vector<Scalar*>& messages)
    {
        if (nv_streams() > 1) {
            const std::vector<char> cls = nv_two_classes(grid);
            if (!cls.empty()) return bp_update_norm_full_lanes(grid, psi, messages, nv_streams(), cls);
            static bool told = false;
            if (!told) { printf("[norm BP] NV_STREAMS ignored: the lattice has an odd loop\n"); told = true; }
        }
        hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);
        HIP_CHECK(hipMemsetAsync(d_delta, 0, sizeof(float), rbstream));
        for (auto& bond : grid.bonds) {
            if (bond.chi_alloc == 1) continue;
            for (int dir = 0; dir < 2; dir++)
                bp_one_message_full(grid, psi, messages, bond, dir, handle, rbstream,
                                    ws.cv1, ws.cv2, ws.Q1, ws.Q2, d_M, d_s, d_delta);
        }
        float max_change;
        HIP_CHECK(hipMemcpy(&max_change, d_delta, sizeof(float), hipMemcpyDeviceToHost));
        return max_change;
    }

    /* Two classes of sites such that every bond joins the two classes (a walk over the
     * bonds; row + column would do on a full rectangle, but a strip also has the sites of its
     * stub bonds). Empty when the lattice has an odd loop. */
    static std::vector<char> nv_two_classes(const Grid& grid) {
        const int n = (int)grid.sites.size();
        std::vector<std::vector<int>> adj(n);
        for (auto& b : grid.bonds) { adj[b.site_a].push_back(b.site_b); adj[b.site_b].push_back(b.site_a); }
        std::vector<char> cls(n, -1);
        for (int s0 = 0; s0 < n; s0++) {
            if (cls[s0] >= 0) continue;
            cls[s0] = 0;
            std::vector<int> stack{ s0 };
            while (!stack.empty()) {
                const int u = stack.back(); stack.pop_back();
                for (int v : adj[u]) {
                    if (cls[v] < 0) { cls[v] = 1 - cls[u]; stack.push_back(v); }
                    else if (cls[v] == cls[u]) return {};
                }
            }
        }
        return cls;
    }

    /* Diagnostics for the norm BP (2026-12-05, see NOTES_20261205_21x21_two_sources_norm_bp.md):
     *   NV_DAMP=a  : damping of the message update, new = (1-a)·old + a·computed (default 1 = none)
     *   NV_COLD=1  : start the norm BP of every step from uniform messages instead of the
     *                messages of the previous step */
    static float nv_damp() {
        static const float a = [] { const char* e = getenv("NV_DAMP"); float v = e ? (float)atof(e) : 1.0f;
                                    if (e) printf("[norm BP] damping %.3f\n", v); return v; }();
        return a;
    }

    /* Runs norm BP to convergence and stores messages in norm_bp_msg. */
    BpResult bp_converge_norm(const Grid& grid,
                              const std::vector<Scalar*>& psi,
                              int n_sweeps, float tol=1e-5f)
    {
        // Allocate / reallocate norm_bp_msg when chi grows
        int nm = 2 * grid.n_bonds;
        if ((int)norm_bp_msg.size() != nm) {
            for (auto p : norm_bp_msg) if (p) HIP_CHECK(hipFree(p));
            norm_bp_msg.assign(nm, nullptr);
            norm_bp_msg_chi.assign(nm, 0);
        }
        // NV_DIAG=1: report how many messages do not come from the previous step (their bond
        // changed dimension) and where those bonds are, then the rounds used.
        static const bool nv_diag = getenv("NV_DIAG") != nullptr;
        int n_reset = 0, r0 = 1 << 30, r1 = -1, c0 = 1 << 30, c1 = -1;
        for (auto& bond : grid.bonds) {
            for (int d = 0; d < 2; d++) {
                int idx = (d==0) ? bond.msg_from_a() : bond.msg_from_b();
                static const bool nv_cold = getenv("NV_COLD") != nullptr;
                if (norm_bp_msg_chi[idx] != bond.chi || nv_cold) {
                    if (nv_diag && d == 0) {
                        n_reset++;
                        for (int sid : {bond.site_a, bond.site_b}) {
                            const Site& st = grid.sites[sid];
                            r0 = std::min(r0, st.row); r1 = std::max(r1, st.row);
                            c0 = std::min(c0, st.col); c1 = std::max(c1, st.col);
                        }
                    }
                    // Initialize to identity (diagonal 1/chi) so first sweep is meaningful
                    std::vector<Scalar> init(bond.chi * bond.chi, 0.f);
                    for (int i = 0; i < bond.chi; i++) init[i + i*bond.chi] = 1.f / bond.chi;
                    // NV_FULL: a bond that changes dimension keeps its message (the common block;
                    // new rows and columns start at zero). Restarting it from the identity is a
                    // partial cold start, and on 21x21 it sends the BP to another fixed point
                    // (NOTES_20261210_exact_ladder_reference.md). NV_RESET=1: old behaviour.
                    static const bool nv_reset = getenv("NV_RESET") != nullptr;
                    const int oc = norm_bp_msg_chi[idx];
                    // NV_KEEP=1: the same for the chi BP (diagonal messages), to test whether its
                    // jump also comes from restarting messages (12 Dec).
                    static const bool nv_keep = getenv("NV_KEEP") != nullptr;
                    if ((nv_full() || nv_keep) && !nv_reset && !nv_cold && norm_bp_msg[idx] && oc >= 1) {
                        std::vector<Scalar> old((size_t)oc * oc);
                        HIP_CHECK(hipMemcpy(old.data(), norm_bp_msg[idx], old.size()*sizeof(Scalar),
                                            hipMemcpyDeviceToHost));
                        std::fill(init.begin(), init.end(), (Scalar)0);
                        const int mc = std::min(oc, bond.chi);
                        for (int j = 0; j < mc; j++)
                            for (int i = 0; i < mc; i++) init[i + (size_t)j*bond.chi] = old[i + (size_t)j*oc];
                    }
                    if (norm_bp_msg[idx]) HIP_CHECK(hipFree(norm_bp_msg[idx]));
                    HIP_CHECK(hipMalloc(&norm_bp_msg[idx], (size_t)bond.chi*bond.chi*sizeof(Scalar)));
                    norm_bp_msg_chi[idx] = bond.chi;
                    HIP_CHECK(hipMemcpy(norm_bp_msg[idx], init.data(),
                        bond.chi*bond.chi*sizeof(Scalar), hipMemcpyHostToDevice));
                }
            }
        }

        float last_delta = 1e30f;
        int used = n_sweeps;
        for (int i = 0; i < n_sweeps; i++) {
            last_delta = bp_update_norm(grid, psi, norm_bp_msg);
            if (last_delta < tol) { used = i + 1; break; }
        }
        if (nv_diag) {
            if (n_reset) printf("[bp_norm] reset %d bonds (rows %d-%d, cols %d-%d)  rounds %d  delta %.2e\n",
                                n_reset, r0, r1, c0, c1, used, (double)last_delta);
            else         printf("[bp_norm] reset 0 bonds  rounds %d  delta %.2e\n", used, (double)last_delta);
        }
        return {used, last_delta};
    }

    /* Set norm_bp_msg for one bond direction from a device-side chi×chi diagonal matrix.
     * Call after bp_converge_norm (which allocates) to override stub bond messages.
     * dir=0 → msg_from_a, dir=1 → msg_from_b.  chi must match bond.chi. */
    void set_norm_bp_msg(int bond_id, int dir, const Scalar* lam2_diag_device, int chi) {
        int nm = (int)norm_bp_msg.size();
        int idx = 2*bond_id + dir;
        if (idx < 0 || idx >= nm) return;
        size_t sz = (size_t)chi*chi*sizeof(Scalar);
        if (norm_bp_msg_chi[idx] != chi) {
            if (norm_bp_msg[idx]) HIP_CHECK(hipFree(norm_bp_msg[idx]));
            HIP_CHECK(hipMalloc(&norm_bp_msg[idx], sz));
            norm_bp_msg_chi[idx] = chi;
        }
        HIP_CHECK(hipMemcpy(norm_bp_msg[idx], lam2_diag_device, sz, hipMemcpyDeviceToDevice));
    }

    /* Returns the device pointer to norm_bp_msg[bond_id][dir] after bp_converge_norm.
     * dir=0 → msg_from_a, dir=1 → msg_from_b.  nullptr if not yet allocated. */
    Scalar* norm_bp_msg_ptr(int bond_id, int dir) {
        int idx = 2*bond_id + dir;
        if (idx < 0 || idx >= (int)norm_bp_msg.size()) return nullptr;
        return norm_bp_msg[idx];
    }

    /* ── partial_log_ct ──────────────────────────────────────────────────
     * Computes the partial Bethe log-C(t) contribution from this GPU's domain.
     * Uses EXISTING norm_bp_msg (must be converged before calling — no new BP sweeps).
     *
     * Ownership scheme for 2-GPU split (generalizes to k GPUs):
     *   Each GPU owns its upper cut row; lower cut row belongs to neighbor above.
     *   Caller builds include_site / include_bond masks accordingly:
     *     GPU0: include all real sites and bonds (skip ghost/stub)
     *     GPU1: skip row0 sites (owned by GPU0) + skip row0 H bonds + skip boff1 + skip stub/ghost
     *
     * center_site: global site id of Z observable; -1 if not in this GPU's domain.
     *
     * Returns {log_mag, sign, valid} where:
     *   log_mag = Σ_{v∈domain} log|vs_v| - Σ_{e∈domain} log|Z_e|
     *   sign    = Π_{v∈domain} sign(vs_v) × Π_{e∈domain} sign(Z_e)
     *
     * Global C(t) = exp(log_mag0 + log_mag1) × sign0 × sign1
     * This is EXACT at the Bethe level (same approximation as 1GPU autocorrelation).
     */
    struct PartialLogCt {
        double log_mag = 0.0;
        double sign    = 1.0;
        bool   valid   = true;
    };

    PartialLogCt partial_log_ct(
        const Grid& grid,
        const std::vector<Scalar*>& psi,
        int center_site,
        const std::vector<bool>& incl_site,
        const std::vector<bool>& incl_bond,
        const std::vector<Scalar*>* msgs_v = nullptr)  // center-aware BP chi-vectors (ct_bp_*)
    {
        PartialLogCt r;
        // C(t) needs the messages of the center-aware BP (Z selector at the center,
        // I selector elsewhere), the same BP autocorrelation_with_bp runs on 1GPU.
        // norm_bp_msg (norm BP on psi^2) is a different message set; it is only the
        // fallback when no messages are passed.
        const std::vector<Scalar*>& mv = msgs_v ? *msgs_v : norm_bp_msg;
        if (mv.empty()) return r;
        const bool ct_dbg = getenv("CT_DEBUG") != nullptr;  // list the negative factors

        // D×D selectors, as in bp_partitionfunction: Operators::I() picks the I
        // component (index 0) at non-center sites, Operators::Z() picks Z at the center.
        std::vector<double> I_d(D*D, 0.0), Z_d(D*D, 0.0);
        I_d[0] = 1.0;
        Z_d[(D-1)*D+(D-1)] = 1.0;  // Z[3,3]=1 in Pauli basis {I,X,Y,Z}

        double *d_I_op = nullptr, *d_Z_op = nullptr;
        HIP_CHECK(hipMalloc(&d_I_op, D*D*sizeof(double)));
        HIP_CHECK(hipMalloc(&d_Z_op, D*D*sizeof(double)));
        HIP_CHECK(hipMemcpy(d_I_op, I_d.data(), D*D*sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_Z_op, Z_d.data(), D*D*sizeof(double), hipMemcpyHostToDevice));

        // Site contributions: Σ_v log|vs_v|
        for (const auto& site : grid.sites) {
            const bool incl = site.id < (int)incl_site.size() && incl_site[site.id];
            if (!incl && !ct_dbg) continue;
            const double* op = (site.id == center_site) ? d_Z_op : d_I_op;
            double vs = vertex_scalar_diag(handle, site, psi[site.id], grid,
                                           mv, op, dbl_a, dbl_b);
            if (!incl) {  // CT_DEBUG only: show the sites this half does not own
                if (vs < 0.0) printf("[CTDBG] site %d vs %.6e (not owned)\n", site.id, vs);
                continue;
            }
            if (!std::isfinite(vs) || vs == 0.0) { r.valid = false; break; }
            if (ct_dbg && vs < 0.0) printf("[CTDBG] site %d vs %.6e%s\n", site.id, vs, site.id == center_site ? " (center)" : "");
            r.sign    *= (vs > 0.0 ? 1.0 : -1.0);
            r.log_mag += std::log(std::abs(vs));
        }

        // Bond edge corrections: -Σ_e log|Z_e|   (Z_e = dot of chi-vectors)
        if (r.valid) {
            for (const auto& bond : grid.bonds) {
                if (bond.id >= (int)incl_bond.size() || !incl_bond[bond.id]) continue;
                int chi = bond.chi;
                if (chi <= 1) continue;
                Scalar* ma_d = mv[bond.msg_from_a()];
                Scalar* mb_d = mv[bond.msg_from_b()];
                if (!ma_d || !mb_d) continue;
                std::vector<Scalar> ma(chi), mb(chi);
                HIP_CHECK(hipMemcpy(ma.data(), ma_d, chi*sizeof(Scalar), hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(mb.data(), mb_d, chi*sizeof(Scalar), hipMemcpyDeviceToHost));
                double ze = 0.0;
                for (int k = 0; k < chi; k++) ze += (double)ma[k] * mb[k];
                if (ct_dbg && ze < 0.0) printf("[CTDBG] bond %d (%d-%d) chi %d ze %.6e\n", bond.id, bond.site_a, bond.site_b, chi, ze);
                if (std::abs(ze) > 1e-30) {
                    r.sign    *= (ze > 0.0 ? 1.0 : -1.0);
                    r.log_mag -= std::log(std::abs(ze));
                }
            }
        }

        HIP_CHECK(hipFree(d_I_op));
        HIP_CHECK(hipFree(d_Z_op));
        return r;
    }

    /* ── Center-aware BP on chi-vectors, for C(t) across a GPU cut ──────────
     * alloc_ct_bp_v : chi-vector copy of the gate messages (diagonal of each chi×chi
     *                 message), the warm start autocorrelation_with_bp uses.
     * ct_bp_sweep   : one bp_update sweep (Z selector at center_site, -1 = none).
     *                 Bonds with chi_alloc==1 are not updated but are still used as
     *                 environment, so the caller can freeze stub bonds and overwrite
     *                 their vectors with the neighbor GPU's messages between sweeps.
     * free_ct_bp_v  : release. */
    std::vector<Scalar*> alloc_ct_bp_v(const Grid& grid,
                                       const std::vector<Scalar*>& messages,
                                       int chi_cap) {
        std::vector<Scalar*> v(2 * grid.n_bonds, nullptr);
        for (auto& bond : grid.bonds) {
            for (int d = 0; d < 2; d++) {
                int idx = (d == 0) ? bond.msg_from_a() : bond.msg_from_b();
                int chi = bond.chi;
                HIP_CHECK(hipMalloc(&v[idx], (size_t)std::max(chi, chi_cap) * sizeof(Scalar)));
                int blocks = (chi + 255) / 256;
                extract_diagonal<<<blocks,256>>>(messages[idx], v[idx], chi);
            }
        }
        HIP_CHECK(hipDeviceSynchronize());
        return v;
    }
    float ct_bp_sweep(const Grid& grid, const std::vector<Scalar*>& psi,
                      std::vector<Scalar*>& messages, std::vector<Scalar*>& msgs_v,
                      int center_site) {
        return bp_update(grid, psi, messages, center_site, 1.0f, &msgs_v);
    }
    void free_ct_bp_v(std::vector<Scalar*>& v) {
        for (auto p : v) if (p) HIP_CHECK(hipFree(p));
        v.clear();
    }

    /* Runs exactly one sweep of Frobenius-norm BP update. Use after boundary exchange
     * (with stubs set to chi_alloc=1 so their overridden messages are preserved).
     * Returns max message change delta. */
    float bp_norm_sweep_once(const Grid& grid, const std::vector<Scalar*>& psi) {
        return bp_update_norm(grid, psi, norm_bp_msg);
    }

    Scalar norm_sqr(
        const Grid& grid,
        const std::vector<Scalar*>& psi,
        const std::vector<Scalar*>& messages)
    {
        return bp_partitionfunction(handle, grid, psi, messages,
            Operators::I(), -1, ws.cv1, ws.cv2);
    }

    /* ── expect_z: C(t) = Tr(Z_v · O(t)) / Tr(I) ───────────────────
     * Numerator: BP partition function with Z at site_id.
     * Denominator: D^n_sites (constant Hilbert space dimension).
     * At t=0 with O(0)=Z at center: Tr(Z·Z)=Tr(I)=D^n → C=1. */
    Scalar expect_z(
        const Grid& grid,
        const std::vector<Scalar*>& psi,
        const std::vector<Scalar*>& messages,
        int site_id)
    {
        Scalar num = bp_partitionfunction(handle, grid, psi, messages,
            Operators::Z(), site_id, ws.cv1, ws.cv2);
        Scalar den = norm_sqr(grid, psi, messages);
        return (std::abs(den) > 0.f) ? num/den : 0.f;
    }

    Scalar autocorrelation(
        const Grid& grid,
        const std::vector<Scalar*>& psi,
        const std::vector<Scalar*>& messages,
        int center_site)
    {
        return bp_partitionfunction(handle, grid, psi, messages,
            Operators::Z(), center_site, ws.cv1, ws.cv2);
    }

    /* ── autocorrelation_with_bp ─────────────────────────────────────
     * Runs BP on a COPY of messages (state.messages unchanged), then
     * measures C(t) = bp_partitionfunction(Z, center) in log space.
     * bp_converge stops early when max message change < tol (default 1e-5).
     *
     * Optional timing outputs (milliseconds):
     *   t_bp_ms  — time spent in bp_converge (belief propagation sweeps)
     *   t_pf_ms  — time spent in bp_partitionfunction (Bethe contraction)
     */
    Scalar autocorrelation_with_bp(
        const Grid& grid,
        const std::vector<Scalar*>& psi,
        const std::vector<Scalar*>& messages,
        int center_site, int n_sweeps=100,
        double* t_bp_ms=nullptr, double* t_pf_ms=nullptr,
        int* n_sweeps_out=nullptr, float* delta_out=nullptr,
        float* spatial_out=nullptr,
        const std::vector<Scalar*>* messages_v_in=nullptr)  // chi-vector gate messages
    {
        using clk = std::chrono::high_resolution_clock;
        using ms  = std::chrono::duration<double, std::milli>;

        // Allocate temporary BP messages — warm start from gate messages.
        int nm = 2 * grid.n_bonds;
        std::vector<Scalar*> bp_msg(nm, nullptr);
        std::vector<Scalar*> bp_msg_v(nm, nullptr);  // chi-vector companion
        for (auto& bond : grid.bonds) {
            for (int d=0; d<2; d++) {
                int idx = (d==0) ? bond.msg_from_a() : bond.msg_from_b();
                int chi = bond.chi;
                HIP_CHECK(hipMalloc(&bp_msg[idx], (size_t)chi*chi*sizeof(Scalar)));
                HIP_CHECK(hipMemcpy(bp_msg[idx], messages[idx],
                    (size_t)chi*chi*sizeof(Scalar), hipMemcpyDeviceToDevice));
                // Chi-vector: warm start from gate messages_v if available,
                // else derive from diag(messages) — messages are diagonal
                // (Vidal gauge), so this is the same values. This makes the
                // mode_n_scale diagonal path correct for callers that do not
                // pass messages_v_in (e.g. the 2-GPU overlap path).
                HIP_CHECK(hipMalloc(&bp_msg_v[idx], (size_t)chi*sizeof(Scalar)));
                if (messages_v_in && (*messages_v_in)[idx])
                    HIP_CHECK(hipMemcpy(bp_msg_v[idx], (*messages_v_in)[idx],
                        (size_t)chi*sizeof(Scalar), hipMemcpyDeviceToDevice));
                else {
                    int blocks = (chi+255)/256;
                    extract_diagonal<<<blocks,256>>>(bp_msg[idx], bp_msg_v[idx], chi);
                }
            }
        }

        float alpha = (damped_bp) ? bp_alpha : 1.0f;
        auto t0 = clk::now();
        BpResult bpr = bp_converge(grid, psi, bp_msg, n_sweeps, center_site, 1e-5f, alpha,
                                   &bp_msg_v);
        auto t1 = clk::now();
        if (t_bp_ms)    *t_bp_ms    = ms(t1 - t0).count();
        if (n_sweeps_out) *n_sweeps_out = bpr.sweeps;
        if (delta_out)    *delta_out    = bpr.delta;

        Scalar C = bp_partitionfunction(handle, grid, psi, bp_msg,
            Operators::Z(), center_site, ws.cv1, ws.cv2, full_bp,
            dbl_a, dbl_b, dbl_msg, &bp_msg_v);
        auto t2 = clk::now();
        if (t_pf_ms) *t_pf_ms = ms(t2 - t1).count();

        // Optional spatial C(r,t): reuse converged messages, one call per site
        if (spatial_out) {
            for (int s = 0; s < (int)grid.n_sites; s++)
                spatial_out[s] = bp_partitionfunction(handle, grid, psi, bp_msg,
                    Operators::Z(), s, ws.cv1, ws.cv2, full_bp,
                    dbl_a, dbl_b, dbl_msg, &bp_msg_v);
        }

        for (auto p : bp_msg)   if (p) HIP_CHECK(hipFree(p));
        for (auto p : bp_msg_v) if (p) HIP_CHECK(hipFree(p));
        return C;
    }

    /* ── inner_op_state ──────────────────────────────────────────────
     * Computes C(t) = Tr(O(t) · ρ) = inner(ψ(t), ρ) via BP.
     *
     * Mirrors Julia's inner(ψ, ρ; alg="bp"):
     *   1. BilinearForm(ψ, ρ) — fresh BPC with identity messages
     *   2. update(bpc) — BP sweeps on ψ⊗ρ bilinear form
     *   3. partition function
     *
     * Since ρ is a product state (chi=1), the bilinear form bond dim
     * equals ψ's bond dim. BP uses per-site ρ selectors:
     *   rho_spins[v]=+1 → sel=[1,0,0,+1], -1 → sel=[1,0,0,-1]
     *   center_site   → sel=[0,0,0,1] (Z observable)
     *
     * Fresh identity messages (not reusing ψ's BPC messages).
     * Sign tracked in log-space — no sqrt(-1) issue.
     */
    Scalar inner_op_state(
        const Grid& grid,
        const std::vector<Scalar*>& psi,
        const std::vector<Scalar*>& messages,
        const int* rho_spins,
        int center_site,
        int n_sweeps = 100)
    {
        // Step 1: Allocate fresh identity messages for ⟨ψ|ρ⟩ bilinear form
        int nm = 2 * grid.n_bonds;
        std::vector<Scalar*> bp_msg(nm, nullptr);
        for (auto& bond : grid.bonds) {
            for (int d = 0; d < 2; d++) {
                int idx = (d==0) ? bond.msg_from_a() : bond.msg_from_b();
                int chi = bond.chi;
                HIP_CHECK(hipMalloc(&bp_msg[idx], (size_t)chi*chi*sizeof(Scalar)));
                // Julia uses delta(linds) = plain chi×chi identity (no 1/chi)
                std::vector<Scalar> eye(chi*chi, 0.f);
                for (int i = 0; i < chi; i++) eye[i*chi+i] = 1.f;
                HIP_CHECK(hipMemcpy(bp_msg[idx], eye.data(),
                    (size_t)chi*chi*sizeof(Scalar), hipMemcpyHostToDevice));
            }
        }

        // Step 2: Run BP on ψ using per-site ρ selectors
        // bp_converge_with_rho selects [1,0,0,±1] per site instead of [1,0,0,0]
        bp_converge_with_rho(grid, psi, bp_msg, center_site, rho_spins, n_sweeps);

        // Step 3: Compute Bethe partition function with ρ selectors
        // Use bp_partitionfunction with per-site ρ operators
        // Upload per-site operators to GPU once via vertex_scalar loop
        // (reuse bp_partitionfunction with rho ops)

        // Build per-site D×D operator matrices: diag([1,0,0,±1]) or diag([0,0,0,1])
        // These are the same as d_sel_rho_p/m/Z but as D×D diagonal matrices
        std::vector<Scalar> op_rho_p(D*D, 0.f); op_rho_p[0]   = 1.f; op_rho_p[3+D*3] = 1.f;
        std::vector<Scalar> op_rho_m(D*D, 0.f); op_rho_m[0]   = 1.f; op_rho_m[3+D*3] = -1.f;
        std::vector<Scalar> op_Z(D*D, 0.f);     op_Z[3+D*3]   = 1.f;

        Scalar *d_op_rho_p, *d_op_rho_m, *d_op_Z;
        HIP_CHECK(hipMalloc(&d_op_rho_p, D*D*sizeof(Scalar)));
        HIP_CHECK(hipMalloc(&d_op_rho_m, D*D*sizeof(Scalar)));
        HIP_CHECK(hipMalloc(&d_op_Z,     D*D*sizeof(Scalar)));
        HIP_CHECK(hipMemcpy(d_op_rho_p, op_rho_p.data(), D*D*sizeof(Scalar), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_op_rho_m, op_rho_m.data(), D*D*sizeof(Scalar), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_op_Z,     op_Z.data(),     D*D*sizeof(Scalar), hipMemcpyHostToDevice));

        // Bethe partition function: Π_v a_v / Π_e ze_e
        double log_num  = 0.0;
        double sign_num = 1.0;

        for (auto& site : grid.sites) {
            const Scalar* op = (site.id == center_site)       ? d_op_Z :
                               (rho_spins[site.id] >= 0)      ? d_op_rho_p : d_op_rho_m;
            Scalar vs = vertex_scalar(handle, site, psi[site.id], grid, bp_msg,
                                      op, ws.cv1, ws.cv2, false);
            if (!std::isfinite(vs)) { sign_num = 0.0; break; }
            if (vs == 0.f)          { sign_num = 0.0; break; }
            sign_num *= (vs > 0.f ? 1.0 : -1.0);
            log_num  += std::log(std::abs((double)vs));
        }

        // Bethe edge correction
        double log_den  = 0.0;
        double sign_den = 1.0;
        for (auto& bond : grid.bonds) {
            int chi = bond.chi, chi2 = chi*chi;
            std::vector<Scalar> ma(chi2), mb(chi2);
            HIP_CHECK(hipMemcpy(ma.data(), bp_msg[bond.msg_from_a()],
                chi2*sizeof(Scalar), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(mb.data(), bp_msg[bond.msg_from_b()],
                chi2*sizeof(Scalar), hipMemcpyDeviceToHost));
            double ze = 0.0;
            for (int k = 0; k < chi2; k++) ze += (double)ma[k] * mb[k];
            if (std::abs(ze) > 1e-30) {
                sign_den *= (ze > 0 ? 1.0 : -1.0);
                log_den  += std::log(std::abs(ze));
            }
        }

        // Cleanup
        for (auto p : bp_msg) if (p) HIP_CHECK(hipFree(p));
        HIP_CHECK(hipFree(d_op_rho_p));
        HIP_CHECK(hipFree(d_op_rho_m));
        HIP_CHECK(hipFree(d_op_Z));

        if (sign_num == 0.0) return 0.f;
        return (Scalar)(sign_num * sign_den * std::exp(log_num - log_den));
    }

    /* ── rescale ─────────────────────────────────────────────────────
     * Normalises the tensor network so the Frobenius "partition function"
     * equals 1, matching Julia's rescale(ψ_bpc) called after each layer.
     *
     * Z_full = bp_partitionfunction with the full D×D identity (sums ALL
     * Pauli components), so it measures Σ_d (ψ_v[d])² · messages — the
     * true Frobenius norm of the operator network.
     *
     * Each site tensor is divided by Z_full^(1/n_sites) so that after
     * rescaling Z_full = 1.  Without this, norms grow to ~18 by layer 2
     * and vertex_scalars go to zero, making C(t)=0 for all t>1. */
    void rescale(const Grid& grid,
                 std::vector<Scalar*>& psi,
                 std::vector<Scalar*>& messages,
                 Workspace& ws_)
    {
        // Match Julia's rescale_vertices!: T_v → T_v * sign(vs_v) / sqrt(|vs_v|)
        // where vs_v = vertex_scalar with full D×D identity (summing all Paulis).
        // This normalises each site independently so vs_v → sign(vs_v) after rescale.
        // Julia also rescales messages (rescale_messages!) but we skip that for now
        // since our messages come from SVD and are already normalised.
        std::vector<Scalar> Id_full(D*D, 0.f);
        for (int d=0; d<D; d++) Id_full[d + D*d] = 1.f;
        Scalar *d_Id;
        HIP_CHECK(hipMalloc(&d_Id, D*D*sizeof(Scalar)));
        HIP_CHECK(hipMemcpy(d_Id, Id_full.data(), D*D*sizeof(Scalar), hipMemcpyHostToDevice));

        for (auto& site : grid.sites) {
            Scalar vs = vertex_scalar(handle, site, psi[site.id],
                                      grid, messages, d_Id, ws_.cv1, ws_.cv2);
            float absv = std::abs(vs);
            if (absv < 1e-12f) continue;
            // T_v → T_v * sign(vs) / sqrt(|vs|)  (Julia: s * inv(sqrt(vn)))
            float factor = (vs > 0.f ? 1.f : -1.f) / std::sqrt(absv);

            int total = D;
            for (int d=0; d<MAX_DEGREE; d++)
                if (site.bond_id[d] >= 0)
                    total *= grid.bonds[site.bond_id[d]].chi;

            std::vector<Scalar> h(total);
            HIP_CHECK(hipMemcpy(h.data(), psi[site.id],
                total*sizeof(Scalar), hipMemcpyDeviceToHost));
            for (auto& v : h) v *= factor;
            HIP_CHECK(hipMemcpy(psi[site.id], h.data(),
                total*sizeof(Scalar), hipMemcpyHostToDevice));
        }

        HIP_CHECK(hipFree(d_Id));
    }

    /* ── print_all ───────────────────────────────────────────────────
     * Prints Z expectation at every site — useful for debugging.
     * Shows the spatial spreading of the operator across the grid. */
    void print_all(
        const Grid& grid,
        const std::vector<Scalar*>& psi,
        const std::vector<Scalar*>& messages,
        int layer)
    {
        Scalar den = norm_sqr(grid, psi, messages);  // D^n_sites
        printf("Layer %d  Tr(I)=%.0f\n", layer, den);
        for (int r=0; r<grid.nrows; r++) {
            printf("  row %d: ", r);
            for (int c=0; c<grid.ncols; c++) {
                int sid = grid.site_id(r,c);
                Scalar num = bp_partitionfunction(handle, grid, psi, messages,
                    Operators::Z(), sid, ws.cv1, ws.cv2);
                printf("Z(%d,%d)=%+.4f  ", r, c, num/den);
            }
            printf("\n");
        }
    }

    /* ── compute_pauli_profile ───────────────────────────────────────────
     * Non-identity Pauli weight at each site, normalized by total weight.
     *
     *   n(v) = [w_X(v) + w_Y(v) + w_Z(v)] / Σ_{v,d} w_d(v)
     *
     * where  w_d(v) = Σ_{L,R,...} ψ_v[L,d,R,...]² × env(norm_bp_msg).
     *
     * Shows the operator footprint spreading from center outward.
     * At t=0: n(center)=1, n(elsewhere)=0.
     * As t grows: spreading disc tracing the operator lightcone.
     *
     * Calls bp_converge_norm internally — free if compute_norm already ran
     * this layer (messages are at fixed point, exits in 1 sweep).
     */
    // compute_pauli_profile: n(v,t) = normalized non-identity Pauli weight per site.
    //
    // Uses bond.chi (runtime, updated by SVD during Trotter) not chi_alloc.
    // Sites outside the lightcone have all bonds at chi=1 (identity tensors)
    // → total=D → pauli weight = 0 exactly, enforcing causal locality.
    //
    // Detection threshold note: sites at the lightcone boundary may have chi>1
    // due to the OR rule in apply_lightcone (one endpoint inside, one outside).
    // Their n(v,t) may be tiny but nonzero (Trotter artifact, not physics).
    // Set detection threshold >= Trotter cutoff (default 1e-3) to suppress these.
    void compute_pauli_profile(
        const Grid& grid,
        const std::vector<Scalar*>& psi,
        float* out_nid,   // [n_sites] normalized non-identity weight
        bool skip_bp_converge = false,  // set true after external boundary exchange
        float* out_nloc = nullptr,      // [n_sites] (w_X+w_Y+w_Z)/f_v: per-site ratio, no global sum
        float* out_f = nullptr)         // [n_sites] f_v = w_I+w_X+w_Y+w_Z (local weight)
    {
        if (!skip_bp_converge) bp_converge_norm(grid, psi, 100);

        // Upload the 4 Pauli selector matrices (D×D diagonal, picks one component)
        const std::vector<Scalar> op_data[D] = {
            Operators::I(), Operators::X(), Operators::Y(), Operators::Z()
        };
        Scalar* d_ops[D];
        for (int d = 0; d < D; d++) {
            HIP_CHECK(hipMalloc(&d_ops[d], D*D*sizeof(Scalar)));
            HIP_CHECK(hipMemcpy(d_ops[d], op_data[d].data(),
                D*D*sizeof(Scalar), hipMemcpyHostToDevice));
        }

        hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);

        std::vector<float> w((size_t)grid.n_sites * D, 0.f);
        double total_w = 0.0;
        double ln_z = 0.0;   // NV_FULL: Bethe estimate of ln(sum of the weights), sites minus bonds

        static const bool nv_ref = getenv("NV_REF") != nullptr;
        for (auto& site : grid.sites) {
            int total = D;
            for (int bd = 0; bd < MAX_DEGREE; bd++)
                if (site.bond_id[bd] >= 0) total *= grid.bonds[site.bond_id[bd]].chi;

            // NV_FULL=1: w[d] = sum over the slice d of X·psi, with X = psi contracted with the
            // full incoming message on every bond (double layer).
            if (nv_full()) {
                std::vector<int> shape;
                for (int bd = 0; bd < MAX_DEGREE; bd++)
                    if (site.bond_id[bd] >= 0) shape.push_back(grid.bonds[site.bond_id[bd]].chi);
                shape.push_back(D);
                const int ndim = (int)shape.size();
                const Scalar* cur = psi[site.id];
                Scalar* bufs[2] = { ws.cv1, ws.cv2 }; int nb = 0;
                for (int bd = 0; bd < MAX_DEGREE; bd++) {
                    if (site.bond_id[bd] < 0) continue;
                    const Bond& b = grid.bonds[site.bond_id[bd]];
                    const Scalar* m = norm_bp_msg[b.msg_incoming(site.id)];
                    if (!m || b.chi == 1) continue;
                    mode_n_contract(handle, cur, shape.data(), ndim, m, b.chi, b.chi, site.bond_local[bd], bufs[nb]);
                    cur = bufs[nb]; nb ^= 1;
                }
                const int n = total / D;
                for (int d = 0; d < D; d++) {
                    Scalar sd = 0;
                    RB_CHECK(sblas::dot(handle, n, cur + (size_t)d * n, 1, psi[site.id] + (size_t)d * n, 1, &sd));
                    float wv = std::abs((float)sd);
                    w[(size_t)site.id * D + d] = wv;
                    total_w += wv;
                }
                {
                    double fv = 0.0;
                    for (int d = 0; d < D; d++) fv += w[(size_t)site.id * D + d];
                    if (fv > 0.0) ln_z += std::log(fv);
                }
                continue;
            }

            // One-pass path: w[d] = sum of psi^2 over the physical slice d, weighted by the
            // diagonals of the norm messages (vs_diag_partial_kernel); the D slices of a site
            // are launched together and read back with one copy. NV_REF=1: reference path.
            if (!nv_ref) {
                DiagEnv e{{}, {1,1,1,1,1,1}, {1,1,1,1,1,1}};
                bool ok = true;
                for (int bd = 0; bd < MAX_DEGREE; bd++) {
                    if (site.bond_id[bd] < 0) continue;
                    const Bond& b = grid.bonds[site.bond_id[bd]];
                    const int li = site.bond_local[bd];
                    e.c[li]  = b.chi;
                    e.m[li]  = norm_bp_msg[b.msg_incoming(site.id)];
                    e.ms[li] = b.chi + 1;
                    if (!e.m[li]) ok = false;
                }
                if (ok) {
                    const long long n = (long long)total / D;
                    const long long nchunk = (n + VS_CHUNK - 1) / VS_CHUNK;
                    double* partial = reinterpret_cast<double*>(ws.cv1);   // D·nchunk doubles
                    const unsigned blocks = (unsigned)((nchunk + 255) / 256);
                    for (int d = 0; d < D; d++)
                        vs_diag_partial_kernel<<<blocks, 256, 0, rbstream>>>(
                            psi[site.id] + (size_t)d * n, e, n, 1.0, partial + (size_t)d * nchunk, 0, 1);
                    HIP_CHECK(hipStreamSynchronize(rbstream));
                    std::vector<double> h((size_t)D * nchunk);
                    HIP_CHECK(hipMemcpy(h.data(), partial, h.size() * sizeof(double), hipMemcpyDeviceToHost));
                    for (int d = 0; d < D; d++) {
                        double sd = 0.0;
                        for (long long c = 0; c < nchunk; c++) sd += h[(size_t)d * nchunk + c];
                        float wv = std::abs((float)sd);
                        w[(size_t)site.id * D + d] = wv;
                        total_w += wv;
                    }
                    continue;
                }
            }

            int sq_blocks = (total + 255) / 256;
            square_elements<<<sq_blocks, 256, 0, rbstream>>>(
                psi[site.id], d_psi_sq, total);
            HIP_CHECK(hipStreamSynchronize(rbstream));

            for (int d = 0; d < D; d++) {
                Scalar vs = vertex_scalar(handle, site, d_psi_sq,
                                          grid, norm_bp_msg, d_ops[d],
                                          ws.cv1, ws.cv2);
                float wv = std::abs((float)vs);
                w[(size_t)site.id * D + d] = wv;
                total_w += wv;
            }
        }

        if (nv_full()) {
            // Bethe estimate of the sum of the weights: prod_v f_v / prod_b z_b, with
            // z_b = sum_{i,i'} M_{a->b}[i,i'] M_{b->a}[i,i']. The true sum is of order 1; a value
            // far from it marks a wrong fixed point of the BP. One strip: the whole lattice.
            for (auto& bond : grid.bonds) {
                const Scalar* ma = norm_bp_msg[bond.msg_from_a()];
                const Scalar* mb = norm_bp_msg[bond.msg_from_b()];
                if (!ma || !mb) continue;
                Scalar zb = 0;
                RB_CHECK(sblas::dot(handle, bond.chi * bond.chi, ma, 1, mb, 1, &zb));
                if (std::abs((double)zb) > 0.0) ln_z -= std::log(std::abs((double)zb));
            }
            printf("NV_LNZ %.4f\n", ln_z);
        }
        float inv = (total_w > 1e-30) ? 1.f / (float)total_w : 0.f;
        for (int s = 0; s < (int)grid.n_sites; s++) {
            float nid = 0.f;
            for (int d = 1; d < D; d++) nid += w[(size_t)s * D + d];  // X + Y + Z
            out_nid[s] = nid * inv;
            float fs = w[(size_t)s * D + 0] + nid;
            if (out_nloc) out_nloc[s] = (fs > 1e-30f) ? nid / fs : 0.f;
            if (out_f)    out_f[s]    = fs;
        }

        for (int d = 0; d < D; d++) HIP_CHECK(hipFree(d_ops[d]));
    }

    /* ── compute_norm ────────────────────────────────────────────────────
     * Bethe approximation of Tr(O†O) = ||ψ||²_Frobenius in operator space.
     *
     * Formula:  ||ψ||²_Bethe = (∏_v vs_v[Id_full]) / (∏_e ze_e)
     *
     * vs_v[Id_full] = vertex_scalar with the full D×D identity at site v.
     *   This sums all D Pauli components squared: Σ_d ψ_v[L,d,R]² × env.
     *   (Operators::Z()/I() are selectors that pick ONE component; here we
     *   want ALL D components — same operator used by rescale().)
     *
     * ze_e = Frobenius inner product of both directional messages:
     *   Σ_{ij} M_{a→b}[i,j] × M_{b→a}[i,j]  (= Σ_k ma[k]*mb[k] flat)
     *   This is the same edge correction used by bp_partitionfunction.
     *
     * Accumulate numerator/denominator in log-space to avoid overflow at
     * large chi (product of 16 floats for a 4×4 grid overflows easily).
     * After rescale() the tensors are O(1), so the ratio stays near 1.
     */
    /* ── compute_norm ────────────────────────────────────────────────────
     * Bethe approximation of Tr(O†O)/D^N — should be 1.0 under exact
     * (zero-truncation) evolution, drifting below 1 as gate_err accumulates.
     *
     * Uses a SEPARATE norm BP (bp_converge_norm) whose messages are
     * self-consistent for the quadratic form Σ_{d,L,R} ψ[L,i,R,d]²·env,
     * distinct from the C(t) bilinear-form messages. Running with C(t)
     * messages gives C(t) back, not the norm — hence the separate BP.
     *
     * Vertex formula (squared ψ):
     *   f_v = Σ_{d,L,R,...} ψ_v[L,d,R,...]² × Π_b μ_b[bond_index]
     * Edge correction (same as C(t)):
     *   ze_e = Σ_i μ_{a→b}[i] × μ_{b→a}[i]
     * norm = (Π_v f_v) / (Π_e ze_e)
     */
    float compute_norm(
        const Grid& grid,
        const std::vector<Scalar*>& psi,
        const std::vector<Scalar*>& /*messages*/)  // ignored — runs its own BP
    {
        // Run norm BP to convergence (separate from C(t) BP)
        bp_converge_norm(grid, psi, 100);

        const auto& msg = norm_bp_msg;

        // Upload Id_full operator once (sums all D components linearly on ψ²)
        std::vector<Scalar> Id_full(D*D, 0.f);
        for (int d = 0; d < D; d++) Id_full[d + D*d] = 1.f;
        Scalar* d_Id;
        HIP_CHECK(hipMalloc(&d_Id, D*D*sizeof(Scalar)));
        HIP_CHECK(hipMemcpy(d_Id, Id_full.data(), D*D*sizeof(Scalar), hipMemcpyHostToDevice));

        // d_psi_sq is a permanent member (pre-allocated chi_max^4*D in constructor).

        hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);

        // Numerator: Π_v f_v  where  f_v = Σ_{d,L,R,...} ψ_v[L,d,R,...]² × env(norm_msg)
        double log_num  = 0.0;
        double sign_num = 1.0;
        for (auto& site : grid.sites) {
            std::vector<int> shape;
            for (int d = 0; d < MAX_DEGREE; d++)
                if (site.bond_id[d] >= 0)
                    shape.push_back(grid.bonds[site.bond_id[d]].chi);
            shape.push_back(D);
            int total = 1; for (auto s : shape) total *= s;

            int sq_blocks = (total + 255) / 256;
            square_elements<<<sq_blocks, 256, 0, rbstream>>>(psi[site.id], d_psi_sq, total);
            HIP_CHECK(hipStreamSynchronize(rbstream));

            Scalar vs = vertex_scalar(handle, site, d_psi_sq,
                                      grid, msg, d_Id,
                                      ws.cv1, ws.cv2);
            if (!std::isfinite(vs)) {
                HIP_CHECK(hipFree(d_Id)); HIP_CHECK(hipFree(d_psi_sq));
                return std::numeric_limits<float>::quiet_NaN();
            }
            if (vs == 0.f) { sign_num = 0.0; break; }
            sign_num *= (vs > 0.f ? 1.0 : -1.0);
            log_num  += std::log(std::abs((double)vs));
        }

        HIP_CHECK(hipFree(d_Id));

        if (sign_num == 0.0) return 0.f;

        // Denominator: Π_e ze_e = Σ_i μ_{a→b}[i] × μ_{b→a}[i]
        double log_den  = 0.0;
        double sign_den = 1.0;
        for (auto& bond : grid.bonds) {
            int chi = bond.chi;
            // norm_bp_msg are chi-vectors stored as chi×chi with zeros off-diagonal
            // — read only the diagonal elements (stride chi+1)
            std::vector<Scalar> ma_full(chi*chi), mb_full(chi*chi);
            HIP_CHECK(hipMemcpy(ma_full.data(), msg[bond.msg_from_a()],
                chi*chi*sizeof(Scalar), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(mb_full.data(), msg[bond.msg_from_b()],
                chi*chi*sizeof(Scalar), hipMemcpyDeviceToHost));
            double ze = 0.0;
            for (int i = 0; i < chi; i++)
                ze += (double)ma_full[i*(chi+1)] * (double)mb_full[i*(chi+1)];
            if (std::abs(ze) > 1e-30) {
                sign_den *= (ze > 0 ? 1.0 : -1.0);
                log_den  += std::log(std::abs(ze));
            }
        }

        return (float)(sign_num * sign_den * std::exp(log_num - log_den));
    }

    /* ── compute_osee ────────────────────────────────────────────────────
     * Operator Space Entanglement Entropy across a horizontal bipartition.
     *
     * Uses Vidal-gauge singular values already in state.messages (set by
     * Trotter SVD — no extra GPU work). For each bond crossing the cut
     * between rows (cut_row) and (cut_row+1), reads the diagonal of the
     * message matrix, normalises to get Schmidt probabilities p_i = λ²_i/Σλ²,
     * and accumulates S = -Σ p_i log p_i. Sums over all cut bonds.
     *
     * cut_row = -1 (default): horizontal cut at nrows/2 - 1 (center).
     * Also returns n_cut_bonds and log(chi_max) so the caller can normalise:
     *   OSEE / (n_cut_bonds * log(chi_max))  →  0..1 saturation metric.
     */
    float compute_osee(
        const Grid& grid,
        const std::vector<Scalar*>& messages,
        int cut_row = -1,
        int* n_cut_bonds_out = nullptr,
        float* osee_max_out  = nullptr)
    {
        if (cut_row < 0) cut_row = grid.nrows / 2 - 1;

        float osee      = 0.f;
        int   n_bonds   = 0;
        int   chi_max_cut = 1;

        for (auto& bond : grid.bonds) {
            int ra = bond.site_a / grid.ncols;
            int rb = bond.site_b / grid.ncols;
            bool crosses = (ra == cut_row && rb == cut_row + 1) ||
                           (rb == cut_row && ra == cut_row + 1);
            if (!crosses) continue;

            int chi = bond.chi;
            if (chi == 0) continue;
            chi_max_cut = std::max(chi_max_cut, chi);
            n_bonds++;

            // D2H the full chi×chi message — diagonal holds Vidal singular values
            int msg_idx = bond.msg_from_a();
            std::vector<Scalar> h_msg((size_t)chi * chi);
            HIP_CHECK(hipMemcpy(h_msg.data(), messages[msg_idx],
                (size_t)chi * chi * sizeof(Scalar), hipMemcpyDeviceToHost));

            // Squared singular values: diagonal element i is at h_msg[i*(chi+1)]
            float norm2 = 0.f;
            for (int i = 0; i < chi; i++) {
                float v = h_msg[(size_t)i * (chi + 1)];
                norm2 += v * v;
            }
            if (norm2 < 1e-12f) continue;

            float inv_norm2 = 1.f / norm2;
            for (int i = 0; i < chi; i++) {
                float v = h_msg[(size_t)i * (chi + 1)];
                float p = v * v * inv_norm2;
                if (p > 1e-15f) osee -= p * logf(p);
            }
        }

        if (n_cut_bonds_out) *n_cut_bonds_out = n_bonds;
        if (osee_max_out)    *osee_max_out    = n_bonds * logf((float)chi_max_cut);
        return osee;
    }
};
