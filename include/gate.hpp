#pragma once
/*
 * gate.hpp — CppSim gate computation (D=4 Pauli basis)
 *
 * Matches Julia's simple_update exactly.
 *
 * KEY INSIGHT — TENSOR LAYOUT AND QR:
 *
 *   Canonical tensor shape: [chi_UP, chi_DOWN, chi_LEFT, chi_RIGHT, D]
 *   (missing bonds skipped, D always last)
 *
 *   QR requires layout [env_dims..., chi_cut, D] — cut bond second-to-last.
 *   When cut_dir has bond_local != degree-1, we permute before QR and
 *   inverse-permute after reconstruction (before deabsorb_env).
 *
 *   All permutations are host-side element shuffles on small tensors.
 *
 * ENV POLICY (FROZEN):
 *   frozen_chi and frozen_msg are captured once at layer start.
 *   They never change during the Rxx layer — correct physics.
 *   Actual bond.chi grows between color classes; absorb_env reads
 *   the actual tensor size but skips env contraction for bonds that
 *   grew (chi_tens != chi_msg).
 */

#include "types.hpp"
#include "scalar_blas.hpp"
#include "tensor.hpp"
#include "grid.hpp"
#include "workspace.hpp"
#include "permute_gpu.hpp"
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>
#include <cstdlib>
#include <string>
#include <chrono>
#include <mutex>
#include <cmath>
#include <cfloat>
#include <vector>
#include <cstdio>
#include <cassert>
#include <algorithm>

// Diagnostic helper: parse a comma-separated list of bond ids from an env var.
static inline std::vector<int> gate_dbg_bond_list(const char* env_name) {
    std::vector<int> v;
    if (const char* e = getenv(env_name)) {
        const char* p = e;
        while (*p) { v.push_back(atoi(p)); while (*p && *p != ',') p++; if (*p == ',') p++; }
    }
    return v;
}

/* ── extract_diagonal ────────────────────────────────────────────────────────
 * Extracts diagonal of chi×chi matrix M into chi-vector d: d[i] = M[i + chi*i]. */
__global__ void extract_diagonal(const Scalar* __restrict__ M, Scalar* d, int chi) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < chi) d[i] = M[i + chi * i];
}

/* ── diag_sqrt_vectors ───────────────────────────────────────────────────────
 * Vidal/sqrt gauge: sqrt/inv_sqrt of a diagonal BP message.
 * sqV[k] = sqrt(diag[k]), isqV[k] = 1/sqrt(diag[k]) with threshold cut.
 * inv_cap: cap on isqV = 1/sqrt(inv_cap). Limits deabsorb amplification for
 * near-threshold channels. The gate rotates ψ but messages don't rotate —
 * 1/sqrt(λ) amplifies the mismatch. Capping at 1/sqrt(δ) (SVD cutoff)
 * prevents near-cutoff channels from amplifying ||ψ|| unboundedly.
 * Set inv_cap=cut (default) to get original behavior (no extra cap).
 * Writes chi entries (not chi²) — used by absorb_env/deabsorb_env via mode_n_scale. */
__global__ void diag_sqrt_vectors(const Scalar* __restrict__ diag,
                                   Scalar* sqV, Scalar* isqV,
                                   int chi, Scalar cut,
                                   Scalar inv_cap=0)  // 0 = no cap (use cut)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= chi) return;
    Scalar w  = diag[k];
    Scalar sq = 0, sqi = 0;
    if (fabs(w) >= cut) {
        sq  = sqrt(fabs(w));
        sqi = (Scalar)1 / sq;
        // Cap 1/sqrt(λ) to prevent deabsorb from amplifying dimensions
        // that the gate rotation has made inconsistent with frozen messages.
        Scalar cap_thresh = (inv_cap > 0) ? inv_cap : cut;
        Scalar max_sqi = (Scalar)1 / sqrt(cap_thresh);
        if (sqi > max_sqi) sqi = max_sqi;
    }
    sqV[k]  = sq;
    isqV[k] = sqi;
}

/* ── mode_n_scale_kernel_gate ───────────────────────────────────────────────
 * Scale one tensor index by a diagonal chi-vector (Vidal/sqrt gauge).
 * Layout matches mode_n_contract's rocBLAS strided-batched view:
 * R batches of [L × chi] col-major; element (r,l,k) at r*(L*chi)+k*L+l. */
__global__ void mode_n_scale_kernel_gate(const Scalar* __restrict__ in,
                                         const Scalar* __restrict__ scale,
                                         Scalar* out, int L, int chi, int R) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * chi * R;
    if (idx >= total) return;
    int l =  idx % L;
    int k = (idx / L) % chi;
    int pos = idx;               // r*(L*chi)+k*L+l == idx by construction
    (void)l;
    out[pos] = in[pos] * scale[k];
}

/* ── extract_upper_triangle ─────────────────────────────────────────────────
 * Extracts the k×n upper triangle from Q[m×n] (col-major, stride m) into
 * R[k×n] (col-major, stride k), zeroing the lower triangle.
 * Replaces: D2H Q (up to 655 MB) → CPU loop → H2D R.
 * Must run on the same stream as the surrounding rocsolver calls. */
__global__ void extract_upper_triangle(const Scalar* Q, Scalar* R,
                                        int m, int k, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k * n) return;
    int i = idx % k;
    int j = idx / k;
    R[idx] = (i <= j) ? Q[i + (size_t)m * j] : 0.f;
}

/* ── add_diagonal ────────────────────────────────────────────────────────────
 * Adds val to each diagonal element of n×n col-major matrix A.
 * Replaces: D2H gram → CPU loop → H2D gram (2×n²×float per gate). */
__global__ void add_diagonal(Scalar* A, int n, Scalar val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    A[i + (size_t)n * i] += val;
}

/* ── fix_qr_sign ─────────────────────────────────────────────────────────────
 * Enforce positive diagonal of R after Householder QR.
 * If R[i,i] < 0: flip sign of Q[:,i] (col i, stride m) and R[i,:] (row i).
 * This makes the QR factorization unique (positive-diagonal convention),
 * ensuring independent runs on nearly-identical states produce consistent
 * gauge choices — required for bilinear_form_bp cross inner products. */
__global__ void fix_qr_sign_Q(Scalar* Q, const Scalar* R, int m, int k) {
    // One thread per (row, col) in Q[m×k]
    int col = blockIdx.x;   // k columns
    int row = blockIdx.y * blockDim.x + threadIdx.x;  // m rows
    if (col >= k || row >= m) return;
    // R is k×n col-major; R[i,i] = R[i + k*i]
    if (R[col + (size_t)k * col] < 0.f)
        Q[row + (size_t)m * col] = -Q[row + (size_t)m * col];
}
// fix_qr_sign_R flips only the strictly-upper entries of rows with a negative
// diagonal; the diagonal itself is left untouched so that every thread of the row
// reads the same sign. fix_qr_sign_R_diag then makes the diagonal positive.
// (Flipping the diagonal in the same kernel is a data race: threads of the same row
// that run after the diagonal thread see a positive value and skip their flip.)
__global__ void fix_qr_sign_R(Scalar* R, int k, int n) {
    // One thread per (row, col) in R[k×n] — only upper triangle matters
    int col = blockIdx.x;   // n columns
    int row = blockIdx.y * blockDim.x + threadIdx.x;  // k rows
    if (col >= n || row >= k || row >= col) return;
    if (R[row + (size_t)k * row] < 0.f)
        R[row + (size_t)k * col] = -R[row + (size_t)k * col];
}
__global__ void fix_qr_sign_R_diag(Scalar* R, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    Scalar d = R[i + (size_t)k * i];
    if (d < 0.f) R[i + (size_t)k * i] = -d;
}

/* ── build_M_from_U ──────────────────────────────────────────────────────────
 * Scales U columns by sqrt(S[c]*inv_snorm) and reorders into M for GEMM.
 * M[r + k*(c + new_chi*d)] = U[(r*D_+d) + k_D*c] * sqrt(S[c]*inv_snorm)
 * Replaces: D2H U (up to 6.5 MB) + CPU scale+reorder + H2D M1. */
__global__ void build_M_from_U(const Scalar* __restrict__ U,
                                const Scalar* __restrict__ S,
                                Scalar* M, int k, int k_D,
                                int new_chi, int D_, Scalar inv_snorm) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k * new_chi * D_) return;
    int r   = idx % k;
    int col = idx / k;      // col = c + new_chi*d
    int c   = col % new_chi;
    int d   = col / new_chi;
    Scalar sqS = sqrt(fmax(S[c] * inv_snorm, (Scalar)0));
    M[idx] = U[(r * D_ + d) + (size_t)k_D * c] * sqS;
}

/* ── build_M_from_Vt ─────────────────────────────────────────────────────────
 * Scales Vt rows by sqrt(S[c]*inv_snorm), transposes, and reorders into M.
 * Vt is [kfull × k2D] col-major: Vt[c + kfull*(r*D_+d)]
 * M[r + k2*(c + new_chi*d)] = Vt[c + kfull*(r*D_+d)] * sqrt(S[c]*inv_snorm)
 * Replaces: D2H Vt (up to 6.5 MB) + CPU scale+reorder + H2D M2. */
__global__ void build_M_from_Vt(const Scalar* __restrict__ Vt,
                                 const Scalar* __restrict__ S,
                                 Scalar* M, int k2, int kfull,
                                 int new_chi, int D_, Scalar inv_snorm) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k2 * new_chi * D_) return;
    int r   = idx % k2;
    int col = idx / k2;     // col = c + new_chi*d
    int c   = col % new_chi;
    int d   = col / new_chi;
    Scalar sqS = sqrt(fmax(S[c] * inv_snorm, (Scalar)0));
    M[idx] = Vt[c + (size_t)kfull * (r * D_ + d)] * sqS;
}

/* ── apply_gate_to_RR4 ───────────────────────────────────────────────────────
 * Contracts the D²×D² gate G with RR4[k1D×k2D] → oR4[k1D×k2D] (col-major).
 * oR4[r1*D+d1p, r2*D+d2p] = Σ_{d1,d2} G[d1p*D+d2p, d1*D+d2] * RR4[r1*D+d1, r2*D+d2]
 * G is cached in shared memory (D⁴ = 256 floats = 1 KB). */
__global__ void apply_gate_to_RR4(const Scalar* __restrict__ G,
                                   const Scalar* __restrict__ RR4,
                                   Scalar* oR4, int k1, int k2, int D_) {
    extern __shared__ Scalar sG[];
    int D2 = D_ * D_;
    for (int i = threadIdx.x; i < D2*D2; i += blockDim.x) sG[i] = G[i];
    __syncthreads();

    int k1D = k1 * D_;
    int idx  = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k1D * k2 * D_) return;
    int row = idx % k1D, col = idx / k1D;
    int r1 = row / D_, d1p = row % D_;
    int r2 = col / D_, d2p = col % D_;
    int g_row = d1p * D_ + d2p;
    Scalar s = 0.f;
    for (int d1 = 0; d1 < D_; d1++)
        for (int d2 = 0; d2 < D_; d2++)
            s += sG[g_row + D2*(d1*D_+d2)]
               * RR4[(r1*D_+d1) + (size_t)k1D*(r2*D_+d2)];
    oR4[idx] = s;
}

/* ── reshape_R_to_A ──────────────────────────────────────────────────────────
 * Reshapes R[k × chi_cut*D_] (col-major) into A[k*D_ × chi_cut] (col-major).
 * A[(r*D_+d) + k*D_*b] = R[r + k*(b + chi_cut*d)]
 * Replaces: D2H R1/R2 → CPU triple loop → H2D A1/A2 (~19 MB/layer). */
__global__ void reshape_R_to_A(const Scalar* R, Scalar* A,
                                int k, int chi_cut, int D_) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int kD  = k * D_;
    if (idx >= kD * chi_cut) return;
    int row = idx % kD;
    int b   = idx / kD;
    int r   = row / D_;
    int d   = row % D_;
    A[idx] = R[r + (size_t)k * (b + (size_t)chi_cut * d)];
}

/* ── LayerMetrics ────────────────────────────────────────────────────────────
 * Per-layer SVD quality metrics accumulated across all gates in one Trotter layer.
 * All fields are max/sum over gates; reset to zero before each layer. */
struct LayerMetrics {
    float gate_err   = 0.f; // max truncation weight Σ_{i>χ} S_i² / Σ_all S_i²  (per gate, take max)
    float Se_over_logchi = 0.f; // max S_bottleneck/log(χ_max): bond entanglement saturation
    float gap        = 1.f; // min singular value gap σ_{χ+1}/σ_χ (min over gates; 1 = no truncation)
    int   n_gates    = 0;   // number of gates that actually truncated (new_chi < kfull)
};

// QR strategy — selectable via --qr= on the command line.
enum class QrMode {
    Adaptive,    // Cholesky for large tall-thin matrices, Householder otherwise (default)
    Cholesky,    // always attempt Cholesky (may fall back if SPOTRF fails)
    Householder, // always Householder (backward stable, avoids float32 conditioning issues)
    Cholesky64,  // mixed precision: Gram matrix and Cholesky factor in double, Q = A R^-1 in Scalar;
                 // falls back to Householder if the factorization fails
};

// CPPSIM_QR = householder | cholesky | adaptive | cholesky64 (programs set it from --qr=...).
inline QrMode qr_mode_from_env() {
    const char* e = getenv("CPPSIM_QR");
    if (!e) return QrMode::Householder;
    std::string v(e);
    QrMode m = QrMode::Householder;
    if      (v == "cholesky")   m = QrMode::Cholesky;
    else if (v == "adaptive")   m = QrMode::Adaptive;
    else if (v == "cholesky64") m = QrMode::Cholesky64;
    else if (v != "householder") fprintf(stderr, "[gate] unknown CPPSIM_QR=%s, using householder\n", e);
    static bool said = false;
    if (!said) { said = true; printf("[gate] QR of the site tensor: %s\n", v == "cholesky" || v == "adaptive" || v == "cholesky64" ? e : "householder"); }
    return m;
}

// Cholesky64 helpers: G (double, n x n, upper triangle valid) -> R (Scalar, upper triangular)
__global__ void c64_upper_to_scalar(const double* __restrict__ g, Scalar* __restrict__ r, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;
    int i = idx % n, j = idx / n;
    r[idx] = (i <= j) ? (Scalar)g[idx] : (Scalar)0;
}
// G[i,i] *= (1 + rel): a relative shift keeps the Gram matrix positive definite at any scale.
__global__ void c64_scale_diagonal(double* g, int n, double rel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i + (size_t)n * i] *= (1.0 + rel);
}

/* ── GATE_TIMING=1 : wall time of each phase of apply_binary_gate, summed over all gates ──
 * Prints a [GTIME] table when the program exits. Each phase boundary synchronizes the
 * gate's stream, so the run is a little slower than without it; off unless the variable is set. */
struct GateTiming {
    enum { ABSORB, QR, BOND, SVD, RECON, UNPERM, STORE, NPH };
    double acc[NPH] = {0,0,0,0,0,0,0};
    long   gates = 0;
    std::mutex mu;
    bool on = (getenv("GATE_TIMING") != nullptr);
    static double now() { using namespace std::chrono; return duration<double>(steady_clock::now().time_since_epoch()).count(); }
    ~GateTiming() {
        if (!on || gates == 0) return;
        const char* nm[NPH] = {"absorb + permute", "QR (2 sites)", "bond matrix + gate", "SVD + truncation",
                               "reconstruct (GEMM)", "inverse permute + deabsorb", "copy back + messages"};
        double tot = 0; for (double a : acc) tot += a;
        printf("[GTIME] %ld gates, %.2f s in apply_binary_gate\n", gates, tot);
        for (int i = 0; i < NPH; i++) printf("[GTIME]   %-28s %10.2f s  %5.1f%%\n", nm[i], acc[i], 100.0 * acc[i] / tot);
    }
};
inline GateTiming& gate_timing() { static GateTiming g; return g; }

/* ── SVD of the bond matrix: choice of algorithm (trade-off of speed and precision) ──
 *   Gesvd  : rocSOLVER gesvd (bidiagonalization + QR iteration). The reference.
 *   Jacobi : rocSOLVER gesvdj, tolerance = machine precision. About 5x faster than
 *            gesvd on a 16chi x 16chi bond matrix; singular values to working precision.
 *   Gram64 : mixed precision. The Gram matrix of the bond matrix is formed and
 *            diagonalized in double (dgemm + dsyevd); sigma = sqrt(lambda), the other
 *            set of vectors from one more dgemm. Fastest. Forming the Gram matrix
 *            squares the condition number, which is why it is done in double: singular
 *            values down to about 1e-8 of the largest are resolved (the float input
 *            itself carries about 1e-7).
 * Selected with the environment variable CPPSIM_SVD = gesvd | jacobi | gram64 (the
 * programs set it from --svd=...). Default: gesvd. */
enum class SvdMode { Gesvd, Jacobi, Gram64 };

inline SvdMode svd_mode_from_env() {
    const char* e = getenv("CPPSIM_SVD");
    if (!e) return SvdMode::Gesvd;
    std::string v(e);
    SvdMode m = SvdMode::Gesvd;
    if      (v == "jacobi") m = SvdMode::Jacobi;
    else if (v == "gram64") m = SvdMode::Gram64;
    else if (v != "gesvd")  fprintf(stderr, "[gate] unknown CPPSIM_SVD=%s, using gesvd\n", e);
    static bool said = false;
    if (!said) { said = true; printf("[gate] SVD of the bond matrix: %s\n", m == SvdMode::Jacobi ? "jacobi" : m == SvdMode::Gram64 ? "gram64" : "gesvd"); }
    return m;
}

// Gram64 helpers ------------------------------------------------------------
__global__ void g64_to_double(const Scalar* __restrict__ a, double* __restrict__ d, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = (double)a[i];
}
// Eigenvalues come in ascending order; singular value j is sqrt of eigenvalue n-1-j.
__global__ void g64_sigma(const double* __restrict__ w, Scalar* __restrict__ S, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    double lam = w[n - 1 - j];
    S[j] = (Scalar)(lam > 0.0 ? sqrt(lam) : 0.0);
}
// out[i + ld_out*j] = src[i + ld_src*(n-1-j)] * (scale ? 1/sigma_j : 1), column-major, rows x n.
__global__ void g64_cols(const double* __restrict__ src, int ld_src, const double* __restrict__ w,
                         Scalar* __restrict__ out, int ld_out, int rows, int n, int scale) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * n) return;
    int i = (int)(idx % rows), j = (int)(idx / rows);
    double v = src[i + (size_t)ld_src * (n - 1 - j)];
    if (scale) {
        double lam = w[n - 1 - j], lmax = w[n - 1];
        v = (lam > 1e-24 * lmax && lam > 0.0) ? v / sqrt(lam) : 0.0;
    }
    out[i + (size_t)ld_out * j] = (Scalar)v;
}
// out[j + ld_out*c] = src[c + ld_src*(n-1-j)] * (scale ? 1/sigma_j : 1): rows of out = reversed columns of src.
__global__ void g64_rows(const double* __restrict__ src, int ld_src, const double* __restrict__ w,
                         Scalar* __restrict__ out, int ld_out, int cols, int n, int scale) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)cols * n) return;
    int c = (int)(idx % cols), j = (int)(idx / cols);
    double v = src[c + (size_t)ld_src * (n - 1 - j)];
    if (scale) {
        double lam = w[n - 1 - j], lmax = w[n - 1];
        v = (lam > 1e-24 * lmax && lam > 0.0) ? v / sqrt(lam) : 0.0;
    }
    out[j + (size_t)ld_out * c] = (Scalar)v;
}

struct GateOps {
    rocblas_handle handle;
    Scalar* d_G = nullptr;  // device copy of current gate matrix [D²×D²]
    QrMode qr_mode = qr_mode_from_env();
    SvdMode svd_mode = svd_mode_from_env();

    GateOps(rocblas_handle h) : handle(h) {
        HIP_CHECK(hipMalloc(&d_G, D*D*D*D*sizeof(Scalar)));
    }
    ~GateOps() {
        if (d_G) { HIP_CHECK(hipFree(d_G)); d_G = nullptr; }
        for (int d = 0; d < MAX_DEGREE; d++) {
            if (m_sq[d])  (void)hipFree(m_sq[d]);
            if (m_isq[d]) (void)hipFree(m_isq[d]);
        }
    }

    /* ── NV_GATE_FULL=1 (CF, 23 Dec 2026) ─────────────────────────────────
     * The environment of a gate is a full chi x chi message (the driver copies the matrix
     * BP of the norm into the state messages before each colour, strips.hpp), and
     * absorb/deabsorb use its matrix square root and pseudo-inverse square root instead of
     * the square root of its diagonal. Off (default): the diagonal path, unchanged.
     * Normalization and cut follow pseudo_sqrt: the message is scaled to Frobenius norm 1
     * (as the bond weights have sum lambda^2 = 1), eigenvalues below `cut` are dropped, and
     * 1/sqrt is capped at 1/sqrt(cut). The cut is PSEUDO_SQRT_CUT, not the SVD cutoff: the bond
     * weights never fall below the SVD cutoff (the SVD removed those), but the eigenvalues of a
     * BP message do (14% below 1e-3 on 11x11 chi=4, step 20), and cutting them there projects
     * directions out of the tensor at every gate (chi 3.6 -> 2.9). NOTES/NOTES_20261223_cf_bp_gauge.md §6. */
    static bool gate_full_env() {
        static const bool on = [] { bool v = getenv("NV_GATE_FULL") != nullptr;
            if (v) printf("[gate] NV_GATE_FULL: gates absorb the matrix square root of chi x chi messages\n");
            return v; }();
        return on;
    }
    const bool gate_full_ = gate_full_env();
    Scalar* m_sq [MAX_DEGREE] = {};
    Scalar* m_isq[MAX_DEGREE] = {};
    int     m_cap[MAX_DEGREE] = {};

    void full_sqrt(const Scalar* M, int chi, int li, Scalar cut) {
        hipStream_t st; rocblas_get_stream(handle, &st);
        HIP_CHECK(hipStreamSynchronize(st));
        const size_t n2 = (size_t)chi * chi;
        if (m_cap[li] < (int)n2) {
            if (m_sq[li])  HIP_CHECK(hipFree(m_sq[li]));
            if (m_isq[li]) HIP_CHECK(hipFree(m_isq[li]));
            HIP_CHECK(hipMalloc(&m_sq[li],  n2 * sizeof(Scalar)));
            HIP_CHECK(hipMalloc(&m_isq[li], n2 * sizeof(Scalar)));
            m_cap[li] = (int)n2;
        }
        std::vector<Scalar> h(n2);
        HIP_CHECK(hipMemcpy(h.data(), M, n2 * sizeof(Scalar), hipMemcpyDeviceToHost));
        // symmetric part, Frobenius norm 1, in double
        std::vector<double> A(n2), V(n2, 0.0);
        double fro = 0;
        for (int j = 0; j < chi; j++) for (int i = 0; i < chi; i++) {
            double a = 0.5 * ((double)h[i + (size_t)j*chi] + (double)h[j + (size_t)i*chi]);
            A[i + (size_t)j*chi] = a; fro += a * a;
        }
        fro = std::sqrt(fro);
        if (fro > 0) for (auto& a : A) a /= fro;
        for (int i = 0; i < chi; i++) V[i + (size_t)i*chi] = 1.0;
        // cyclic Jacobi: A = V diag(w) V^T
        for (int sweep = 0; sweep < 60; sweep++) {
            double off = 0;
            for (int j = 0; j < chi; j++) for (int i = 0; i < j; i++) off += A[i + (size_t)j*chi] * A[i + (size_t)j*chi];
            if (off < 1e-30) break;
            for (int p = 0; p < chi - 1; p++) for (int q = p + 1; q < chi; q++) {
                double apq = A[p + (size_t)q*chi];
                if (std::fabs(apq) < 1e-300) continue;
                double app = A[p + (size_t)p*chi], aqq = A[q + (size_t)q*chi];
                double th = 0.5 * (aqq - app) / apq;
                double t = (th >= 0 ? 1.0 : -1.0) / (std::fabs(th) + std::sqrt(th * th + 1.0));
                double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < chi; k++) {           // columns p, q
                    double akp = A[k + (size_t)p*chi], akq = A[k + (size_t)q*chi];
                    A[k + (size_t)p*chi] = c * akp - s * akq;
                    A[k + (size_t)q*chi] = s * akp + c * akq;
                }
                for (int k = 0; k < chi; k++) {           // rows p, q
                    double apk = A[p + (size_t)k*chi], aqk = A[q + (size_t)k*chi];
                    A[p + (size_t)k*chi] = c * apk - s * aqk;
                    A[q + (size_t)k*chi] = s * apk + c * aqk;
                }
                for (int k = 0; k < chi; k++) {
                    double vkp = V[k + (size_t)p*chi], vkq = V[k + (size_t)q*chi];
                    V[k + (size_t)p*chi] = c * vkp - s * vkq;
                    V[k + (size_t)q*chi] = s * vkp + c * vkq;
                }
            }
        }
        std::vector<double> sq(chi), isq(chi);
        const double maxi = 1.0 / std::sqrt((double)cut);
        for (int k = 0; k < chi; k++) {
            double w = A[k + (size_t)k*chi];
            sq[k] = isq[k] = 0;
            if (std::fabs(w) >= cut) { sq[k] = std::sqrt(std::fabs(w)); isq[k] = std::min(1.0 / sq[k], maxi); }
        }
        std::vector<Scalar> S(n2), Si(n2);
        for (int j = 0; j < chi; j++) for (int i = 0; i < chi; i++) {
            double a = 0, b = 0;
            for (int k = 0; k < chi; k++) {
                double vv = V[i + (size_t)k*chi] * V[j + (size_t)k*chi];
                a += vv * sq[k]; b += vv * isq[k];
            }
            S[i + (size_t)j*chi] = (Scalar)a; Si[i + (size_t)j*chi] = (Scalar)b;
        }
        HIP_CHECK(hipMemcpy(m_sq[li],  S.data(),  n2 * sizeof(Scalar), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(m_isq[li], Si.data(), n2 * sizeof(Scalar), hipMemcpyHostToDevice));
    }

    // Threshold for pseudo_sqrt: channels with λ < PSEUDO_SQRT_CUT are dropped.
    // Reverted to original — 1e-4 was too aggressive and zeroed valid channels
    // in the Vidal-normalized messages (Σλ²=1 at chi=400 has many small entries).
    static constexpr Scalar PSEUDO_SQRT_CUT = 10.f * FLT_EPSILON;
    Scalar CHOL_DIAG_REG = 1e-8f;  // runtime-settable: gate_ops.CHOL_DIAG_REG = X
    double CHOL64_REL_REG = 1e-14; // Cholesky64: relative shift of the Gram diagonal, in double
    static constexpr int    CHOL_QR_MIN_N   = 150;
    static constexpr float  CHOL_QR_ASPECT  = 150.f;

    /* ── GEMM ─────────────────────────────────────────────────────────── */
    void sgemm(rocblas_operation opA, rocblas_operation opB,
               int m, int n, int k,
               const Scalar* A, int lda,
               const Scalar* B, int ldb,
               Scalar* C, int ldc,
               Scalar alpha=1, Scalar beta=0)
    {
        RB_CHECK(sblas::gemm(handle,opA,opB,m,n,k,
                             &alpha,A,lda,B,ldb,&beta,C,ldc));
    }

    /* ── mode_n_contract ─────────────────────────────────────────────── */
    void mode_n_contract(const Scalar* in, const int* shape, int ndim,
                         const Scalar* E, int chi_in, int chi_out,
                         int mode, Scalar* out)
    {
        int L=1, R=1;
        for(int i=0;i<mode;i++)      L *= shape[i];
        for(int i=mode+1;i<ndim;i++) R *= shape[i];
        Scalar alpha=1, beta=0;
        RB_CHECK(sblas::gemm_strided_batched(handle,
            rocblas_operation_none,
            rocblas_operation_transpose,
            L, chi_out, chi_in,
            &alpha,
            in,  L, (rocblas_stride)(L*chi_in),
            E,   chi_out, (rocblas_stride)(0),
            &beta,
            out, L, (rocblas_stride)(L*chi_out),
            R));
    }

    /* ── mode_n_scale ────────────────────────────────────────────────── */
    // Diagonal-message counterpart of mode_n_contract: scale index `mode`
    // by a chi-vector. O(chi×vol) vs O(chi²×vol), exact in Vidal gauge.
    void mode_n_scale(const Scalar* in, const int* shape, int ndim,
                      const Scalar* scale, int chi, int mode, Scalar* out)
    {
        int L=1, R=1;
        for(int i=0;i<mode;i++)      L *= shape[i];
        for(int i=mode+1;i<ndim;i++) R *= shape[i];
        int total = L * chi * R;
        int blocks = (total + 255) / 256;
        hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);
        mode_n_scale_kernel_gate<<<blocks,256,0,rbstream>>>(in, scale, out, L, chi, R);
    }

    /* ── pseudo_sqrt ─────────────────────────────────────────────────── */
    // Fast diagonal path: BP diagonal messages are always diagonal (normalize_and_delta
    // zeros off-diagonal elements every sweep). Extract diagonal entries and compute
    // sqrt/inv_sqrt directly — O(chi) instead of O(chi³) ssyevd.
    // cut_rel: threshold relative to max diagonal entry. Entries below cut_rel*max
    // are zeroed in isqE (avoiding 1/sqrt(tiny) amplification). Default 1e-4 matches
    // the typical SVD cutoff — entries below this were already truncated by the gate.
    // Vidal/sqrt gauge: the BP message is diagonal, so sqrt/inv_sqrt are
    // chi-vectors. sqV[k]=sqrt(λ_k), isqV[k]=1/sqrt(λ_k) (0 if λ_k<cut).
    void pseudo_sqrt(const Scalar* M, int chi, Workspace& ws,
                     Scalar* sqV, Scalar* isqV,
                     Scalar cut=PSEUDO_SQRT_CUT,
                     Scalar inv_cap=0)  // 0 = use cut as cap (no extra limit)
    {
        hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);
        int blocks=(chi+255)/256;
        extract_diagonal<<<blocks,256,0,rbstream>>>(M, ws.syevd_W, chi);
        diag_sqrt_vectors<<<blocks,256,0,rbstream>>>(ws.syevd_W, sqV, isqV, chi, cut, inv_cap);
    }

    /* ── absorb_env ──────────────────────────────────────────────────── */
    // Uses ACTUAL bond.chi for tensor shape (the full tensor including cut bond).
    // Skips env contraction for bonds where chi grew (chi_tens != chi_msg).
    void absorb_env(const Scalar* psi, const Site& site, const Grid& grid,
                    Workspace& ws, int cut_dir,
                    const std::vector<int>& frozen_chi,
                    Scalar* dst, Scalar* tmp)
    {
        std::vector<int> shape;
        for(int d=0;d<MAX_DEGREE;d++)
            if(site.bond_id[d]>=0)
                shape.push_back(grid.bonds[site.bond_id[d]].chi);
        shape.push_back(D);
        int ndim=(int)shape.size(), total=1;
        for(auto s:shape) total*=s;
        HIP_CHECK(hipMemcpy(dst,psi,total*sizeof(Scalar),hipMemcpyDeviceToDevice));
        Scalar* cur=dst; Scalar* nxt=tmp;
        for(int d=0;d<MAX_DEGREE;d++){
            if(site.bond_id[d]<0||d==cut_dir) continue;
            int li       = site.bond_local[d];
            int chi_msg  = frozen_chi[grid.bonds[site.bond_id[d]].id];
            int chi_tens = grid.bonds[site.bond_id[d]].chi;
            if(chi_tens == chi_msg){
                // Vidal/sqrt gauge: message is diagonal → O(chi) scale, exact.
                if (gate_full_) mode_n_contract(cur,shape.data(),ndim,m_sq[li],chi_tens,chi_tens,li,nxt);
                else mode_n_scale(cur,shape.data(),ndim,ws.sqrt_env_v[li],
                             chi_tens,li,nxt);
                std::swap(cur,nxt);
            }
        }
        // mode_n_scale runs on the gate's stream; the copy is a blocking call outside it.
        { hipStream_t st; rocblas_get_stream(handle, &st); HIP_CHECK(hipStreamSynchronize(st)); }
        if(cur!=dst)
            HIP_CHECK(hipMemcpy(dst,cur,total*sizeof(Scalar),hipMemcpyDeviceToDevice));
    }

    /* ── permute_cut_to_last ─────────────────────────────────────────── */
    // Permute tensor in-place so the cut bond is at position (degree-1),
    // just before D. Required for QR to work as a flat [m×n] matrix.
    // Returns the new shape. No-op if cut is already last bond.
    // scratch must point to a GPU buffer of at least `total` Scalars.
    std::vector<int> permute_cut_to_last(Scalar* cv, Scalar* scratch,
                                          const Site& sv, int cut_dir,
                                          const Grid& grid)
    {
        // Build current canonical shape
        std::vector<int> shape;
        for(int d=0;d<MAX_DEGREE;d++)
            if(sv.bond_id[d]>=0)
                shape.push_back(grid.bonds[sv.bond_id[d]].chi);
        shape.push_back(D);
        int ndim=(int)shape.size();
        int degree = sv.degree;
        int cut_local = sv.bond_local[cut_dir];

        if(cut_local == degree-1) return shape;  // already in right place

        // perm[new_pos] = old_pos: move cut_local to position degree-1
        std::vector<int> perm;
        for(int i=0;i<ndim;i++) perm.push_back(i);
        perm.erase(perm.begin()+cut_local);
        perm.insert(perm.begin()+(degree-1), cut_local);

        int total=1; for(auto s:shape) total*=s;

        // GPU permute: cv → scratch (no PCIe), then copy back
        // The permute runs on this gate's stream, after whatever produced cv on it, and the
        // blocking copy waits for it. (With one stream the handle's stream is the default
        // stream and this is what always happened; with colour streams it must be explicit.)
        { hipStream_t st; rocblas_get_stream(handle, &st);
          gpu_tensor_permute(cv, scratch, shape.data(), perm.data(), ndim, total, st);
          HIP_CHECK(hipStreamSynchronize(st)); }
        HIP_CHECK(hipMemcpy(cv, scratch, (size_t)total*sizeof(Scalar),
                            hipMemcpyDeviceToDevice));

        std::vector<int> new_shape(ndim);
        for(int i=0;i<ndim;i++) new_shape[i]=shape[perm[i]];
        return new_shape;
    }

    /* ── inverse_permute_cut ─────────────────────────────────────────── */
    // Inverse of permute_cut_to_last: move cut bond from position (degree-1)
    // back to its canonical position cut_local.
    // new_chi_val is the size of the cut bond after SVD.
    // scratch must point to a GPU buffer of at least `total` Scalars.
    void inverse_permute_cut(Scalar* cv, Scalar* scratch,
                              const Site& sv, int cut_dir, int new_chi_val,
                              const Grid& grid)
    {
        int degree = sv.degree;
        int cut_local = sv.bond_local[cut_dir];
        if(cut_local == degree-1) return;  // no permutation was done

        // Current (permuted) shape: all non-cut bonds in dir order,
        // then new_chi_val at position degree-1, then D
        std::vector<int> perm_shape;
        for(int d=0;d<MAX_DEGREE;d++){
            if(sv.bond_id[d]<0||d==cut_dir) continue;
            perm_shape.push_back(grid.bonds[sv.bond_id[d]].chi);
        }
        perm_shape.insert(perm_shape.begin()+(degree-1), new_chi_val);
        perm_shape.push_back(D);
        int ndim=(int)perm_shape.size();

        // Target canonical shape: cut at cut_local
        std::vector<int> canon_shape;
        for(int d=0;d<MAX_DEGREE;d++){
            if(sv.bond_id[d]<0) continue;
            canon_shape.push_back(d==cut_dir ? new_chi_val : grid.bonds[sv.bond_id[d]].chi);
        }
        canon_shape.push_back(D);

        int total=1; for(auto s:perm_shape) total*=s;

        // The forward permutation perm[new_pos]=old_pos moved cut from cut_local to degree-1.
        // Invert it: inv_perm[old_pos] = new_pos, then apply as forward permute on perm_shape.
        // This maps permuted → canonical layout.
        std::vector<int> fwd_perm;
        for(int i=0;i<ndim;i++) fwd_perm.push_back(i);
        fwd_perm.erase(fwd_perm.begin()+cut_local);
        fwd_perm.insert(fwd_perm.begin()+(degree-1), cut_local);
        std::vector<int> inv_perm(ndim);
        for(int i=0;i<ndim;i++) inv_perm[fwd_perm[i]]=i;
        // inv_perm[new_canon_pos] = old_perm_pos — use as perm arg to gpu_tensor_permute

        // GPU permute: cv (permuted layout) → scratch (canonical layout), then copy back
        { hipStream_t st; rocblas_get_stream(handle, &st);
          gpu_tensor_permute(cv, scratch, perm_shape.data(), inv_perm.data(), ndim, total, st);
          HIP_CHECK(hipStreamSynchronize(st)); }
        HIP_CHECK(hipMemcpy(cv, scratch, (size_t)total*sizeof(Scalar),
                            hipMemcpyDeviceToDevice));
    }

    /* ── deabsorb_env ────────────────────────────────────────────────── */
    // Called after inverse_permute_cut, so cv is in canonical layout.
    void deabsorb_env(Scalar* psi, const Site& site, const Grid& grid,
                      Workspace& ws, int cut_dir, int new_chi,
                      const std::vector<int>& frozen_chi, Scalar* tmp)
    {
        std::vector<int> shape;
        for(int d=0;d<MAX_DEGREE;d++){
            if(site.bond_id[d]<0) continue;
            shape.push_back(d==cut_dir ? new_chi : grid.bonds[site.bond_id[d]].chi);
        }
        shape.push_back(D);
        int ndim=(int)shape.size(), total=1;
        for(auto s:shape) total*=s;
        Scalar* cur=psi; Scalar* nxt=tmp;
        for(int d=0;d<MAX_DEGREE;d++){
            if(site.bond_id[d]<0||d==cut_dir) continue;
            int li       = site.bond_local[d];
            int chi_msg  = frozen_chi[grid.bonds[site.bond_id[d]].id];
            int chi_tens = grid.bonds[site.bond_id[d]].chi;
            if(chi_tens == chi_msg){
                // Vidal/sqrt gauge: message is diagonal → O(chi) scale, exact.
                if (gate_full_) mode_n_contract(cur,shape.data(),ndim,m_isq[li],chi_tens,chi_tens,li,nxt);
                else mode_n_scale(cur,shape.data(),ndim,ws.inv_sqrt_env_v[li],
                             chi_tens,li,nxt);
                std::swap(cur,nxt);
            }
        }
        // mode_n_scale runs on the gate's stream; the copy is a blocking call outside it.
        { hipStream_t st; rocblas_get_stream(handle, &st); HIP_CHECK(hipStreamSynchronize(st)); }
        if(cur!=psi)
            HIP_CHECK(hipMemcpy(psi,cur,total*sizeof(Scalar),hipMemcpyDeviceToDevice));
    }

    /* ── upload_gate ─────────────────────────────────────────────────── */
    // PTMs are generated as float (gates are real, RST=real). Convert to the
    // Scalar type on the host, then upload — the one f32→Scalar boundary.
    void upload_gate(const float* G, int n, Scalar* dG) {
        if constexpr (sizeof(Scalar) == sizeof(float)) {
            HIP_CHECK(hipMemcpy(dG, G, (size_t)n*sizeof(Scalar), hipMemcpyHostToDevice));
        } else {
            std::vector<Scalar> tmp(n);
            for (int i=0;i<n;i++) tmp[i] = (Scalar)G[i];
            HIP_CHECK(hipMemcpy(dG, tmp.data(), (size_t)n*sizeof(Scalar), hipMemcpyHostToDevice));
        }
    }

    /* ── apply_unary_gate ────────────────────────────────────────────── */
    void apply_unary_gate(Scalar* psi, const Site& site, const Grid& grid,
                          const float* G, Scalar* tmp)
    {
        std::vector<int> shape;
        for(int d=0;d<MAX_DEGREE;d++)
            if(site.bond_id[d]>=0)
                shape.push_back(grid.bonds[site.bond_id[d]].chi);
        shape.push_back(D);
        int ndim=(int)shape.size(), total=1;
        for(auto s:shape) total*=s;
        Scalar* dG;
        HIP_CHECK(hipMalloc(&dG,D*D*sizeof(Scalar)));
        upload_gate(G, D*D, dG);
        mode_n_contract(psi,shape.data(),ndim,dG,D,D,ndim-1,tmp);
        HIP_CHECK(hipMemcpy(psi,tmp,total*sizeof(Scalar),hipMemcpyDeviceToDevice));
        HIP_CHECK(hipFree(dG));
    }

    /* ── householder_qr ──────────────────────────────────────────────── */
    void householder_qr(const Scalar* A, int m, int n,
                        Scalar* Q, Scalar* R, int& k_out)
    {
        hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);
        int k=std::min(m,n); k_out=k;
        HIP_CHECK(hipMemcpy(Q,A,(size_t)m*n*sizeof(Scalar),hipMemcpyDeviceToDevice));
        Scalar* tau; HIP_CHECK(hipMalloc(&tau,k*sizeof(Scalar)));
        RB_CHECK(sblas::geqrf(handle,m,n,Q,m,tau));
        HIP_CHECK(hipStreamSynchronize(rbstream));
        {
            int threads = 256;
            int blocks  = ((size_t)k*n + threads-1) / threads;
            extract_upper_triangle<<<blocks, threads, 0, rbstream>>>(Q, R, m, k, n);
        }
        RB_CHECK(sblas::orgqr(handle,m,k,k,Q,m,tau));
        HIP_CHECK(hipStreamSynchronize(rbstream));
        HIP_CHECK(hipFree(tau));
        // Enforce positive diagonal of R → unique gauge for cross inner products
        {
            int threads = 256;
            dim3 bQ(k, (m + threads - 1) / threads);
            fix_qr_sign_Q<<<bQ, threads, 0, rbstream>>>(Q, R, m, k);
            dim3 bR(n, (k + threads - 1) / threads);
            fix_qr_sign_R<<<bR, threads, 0, rbstream>>>(R, k, n);
            fix_qr_sign_R_diag<<<(k + threads - 1) / threads, threads, 0, rbstream>>>(R, k);
            HIP_CHECK(hipStreamSynchronize(rbstream));
        }
    }

    /* ── cholesky_qr ─────────────────────────────────────────────────── */
    bool cholesky_qr(const Scalar* A, int m, int n,
                     Scalar* Q, Scalar* R,
                     Scalar* gram, int* potrf_info, int& k_out)
    {
        hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);
        k_out=n;
        sgemm(rocblas_operation_transpose,rocblas_operation_none,
              n,n,m,A,m,A,m,gram,n);
        { int blocks=(n+255)/256; add_diagonal<<<blocks,256,0,rbstream>>>(gram,n,CHOL_DIAG_REG); }
        RB_CHECK(sblas::potrf(handle,rocblas_fill_upper,n,gram,n,potrf_info));
        HIP_CHECK(hipStreamSynchronize(rbstream));
        int hinfo; HIP_CHECK(hipMemcpy(&hinfo,potrf_info,sizeof(int),hipMemcpyDeviceToHost));
        if(hinfo!=0){k_out=0;return false;}
        { int blocks=(n*n+255)/256; extract_upper_triangle<<<blocks,256,0,rbstream>>>(gram,R,n,n,n); }
        // STRSM: Q = A × R^{-1} on-device — replaces CPU back-sub + H2D Rinv + SGEMM.
        // Solve Q × R = A in-place: init Q ← A, then rocblas_strsm overwrites Q.
        // rocblas_fill_upper: only reads upper triangle of R, lower ignored.
        HIP_CHECK(hipMemcpy(Q, A, (size_t)m*n*sizeof(Scalar), hipMemcpyDeviceToDevice));
        Scalar alpha = 1;
        RB_CHECK(sblas::trsm(handle,
            rocblas_side_right,
            rocblas_fill_upper,
            rocblas_operation_none,
            rocblas_diagonal_non_unit,
            m, n, &alpha,
            R, n,
            Q, m));
        return true;
    }

    /* ── adaptive_qr ─────────────────────────────────────────────────── */
    /* ── cholesky_qr64 ───────────────────────────────────────────────────
     * Mixed-precision Cholesky QR. The Gram matrix A^T A is formed in double
     * (A converted once, dgemm), shifted by a relative 1e-14 on the diagonal,
     * factored in double (dpotrf); R goes back to Scalar and Q = A R^-1 is
     * computed in Scalar (trsm). Forming the Gram matrix squares the condition
     * number; in double that leaves about 16 - 2*log10(cond) digits, where single
     * precision leaves 7 - 2*log10(cond). Returns false if the factorization
     * fails (the caller falls back to Householder). */
    bool cholesky_qr64(const Scalar* A, int m, int n, Scalar* Q, Scalar* R,
                       Workspace& ws, int& k_out)
    {
        hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);
        k_out = n;
        if (m < n) { k_out = 0; return false; }
        ws.ensure_q64((size_t)m * n, n);
        { size_t tot = (size_t)m * n; int b = (int)((tot + 255) / 256);
          g64_to_double<<<b,256,0,rbstream>>>(A, ws.q64_A, tot); }
        const double one = 1.0, zero = 0.0;
        RB_CHECK(rocblas_dgemm(handle, rocblas_operation_transpose, rocblas_operation_none,
            n, n, m, &one, ws.q64_A, m, ws.q64_A, m, &zero, ws.q64_G, n));
        { int b = (n + 255) / 256; c64_scale_diagonal<<<b,256,0,rbstream>>>(ws.q64_G, n, CHOL64_REL_REG); }
        RB_CHECK(rocsolver_dpotrf(handle, rocblas_fill_upper, n, ws.q64_G, n, ws.potrf_info));
        HIP_CHECK(hipStreamSynchronize(rbstream));
        int hinfo; HIP_CHECK(hipMemcpy(&hinfo, ws.potrf_info, sizeof(int), hipMemcpyDeviceToHost));
        if (hinfo != 0) { k_out = 0; return false; }
        { int b = (n * n + 255) / 256; c64_upper_to_scalar<<<b,256,0,rbstream>>>(ws.q64_G, R, n); }
        HIP_CHECK(hipMemcpy(Q, A, (size_t)m * n * sizeof(Scalar), hipMemcpyDeviceToDevice));
        Scalar alpha = 1;
        RB_CHECK(sblas::trsm(handle, rocblas_side_right, rocblas_fill_upper,
            rocblas_operation_none, rocblas_diagonal_non_unit, m, n, &alpha, R, n, Q, m));
        return true;
    }

    int adaptive_qr(const Scalar* A, int m, int n,
                    Scalar* Q, Scalar* R,
                    Scalar* gram, int* potrf_info,
                    int& chol_attempted, int& chol_fallback, int& chol_skipped,
                    Workspace* wsp = nullptr)
    {
        int k=0;
        bool try_chol = false;
        if (qr_mode == QrMode::Cholesky64 && wsp) {
            chol_attempted++;
            if (cholesky_qr64(A,m,n,Q,R,*wsp,k) && k==n) return k;
            chol_fallback++;   // not positive definite (or m < n) → Householder
            householder_qr(A,m,n,Q,R,k);
            return k;
        }
        switch (qr_mode) {
            case QrMode::Cholesky:   try_chol = true; break;
            case QrMode::Householder: try_chol = false; break;
            case QrMode::Adaptive:
            default:
                try_chol = (n > CHOL_QR_MIN_N && (float)m/n > CHOL_QR_ASPECT);
        }
        if (try_chol) {
            chol_attempted++;
            if(cholesky_qr(A,m,n,Q,R,gram,potrf_info,k)&&k==n) return k;
            chol_fallback++;   // SPOTRF failed or rank deficient → Householder
        } else {
            chol_skipped++;    // skipped by mode or below threshold
        }
        householder_qr(A,m,n,Q,R,k);
        return k;
    }

    /* ================================================================
     * apply_binary_gate
     * ================================================================ */
    template<typename GridT = Grid>
    void apply_binary_gate(
        Scalar* psi_v1, Scalar* psi_v2,
        const Gate& gate, GridT& grid,
        std::vector<Scalar*>& out_messages,
        const std::vector<Scalar*>& env_messages,
        const std::vector<int>& frozen_chi,
        const float* G,
        Workspace& ws,
        int chi_max, Scalar cutoff=1e-10f,
        LayerMetrics* lm=nullptr,
        std::vector<Scalar*>* out_messages_v=nullptr,  // chi-vector output (optional)
        const std::vector<Scalar*>* env_messages_v=nullptr)  // chi-vector env (optional)
    {
        hipStream_t rbstream; rocblas_get_stream(handle, &rbstream);
        const Site& sv1=grid.sites[gate.site_a];
        const Site& sv2=grid.sites[gate.site_b];
        int cd1=gate.dir_a_to_b, cd2=gate.dir_b_to_a;
        Bond& bond=grid.bonds[gate.bond_id];

        // Diagnostic: GATE_CKSUM_BONDS=171 prints a checksum of every intermediate
        // buffer of the gate on the listed bonds (inputs, absorbed tensors, QR factors,
        // matrix before/after the gate). Adds stream syncs; off when the variable is unset.
        static const std::vector<int> CKS_BONDS = gate_dbg_bond_list("GATE_CKSUM_BONDS");
        const bool cks_on = !CKS_BONDS.empty() &&
            std::find(CKS_BONDS.begin(), CKS_BONDS.end(), bond.id) != CKS_BONDS.end();
        auto cks = [&](const char* name, const Scalar* buf, size_t n) {
            if (!cks_on) return;
            HIP_CHECK(hipStreamSynchronize(rbstream));
            std::vector<Scalar> h(n);
            HIP_CHECK(hipMemcpy(h.data(), buf, n*sizeof(Scalar), hipMemcpyDeviceToHost));
            double sm=0, sq=0; for (auto x : h) { sm += (double)x; sq += (double)x*(double)x; }
            fprintf(stderr, "[CKS] bond=%d %-6s n=%zu sum=%+.10e sumsq=%.10e\n", bond.id, name, n, sm, sq);
        };
        if (cks_on) {
            size_t t1=D, t2=D;
            for(int d=0;d<MAX_DEGREE;d++){
                if(sv1.bond_id[d]>=0) t1*=frozen_chi[sv1.bond_id[d]];
                if(sv2.bond_id[d]>=0) t2*=frozen_chi[sv2.bond_id[d]];
            }
            cks("psi1", psi_v1, t1); cks("psi2", psi_v2, t2);
        }

        GateTiming& gt = gate_timing();
        double gt_last = gt.on ? GateTiming::now() : 0.0;
        double gt_loc[GateTiming::NPH] = {0,0,0,0,0,0,0};
        auto gt_tick = [&](int phase) {
            if (!gt.on) return;
            HIP_CHECK(hipStreamSynchronize(rbstream));
            double t = GateTiming::now(); gt_loc[phase] += t - gt_last; gt_last = t;
        };
        // ── Step 1+2: pseudo_sqrt then absorb — per site, not interleaved.
        // When env_messages_v (chi-vector) is provided, use it directly —
        // no extract_diagonal needed since messages_v IS the diagonal, and it
        // carries the correctly Vidal-normalized lam[k] = hS[k]/snorm with
        // Σlam²≤1. This fixes the ||cv||>1 gauge drift: pseudo_sqrt was
        // reading chi×chi env_messages (potentially inflated) instead of the
        // clean chi-vector written by the gate SVD.
        for(int d=0;d<MAX_DEGREE;d++){
            if(sv1.bond_id[d]<0||d==cd1) continue;
            int li=sv1.bond_local[d];
            const Bond& eb=grid.bonds[sv1.bond_id[d]];
            int chi = frozen_chi[eb.id];
            int msg_idx = eb.msg_incoming(sv1.id);
            if(env_messages_v && (*env_messages_v)[msg_idx]) {
                // Direct chi-vector path: diag_sqrt_vectors on messages_v
                int blocks=(chi+255)/256;
                diag_sqrt_vectors<<<blocks,256,0,rbstream>>>(
                    (*env_messages_v)[msg_idx],
                    ws.sqrt_env_v[li], ws.inv_sqrt_env_v[li], chi, cutoff, cutoff);
            } else {
                if (gate_full_) full_sqrt(env_messages[msg_idx], chi, li, PSEUDO_SQRT_CUT);
                            else pseudo_sqrt(env_messages[msg_idx], chi, ws,
                            ws.sqrt_env_v[li], ws.inv_sqrt_env_v[li], cutoff, cutoff);
            }
        }
        absorb_env(psi_v1,sv1,grid,ws,cd1,frozen_chi,ws.cv1,ws.Q1);

        for(int d=0;d<MAX_DEGREE;d++){
            if(sv2.bond_id[d]<0||d==cd2) continue;
            int li=sv2.bond_local[d];
            const Bond& eb=grid.bonds[sv2.bond_id[d]];
            int chi = frozen_chi[eb.id];
            int msg_idx = eb.msg_incoming(sv2.id);
            if(env_messages_v && (*env_messages_v)[msg_idx]) {
                int blocks=(chi+255)/256;
                diag_sqrt_vectors<<<blocks,256,0,rbstream>>>(
                    (*env_messages_v)[msg_idx],
                    ws.sqrt_env_v[li], ws.inv_sqrt_env_v[li], chi, cutoff, cutoff);
            } else {
                if (gate_full_) full_sqrt(env_messages[msg_idx], chi, li, PSEUDO_SQRT_CUT);
                            else pseudo_sqrt(env_messages[msg_idx], chi, ws,
                            ws.sqrt_env_v[li], ws.inv_sqrt_env_v[li], cutoff, cutoff);
            }
        }
        absorb_env(psi_v2,sv2,grid,ws,cd2,frozen_chi,ws.cv2,ws.Q2);

        // ── Step 2b: permute cut bond to last-bond position ───────────
        // QR needs layout [..., chi_cut, D]. Permute if cut_local != degree-1.
        std::vector<int> shape1 = permute_cut_to_last(ws.cv1, ws.Q1, sv1, cd1, grid);
        std::vector<int> shape2 = permute_cut_to_last(ws.cv2, ws.Q2, sv2, cd2, grid);

        // ── Step 3: QR dimensions from permuted shapes ────────────────
        // shape = [...env_dims..., chi_cut, D]
        // m = product of all except last two; n = chi_cut * D
        int chi_cut = frozen_chi[bond.id];
        int n1 = chi_cut * D;
        int m1 = 1;
        for(int i=0;i<(int)shape1.size()-2;i++) m1*=shape1[i];
        int k1 = std::min(m1,n1);

        int n2 = chi_cut * D;
        int m2 = 1;
        for(int i=0;i<(int)shape2.size()-2;i++) m2*=shape2[i];
        int k2 = std::min(m2,n2);

        gt_tick(GateTiming::ABSORB);
        // ── Step 4: QR decomposition ──────────────────────────────────
        // Diagnostic: print ||cv|| for center bonds (32/33/34) before QR.
        // ||cv||_F should be ≤ 1 if the state is properly normalized.
        // ||cv|| > 1 means the input to QR is already inflated — gauge broken
        // BEFORE QR runs, so the QR algorithm choice cannot be the root cause.
        static bool SVD_DBG_CV = (getenv("SVD_DEBUG") != nullptr);
        if (SVD_DBG_CV && (bond.id==32||bond.id==33||bond.id==34)) {
            auto frob = [&](const Scalar* buf, int sz) {
                std::vector<Scalar> h(sz);
                HIP_CHECK(hipMemcpy(h.data(), buf, sz*sizeof(Scalar), hipMemcpyDeviceToHost));
                double s=0; for(auto v:h) s+=(double)v*(double)v;
                return std::sqrt(s);
            };
            double n1_frob = frob(ws.cv1, m1*n1);
            double n2_frob = frob(ws.cv2, m2*n2);
            fprintf(stderr,"[CV] bond=%d sites=%d↔%d  m1=%d n1=%d ||cv1||=%.6g  "
                    "m2=%d n2=%d ||cv2||=%.6g\n",
                    bond.id, bond.site_a, bond.site_b,
                    m1, n1, n1_frob, m2, n2, n2_frob);
        }
        cks("cv1", ws.cv1, (size_t)m1*n1);
        int k1_out = adaptive_qr(ws.cv1,m1,n1,ws.Q1,ws.R1,ws.gram,ws.potrf_info,
                                 ws.chol_attempted,ws.chol_fallback,ws.chol_skipped,&ws);
        cks("R1", ws.R1, (size_t)k1_out*n1);
        cks("cv2", ws.cv2, (size_t)m2*n2);
        int k2_out = adaptive_qr(ws.cv2,m2,n2,ws.Q2,ws.R2,ws.gram,ws.potrf_info,
                                 ws.chol_attempted,ws.chol_fallback,ws.chol_skipped,&ws);
        cks("R2", ws.R2, (size_t)k2_out*n2);
        k1=k1_out; k2=k2_out;

        gt_tick(GateTiming::QR);
        // ── Step 5: Build RR4[k1D × k2D] via GPU GEMM ────────────────
        // Tensor after permute_cut_to_last: [...env..., chi_cut, D] (col-major).
        // QR left=env, right=[chi_cut,D], n1=chi_cut*D columns.
        // R1 col-major [k1 × n1]: R1[r1 + k1*col] where col = b + chi_cut*d
        // A1 col-major [k1D × chi_cut]: A1[(r1*D+d) + k1D*b] = R1[r1 + k1*(b + chi_cut*d)]
        // RR4 = A1 * A2^T
        int k1D=k1*D, k2D=k2*D;
        { int b1=(k1D*chi_cut+255)/256; reshape_R_to_A<<<b1,256,0,rbstream>>>(ws.R1,ws.A1,k1,chi_cut,D); }
        { int b2=(k2D*chi_cut+255)/256; reshape_R_to_A<<<b2,256,0,rbstream>>>(ws.R2,ws.A2,k2,chi_cut,D); }
        sgemm(rocblas_operation_none,rocblas_operation_transpose,
              k1D,k2D,chi_cut,ws.A1,k1D,ws.A2,k2D,ws.RR4,k1D);

        // ── Step 6: Apply gate to RR4 ─────────────────────────────────
        upload_gate(G, D*D*D*D, d_G);
        { int tot=(k1D*k2D+255)/256;
          apply_gate_to_RR4<<<tot,256,D*D*D*D*sizeof(Scalar),rbstream>>>(
              d_G,ws.RR4,ws.oR4,k1,k2,D); }
        cks("RR4", ws.RR4, (size_t)k1D*k2D);
        cks("oR4", ws.oR4, (size_t)k1D*k2D);

        gt_tick(GateTiming::BOND);
        // ── Step 7: SVD of oR4 [k1D × k2D] in Scalar precision ──────────
        // SVD follows the Scalar type (sgesvd in float, dgesvd in double). At
        // large chi with Σλ²=1 over many channels, λ_min can fall below float32
        // relative precision — that is exactly what the double build is for
        // (dgesvd gives 15 digits → accurate Vidal messages → correct BP).
        int kfull=std::min(k1D,k2D);
        if (cks_on) fprintf(stderr,"[CKS] bond=%d pre-SVD k1D=%d k2D=%d kfull=%d U=%p Vt=%p oR4=%p svd_work=%p svd_info=%p\n",
            bond.id,k1D,k2D,kfull,(void*)ws.U,(void*)ws.Vt,(void*)ws.oR4,(void*)ws.svd_work,(void*)ws.svd_info);
        // Zero U and Vt — gesvd(outofplace) may leave unused entries stale.
        // Stale garbage from the previous gate feeds the reconstruction GEMM and
        // causes run-to-run non-determinism (and corruption at chi saturation).
        HIP_CHECK(hipMemsetAsync(ws.U,  0, (size_t)k1D*kfull*sizeof(Scalar), rbstream));
        HIP_CHECK(hipMemsetAsync(ws.Vt, 0, (size_t)kfull*k2D*sizeof(Scalar), rbstream));
        HIP_CHECK(hipMemset(ws.svd_info, 0, sizeof(int)));
        if (svd_mode == SvdMode::Jacobi) {
            // Jacobi SVD, tolerance = machine precision (abstol <= 0), V returned as V^T.
            RB_CHECK(sblas::gesvdj(handle,
                rocblas_svect_singular, rocblas_svect_singular,
                k1D, k2D, ws.oR4, k1D, (Scalar)0, ws.svdj_res, 100, ws.svdj_sweeps,
                ws.S, ws.U, k1D, ws.Vt, kfull, ws.svd_info));
        } else if (svd_mode == SvdMode::Gram64) {
            // Mixed precision: Gram matrix on the smaller side, in double.
            const double one = 1.0, zero = 0.0;
            { size_t n = (size_t)k1D * k2D; int b = (int)((n + 255) / 256);
              g64_to_double<<<b,256,0,rbstream>>>(ws.oR4, ws.g64_A, n); }
            const int n = kfull;
            if (k2D <= k1D) {   // G = A^T A [k2D x k2D]; V = eigenvectors; U = A V / sigma
                RB_CHECK(rocblas_dgemm(handle, rocblas_operation_transpose, rocblas_operation_none,
                    k2D, k2D, k1D, &one, ws.g64_A, k1D, ws.g64_A, k1D, &zero, ws.g64_G, k2D));
                RB_CHECK(rocsolver_dsyevd(handle, rocblas_evect_original, rocblas_fill_upper,
                    n, ws.g64_G, n, ws.g64_W, ws.g64_E, ws.svd_info));
                RB_CHECK(rocblas_dgemm(handle, rocblas_operation_none, rocblas_operation_none,
                    k1D, n, k2D, &one, ws.g64_A, k1D, ws.g64_G, n, &zero, ws.g64_X, k1D));
                { size_t t = (size_t)k1D * n; int b = (int)((t + 255) / 256);
                  g64_cols<<<b,256,0,rbstream>>>(ws.g64_X, k1D, ws.g64_W, ws.U, k1D, k1D, n, 1); }
                { size_t t = (size_t)k2D * n; int b = (int)((t + 255) / 256);
                  g64_rows<<<b,256,0,rbstream>>>(ws.g64_G, n, ws.g64_W, ws.Vt, kfull, k2D, n, 0); }
            } else {            // G = A A^T [k1D x k1D]; U = eigenvectors; V^T = (A^T U / sigma)^T
                RB_CHECK(rocblas_dgemm(handle, rocblas_operation_none, rocblas_operation_transpose,
                    k1D, k1D, k2D, &one, ws.g64_A, k1D, ws.g64_A, k1D, &zero, ws.g64_G, k1D));
                RB_CHECK(rocsolver_dsyevd(handle, rocblas_evect_original, rocblas_fill_upper,
                    n, ws.g64_G, n, ws.g64_W, ws.g64_E, ws.svd_info));
                RB_CHECK(rocblas_dgemm(handle, rocblas_operation_transpose, rocblas_operation_none,
                    k2D, n, k1D, &one, ws.g64_A, k1D, ws.g64_G, n, &zero, ws.g64_X, k2D));
                { size_t t = (size_t)k1D * n; int b = (int)((t + 255) / 256);
                  g64_cols<<<b,256,0,rbstream>>>(ws.g64_G, n, ws.g64_W, ws.U, k1D, k1D, n, 0); }
                { size_t t = (size_t)k2D * n; int b = (int)((t + 255) / 256);
                  g64_rows<<<b,256,0,rbstream>>>(ws.g64_X, k2D, ws.g64_W, ws.Vt, kfull, k2D, n, 1); }
            }
            { int b = (n + 255) / 256; g64_sigma<<<b,256,0,rbstream>>>(ws.g64_W, ws.S, n); }
        } else {
            RB_CHECK(sblas::gesvd(handle,
                rocblas_svect_singular, rocblas_svect_singular,
                k1D, k2D, ws.oR4, k1D, ws.S, ws.U, k1D, ws.Vt, kfull,
                ws.svd_work, rocblas_outofplace, ws.svd_info));
        }
        HIP_CHECK(hipStreamSynchronize(rbstream));
        if (cks_on) fprintf(stderr,"[CKS] bond=%d post-SVD-sync OK\n", bond.id);

        // D2H singular values to determine new_chi (data-dependent truncation rank)
        std::vector<Scalar> hS(kfull);
        HIP_CHECK(hipMemcpy(hS.data(),ws.S,(size_t)kfull*sizeof(Scalar),hipMemcpyDeviceToHost));
        if (cks_on) fprintf(stderr,"[CKS] bond=%d post-D2H-S new_chi-loop starting kfull=%d\n", bond.id, kfull);
        Scalar smax=hS.empty()?1.f:hS[0];
        int new_chi=0;
        for(int i=0;i<kfull;i++){
            if(hS[i]<cutoff*smax||i>=chi_max) break;
            new_chi++;
        }
        if(new_chi==0) new_chi=1;

        // Diagnostic: dump SVD spectrum for bonds touching center site 13
        // (bonds 32, 33, 34: sites 13↔48, 13↔49, 13↔50).
        // Enable with SVD_DEBUG=1 env var.
        static bool SVD_DBG = (getenv("SVD_DEBUG") != nullptr);
        if (SVD_DBG && (bond.id==32||bond.id==33||bond.id==34)) {
            Scalar snorm2=0; for(int i=0;i<new_chi;i++) snorm2+=hS[i]*hS[i];
            Scalar snorm=(snorm2>0)?std::sqrt(snorm2):1;
            fprintf(stderr,"[SVD] bond=%d sites=%d↔%d  kfull=%d new_chi=%d "
                    "smax=%.6g  s[0]=%.6g s[new_chi-1]=%.6g "
                    "s[new_chi]=%.6g (first skip)  snorm=%.6g  "
                    "ratio_skip=%.4g\n",
                    bond.id, bond.site_a, bond.site_b,
                    kfull, new_chi,
                    (double)smax,
                    kfull>0?(double)hS[0]:0.0,
                    new_chi>0?(double)hS[new_chi-1]:0.0,
                    new_chi<kfull?(double)hS[new_chi]:0.0,
                    (double)snorm,
                    new_chi<kfull&&smax>0?(double)hS[new_chi]/(double)smax:0.0);
            // Full spectrum (first 20 + last 5)
            int show = std::min(kfull, 20);
            fprintf(stderr,"[SVD]   spectrum[0..%d]: ", show-1);
            for(int i=0;i<show;i++) fprintf(stderr,"%.4g ", (double)hS[i]);
            if(kfull>show) {
                fprintf(stderr,"... ");
                int tail=std::min(5,kfull-show);
                for(int i=kfull-tail;i<kfull;i++) fprintf(stderr,"%.4g ",(double)hS[i]);
            }
            fprintf(stderr,"\n");
        }

        // Diagnostic: SVD_DEBUG_BONDS=171,172 dumps the spectrum around the
        // truncation point for the listed bond ids (one line per gate on that bond).
        static const std::vector<int> SVD_DBG_BONDS = gate_dbg_bond_list("SVD_DEBUG_BONDS");
        if (!SVD_DBG_BONDS.empty() &&
            std::find(SVD_DBG_BONDS.begin(), SVD_DBG_BONDS.end(), bond.id) != SVD_DBG_BONDS.end()) {
            int dev = -1; hipGetDevice(&dev);
            fprintf(stderr, "[SVDB] dev=%d bond=%d sites=%d-%d kfull=%d new_chi=%d smax=%.7e  s/smax[new_chi-3..new_chi+2]:",
                    dev, bond.id, bond.site_a, bond.site_b, kfull, new_chi, (double)smax);
            for (int i = new_chi-3; i <= new_chi+2; i++)
                if (i >= 0 && i < kfull) fprintf(stderr, " [%d]%.7e", i, (double)(hS[i]/smax));
            fprintf(stderr, "\n");
        }

        // NV_GATE_LOG=1: one line per gate with the weight its truncation discards
        // (fraction of the sum of the squared singular values), for locating a bad gate.
        static const bool nv_gate_log = getenv("NV_GATE_LOG") != nullptr;
        if (nv_gate_log) {
            double tw = 0.0, kw = 0.0;
            for (int i = 0; i < kfull; i++)   tw += (double)hS[i] * hS[i];
            for (int i = 0; i < new_chi; i++) kw += (double)hS[i] * hS[i];
            printf("GATE bond %d sites %d %d kfull %d new_chi %d discarded %.6e smax %.6e smin_kept %.6e\n",
                   bond.id, bond.site_a, bond.site_b, kfull, new_chi, tw > 0 ? (tw - kw) / tw : 0.0,
                   (double)hS[0], (double)hS[new_chi > 0 ? new_chi - 1 : 0]);
        }

        // ── SVD quality metrics ───────────────────────────────────────
        if(lm) {
            // Truncation error: discarded weight fraction (normalized by total)
            float total_w = 0.f, kept_w = 0.f;
            for(int i=0;i<kfull;i++) total_w += hS[i]*hS[i];
            for(int i=0;i<new_chi;i++) kept_w  += hS[i]*hS[i];
            float err = (total_w > 0.f) ? (total_w - kept_w) / total_w : 0.f;
            lm->gate_err = std::max(lm->gate_err, err);

            // Bond entanglement entropy S_e = -Σ p_i log p_i, normalized by log(chi_max)
            float Se = 0.f;
            if(kept_w > 0.f){
                for(int i=0;i<new_chi;i++){
                    float p = (hS[i]*hS[i]) / kept_w;
                    if(p > 1e-12f) Se -= p * std::log(p);
                }
            }
            float logchi = (chi_max > 1) ? std::log((float)chi_max) : 1.f;
            lm->Se_over_logchi = std::max(lm->Se_over_logchi, Se / logchi);

            // Singular value gap: σ_{new_chi} / σ_{new_chi-1} (ratio at cut edge)
            if(new_chi < kfull && new_chi > 0 && hS[new_chi-1] > 0)
                lm->gap = std::min(lm->gap, (float)(hS[new_chi] / hS[new_chi-1]));

            lm->n_gates++;
        }

        // Vidal gauge normalization: enforce Σ λ²=1 over kept singular values.
        // Prevents float32 overflow at large chi; physics preserved because
        // autocorrelation_with_bp computes num/den and the scale cancels.
        // Normalize over the FULL spectrum (all kfull singular values), not just
        // the kept new_chi channels. This keeps snorm honest: lam[k]=hS[k]/snorm
        // satisfies Σlam²_kept < 1, preventing gauge inflation at chi saturation.
        // When chi is unsaturated kfull≈new_chi and the result is identical to
        // the old kept-only sum. At saturation (new_chi=chi_max << kfull) the old
        // sum gave snorm_kept > 1 → inflated messages → absorb_env inflated ψ →
        // SVD produced smax > 1 (physically impossible) → exponential blowup.
        // Sum smallest→largest for better float32 precision.
        Scalar snorm2=0;
        for(int i=kfull-1;i>=0;i--) snorm2+=hS[i]*hS[i];
        Scalar snorm=(snorm2>0)?std::sqrt(snorm2):(Scalar)1;
        Scalar inv_snorm=(Scalar)1/snorm;

        gt_tick(GateTiming::SVD);
        // ── Step 8: Reconstruct tensors via GPU kernels + GEMM ────────
        // build_M_from_U:  ws.U[k1D×kfull]  → ws.A1[k1×new_chi*D]
        // build_M_from_Vt: ws.Vt[kfull×k2D] → ws.A2[k2×new_chi*D]
        // M[r + k*(c + new_chi*d)] = src * sqrt(S[c]*inv_snorm)
        // Then GEMM: cv = Q[m×k] × M[k×new_chi*D]
        { int tot=(k1*new_chi*D+255)/256;
          build_M_from_U<<<tot,256,0,rbstream>>>(
              ws.U,ws.S,ws.A1,k1,k1D,new_chi,D,inv_snorm); }
        { int tot=(k2*new_chi*D+255)/256;
          build_M_from_Vt<<<tot,256,0,rbstream>>>(
              ws.Vt,ws.S,ws.A2,k2,kfull,new_chi,D,inv_snorm); }
        sgemm(rocblas_operation_none,rocblas_operation_none,
              m1,new_chi*D,k1,ws.Q1,m1,ws.A1,k1,ws.cv1,m1);
        sgemm(rocblas_operation_none,rocblas_operation_none,
              m2,new_chi*D,k2,ws.Q2,m2,ws.A2,k2,ws.cv2,m2);

        gt_tick(GateTiming::RECON);
        if (cks_on) {
            HIP_CHECK(hipStreamSynchronize(rbstream));
            fprintf(stderr,"[CKS] bond=%d post-GEMM new_chi=%d m1=%d m2=%d\n",bond.id,new_chi,m1,m2);
        }
        // ── Step 9: inverse permute to canonical layout ───────────────
        // cv is in permuted layout [env_permuted..., new_chi, D].
        // Restore canonical [UP,DOWN,LEFT,RIGHT order..., D] so that
        // deabsorb_env (which uses canonical direction order) works correctly.
        inverse_permute_cut(ws.cv1, ws.Q1, sv1, cd1, new_chi, grid);
        inverse_permute_cut(ws.cv2, ws.Q2, sv2, cd2, new_chi, grid);
        if (cks_on) fprintf(stderr,"[CKS] bond=%d post-inv-permute\n", bond.id);

        // ── Step 9b: deabsorb inv_sqrt envs ──────────────────────────
        // Recompute pseudo_sqrt per site immediately before its deabsorb so
        // ws.inv_sqrt_env_v slots hold the correct site's values.
        for(int d=0;d<MAX_DEGREE;d++){
            if(sv1.bond_id[d]<0||d==cd1) continue;
            int li=sv1.bond_local[d];
            const Bond& eb=grid.bonds[sv1.bond_id[d]];
            int chi = frozen_chi[eb.id];
            int msg_idx = eb.msg_incoming(sv1.id);
            if(env_messages_v && (*env_messages_v)[msg_idx]) {
                int blocks=(chi+255)/256;
                diag_sqrt_vectors<<<blocks,256,0,rbstream>>>(
                    (*env_messages_v)[msg_idx],
                    ws.sqrt_env_v[li], ws.inv_sqrt_env_v[li], chi, cutoff, cutoff);
            } else {
                if (gate_full_) full_sqrt(env_messages[msg_idx], chi, li, PSEUDO_SQRT_CUT);
                            else pseudo_sqrt(env_messages[msg_idx], chi, ws,
                            ws.sqrt_env_v[li], ws.inv_sqrt_env_v[li], cutoff, cutoff);
            }
        }
        deabsorb_env(ws.cv1,sv1,grid,ws,cd1,new_chi,frozen_chi,ws.Q1);
        if (cks_on) fprintf(stderr,"[CKS] bond=%d post-deabsorb-sv1\n", bond.id);

        for(int d=0;d<MAX_DEGREE;d++){
            if(sv2.bond_id[d]<0||d==cd2) continue;
            int li=sv2.bond_local[d];
            const Bond& eb=grid.bonds[sv2.bond_id[d]];
            int chi = frozen_chi[eb.id];
            int msg_idx = eb.msg_incoming(sv2.id);
            if(env_messages_v && (*env_messages_v)[msg_idx]) {
                int blocks=(chi+255)/256;
                diag_sqrt_vectors<<<blocks,256,0,rbstream>>>(
                    (*env_messages_v)[msg_idx],
                    ws.sqrt_env_v[li], ws.inv_sqrt_env_v[li], chi, cutoff, cutoff);
            } else {
                if (gate_full_) full_sqrt(env_messages[msg_idx], chi, li, PSEUDO_SQRT_CUT);
                            else pseudo_sqrt(env_messages[msg_idx], chi, ws,
                            ws.sqrt_env_v[li], ws.inv_sqrt_env_v[li], cutoff, cutoff);
            }
        }
        deabsorb_env(ws.cv2,sv2,grid,ws,cd2,new_chi,frozen_chi,ws.Q2);
        if (cks_on) fprintf(stderr,"[CKS] bond=%d post-deabsorb-sv2\n", bond.id);

        gt_tick(GateTiming::UNPERM);
        // ── Step 10: copy back to psi ─────────────────────────────────
        // The copies below are blocking calls outside the stream: wait for the gate's stream first.
        HIP_CHECK(hipStreamSynchronize(rbstream));
        // Shape is now canonical [chi_UP,...,new_chi_at_cut,...,D]
        int tot1=new_chi*D;
        for(int d=0;d<MAX_DEGREE;d++)
            if(sv1.bond_id[d]>=0&&d!=cd1)
                tot1*=grid.bonds[sv1.bond_id[d]].chi;
        int tot2=new_chi*D;
        for(int d=0;d<MAX_DEGREE;d++)
            if(sv2.bond_id[d]>=0&&d!=cd2)
                tot2*=grid.bonds[sv2.bond_id[d]].chi;
        HIP_CHECK(hipMemcpy(psi_v1,ws.cv1,(size_t)tot1*sizeof(Scalar),hipMemcpyDeviceToDevice));
        HIP_CHECK(hipMemcpy(psi_v2,ws.cv2,(size_t)tot2*sizeof(Scalar),hipMemcpyDeviceToDevice));

        // ── Step 11: update bond.chi and messages ────────────────────
        // Store Vidal-normalized singular values (λ_i / snorm so Σ λ²=1).
        bond.chi=new_chi;
        std::vector<Scalar> msg((size_t)new_chi*new_chi,0.f);
        std::vector<Scalar> msg_v(new_chi);
        for(int i=0;i<new_chi;i++){
            Scalar lam = std::max(hS[i]/snorm,(Scalar)0);
            msg[i+i*new_chi] = lam;
            msg_v[i]         = lam;
        }
        HIP_CHECK(hipMemcpy(out_messages[bond.msg_from_a()],msg.data(),
                            (size_t)new_chi*new_chi*sizeof(Scalar),hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(out_messages[bond.msg_from_b()],msg.data(),
                            (size_t)new_chi*new_chi*sizeof(Scalar),hipMemcpyHostToDevice));
        // Also write chi-vector if provided
        if(out_messages_v){
            HIP_CHECK(hipMemcpy((*out_messages_v)[bond.msg_from_a()],msg_v.data(),
                                (size_t)new_chi*sizeof(Scalar),hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy((*out_messages_v)[bond.msg_from_b()],msg_v.data(),
                                (size_t)new_chi*sizeof(Scalar),hipMemcpyHostToDevice));
        }
        if (gt.on) {
            gt_tick(GateTiming::STORE);
            std::lock_guard<std::mutex> lk(gt.mu);
            for (int i = 0; i < GateTiming::NPH; i++) gt.acc[i] += gt_loc[i];
            gt.gates++;
        }
    }

    /* ── convenience overload ────────────────────────────────────────── */
    void apply_binary_gate(Scalar* psi_v1, Scalar* psi_v2,
                           const Gate& gate, Grid& grid,
                           std::vector<Scalar*>& messages,
                           const float* G, Workspace& ws,
                           int chi_max, Scalar cutoff=1e-10f)
    {
        std::vector<int> cur_chi(grid.n_bonds);
        for(auto& b:grid.bonds) cur_chi[b.id]=b.chi;
        apply_binary_gate(psi_v1,psi_v2,gate,grid,
                          messages,messages,cur_chi,
                          G,ws,chi_max,cutoff);
    }
};
