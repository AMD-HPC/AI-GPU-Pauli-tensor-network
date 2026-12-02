// QR of the site tensor at the gate's shape (chi^3 x 4chi), FP32 input, one card.
//   householder : sgeqrf + sorgqr (what the gate uses today)
//   cholqr32    : G = A^T A (sgemm), spotrf, Q = A R^-1 (strsm), all in float
//   cholqr64    : G in double (A converted, dgemm, dpotrf), R back to float, Q = A R^-1 (strsm, float)
//   cholqr64x2  : cholqr64 applied twice (CholeskyQR2): Q1 R1 = A, Q R2 = Q1, R = R2 R1
// Reported: time, orthogonality max|Q^T Q - I|, residual max|A - Q R| / max|A|.
//   hipcc -O3 -o qr_alternatives_bench qr_alternatives_bench.cpp -lrocblas -lrocsolver
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
static double now() { using namespace std::chrono; return duration<double>(steady_clock::now().time_since_epoch()).count(); }
static void wait(void* p) { float probe; hipMemcpy(&probe, p, 4, hipMemcpyDeviceToHost); hipDeviceSynchronize(); }
__global__ void to_double(const float* a, double* d, size_t n) { size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) d[i] = a[i]; }
__global__ void to_float_upper(const double* g, float* r, int n) {   // upper triangle of the Cholesky factor, rest zero
    int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= n * n) return;
    int i = idx % n, j = idx / n; r[idx] = (i <= j) ? (float)g[idx] : 0.f;
}
__global__ void add_diag_f(float* g, int n, float v) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) g[i + (size_t)n * i] += v; }
__global__ void add_diag_d(double* g, int n, double v) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) g[i + (size_t)n * i] += v; }
__global__ void zero_lower(float* r, int n) { int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= n * n) return; int i = idx % n, j = idx / n; if (i > j) r[idx] = 0.f; }

struct Buf { float *A, *Q, *R, *R2, *T, *tau; double *Ad, *Gd; int* info; };
static rocblas_handle h;

// reg: value added to the diagonal of the Gram matrix before the Cholesky factorization
// (the gate uses CHOL_DIAG_REG = 1e-8 in the precision of the Gram matrix).
static int cholqr(const float* A, float* Q, float* R, int m, int n, Buf& b, bool dbl, double reg = 1e-8) {
    const float one = 1.f, zero = 0.f; const double oned = 1.0, zerod = 0.0; int inf = 0;
    if (dbl) {
        size_t tot = (size_t)m * n; to_double<<<(unsigned)((tot + 255) / 256), 256>>>(A, b.Ad, tot);
        rocblas_dgemm(h, rocblas_operation_transpose, rocblas_operation_none, n, n, m, &oned, b.Ad, m, b.Ad, m, &zerod, b.Gd, n);
        if (reg > 0) add_diag_d<<<(n + 255) / 256, 256>>>(b.Gd, n, reg);
        rocsolver_dpotrf(h, rocblas_fill_upper, n, b.Gd, n, b.info);
        to_float_upper<<<(n * n + 255) / 256, 256>>>(b.Gd, R, n);
    } else {
        rocblas_sgemm(h, rocblas_operation_transpose, rocblas_operation_none, n, n, m, &one, A, m, A, m, &zero, R, n);
        if (reg > 0) add_diag_f<<<(n + 255) / 256, 256>>>(R, n, (float)reg);
        rocsolver_spotrf(h, rocblas_fill_upper, n, R, n, b.info);
        zero_lower<<<(n * n + 255) / 256, 256>>>(R, n);
    }
    hipMemcpy(&inf, b.info, sizeof(int), hipMemcpyDeviceToHost);
    hipMemcpy(Q, A, (size_t)m * n * 4, hipMemcpyDeviceToDevice);
    rocblas_strsm(h, rocblas_side_right, rocblas_fill_upper, rocblas_operation_none, rocblas_diagonal_non_unit, m, n, &one, R, n, Q, m);
    return inf;
}
static void quality(const float* A, const float* Q, const float* R, int m, int n, Buf& b, double amax, double& orth, double& res) {
    const float one = 1.f, zero = 0.f, mone = -1.f;
    rocblas_sgemm(h, rocblas_operation_transpose, rocblas_operation_none, n, n, m, &one, Q, m, Q, m, &zero, b.T, n);
    std::vector<float> g((size_t)n * n); hipMemcpy(g.data(), b.T, (size_t)n * n * 4, hipMemcpyDeviceToHost);
    orth = 0; for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) orth = std::max(orth, (double)std::abs(g[i + (size_t)n * j] - (i == j ? 1.f : 0.f)));
    // residual on a sample of rows: QR - A for the first 512 rows
    int ms = std::min(m, 512);
    std::vector<float> q((size_t)ms * n), r((size_t)n * n), a((size_t)ms * n);
    for (int j = 0; j < n; j++) { hipMemcpy(&q[(size_t)ms * j], Q + (size_t)m * j, ms * 4, hipMemcpyDeviceToHost); hipMemcpy(&a[(size_t)ms * j], A + (size_t)m * j, ms * 4, hipMemcpyDeviceToHost); }
    hipMemcpy(r.data(), R, (size_t)n * n * 4, hipMemcpyDeviceToHost);
    res = 0;
    for (int j = 0; j < n; j++) for (int i = 0; i < ms; i++) { double x = 0; for (int l = 0; l <= j; l++) x += (double)q[i + (size_t)ms * l] * r[l + (size_t)n * j]; res = std::max(res, std::abs(x - a[i + (size_t)ms * j])); }
    res /= amax; (void)mone;
}
int main(int argc, char** argv) {
    rocblas_create_handle(&h);
    double decades = argc > 1 ? atof(argv[1]) : 3.0;   // spread of the column scales, in decades
    printf("column scales spread over %.1f decades\n", decades);
    for (int chi : {10, 20, 30, 40, 50, 60, 70}) {   // small chi included: Cholesky-QR only pays for large problems
        const int m = chi * chi * chi, n = 4 * chi;
        std::vector<float> ha((size_t)m * n); unsigned r = 11u + chi; double amax = 0;
        for (int j = 0; j < n; j++) { float sc = std::pow(10.0f, -(float)decades * j / n);
            for (int i = 0; i < m; i++) { r = r * 1664525u + 1013904223u; float v = sc * ((float)(r >> 8) / 16777216.0f - 0.5f); ha[(size_t)j * m + i] = v; amax = std::max(amax, (double)std::abs(v)); } }
        Buf b;
        hipMalloc(&b.A, (size_t)m * n * 4); hipMalloc(&b.Q, (size_t)m * n * 4); hipMalloc(&b.R, (size_t)n * n * 4); hipMalloc(&b.R2, (size_t)n * n * 4);
        hipMalloc(&b.T, (size_t)m * n * 4); hipMalloc(&b.tau, n * 4); hipMalloc(&b.Ad, (size_t)m * n * 8); hipMalloc(&b.Gd, (size_t)n * n * 8); hipMalloc(&b.info, sizeof(int));
        hipMemcpy(b.A, ha.data(), (size_t)m * n * 4, hipMemcpyHostToDevice);
        printf("chi=%d  site tensor %d x %d\n", chi, m, n);
        auto report = [&](const char* name, double t, int inf) { double o, e; quality(b.A, b.Q, b.R, m, n, b, amax, o, e);
            printf("  %-20s %8.4f s   orth %.1e   resid %.1e   info=%d\n", name, t, o, e, inf); };
        // householder: R = upper triangle of the factored matrix, Q from orgqr
        { double best = 1e30; for (int rep = 0; rep < 3; rep++) {
              hipMemcpy(b.Q, b.A, (size_t)m * n * 4, hipMemcpyDeviceToDevice); wait(b.Q); double t0 = now();
              rocsolver_sgeqrf(h, m, n, b.Q, m, b.tau);
              for (int j = 0; j < n; j++) hipMemcpy(b.R + (size_t)n * j, b.Q + (size_t)m * j, n * 4, hipMemcpyDeviceToDevice);
              zero_lower<<<(n * n + 255) / 256, 256>>>(b.R, n);
              rocsolver_sorgqr(h, m, n, n, b.Q, m, b.tau); wait(b.Q); double t = now() - t0; if (rep > 0) best = std::min(best, t); }
          report("householder", best, 0); }
        struct V { const char* name; bool dbl; double reg; };
        for (V v : {V{"cholqr32 reg=1e-8", false, 1e-8}, V{"cholqr32 reg=0", false, 0.0},
                    V{"cholqr64 reg=1e-8", true, 1e-8}, V{"cholqr64 reg=1e-14", true, 1e-14}, V{"cholqr64 reg=0", true, 0.0}}) {
            double best = 1e30; int inf = 0;
            for (int rep = 0; rep < 3; rep++) { wait(b.A); double t0 = now(); inf = cholqr(b.A, b.Q, b.R, m, n, b, v.dbl, v.reg); wait(b.Q); double t = now() - t0; if (rep > 0) best = std::min(best, t); }
            report(v.name, best, inf);   // info > 0: the Cholesky factorization failed (the gate would fall back to Householder)
        }
        { double best = 1e30; int inf = 0; const float one = 1.f;
          for (int rep = 0; rep < 3; rep++) { wait(b.A); double t0 = now();
              inf = cholqr(b.A, b.T, b.R, m, n, b, true);            // Q1 in T, R1 in R
              inf |= cholqr(b.T, b.Q, b.R2, m, n, b, true);          // Q in Q, R2
              rocblas_strmm(h, rocblas_side_left, rocblas_fill_upper, rocblas_operation_none, rocblas_diagonal_non_unit, n, n, &one, b.R2, n, b.R, n, b.R, n);  // R = R2 R1
              wait(b.Q); double t = now() - t0; if (rep > 0) best = std::min(best, t); }
          report("cholqr64x2", best, inf); }
        hipFree(b.A); hipFree(b.Q); hipFree(b.R); hipFree(b.R2); hipFree(b.T); hipFree(b.tau); hipFree(b.Ad); hipFree(b.Gd); hipFree(b.info);
    }
    return 0;
}
