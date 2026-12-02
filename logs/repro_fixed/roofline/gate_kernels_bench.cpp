// Rates of the kernels of one bond gate at the gate's own shapes (FP32), next to GEMM.
//   QR of the site tensor  : sgeqrf + sorgqr on (chi^3 x 4chi)
//   SVD of the bond matrix : sgesvd on (16chi x 16chi)
//   back-multiplication    : sgemm (chi^3 x 4chi)(4chi x 4chi)
//   hipcc -O3 -o gate_kernels_bench gate_kernels_bench.cpp -lrocblas -lrocsolver
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>
#include <chrono>
#include <cstdio>
#include <vector>
static double now() { using namespace std::chrono; return duration<double>(high_resolution_clock::now().time_since_epoch()).count(); }
static void fill(std::vector<float>& v, unsigned seed) { unsigned r = seed; for (auto& x : v) { r = r * 1664525u + 1013904223u; x = (float)(r >> 8) / 16777216.0f - 0.5f; } }
static void wait(float* p) { float probe; hipMemcpy(&probe, p, 4, hipMemcpyDeviceToHost); hipDeviceSynchronize(); }
int main(int argc, char** argv) {
    rocblas_handle h; rocblas_create_handle(&h);
    for (int chi : {40, 50, 60, 70}) {
        const int m = chi * chi * chi, n = 4 * chi, k = 16 * chi;
        std::vector<float> ha((size_t)m * n); fill(ha, 7u + chi);
        float *A, *Q, *tau, *C, *B;
        hipMalloc(&A, (size_t)m * n * 4); hipMalloc(&Q, (size_t)m * n * 4); hipMalloc(&tau, n * 4);
        hipMalloc(&C, (size_t)m * n * 4); hipMalloc(&B, (size_t)n * n * 4);
        hipMemcpy(A, ha.data(), (size_t)m * n * 4, hipMemcpyHostToDevice);
        hipMemcpy(B, ha.data(), (size_t)n * n * 4, hipMemcpyHostToDevice);
        const int reps = 3;
        double t_qr = 0, t_org = 0, t_mm = 0, t_svd = 0;
        for (int r = 0; r <= reps; r++) {            // r = 0 is a warm-up
            hipMemcpy(Q, A, (size_t)m * n * 4, hipMemcpyDeviceToDevice); wait(Q);
            double t0 = now(); rocsolver_sgeqrf(h, m, n, Q, m, tau); wait(Q);
            double t1 = now(); rocsolver_sorgqr(h, m, n, n, Q, m, tau); wait(Q);
            double t2 = now();
            float one = 1.f, zero = 0.f;
            rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, m, n, n, &one, Q, m, B, n, &zero, C, m); wait(C);
            double t3 = now();
            if (r > 0) { t_qr += t1 - t0; t_org += t2 - t1; t_mm += t3 - t2; }
        }
        // SVD of a k x k matrix with singular vectors
        std::vector<float> hm((size_t)k * k); fill(hm, 99u + chi);
        float *M, *S, *U, *V, *E; int* info;
        hipMalloc(&M, (size_t)k * k * 4); hipMalloc(&S, k * 4); hipMalloc(&U, (size_t)k * k * 4);
        hipMalloc(&V, (size_t)k * k * 4); hipMalloc(&E, k * 4); hipMalloc(&info, sizeof(int));
        for (int r = 0; r <= reps; r++) {
            hipMemcpy(M, hm.data(), (size_t)k * k * 4, hipMemcpyHostToDevice);
            double t0 = now();
            rocsolver_sgesvd(h, rocblas_svect_singular, rocblas_svect_singular, k, k, M, k, S, U, k, V, k, E, rocblas_outofplace, info);
            wait(U);
            if (r > 0) t_svd += now() - t0;
        }
        t_qr /= reps; t_org /= reps; t_mm /= reps; t_svd /= reps;
        const double mm = m, nn = n, kk = k;
        const double f_qr = 2 * mm * nn * nn - 2.0 / 3 * nn * nn * nn;   // Householder QR
        const double f_org = 2 * mm * nn * nn - 2.0 / 3 * nn * nn * nn;  // form the thin Q
        const double f_mm = 2 * mm * nn * nn;
        const double f_svd = 22 * kk * kk * kk;                          // SVD with both sets of vectors (textbook count)
        printf("chi=%d  site tensor %d x %d, bond matrix %d x %d\n", chi, m, n, k, k);
        printf("  sgeqrf %8.3f s  %8.1f GFLOPS\n", t_qr, f_qr / t_qr / 1e9);
        printf("  sorgqr %8.3f s  %8.1f GFLOPS\n", t_org, f_org / t_org / 1e9);
        printf("  sgemm  %8.3f s  %8.1f GFLOPS\n", t_mm, f_mm / t_mm / 1e9);
        printf("  sgesvd %8.3f s  %8.1f GFLOPS\n", t_svd, f_svd / t_svd / 1e9);
        printf("  one bond gate = 2 QR + 2 formQ + 2 gemm + 1 SVD: %.3f s, %.2e flops, %.1f GFLOPS\n",
               2 * (t_qr + t_org + t_mm) + t_svd, 2 * (f_qr + f_org + f_mm) + f_svd, (2 * (f_qr + f_org + f_mm) + f_svd) / (2 * (t_qr + t_org + t_mm) + t_svd) / 1e9);
        hipFree(A); hipFree(Q); hipFree(tau); hipFree(C); hipFree(B); hipFree(M); hipFree(S); hipFree(U); hipFree(V); hipFree(E); hipFree(info);
    }
    rocblas_destroy_handle(h);
    return 0;
}
