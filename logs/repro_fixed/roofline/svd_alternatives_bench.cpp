// Alternatives to sgesvd for the bond matrix (16chi x 16chi), timing only, FP32, one card.
//   sgesvd   : what the gate uses today
//   sgesvdj  : Jacobi SVD
//   ssyevd   : eigen-decomposition of the Gram matrix A^T A (after one sgemm)
//   ssyevj   : Jacobi eigen-decomposition of the Gram matrix
//   hipcc -O3 -o svd_alternatives_bench svd_alternatives_bench.cpp -lrocblas -lrocsolver
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
static double now() { using namespace std::chrono; return duration<double>(high_resolution_clock::now().time_since_epoch()).count(); }
static void wait(void* p) { float probe; hipMemcpy(&probe, p, 4, hipMemcpyDeviceToHost); hipDeviceSynchronize(); }
int main() {
    rocblas_handle h; rocblas_create_handle(&h);
    for (int chi : {40, 50, 60, 70}) {
        const int k = 16 * chi;
        // test matrix with a decaying spectrum, like a bond matrix: A = U diag(s) V^T is costly to build,
        // so use random columns scaled geometrically (singular values spread over ~6 decades)
        std::vector<float> ha((size_t)k * k); unsigned r = 5u + chi;
        for (int j = 0; j < k; j++) { float sc = std::pow(10.0f, -6.0f * j / k);
            for (int i = 0; i < k; i++) { r = r * 1664525u + 1013904223u; ha[(size_t)j * k + i] = sc * ((float)(r >> 8) / 16777216.0f - 0.5f); } }
        float *A, *M, *S, *U, *V, *E, *G, *W; int* info;
        hipMalloc(&A, (size_t)k * k * 4); hipMalloc(&M, (size_t)k * k * 4); hipMalloc(&S, k * 4); hipMalloc(&U, (size_t)k * k * 4);
        hipMalloc(&V, (size_t)k * k * 4); hipMalloc(&E, k * 4); hipMalloc(&G, (size_t)k * k * 4); hipMalloc(&W, k * 4); hipMalloc(&info, sizeof(int));
        hipMemcpy(A, ha.data(), (size_t)k * k * 4, hipMemcpyHostToDevice);
        auto timeit = [&](const char* name, auto fn) {
            double best = 1e30; int inf = 0;
            for (int rep = 0; rep < 3; rep++) {
                hipMemcpy(M, A, (size_t)k * k * 4, hipMemcpyDeviceToDevice); wait(M);
                double t0 = now(); fn(); wait(S); double t = now() - t0; if (rep > 0 && t < best) best = t;
            }
            hipMemcpy(&inf, info, sizeof(int), hipMemcpyDeviceToHost);
            std::vector<float> hs(3); hipMemcpy(hs.data(), S, 12, hipMemcpyDeviceToHost);
            printf("  %-8s %7.3f s   info=%d  first values %.5f %.5f %.5f\n", name, best, inf, hs[0], hs[1], hs[2]);
        };
        printf("chi=%d  bond matrix %d x %d\n", chi, k, k);
        timeit("sgesvd", [&] { rocsolver_sgesvd(h, rocblas_svect_singular, rocblas_svect_singular, k, k, M, k, S, U, k, V, k, E, rocblas_outofplace, info); });
        timeit("sgesvdj", [&] { float res; int sweeps; float* dres; int* dsw; hipMalloc(&dres, 4); hipMalloc(&dsw, sizeof(int));
            rocsolver_sgesvdj(h, rocblas_svect_singular, rocblas_svect_singular, k, k, M, k, 1e-6f, dres, 100, dsw, S, U, k, V, k, info); wait(S); hipFree(dres); hipFree(dsw); (void)res; (void)sweeps; });
        timeit("ssyevd", [&] { float one = 1.f, zero = 0.f;
            rocblas_sgemm(h, rocblas_operation_transpose, rocblas_operation_none, k, k, k, &one, M, k, M, k, &zero, G, k);
            rocsolver_ssyevd(h, rocblas_evect_original, rocblas_fill_upper, k, G, k, S, E, info); });
        timeit("ssyevj", [&] { float one = 1.f, zero = 0.f; float* dres; int* dsw; hipMalloc(&dres, 4); hipMalloc(&dsw, sizeof(int));
            rocblas_sgemm(h, rocblas_operation_transpose, rocblas_operation_none, k, k, k, &one, M, k, M, k, &zero, G, k);
            rocsolver_ssyevj(h, rocblas_esort_ascending, rocblas_evect_original, rocblas_fill_upper, k, G, k, 1e-6f, dres, 100, dsw, S, info); wait(S); hipFree(dres); hipFree(dsw); });
        hipFree(A); hipFree(M); hipFree(S); hipFree(U); hipFree(V); hipFree(E); hipFree(G); hipFree(W); hipFree(info);
    }
    rocblas_destroy_handle(h);
    return 0;
}
