// FP32 GEMM rate of one card (rocBLAS sgemm), the roofline for our gate work.
//   hipcc -O3 -o sgemm_bench sgemm_bench.cpp -lrocblas ;  ROCR_VISIBLE_DEVICES=1 ./sgemm_bench
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <chrono>
#include <cstdio>
#include <vector>
#include <cmath>
static double now() { using namespace std::chrono; return duration<double>(high_resolution_clock::now().time_since_epoch()).count(); }
int main() {
    rocblas_handle h; rocblas_create_handle(&h);
    // square sizes, and the tall shapes of our gates: (chi^3 x 4chi) times (4chi x 4chi)
    struct Case { int m, n, k; const char* name; };
    std::vector<Case> cases = { {2048,2048,2048,"square 2048"}, {4096,4096,4096,"square 4096"}, {8192,8192,8192,"square 8192"},
                                {125000,200,200,"gate shape chi=50: (chi^3 x 4chi)(4chi x 4chi)"},
                                {216000,240,240,"gate shape chi=60"}, {343000,280,280,"gate shape chi=70"} };
    for (auto& c : cases) {
        size_t na = (size_t)c.m * c.k, nb = (size_t)c.k * c.n, nc = (size_t)c.m * c.n;
        float *A, *B, *C;
        if (hipMalloc(&A, na * 4) != hipSuccess || hipMalloc(&B, nb * 4) != hipSuccess || hipMalloc(&C, nc * 4) != hipSuccess) { printf("%s: alloc failed\n", c.name); continue; }
        std::vector<float> ha(na), hb(nb);
        unsigned r = 12345u;
        for (auto& v : ha) { r = r * 1664525u + 1013904223u; v = (float)(r >> 8) / 16777216.0f - 0.5f; }
        for (auto& v : hb) { r = r * 1664525u + 1013904223u; v = (float)(r >> 8) / 16777216.0f - 0.5f; }
        hipMemcpy(A, ha.data(), na * 4, hipMemcpyHostToDevice); hipMemcpy(B, hb.data(), nb * 4, hipMemcpyHostToDevice);
        float one = 1.f, zero = 0.f;
        rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, c.m, c.n, c.k, &one, A, c.m, B, c.k, &zero, C, c.m);  // warm-up
        hipDeviceSynchronize();
        int reps = 0; double t0 = now(), t1 = t0;
        while (t1 - t0 < 3.0) {
            rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, c.m, c.n, c.k, &one, A, c.m, B, c.k, &zero, C, c.m);
            float probe; hipMemcpy(&probe, C, 4, hipMemcpyDeviceToHost);  // blocks until the product is done
            hipDeviceSynchronize(); reps++; t1 = now();
        }
        double flops = 2.0 * c.m * c.n * c.k * reps;
        { std::vector<float> hc(8); hipMemcpy(hc.data(), C, 32, hipMemcpyDeviceToHost); double ref = 0; for (int j = 0; j < c.k; j++) ref += (double)ha[(size_t)j * c.m] * hb[j]; if (std::abs(hc[0] - ref) > 1e-3 * (std::abs(ref) + 1)) printf("  CHECK FAILED: C[0]=%g host=%g\n", hc[0], ref); }
        printf("%-50s m=%d n=%d k=%d  %8.1f GFLOPS  (%d reps, %.2f ms each)\n", c.name, c.m, c.n, c.k, flops / (t1 - t0) / 1e9, reps, 1e3 * (t1 - t0) / reps);
        hipFree(A); hipFree(B); hipFree(C);
    }
    rocblas_destroy_handle(h);
    return 0;
}
