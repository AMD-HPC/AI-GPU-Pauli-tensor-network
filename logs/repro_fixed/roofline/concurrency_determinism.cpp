// Do the library routines of a gate give bit-identical results when two streams of one
// process run them at the same time?  (Paolo, 2026-12-03: the run-to-run differences of the
// colour streams look like a reduction done in a different order.)
//
// For each routine: a reference result from one thread alone; then T threads, each with its
// own stream and rocBLAS handle and its own buffers, repeat the routine R times on the same
// input while the others do the same; every result is compared bit for bit with the reference.
//   hipcc -O3 -o concurrency_determinism concurrency_determinism.cpp -lrocblas -lrocsolver -lpthread
//   ./concurrency_determinism [chi=40] [threads=2] [reps=40]
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

__global__ void to_double(const float* a, double* d, size_t n) { size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) d[i] = a[i]; }

struct Ctx {            // everything one stream needs for itself
    hipStream_t st; rocblas_handle h;
    float *A, *Q, *R, *C; double *Ad, *Gd, *Kd, *Wd, *Ed, *Xd; int* info;
    int m, n, k;
    void init(int m_, int n_, int k_, const std::vector<float>& ha, const std::vector<double>& hk) {
        m = m_; n = n_; k = k_;
        hipStreamCreate(&st); rocblas_create_handle(&h); rocblas_set_stream(h, st);
        hipMalloc(&A, (size_t)m * n * 4); hipMalloc(&Q, (size_t)m * n * 4); hipMalloc(&R, (size_t)n * n * 4); hipMalloc(&C, (size_t)m * n * 4);
        hipMalloc(&Ad, (size_t)m * n * 8); hipMalloc(&Gd, (size_t)n * n * 8);
        hipMalloc(&Kd, (size_t)k * k * 8); hipMalloc(&Wd, k * 8); hipMalloc(&Ed, k * 8); hipMalloc(&Xd, (size_t)k * k * 8); hipMalloc(&info, sizeof(int));
        hipMemcpy(A, ha.data(), (size_t)m * n * 4, hipMemcpyHostToDevice);
        hipMemcpy(Xd, hk.data(), (size_t)k * k * 8, hipMemcpyHostToDevice);   // symmetric k x k input for the eigen-solver
        size_t tot = (size_t)m * n; to_double<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(A, Ad, tot); hipStreamSynchronize(st);
        // R: a well-conditioned upper-triangular matrix for the triangular solve
        std::vector<float> hr((size_t)n * n, 0.f);
        for (int j = 0; j < n; j++) for (int i = 0; i <= j; i++) hr[i + (size_t)n * j] = (i == j) ? 2.0f + 0.001f * j : 0.3f / (1 + j - i);
        hipMemcpy(R, hr.data(), (size_t)n * n * 4, hipMemcpyHostToDevice);
    }
};

struct Routine { std::string name; std::function<void(Ctx&)> run; std::function<void(Ctx&, std::vector<char>&)> fetch; };

int main(int argc, char** argv) {
    int chi = argc > 1 ? atoi(argv[1]) : 40, T = argc > 2 ? atoi(argv[2]) : 2, reps = argc > 3 ? atoi(argv[3]) : 40;
    const int m = chi * chi * chi, n = 4 * chi, k = 16 * chi;
    std::vector<float> ha((size_t)m * n); unsigned r = 17u;
    for (int j = 0; j < n; j++) { float sc = std::pow(10.0f, -3.0f * j / n);
        for (int i = 0; i < m; i++) { r = r * 1664525u + 1013904223u; ha[(size_t)j * m + i] = sc * ((float)(r >> 8) / 16777216.0f - 0.5f); } }
    std::vector<double> hk((size_t)k * k);
    for (int j = 0; j < k; j++) for (int i = 0; i <= j; i++) { r = r * 1664525u + 1013904223u; double v = ((double)(r >> 8) / 16777216.0 - 0.5) * std::pow(10.0, -6.0 * (i + j) / (2.0 * k)); hk[i + (size_t)k * j] = v; hk[j + (size_t)k * i] = v; }

    std::vector<Ctx> ctx(T + 1);                       // ctx[T] is the reference context
    for (auto& c : ctx) c.init(m, n, k, ha, hk);
    const float one = 1.f, zero = 0.f; const double oned = 1.0, zerod = 0.0;
    auto bytes = [](void* dev, size_t nbytes, std::vector<char>& out) { out.resize(nbytes); hipMemcpy(out.data(), dev, nbytes, hipMemcpyDeviceToHost); };

    std::vector<Routine> rs = {
        {"sgemm  (chi^3 x 4chi)(4chi x 4chi)", [&](Ctx& c) { rocblas_sgemm(c.h, rocblas_operation_none, rocblas_operation_none, c.m, c.n, c.n, &one, c.A, c.m, c.R, c.n, &zero, c.C, c.m); hipStreamSynchronize(c.st); },
                                              [&](Ctx& c, std::vector<char>& o) { bytes(c.C, (size_t)c.m * c.n * 4, o); }},
        {"dgemm  Gram A^T A (double)",          [&](Ctx& c) { rocblas_dgemm(c.h, rocblas_operation_transpose, rocblas_operation_none, c.n, c.n, c.m, &oned, c.Ad, c.m, c.Ad, c.m, &zerod, c.Gd, c.n); hipStreamSynchronize(c.st); },
                                              [&](Ctx& c, std::vector<char>& o) { bytes(c.Gd, (size_t)c.n * c.n * 8, o); }},
        {"dpotrf of the Gram matrix",           [&](Ctx& c) { rocblas_dgemm(c.h, rocblas_operation_transpose, rocblas_operation_none, c.n, c.n, c.m, &oned, c.Ad, c.m, c.Ad, c.m, &zerod, c.Gd, c.n);
                                                              rocsolver_dpotrf(c.h, rocblas_fill_upper, c.n, c.Gd, c.n, c.info); hipStreamSynchronize(c.st); },
                                              [&](Ctx& c, std::vector<char>& o) { bytes(c.Gd, (size_t)c.n * c.n * 8, o); }},
        {"strsm  Q = A R^-1 (float)",           [&](Ctx& c) { hipMemcpyAsync(c.Q, c.A, (size_t)c.m * c.n * 4, hipMemcpyDeviceToDevice, c.st);
                                                              rocblas_strsm(c.h, rocblas_side_right, rocblas_fill_upper, rocblas_operation_none, rocblas_diagonal_non_unit, c.m, c.n, &one, c.R, c.n, c.Q, c.m); hipStreamSynchronize(c.st); },
                                              [&](Ctx& c, std::vector<char>& o) { bytes(c.Q, (size_t)c.m * c.n * 4, o); }},
        {"dsyevd (16chi x 16chi, double)",      [&](Ctx& c) { hipMemcpyAsync(c.Kd, c.Xd, (size_t)c.k * c.k * 8, hipMemcpyDeviceToDevice, c.st);
                                                              rocsolver_dsyevd(c.h, rocblas_evect_original, rocblas_fill_upper, c.k, c.Kd, c.k, c.Wd, c.Ed, c.info); hipStreamSynchronize(c.st); },
                                              [&](Ctx& c, std::vector<char>& o) { std::vector<char> a, b; bytes(c.Kd, (size_t)c.k * c.k * 8, a); bytes(c.Wd, (size_t)c.k * 8, b); o = a; o.insert(o.end(), b.begin(), b.end()); }},
        {"dgemm  (16chi x 16chi)^2 (double)",   [&](Ctx& c) { rocblas_dgemm(c.h, rocblas_operation_none, rocblas_operation_none, c.k, c.k, c.k, &oned, c.Xd, c.k, c.Xd, c.k, &zerod, c.Kd, c.k); hipStreamSynchronize(c.st); },
                                              [&](Ctx& c, std::vector<char>& o) { bytes(c.Kd, (size_t)c.k * c.k * 8, o); }},
    };
    printf("chi=%d: site tensor %d x %d, bond matrix %d x %d; %d threads, %d repetitions each\n", chi, m, n, k, k, T, reps);
    for (auto& rt : rs) {
        std::vector<char> ref, again;
        rt.run(ctx[T]); rt.fetch(ctx[T], ref);
        rt.run(ctx[T]); rt.fetch(ctx[T], again);
        bool alone_ok = (ref == again);
        std::atomic<int> bad(0); std::atomic<long> worst_idx(-1);
        std::vector<std::thread> th;
        for (int t = 0; t < T; t++) th.emplace_back([&, t]() {
            std::vector<char> out;
            for (int i = 0; i < reps; i++) { rt.run(ctx[t]); rt.fetch(ctx[t], out); if (out != ref) bad++; }
        });
        for (auto& x : th) x.join();
        printf("  %-38s alone twice: %s   concurrent: %d of %d results differ from the reference\n", rt.name.c_str(), alone_ok ? "identical" : "DIFFERENT", bad.load(), T * reps);
        fflush(stdout);
    }
    return 0;
}
