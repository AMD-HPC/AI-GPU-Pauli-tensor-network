// Which matrix does rocsolver_sgesvdj return in V: V or V^T ?  (rectangular test, host check)
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>
#include <cmath>
#include <cstdio>
#include <vector>
int main() {
    rocblas_handle h; rocblas_create_handle(&h);
    for (auto mn : {std::pair<int,int>{6, 4}, {4, 6}, {5, 5}}) {
        int m = mn.first, n = mn.second, k = std::min(m, n);
        std::vector<float> a(m * n); unsigned r = 3u;
        for (auto& x : a) { r = r * 1664525u + 1013904223u; x = (float)(r >> 8) / 16777216.0f - 0.5f; }
        float *A, *S, *U, *V, *res; int *sw, *info;
        hipMalloc(&A, m * n * 4); hipMalloc(&S, k * 4); hipMalloc(&U, m * k * 4); hipMalloc(&V, k * n * 4 + n * n * 4);
        hipMalloc(&res, 4); hipMalloc(&sw, sizeof(int)); hipMalloc(&info, sizeof(int));
        hipMemcpy(A, a.data(), m * n * 4, hipMemcpyHostToDevice);
        // ldv = k : if V is returned as V^T it is k x n; if as V it is n x k (then ldv must be n)
        for (int ldv : {k, n}) {
            hipMemcpy(A, a.data(), m * n * 4, hipMemcpyHostToDevice);
            rocblas_status st = rocsolver_sgesvdj(h, rocblas_svect_singular, rocblas_svect_singular, m, n, A, m, 1e-7f, res, 100, sw, S, U, m, V, ldv, info);
            hipDeviceSynchronize();
            std::vector<float> s(k), u(m * k), v(ldv * std::max(n, k));
            hipMemcpy(s.data(), S, k * 4, hipMemcpyDeviceToHost); hipMemcpy(u.data(), U, m * k * 4, hipMemcpyDeviceToHost);
            hipMemcpy(v.data(), V, v.size() * 4, hipMemcpyDeviceToHost);
            double e_vt = 0, e_v = 0;   // A - U S (V as V^T [k x n, ld=ldv]) ; A - U S (V as V [n x k, ld=ldv])^T
            for (int i = 0; i < m; i++) for (int j = 0; j < n; j++) {
                double x = 0, y = 0;
                for (int l = 0; l < k; l++) {
                    if (ldv >= k) x += (double)u[i + m * l] * s[l] * v[l + (size_t)ldv * j];
                    if (ldv >= n) y += (double)u[i + m * l] * s[l] * v[j + (size_t)ldv * l];
                }
                e_vt = std::max(e_vt, std::abs(x - a[i + m * j])); e_v = std::max(e_v, std::abs(y - a[i + m * j]));
            }
            printf("m=%d n=%d ldv=%d status=%d  max|A-U S V^T-as-returned(k x n)|=%.2e   max|A-U S (n x k)^T|=%.2e   s0=%.4f\n", m, n, ldv, (int)st, e_vt, e_v, s[0]);
        }
    }
    return 0;
}
