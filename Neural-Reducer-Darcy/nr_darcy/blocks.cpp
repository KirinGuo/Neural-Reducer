// Optional CPU kernel for the small dense products in assembly.numpy_blocks.
// Each work item owns one pair of patches. No reductions across threads.
#include <algorithm>

#ifdef _WIN32
#define NR_EXPORT extern "C" __declspec(dllexport)
#else
#define NR_EXPORT extern "C" __attribute__((visibility("default")))
#endif

NR_EXPORT void nr_blocks(int count, int threads, const int *offsets, const int *cells,
                         const double *gram, const double *k, const double *shape,
                         double *out) {
    constexpr int jump[4] = {0, 11, 12, 1};
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int p = 0; p < count; ++p) {
        double block[5][5] = {};
        for (int i = offsets[p]; i < offsets[p + 1]; ++i) {
            const int *cell = cells + 4*i;
            const double *left = shape + 5*cell[0];
            const double *right = shape + 5*cell[1];
            const double *g = gram + 16*cell[3];
            const double material = k[cell[2]];
            // Accumulate T_left^T (k G) T_right. Last row/column = lift.
            for (int a = 0; a < 4; ++a) {
                double row[5] = {};
                for (int b = 0; b < 4; ++b) {
                    const double *v = right + 5*jump[b];
                    for (int j = 0; j < 5; ++j)
                        row[j] += g[4*a + b] * v[j];
                }
                for (int b = 0; b < 5; ++b) {
                    double scalar = left[5*jump[a] + b] * material;
                    for (int j = 0; j < 5; ++j)
                        block[b][j] += scalar * row[j];
                }
            }
        }
        for (int i = 0; i < 5; ++i)
            std::copy_n(block[i], 5, out + 25*p + 5*i);
    }
}
