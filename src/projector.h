#ifndef PROJECTOR_H_INCLUDED
#define PROJECTOR_H_INCLUDED

#include "data.h"
#include <vector>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <type_traits>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    #define SOM_PROJ_X86_SIMD 1
    #if defined(__GNUC__) && !defined(__clang__)
        #pragma GCC diagnostic push
        #pragma GCC diagnostic ignored "-Wuninitialized"
        #pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
    #endif
    #include <immintrin.h>
    #if defined(__GNUC__) && !defined(__clang__)
        #pragma GCC diagnostic pop
    #endif
#else
    #define SOM_PROJ_X86_SIMD 0
#endif

namespace som {
namespace proj_detail {

template<class T>
class AlignedArray {
public:
    AlignedArray() : m_raw(nullptr), m_ptr(nullptr), m_size(0) {}
    explicit AlignedArray(size_t n) : m_raw(nullptr), m_ptr(nullptr), m_size(0) { resize(n); }
    ~AlignedArray() { delete[] m_raw; }

    AlignedArray(const AlignedArray&) = delete;
    AlignedArray& operator=(const AlignedArray&) = delete;

    void resize(size_t n) {
        delete[] m_raw;
        m_size = n;
        if (n == 0) {
            m_raw = nullptr;
            m_ptr = nullptr;
            return;
        }
        m_raw = new char[n * sizeof(T) + 64];
        uintptr_t addr = reinterpret_cast<uintptr_t>(m_raw);
        m_ptr = reinterpret_cast<T*>((addr + 63u) & ~uintptr_t(63u));
    }

    inline T* data() { return m_ptr; }
    inline const T* data() const { return m_ptr; }
    inline size_t size() const { return m_size; }
    inline size_t bytes() const { return m_size * sizeof(T); }

private:
    char* m_raw;
    T* m_ptr;
    size_t m_size;
};

#if SOM_PROJ_X86_SIMD

inline int simd_level() {
    static const int lvl = []() -> int {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma"))
            return 2;
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
            return 1;
        return 0;
    }();
    return lvl;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

// units [u, N) left over by the vector blocks, with the same fused
// multiply-add as the vector lanes
template<class T>
__attribute__((target("fma")))
inline void fma_tail(const float* vsp, const int* vind, size_t vsz,
                     const T* W_T, size_t N, size_t u, double* acc)
{
    for (; u < N; ++u) {
        double a = 0.;
        for (size_t t = 0; t < vsz; ++t)
            a = std::fma((double)vsp[t], (double)W_T[(size_t)vind[t] * N + u], a);
        acc[u] = a;
    }
}

__attribute__((target("avx512f,fma")))
inline void spmv_f32_to_f64_avx512(const float* __restrict__ vsp,
                                   const int* __restrict__ vind,
                                   size_t vsz,
                                   const float* __restrict__ W_T,
                                   size_t N,
                                   double* __restrict__ acc)
{
    size_t u = 0;
    for (; u + 64 <= N; u += 64) {
        __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
        __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
        __m512d a4 = _mm512_setzero_pd(), a5 = _mm512_setzero_pd();
        __m512d a6 = _mm512_setzero_pd(), a7 = _mm512_setzero_pd();
        for (size_t t = 0; t < vsz; ++t) {
            if (t + 2 < vsz) {
                _mm_prefetch(reinterpret_cast<const char*>(W_T + (size_t)vind[t + 2] * N + u), _MM_HINT_T0);
            }
            const __m512d v = _mm512_set1_pd((double)vsp[t]);
            const float* wt = W_T + (size_t)vind[t] * N + u;
            a0 = _mm512_fmadd_pd(v, _mm512_cvtps_pd(_mm256_loadu_ps(wt +  0)), a0);
            a1 = _mm512_fmadd_pd(v, _mm512_cvtps_pd(_mm256_loadu_ps(wt +  8)), a1);
            a2 = _mm512_fmadd_pd(v, _mm512_cvtps_pd(_mm256_loadu_ps(wt + 16)), a2);
            a3 = _mm512_fmadd_pd(v, _mm512_cvtps_pd(_mm256_loadu_ps(wt + 24)), a3);
            a4 = _mm512_fmadd_pd(v, _mm512_cvtps_pd(_mm256_loadu_ps(wt + 32)), a4);
            a5 = _mm512_fmadd_pd(v, _mm512_cvtps_pd(_mm256_loadu_ps(wt + 40)), a5);
            a6 = _mm512_fmadd_pd(v, _mm512_cvtps_pd(_mm256_loadu_ps(wt + 48)), a6);
            a7 = _mm512_fmadd_pd(v, _mm512_cvtps_pd(_mm256_loadu_ps(wt + 56)), a7);
        }
        _mm512_storeu_pd(acc + u +  0, a0); _mm512_storeu_pd(acc + u +  8, a1);
        _mm512_storeu_pd(acc + u + 16, a2); _mm512_storeu_pd(acc + u + 24, a3);
        _mm512_storeu_pd(acc + u + 32, a4); _mm512_storeu_pd(acc + u + 40, a5);
        _mm512_storeu_pd(acc + u + 48, a6); _mm512_storeu_pd(acc + u + 56, a7);
    }
    for (; u + 16 <= N; u += 16) {
        __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
        for (size_t t = 0; t < vsz; ++t) {
            const __m512d v = _mm512_set1_pd((double)vsp[t]);
            const float* wt = W_T + (size_t)vind[t] * N + u;
            a0 = _mm512_fmadd_pd(v, _mm512_cvtps_pd(_mm256_loadu_ps(wt + 0)), a0);
            a1 = _mm512_fmadd_pd(v, _mm512_cvtps_pd(_mm256_loadu_ps(wt + 8)), a1);
        }
        _mm512_storeu_pd(acc + u + 0, a0); _mm512_storeu_pd(acc + u + 8, a1);
    }
    fma_tail(vsp, vind, vsz, W_T, N, u, acc);
}

__attribute__((target("avx512f,fma")))
inline void spmv_f64_avx512(const float* __restrict__ vsp,
                            const int* __restrict__ vind,
                            size_t vsz,
                            const double* __restrict__ W_T,
                            size_t N,
                            double* __restrict__ acc)
{
    size_t u = 0;
    for (; u + 64 <= N; u += 64) {
        __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
        __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
        __m512d a4 = _mm512_setzero_pd(), a5 = _mm512_setzero_pd();
        __m512d a6 = _mm512_setzero_pd(), a7 = _mm512_setzero_pd();
        for (size_t t = 0; t < vsz; ++t) {
            if (t + 2 < vsz) {
                const char* pf = reinterpret_cast<const char*>(W_T + (size_t)vind[t + 2] * N + u);
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf + 256, _MM_HINT_T0);
            }
            const __m512d v = _mm512_set1_pd((double)vsp[t]);
            const double* wt = W_T + (size_t)vind[t] * N + u;
            a0 = _mm512_fmadd_pd(v, _mm512_loadu_pd(wt +  0), a0);
            a1 = _mm512_fmadd_pd(v, _mm512_loadu_pd(wt +  8), a1);
            a2 = _mm512_fmadd_pd(v, _mm512_loadu_pd(wt + 16), a2);
            a3 = _mm512_fmadd_pd(v, _mm512_loadu_pd(wt + 24), a3);
            a4 = _mm512_fmadd_pd(v, _mm512_loadu_pd(wt + 32), a4);
            a5 = _mm512_fmadd_pd(v, _mm512_loadu_pd(wt + 40), a5);
            a6 = _mm512_fmadd_pd(v, _mm512_loadu_pd(wt + 48), a6);
            a7 = _mm512_fmadd_pd(v, _mm512_loadu_pd(wt + 56), a7);
        }
        _mm512_storeu_pd(acc + u +  0, a0); _mm512_storeu_pd(acc + u +  8, a1);
        _mm512_storeu_pd(acc + u + 16, a2); _mm512_storeu_pd(acc + u + 24, a3);
        _mm512_storeu_pd(acc + u + 32, a4); _mm512_storeu_pd(acc + u + 40, a5);
        _mm512_storeu_pd(acc + u + 48, a6); _mm512_storeu_pd(acc + u + 56, a7);
    }
    for (; u + 8 <= N; u += 8) {
        __m512d a0 = _mm512_setzero_pd();
        for (size_t t = 0; t < vsz; ++t) {
            const __m512d v = _mm512_set1_pd((double)vsp[t]);
            const double* wt = W_T + (size_t)vind[t] * N + u;
            a0 = _mm512_fmadd_pd(v, _mm512_loadu_pd(wt), a0);
        }
        _mm512_storeu_pd(acc + u, a0);
    }
    fma_tail(vsp, vind, vsz, W_T, N, u, acc);
}

__attribute__((target("avx2,fma")))
inline void spmv_f32_to_f64_avx2(const float* __restrict__ vsp,
                                 const int* __restrict__ vind,
                                 size_t vsz,
                                 const float* __restrict__ W_T,
                                 size_t N,
                                 double* __restrict__ acc)
{
    size_t u = 0;
    for (; u + 32 <= N; u += 32) {
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
        __m256d a4 = _mm256_setzero_pd(), a5 = _mm256_setzero_pd();
        __m256d a6 = _mm256_setzero_pd(), a7 = _mm256_setzero_pd();
        for (size_t t = 0; t < vsz; ++t) {
            const __m256d v = _mm256_set1_pd((double)vsp[t]);
            const float* wt = W_T + (size_t)vind[t] * N + u;
            a0 = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm_loadu_ps(wt +  0)), a0);
            a1 = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm_loadu_ps(wt +  4)), a1);
            a2 = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm_loadu_ps(wt +  8)), a2);
            a3 = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm_loadu_ps(wt + 12)), a3);
            a4 = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm_loadu_ps(wt + 16)), a4);
            a5 = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm_loadu_ps(wt + 20)), a5);
            a6 = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm_loadu_ps(wt + 24)), a6);
            a7 = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm_loadu_ps(wt + 28)), a7);
        }
        _mm256_storeu_pd(acc + u +  0, a0); _mm256_storeu_pd(acc + u +  4, a1);
        _mm256_storeu_pd(acc + u +  8, a2); _mm256_storeu_pd(acc + u + 12, a3);
        _mm256_storeu_pd(acc + u + 16, a4); _mm256_storeu_pd(acc + u + 20, a5);
        _mm256_storeu_pd(acc + u + 24, a6); _mm256_storeu_pd(acc + u + 28, a7);
    }
    for (; u + 16 <= N; u += 16) {
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
        for (size_t t = 0; t < vsz; ++t) {
            const __m256d v = _mm256_set1_pd((double)vsp[t]);
            const float* wt = W_T + (size_t)vind[t] * N + u;
            a0 = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm_loadu_ps(wt +  0)), a0);
            a1 = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm_loadu_ps(wt +  4)), a1);
            a2 = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm_loadu_ps(wt +  8)), a2);
            a3 = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm_loadu_ps(wt + 12)), a3);
        }
        _mm256_storeu_pd(acc + u +  0, a0); _mm256_storeu_pd(acc + u +  4, a1);
        _mm256_storeu_pd(acc + u +  8, a2); _mm256_storeu_pd(acc + u + 12, a3);
    }
    fma_tail(vsp, vind, vsz, W_T, N, u, acc);
}

__attribute__((target("avx2,fma")))
inline void spmv_f64_avx2(const float* __restrict__ vsp,
                          const int* __restrict__ vind,
                          size_t vsz,
                          const double* __restrict__ W_T,
                          size_t N,
                          double* __restrict__ acc)
{
    size_t u = 0;
    for (; u + 32 <= N; u += 32) {
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
        __m256d a4 = _mm256_setzero_pd(), a5 = _mm256_setzero_pd();
        __m256d a6 = _mm256_setzero_pd(), a7 = _mm256_setzero_pd();
        for (size_t t = 0; t < vsz; ++t) {
            const __m256d v = _mm256_set1_pd((double)vsp[t]);
            const double* wt = W_T + (size_t)vind[t] * N + u;
            a0 = _mm256_fmadd_pd(v, _mm256_loadu_pd(wt +  0), a0);
            a1 = _mm256_fmadd_pd(v, _mm256_loadu_pd(wt +  4), a1);
            a2 = _mm256_fmadd_pd(v, _mm256_loadu_pd(wt +  8), a2);
            a3 = _mm256_fmadd_pd(v, _mm256_loadu_pd(wt + 12), a3);
            a4 = _mm256_fmadd_pd(v, _mm256_loadu_pd(wt + 16), a4);
            a5 = _mm256_fmadd_pd(v, _mm256_loadu_pd(wt + 20), a5);
            a6 = _mm256_fmadd_pd(v, _mm256_loadu_pd(wt + 24), a6);
            a7 = _mm256_fmadd_pd(v, _mm256_loadu_pd(wt + 28), a7);
        }
        _mm256_storeu_pd(acc + u +  0, a0); _mm256_storeu_pd(acc + u +  4, a1);
        _mm256_storeu_pd(acc + u +  8, a2); _mm256_storeu_pd(acc + u + 12, a3);
        _mm256_storeu_pd(acc + u + 16, a4); _mm256_storeu_pd(acc + u + 20, a5);
        _mm256_storeu_pd(acc + u + 24, a6); _mm256_storeu_pd(acc + u + 28, a7);
    }
    for (; u + 8 <= N; u += 8) {
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        for (size_t t = 0; t < vsz; ++t) {
            const __m256d v = _mm256_set1_pd((double)vsp[t]);
            const double* wt = W_T + (size_t)vind[t] * N + u;
            a0 = _mm256_fmadd_pd(v, _mm256_loadu_pd(wt + 0), a0);
            a1 = _mm256_fmadd_pd(v, _mm256_loadu_pd(wt + 4), a1);
        }
        _mm256_storeu_pd(acc + u + 0, a0); _mm256_storeu_pd(acc + u + 4, a1);
    }
    fma_tail(vsp, vind, vsz, W_T, N, u, acc);
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#endif // SOM_PROJ_X86_SIMD

template<class T>
inline void spmv_to_f64_scalar(const float* vsp, const int* vind, size_t vsz,
                               const T* W_T, size_t N, double* acc)
{
    std::fill_n(acc, N, 0.);
    for (size_t t = 0; t < vsz; ++t) {
        const double v = (double)vsp[t];
        const T* wt = W_T + (size_t)vind[t] * N;
        for (size_t u = 0; u < N; ++u)
            acc[u] += v * (double)wt[u];
    }
}

inline void spmv_row(const float* vsp, const int* vind, size_t vsz,
                     const float* W_T, size_t N, double* acc)
{
#if SOM_PROJ_X86_SIMD
    const int lvl = simd_level();
    if (lvl == 2) { spmv_f32_to_f64_avx512(vsp, vind, vsz, W_T, N, acc); return; }
    if (lvl == 1) { spmv_f32_to_f64_avx2(vsp, vind, vsz, W_T, N, acc); return; }
#endif
    spmv_to_f64_scalar(vsp, vind, vsz, W_T, N, acc);
}

inline void spmv_row(const float* vsp, const int* vind, size_t vsz,
                     const double* W_T, size_t N, double* acc)
{
#if SOM_PROJ_X86_SIMD
    const int lvl = simd_level();
    if (lvl == 2) { spmv_f64_avx512(vsp, vind, vsz, W_T, N, acc); return; }
    if (lvl == 1) { spmv_f64_avx2(vsp, vind, vsz, W_T, N, acc); return; }
#endif
    spmv_to_f64_scalar(vsp, vind, vsz, W_T, N, acc);
}

// Squares of column k of W_T outside the row's columns vind[0..vsz), summed
// directly over the dim features (see sparse_sqdist in som.h).
template<class T>
inline double offsupport_sqsum_T(const int* vind, size_t vsz, const T* W_T,
                                 size_t N, size_t k, size_t dim)
{
    const int* cols = vind;
    std::vector<int> sorted;
    if (!std::is_sorted(vind, vind + vsz)) {
        sorted.assign(vind, vind + vsz);
        std::sort(sorted.begin(), sorted.end());
        cols = sorted.data();
    }
    double off = 0.;
    size_t t = 0;
    for (size_t j = 0; j < dim; ++j) {
        while (t < vsz && (size_t)cols[t] < j)
            ++t;
        if (t < vsz && (size_t)cols[t] == j)
            continue;
        const double wj = (double)W_T[j * N + k];
        off += wj * wj;
    }
    return off;
}

// Direct squared distance to unit k, as sparse_sqdist in som.h: the mass
// outside the row's columns is w2k minus the squares on them, summed directly
// when that difference could lose more than 2^-26 of its value.
template<class T>
inline double sparse_sqdist_T(const float* vsp, const int* vind, size_t vsz,
                              const T* W_T, size_t N, size_t k, double w2k,
                              size_t dim)
{
    double nz = 0., wnz = 0.;
    for (size_t j = 0; j < vsz; ++j) {
        const double wj = (double)W_T[(size_t)vind[j] * N + k];
        const double e = (double)vsp[j] - wj;
        nz += e * e;
        wnz += wj * wj;
    }
    const double off = w2k - wnz;
    // 2^26 E; a zero prototype (w2k == 0) has no mass to sum
    const double bound = 67108864. * (dim + vsz + 1) * DBL_EPSILON * w2k;
    return nz + (off >= bound ? off : offsupport_sqsum_T(vind, vsz, W_T, N, k, dim));
}

} // namespace proj_detail

// values per read when a projector loads a codebook file (overridable for tests)
#ifndef SOM_PROJ_IO_CHUNK
#define SOM_PROJ_IO_CHUNK 1048576
#endif

/*
 * Read-only frozen projection snapshot of a codebook, in float (as BSom) or
 * double (as Som).
 *
 * Owns an immutable feature-major copy W_T[dim][nunits] of the codebook
 * (no padding: the SIMD kernels finish each row with a scalar tail) and the
 * double-precision squared prototype norms w2[0..nunits-1]. It is built from
 * a map (Som::freeze, BSom::freeze), from a unit-major codebook in memory, or
 * straight from a codebook file, read by chunks: the projector never holds
 * another copy of the codebook, so its peak memory is that of W_T plus one
 * chunk. Being independent of the source map, later writes to the map's
 * codebook or retraining cannot invalidate it.
 */
template<class T>
class Projector
{
public:
    // codebook: height x width x dim values, unit-major (as in Som and BSom)
    template<class S>
    Projector(const S* codebook, size_t height, size_t width, size_t dim,
              topology topo, bool toroidal = false) :
        m_height(height), m_width(width), m_dim(dim), m_nunits(height * width),
        m_topo(topo), m_toroidal(toroidal), m_wt(dim * m_nunits), m_w2(m_nunits, 0.)
    {
        check_toroidal_grid(topo, toroidal, height);
        store(codebook, dim, 0, m_nunits, 0, dim);
    }

    // a codebook file as written by Som::dump and BSom::dump (binary)
    Projector(const std::string& filename, topology topo, bool toroidal = false) :
        m_height(0), m_width(0), m_dim(0), m_nunits(0),
        m_topo(topo), m_toroidal(toroidal)
    {
        try {
            load(filename);
        } catch (const std::string& e) {
            throw std::runtime_error(e);      // the IO helpers throw strings
        }
    }

    template<class D>
    void getBmus(const CSR& data, size_t* const bmus,
                 D* const dsts = nullptr, size_t* const second = nullptr,
                 const bool correct = false) const
    {
        if (data.nrows <= 0)
            return;

        const double gamma = 4. * (m_dim + 4) * DBL_EPSILON;
        const T* const wt = m_wt.data();
        const double* const w2 = m_w2.data();

        auto process_row = [&](int i, double* acc_ptr) {
            const int ind = data.indptr[i];
            const size_t vsz = (size_t)(data.indptr[i + 1] - ind);
            const float* const vsp = &data.data[ind];
            const int* const vind = &data.indices[ind];

            proj_detail::spmv_row(vsp, vind, vsz, wt, m_nunits, acc_ptr);

            double s1 = DBL_MAX, s2 = DBL_MAX, s3 = DBL_MAX;
            size_t k1 = 0, k2 = 0, k3 = 0;

            if (second) {
                for (size_t k = 0; k < m_nunits; ++k) {
                    const double s = w2[k] - 2.0 * acc_ptr[k];
                    if (s < s1) { s3 = s2; k3 = k2; s2 = s1; k2 = k1; s1 = s; k1 = k; }
                    else if (s < s2) { s3 = s2; k3 = k2; s2 = s; k2 = k; }
                    else if (s < s3) { s3 = s; k3 = k; }
                }
            } else {
                for (size_t k = 0; k < m_nunits; ++k) {
                    const double s = w2[k] - 2.0 * acc_ptr[k];
                    if (s < s1) { s2 = s1; k2 = k1; s1 = s; k1 = k; }
                    else if (s < s2) { s2 = s; k2 = k; }
                }
            }

            double x2;
            if (data._sqsum) {
                x2 = data._sqsum[i];
            } else {
                x2 = 0.;
                for (size_t j = 0; j < vsz; ++j)
                    x2 += (double)vsp[j] * vsp[j];
            }

            const double e1 = gamma * (2. * w2[k1] + x2);
            const double e2 = gamma * (2. * w2[k2] + x2);
            const double e3 = second ? gamma * (2. * w2[k3] + x2) : 0.;
            const bool tie1 = m_nunits > 1 && (s2 - s1) <= (e1 + e2);
            const bool tie2 = second && m_nunits > 2 && (s3 - s2) <= (e2 + e3);

            double d1 = 0.;
            if (tie1 || tie2) {
                d1 = DBL_MAX;
                double d2 = DBL_MAX;
                k1 = 0; k2 = 0;
                for (size_t k = 0; k < m_nunits; ++k) {
                    const double d = proj_detail::sparse_sqdist_T(vsp, vind, vsz, wt, m_nunits, k, w2[k], m_dim);
                    if (d < d1) { d2 = d1; k2 = k1; d1 = d; k1 = k; }
                    else if (d < d2) { d2 = d; k2 = k; }
                }
            } else if (dsts) {
                d1 = proj_detail::sparse_sqdist_T(vsp, vind, vsz, wt, m_nunits, k1, w2[k1], m_dim);
            }

            bmus[i] = k1;
            if (dsts) dsts[i] = (D)(correct ? d1 : d1 - x2);
            if (second) second[i] = k2;
        };

        // Small-batch / single-query fast path: avoid OpenMP fork/join overhead
        if (data.nrows < 32) {
            if (m_nunits <= 1024) {
                alignas(64) double stack_acc[1024];
                for (int i = 0; i < data.nrows; ++i)
                    process_row(i, stack_acc);
            } else {
                proj_detail::AlignedArray<double> acc(m_nunits);
                for (int i = 0; i < data.nrows; ++i)
                    process_row(i, acc.data());
            }
            return;
        }

#pragma omp parallel
        {
            proj_detail::AlignedArray<double> acc(m_nunits);
            double* const acc_ptr = acc.data();
#pragma omp for schedule(guided, 16)
            for (int i = 0; i < data.nrows; ++i)
                process_row(i, acc_ptr);
        }
    }

    double topographicError(const size_t* const bmus, const size_t* const second, size_t n) const
    {
        size_t errors = 0;
        for (size_t k = 0; k < n; ++k) {
            double d2;
            const int y0 = (int)(bmus[k] / m_width),
                      x0 = (int)(bmus[k] % m_width),
                      y1 = (int)(second[k] / m_width),
                      x1 = (int)(second[k] % m_width);
            if (gridDist(y0, x0, y1, x1, d2) > 1.)
                ++errors;
        }
        return (double)errors / (double)n;
    }

    inline size_t getx() const { return m_width; }
    inline size_t gety() const { return m_height; }
    inline size_t getz() const { return m_dim; }
    inline int getTopologyVal() const { return (int)m_topo; }
    inline bool isToroidal() const { return m_toroidal; }
    inline size_t memoryBytes() const { return m_wt.bytes() + m_w2.size() * sizeof(double); }

private:
    size_t m_height;
    size_t m_width;
    size_t m_dim;
    size_t m_nunits;
    topology m_topo;
    bool m_toroidal;
    proj_detail::AlignedArray<T> m_wt;
    std::vector<double> m_w2;

    double gridDist(int y, int x, int i, int j, double& d2) const
    {
        return grid_distance(m_topo, m_toroidal, (int)m_height, (int)m_width, y, x, i, j, d2);
    }

    /*
     * Store features [j0, j0 + nj) of units [u0, u0 + nu), read from src
     * (unit u, feature j0 + j at src[u * src_stride + j]), into W_T, and add
     * their squares to w2. The squares of a unit are summed in feature order,
     * whatever the chunks: the same w2 from memory or from a file.
     */
    template<class S>
    void store(const S* src, size_t src_stride, size_t u0, size_t nu, size_t j0, size_t nj)
    {
        T* const wt = m_wt.data();
        const size_t N = m_nunits;
        const int B = 32;
#pragma omp parallel for schedule(static)
        for (int jb = 0; jb < (int)nj; jb += B) {
            T tile[B][B];
            const size_t j_len = std::min(nj, (size_t)jb + B) - (size_t)jb;
            for (size_t ub = 0; ub < nu; ub += B) {
                const size_t u_len = std::min(nu, ub + B) - ub;
                for (size_t u = 0; u < u_len; ++u) {
                    const S* row = src + (ub + u) * src_stride + jb;
                    for (size_t j = 0; j < j_len; ++j)
                        tile[j][u] = (T)row[j];
                }
                for (size_t j = 0; j < j_len; ++j) {
                    T* dst = wt + (j0 + jb + j) * N + u0 + ub;
                    for (size_t u = 0; u < u_len; ++u)
                        dst[u] = tile[j][u];
                }
            }
        }
#pragma omp parallel for schedule(static)
        for (int u = 0; u < (int)nu; ++u) {
            const S* row = src + (size_t)u * src_stride;
            double s = m_w2[u0 + u];
            for (size_t j = 0; j < nj; ++j)
                s += (double)row[j] * (double)row[j];
            m_w2[u0 + u] = s;
        }
    }

    void load(const std::string& filename)
    {
        std::ifstream in(filename, std::ios::binary);
        if (!in.is_open())
            throw "unable to open " + filename;
        read_codebook_header(in, filename, sizeof(T), m_height, m_width, m_dim);
        check_toroidal_grid(m_topo, m_toroidal, m_height);
        m_nunits = m_height * m_width;
        const size_t sz = m_nunits * m_dim;

        if (!codebook_stream_sized(in, sz, filename)) {
            // a stream of unknown size (e.g. a pipe): read it first, so that a
            // bogus header allocates no more than the data that is there
            std::unique_ptr<float[]> cb(read_codebook_values<float>(in, sz, filename));
            m_wt.resize(sz);
            m_w2.assign(m_nunits, 0.);
            store(cb.get(), m_dim, 0, m_nunits, 0, m_dim);
            return;
        }

        m_wt.resize(sz);
        m_w2.assign(m_nunits, 0.);
        const size_t chunk = SOM_PROJ_IO_CHUNK;
        std::vector<float> buf(std::min(chunk, sz));
        auto read = [&](size_t n) {
            in.read((char*) buf.data(), n * sizeof(float));
            if ((size_t) in.gcount() != n * sizeof(float))
                throw "incomplete codebook in " + filename;
        };
        if (m_dim <= chunk) {
            // whole units, as many as fit in a chunk
            const size_t per = chunk / m_dim;
            for (size_t u = 0; u < m_nunits; u += per) {
                const size_t nu = std::min(per, m_nunits - u);
                read(nu * m_dim);
                store(buf.data(), m_dim, u, nu, 0, m_dim);
            }
        } else {
            // one unit at a time, by chunks of its features
            for (size_t u = 0; u < m_nunits; ++u)
                for (size_t j = 0; j < m_dim; j += chunk) {
                    const size_t nj = std::min(chunk, m_dim - j);
                    read(nj);
                    store(buf.data(), nj, u, 1, j, nj);
                }
        }
    }
};

} // namespace som

#endif // PROJECTOR_H_INCLUDED
