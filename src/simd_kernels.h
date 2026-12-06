#ifndef SIMD_KERNELS_H_INCLUDED
#define SIMD_KERNELS_H_INCLUDED

/*
 * The inner loops of sparse-som over the units of a map, on a feature-major
 * codebook W_T (dim rows of N units): the dot products of a sparse row with
 * every unit (BMU search) and y += a x (updates).
 *
 * Each kernel is written once, on W lanes, and compiled for AVX-512F
 * (W = 8 doubles or 16 floats), AVX2 (4 or 8) and plain scalar code (1),
 * selected at run time on x86-64 with GCC or clang; other targets use the
 * scalar code. The kernels vectorize across units only, and compute every
 * output value by the same sequence of IEEE operations whatever W: a
 * multiply, then an add, never fused (contraction is turned off in the
 * kernels, and the builds pass -ffp-contract=off). So all levels give
 * bit-identical results.
 *
 * SPARSE_SOM_SIMD=scalar|avx2|avx512, read once, forces a level (clamped to
 * what the CPU supports), e.g. to test the scalar code on any machine.
 */

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define SOM_SIMD_X86 1
#else
#define SOM_SIMD_X86 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SOM_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define SOM_ALWAYS_INLINE inline
#endif

// no fused multiply-add in the kernels: GCC through the entry points'
// attributes (it applies to the kernels inlined there), clang in the kernels
#if defined(__clang__)
#define SOM_NO_CONTRACT _Pragma("clang fp contract(off)")
#define SOM_ATTR_SCALAR
#define SOM_ATTR_AVX2 __attribute__((target("avx2")))
#define SOM_ATTR_AVX512 __attribute__((target("avx512f")))
#elif defined(__GNUC__)
#define SOM_NO_CONTRACT
#define SOM_ATTR_SCALAR __attribute__((optimize("fp-contract=off")))
#define SOM_ATTR_AVX2 __attribute__((target("avx2"), optimize("fp-contract=off")))
#define SOM_ATTR_AVX512 __attribute__((target("avx512f"), optimize("fp-contract=off")))
#else
#define SOM_NO_CONTRACT
#define SOM_ATTR_SCALAR
#endif

namespace som_simd {

enum level { SCALAR = 0, AVX2 = 1, AVX512 = 2 };

// the CPU's level, lowered by SPARSE_SOM_SIMD
inline int detect_level()
{
    int hw = SCALAR;
#if SOM_SIMD_X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f"))
        hw = AVX512;
    else if (__builtin_cpu_supports("avx2"))
        hw = AVX2;
#endif
    const char * const env = std::getenv("SPARSE_SOM_SIMD");
    if (!env)
        return hw;
    if (!std::strcmp(env, "scalar"))
        return SCALAR;
    if (!std::strcmp(env, "avx2"))
        return std::min(hw, (int) AVX2);
    return hw;      // "avx512" or anything else: the CPU's level
}

// detected once (thread-safe initialization of a local static)
inline int simd_level()
{
    static const int lvl = detect_level();
    return lvl;
}

namespace detail {

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
#endif

// W lanes of T: a GCC/clang vector, or T itself for W = 1
template<int W, class T> struct Vec
{
#if defined(__GNUC__) || defined(__clang__)
    typedef T type __attribute__((vector_size(W * sizeof(T))));
#endif
};
template<> struct Vec<1, double> { typedef double type; };
template<> struct Vec<1, float> { typedef float type; };

template<int W> struct Widen
{
    static SOM_ALWAYS_INLINE void load(typename Vec<W, double>::type& v, const float * p)
    {
        typename Vec<W, float>::type f;
        std::memcpy(&f, p, sizeof f);
#if defined(__GNUC__) || defined(__clang__)
        v = __builtin_convertvector(f, typename Vec<W, double>::type);
#endif
    }
};
template<> struct Widen<1>
{
    static SOM_ALWAYS_INLINE void load(double& v, const float * p) { v = (double) *p; }
};

// W lanes of y's type from x (float values widened to double lanes)
template<int W, class T>
SOM_ALWAYS_INLINE void load(typename Vec<W, T>::type& v, const T * p) { std::memcpy(&v, p, sizeof v); }
template<int W>
SOM_ALWAYS_INLINE void load(typename Vec<W, double>::type& v, const float * p) { Widen<W>::load(v, p); }

// y[0..n) += a * x[0..n)
template<int W, class Y, class X>
SOM_ALWAYS_INLINE void axpy(const Y a, const X * const x, Y * const y, const size_t n)
{
    SOM_NO_CONTRACT
    typedef typename Vec<W, Y>::type V;
    size_t i = 0;
    for (; i + W <= n; i += W)
    {
        V xv, yv;
        load<W>(xv, x + i);
        load<W>(yv, y + i);
        yv = yv + a * xv;
        std::memcpy(y + i, &yv, sizeof yv);
    }
    for (; i < n; ++i)
        y[i] = y[i] + a * (Y) x[i];
}

// out[u] = sum_t vsp[t] * W_T[vind[t] * N + u], for u in [0, n), summed in
// the order of t; 4 vectors of units at a time, in registers
template<int W, class T>
SOM_ALWAYS_INLINE void dot(const float * const vsp, const int * const vind, const size_t vsz,
                           const T * const W_T, const size_t N, const size_t n, double * const out)
{
    SOM_NO_CONTRACT
    typedef typename Vec<W, double>::type V;
    const size_t K = 4;
    size_t u = 0;
    for (; u + K * W <= n; u += K * W)
    {
        V a[K];
        for (size_t k = 0; k < K; ++k)
            a[k] = V();
        for (size_t t = 0; t < vsz; ++t)
        {
            const double x = (double) vsp[t];
            const T * const w = W_T + (size_t) vind[t] * N + u;
            for (size_t k = 0; k < K; ++k)
            {
                V wv;
                load<W>(wv, w + k * W);
                a[k] = a[k] + x * wv;
            }
        }
        std::memcpy(out + u, a, sizeof a);
    }
    for (; u < n; ++u)
    {
        double a = 0.;
        for (size_t t = 0; t < vsz; ++t)
            a = a + (double) vsp[t] * (double) W_T[(size_t) vind[t] * N + u];
        out[u] = a;
    }
}

template<class Y, class X>
SOM_ATTR_SCALAR void axpy_scalar(Y a, const X * x, Y * y, size_t n) { axpy<1>(a, x, y, n); }
template<class T>
SOM_ATTR_SCALAR void dot_scalar(const float * vsp, const int * vind, size_t vsz,
                                const T * W_T, size_t N, size_t n, double * out)
{ dot<1>(vsp, vind, vsz, W_T, N, n, out); }

#if SOM_SIMD_X86
template<class Y, class X>
SOM_ATTR_AVX2 void axpy_avx2(Y a, const X * x, Y * y, size_t n) { axpy<32 / sizeof(Y)>(a, x, y, n); }
template<class Y, class X>
SOM_ATTR_AVX512 void axpy_avx512(Y a, const X * x, Y * y, size_t n) { axpy<64 / sizeof(Y)>(a, x, y, n); }
template<class T>
SOM_ATTR_AVX2 void dot_avx2(const float * vsp, const int * vind, size_t vsz,
                            const T * W_T, size_t N, size_t n, double * out)
{ dot<4>(vsp, vind, vsz, W_T, N, n, out); }
template<class T>
SOM_ATTR_AVX512 void dot_avx512(const float * vsp, const int * vind, size_t vsz,
                                const T * W_T, size_t N, size_t n, double * out)
{ dot<8>(vsp, vind, vsz, W_T, N, n, out); }
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

} // namespace detail

// y[0..n) += a * x[0..n); Y is double (X double or float) or float (X float)
template<class Y, class X>
inline void axpy(const Y a, const X * const x, Y * const y, const size_t n)
{
#if SOM_SIMD_X86
    switch (simd_level())
    {
    case AVX512: detail::axpy_avx512(a, x, y, n); return;
    case AVX2:   detail::axpy_avx2(a, x, y, n); return;
    }
#endif
    detail::axpy_scalar(a, x, y, n);
}

// out[u] = x . W_T[:, u] for u in [0, n), x the sparse row (vsp, vind, vsz),
// W_T feature-major with N units per feature
template<class T>
inline void dot(const float * const vsp, const int * const vind, const size_t vsz,
                const T * const W_T, const size_t N, const size_t n, double * const out)
{
#if SOM_SIMD_X86
    switch (simd_level())
    {
    case AVX512: detail::dot_avx512(vsp, vind, vsz, W_T, N, n, out); return;
    case AVX2:   detail::dot_avx2(vsp, vind, vsz, W_T, N, n, out); return;
    }
#endif
    detail::dot_scalar(vsp, vind, vsz, W_T, N, n, out);
}


/////////////////////////////// layout helpers ///////////////////////////////

/*
 * dst[j * dst_stride + u] = src[u * src_stride + j] for the nu units and nj
 * features of a block, by 32 x 32 tiles (in parallel over features).
 */
template<class S, class T>
void transpose_block(const S * const src, const size_t src_stride, const size_t nu, const size_t nj,
                     T * const dst, const size_t dst_stride)
{
    const int B = 32;
#pragma omp parallel for schedule(static)
    for (ptrdiff_t jb = 0; jb < (ptrdiff_t) nj; jb += B)
    {
        T tile[B][B];
        const size_t j_len = std::min(nj, (size_t) jb + B) - (size_t) jb;
        for (size_t ub = 0; ub < nu; ub += B)
        {
            const size_t u_len = std::min(nu, ub + B) - ub;
            for (size_t u = 0; u < u_len; ++u)
            {
                const S * const row = src + (ub + u) * src_stride + jb;
                for (size_t j = 0; j < j_len; ++j)
                    tile[j][u] = (T) row[j];
            }
            for (size_t j = 0; j < j_len; ++j)
            {
                T * const out = dst + ((size_t) jb + j) * dst_stride + ub;
                for (size_t u = 0; u < u_len; ++u)
                    out[u] = tile[j][u];
            }
        }
    }
}

/*
 * In-place transposition of an R x C row-major matrix to C x R (forward) and
 * back (backward), with bounded auxiliary memory, all allocated by the
 * constructor (so that restoring a layout never allocates): a scratch buffer
 * of R B values (B columns per panel, B chosen so that R B values fit in
 * `budget` bytes; at least one column) and one bit per segment.
 *
 * The columns are cut into q panels of B columns, and a last panel of
 * rem < B columns. Forward:
 *  1. the last panel's columns of each row (rem values) are gathered at the
 *     end of the buffer, the other rows packed before them;
 *  2. the R x q grid of segments (B values each) is transposed by following
 *     the cycles of its permutation, so that each panel is contiguous;
 *  3. each panel (R x B, then R x rem) is transposed through the scratch.
 * Backward runs the inverse steps in the reverse order. Every pass moves
 * contiguous runs of values, unlike the cycles of the value permutation.
 */
template<class T>
class InplaceTranspose
{
public:
    InplaceTranspose(const size_t R, const size_t C, const size_t budget = 2u << 20) :
        m_R(R), m_C(C),
        m_B(std::max<size_t>(1, std::min(C, budget / std::max<size_t>(1, R * sizeof(T))))),
        m_q(C / m_B), m_rem(C - m_q * m_B)
    {
        if (R > 1 && C > 1)
        {
            m_scratch.resize(R * m_B);
            m_visited.resize((R * m_q + 7) / 8);
        }
    }

    // buf: R x C to C x R
    void forward(T * const buf)
    {
        if (m_R <= 1 || m_C <= 1)
            return;
        const size_t R = m_R, C = m_C, B = m_B, X = m_q * B, Y = m_rem;
        T * const s = m_scratch.data();
        if (Y > 0)
        {
            for (size_t r = 0; r < R; ++r)
                std::copy(buf + r * C + X, buf + r * C + C, s + r * Y);
            for (size_t r = 1; r < R; ++r)
                std::memmove(buf + r * X, buf + r * C, X * sizeof(T));
            std::copy(s, s + R * Y, buf + R * X);
        }
        segments(buf, R, m_q);
        for (size_t k = 0; k < m_q; ++k)
            panel(buf + k * R * B, R, B);
        if (Y > 0)
            panel(buf + R * X, R, Y);
    }

    // buf: C x R to R x C
    void backward(T * const buf)
    {
        if (m_R <= 1 || m_C <= 1)
            return;
        const size_t R = m_R, C = m_C, B = m_B, X = m_q * B, Y = m_rem;
        T * const s = m_scratch.data();
        for (size_t k = 0; k < m_q; ++k)
            panel(buf + k * R * B, B, R);
        if (Y > 0)
            panel(buf + R * X, Y, R);
        segments(buf, m_q, R);
        if (Y > 0)
        {
            std::copy(buf + R * X, buf + R * C, s);
            for (size_t r = R - 1; r >= 1; --r)
                std::memmove(buf + r * C, buf + r * X, X * sizeof(T));
            for (size_t r = 0; r < R; ++r)
                std::copy(s + r * Y, s + r * Y + Y, buf + r * C + X);
        }
    }

private:
    // the nr x nc block p (contiguous) to nc x nr, through the scratch
    void panel(T * const p, const size_t nr, const size_t nc)
    {
        std::copy(p, p + nr * nc, m_scratch.data());
        transpose_block(m_scratch.data(), nc, nr, nc, p, nr);
    }

    // the m x n grid of segments of B values to n x m: the segment at
    // i n + j goes to j m + i
    void segments(T * const buf, const size_t m, const size_t n)
    {
        if (m <= 1 || n <= 1)
            return;
        const size_t B = m_B, last = m * n - 1;
        T * const tmp = m_scratch.data();
        std::fill(m_visited.begin(), m_visited.end(), 0);
        for (size_t start = 1; start < last; ++start)
        {
            if ((m_visited[start >> 3] >> (start & 7)) & 1)
                continue;
            std::copy(buf + start * B, buf + start * B + B, tmp);
            size_t idx = start;
            for (;;)
            {
                m_visited[idx >> 3] |= (uint8_t) (1u << (idx & 7));
                const size_t next = (idx % n) * m + idx / n;
                std::swap_ranges(tmp, tmp + B, buf + next * B);
                if (next == start)
                    break;
                idx = next;
            }
        }
    }

    InplaceTranspose(const InplaceTranspose&);
    InplaceTranspose& operator=(const InplaceTranspose&);

    const size_t m_R, m_C, m_B, m_q, m_rem;
    std::vector<T> m_scratch;
    std::vector<uint8_t> m_visited;
};

/*
 * w2[u] = sum_j W_T[j * N + u]^2 for the N units, each summed in feature
 * order (as for a unit-major codebook), by tiles of units in parallel: the
 * same value whatever the threads and the layout.
 */
template<class T>
void col_sqsum(const T * const W_T, const size_t N, const size_t dim, double * const w2)
{
    const size_t B = 64;
#pragma omp parallel for schedule(static)
    for (ptrdiff_t u0 = 0; u0 < (ptrdiff_t) N; u0 += (ptrdiff_t) B)
    {
        const size_t n = std::min(B, N - (size_t) u0);
        double s[B];
        std::fill_n(s, n, 0.);
        for (size_t j = 0; j < dim; ++j)
        {
            const T * const row = W_T + j * N + u0;
            for (size_t u = 0; u < n; ++u)
                s[u] += (double) row[u] * (double) row[u];
        }
        std::copy(s, s + n, w2 + u0);
    }
}

} // namespace som_simd

#endif // SIMD_KERNELS_H_INCLUDED
