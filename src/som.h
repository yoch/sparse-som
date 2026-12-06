#ifndef SOM_H_INCLUDED
#define SOM_H_INCLUDED


#include "data.h"
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <cfloat>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <random>
#include <atomic>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <type_traits>

// helper
template<class T>
inline T squared(T x)
{
    return x * x;
}

inline double get_wall_time()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}


/*
 * Grid geometry (shared by both engines, by the topographic error and,
 * in Python, by the U-matrix).
 *
 * Units are addressed by (row, column) = (y, x), with k = y * width + x.
 * Each distance function returns the distance used for the neighborhood
 * cutoff and the topographic error, and stores in d2 the squared distance
 * used by the Gaussian neighborhood weight.
 *
 * - CIRC: Euclidean distance on the square grid; the 4 orthogonal cells are
 *   at distance 1.
 * - RECT: Chebyshev distance on the square grid (cutoff), so the 8 cells
 *   around a unit are at distance 1; d2 is still the Euclidean squared
 *   distance (diagonal cells weigh exp(-2 / (2 sigma^2))).
 * - HEXA: staggered rows ("odd-r" offset layout): odd rows are shifted half
 *   a cell to the right and rows are sqrt(3)/2 apart, so every interior unit
 *   has 6 neighbors at distance exactly 1: (y, x-1), (y, x+1), and in rows
 *   y-1 and y+1 the columns x-1 and x for an even row y, x and x+1 for an
 *   odd row y. Euclidean distance in those coordinates is used for both the
 *   cutoff and the weight.
 */

#define HEX_H 0.8660254037844386

inline double eucdist (int y, int x, int i, int j, double & d2)
{
    d2 = squared(i-y) + squared(j-x);
    return std::sqrt(d2);
}

inline double eucdist_hexa(int y, int x, int i, int j, double & d2)
{
    // odd rows are shifted by half a cell to the right
    const double x6 = x + 0.5 * (y & 1);
    const double j6 = j + 0.5 * (i & 1);
    d2 = squared((i-y)*HEX_H) + squared(j6-x6);
    return std::sqrt(d2);
}

inline double rectdist(int y, int x, int i, int j, double & d2)
{
    d2 = squared(i-y) + squared(j-x); // regular d^2
    return std::max(std::abs(i-y),std::abs(j-x));
}

inline double eucdist_toroidal(int y, int x, int i, int j, int h, int w, double & d2)
{
    const int dy = std::min(std::abs(i - y), h - std::abs(i - y));
    const int dx = std::min(std::abs(j - x), w - std::abs(j - x));
    d2 = squared(dy) + squared(dx);
    return std::sqrt(d2);
}

inline double eucdist_hexa_toroidal(int y, int x, int i, int j, int h, int w, double & d2)
{
    // odd rows are shifted by half a cell to the right; requires h == 1 or even h
    const int dy = std::min(std::abs(i - y), h - std::abs(i - y));
    const double x6 = x + 0.5 * (y & 1);
    const double j6 = j + 0.5 * (i & 1);
    const double dx_raw = std::abs(j6 - x6);
    const double dx = std::min(dx_raw, (double)w - dx_raw);
    d2 = squared(dy * HEX_H) + squared(dx);
    return std::sqrt(d2);
}

inline double rectdist_toroidal(int y, int x, int i, int j, int h, int w, double & d2)
{
    const int dy = std::min(std::abs(i - y), h - std::abs(i - y));
    const int dx = std::min(std::abs(j - x), w - std::abs(j - x));
    d2 = squared(dy) + squared(dx);
    return std::max(dy, dx);
}

namespace som {

enum topology
{
    RECT=8, HEXA=6, CIRC=4
};

enum cooling
{
    LINEAR=0, EXPONENTIAL=1
};

/*
 * Grid distance between units (y, x) and (i, j) of a height x width map of
 * topology `topo`, wrapping around the edges when `toroidal` (see above).
 * The one implementation used by both engines and the frozen projector.
 */
inline double grid_distance(topology topo, bool toroidal, int height, int width,
                            int y, int x, int i, int j, double& d2)
{
    switch (topo) {
    case CIRC: return toroidal ? eucdist_toroidal(y, x, i, j, height, width, d2) : eucdist(y, x, i, j, d2);
    case HEXA: return toroidal ? eucdist_hexa_toroidal(y, x, i, j, height, width, d2) : eucdist_hexa(y, x, i, j, d2);
    case RECT:
    default:   return toroidal ? rectdist_toroidal(y, x, i, j, height, width, d2) : rectdist(y, x, i, j, d2);
    }
}

// a toroidal hexagonal grid needs an even number of rows (or 1): the row
// shift must alternate across the wrap-around
inline void check_toroidal_grid(topology topo, bool toroidal, size_t height)
{
    if (toroidal && topo == HEXA && height > 1 && (height & 1))
        throw std::invalid_argument("toroidal HEXA topology requires an even number of rows (or 1), got "
                                    + std::to_string(height));
}

}


// IO block size, in number of float32 values (overridable for tests)
#ifndef SOM_IO_BUFSIZE
#define SOM_IO_BUFSIZE 16777216
#endif

/*
 * Read the text header "height width dim" of a codebook file. Throws
 * "bad header in <filename>" unless all three are positive, and
 * "codebook too large in <filename>" if height x width x dim values of
 * `elem` bytes do not fit in memory addresses.
 */
inline void read_codebook_header(std::istream& in, const std::string& filename, size_t elem,
                                 size_t& height, size_t& width, size_t& dim)
{
    std::string header;
    std::getline(in, header);
    std::istringstream iss(header);
    long long h = 0, w = 0, d = 0;
    iss >> h >> w >> d;
    if (iss.fail() || h <= 0 || w <= 0 || d <= 0)
        throw "bad header in " + filename;
    height = h;
    width = w;
    dim = d;
    if (width > SIZE_MAX / height || dim > SIZE_MAX / elem / (height * width))
        throw "codebook too large in " + filename;
}

/*
 * Whether the size of what remains of `in` is known (a regular file); if so,
 * throws "incomplete codebook in <filename>" when it holds fewer than sz
 * float32 values. The read position is left unchanged.
 */
inline bool codebook_stream_sized(std::istream& in, size_t sz, const std::string& filename)
{
    const std::streampos start = in.tellg();
    bool sized = false;
    if (start != std::streampos(-1))
    {
        in.seekg(0, std::ios::end);
        const std::streampos stop = in.tellg();
        if (in && stop != std::streampos(-1))
        {
            sized = true;
            if (stop < start || (unsigned long long) (stop - start) < sz * sizeof(float))
                throw "incomplete codebook in " + filename;
        }
        in.clear();
        in.seekg(start);
    }
    return sized;
}

/*
 * Read the sz float32 values of a binary codebook from `in` into a new T[sz].
 * For a regular file, its size is checked before allocating; for a stream of
 * unknown size (e.g. a pipe), memory grows with the values actually read.
 * Throws "incomplete codebook in <filename>" if the data ends early.
 */
template<class T>
T * read_codebook_values(std::istream& in, size_t sz, const std::string& filename)
{
    const std::string incomplete = "incomplete codebook in " + filename;
    const bool sized = codebook_stream_sized(in, sz, filename);

    // a file of known size is read straight into the result; a stream of
    // unknown size into a result that grows (by half) with what is read, so
    // that a bogus header allocates no more than the data that is there
    size_t cap = sized ? sz : std::min<size_t>(SOM_IO_BUFSIZE, sz);
    T * out = new T[cap];
    // float32 values for another T go through a small conversion buffer
    const size_t chunk = std::is_same<T, float>::value ? SOM_IO_BUFSIZE
                         : std::min<size_t>(SOM_IO_BUFSIZE, 65536);
    std::vector<float> buf(std::is_same<T, float>::value ? 0 : std::min(chunk, sz));
    for (size_t k=0; k < sz; )
    {
        if (k == cap)
        {
            const size_t newcap = std::min(sz, cap + std::max<size_t>(cap / 2, 1));
            T * const grown = new T[newcap];
            std::copy(out, out + k, grown);
            delete [] out;
            out = grown;
            cap = newcap;
        }
        const size_t toread = std::min(chunk, cap - k);
        char * const dst = buf.empty() ? (char*) (out + k) : (char*) buf.data();
        in.read(dst, toread * sizeof(float));
        if ((size_t) in.gcount() != toread * sizeof(float))
        {
            delete [] out;
            throw incomplete;
        }
        if (!buf.empty())
            std::copy(buf.begin(), buf.begin() + toread, out + k);
        k += toread;
    }
    return out;
}



// after the grid distances and the codebook IO, which the frozen projector uses
#include "projector.h"


/*
 * Gaussian neighborhood weight h = exp(-d2 / (2 sigma^2)), with
 * sigma = radius * stdCoeff.
 * When sigma is zero (radius 0 or stdCoeff 0), the limit is used: the winner
 * (d2 == 0) has weight 1 and every other unit has weight 0.
 */
inline double neighborhood(double d2, double radius, double stdCoeff)
{
    const double sigma = radius * stdCoeff;
    const double twoSigma2 = 2. * sigma * sigma;  // may underflow to 0 for a tiny sigma
    if (!(twoSigma2 > 0.))
        return d2 == 0. ? 1. : 0.;
    return std::exp(-d2 / twoSigma2);
}


/*
 * Seed of a map's random generator: `seed` itself when it is non-negative,
 * otherwise a fresh seed (random device, clock and a process-wide counter, so
 * that maps created at the same time differ).
 */
inline unsigned long long make_seed(long long seed)
{
    if (seed >= 0)
        return (unsigned long long) seed;
    static std::atomic<unsigned long long> counter(0);
    unsigned long long s = (unsigned long long)
        std::chrono::high_resolution_clock::now().time_since_epoch().count();
    try
    {
        std::random_device rd;
        s ^= ((unsigned long long) rd() << 32) ^ rd();
    }
    catch (...)
    {}
    return s + 0x9E3779B97F4A7C15ULL * ++counter;
}



/*
 * Sum of the squares of the dim values of w outside the columns vind[0..vsz)
 * of a sparse row, summed directly.
 */
template<class T>
inline double offsupport_sqsum(const int * const vind, const size_t vsz,
                               const T * const w, const size_t dim)
{
    const int * cols = vind;
    std::vector<int> sorted;
    if (!std::is_sorted(vind, vind + vsz))
    {
        sorted.assign(vind, vind + vsz);
        std::sort(sorted.begin(), sorted.end());
        cols = sorted.data();
    }
    double off = 0.;
    size_t t = 0;
    for (size_t j=0; j < dim; ++j)
    {
        while (t < vsz && (size_t) cols[t] < j)
            ++t;
        if (t < vsz && (size_t) cols[t] == j)
            continue;
        off += (double) w[j] * w[j];
    }
    return off;
}

/*
 * Squared distance between the sparse row (vsp, vind, vsz), with distinct
 * indices, and the dense prototype w of dim values, whose squared norm is w2:
 * the sum over the row's columns of (x_j - w_j)^2, plus the prototype mass
 * outside them. Unlike w2 - 2 x.w + x2, it cancels no large terms on the
 * row's columns: an exact match gives 0 whatever the norms.
 *
 * The mass outside the row's columns is w2 minus the squares of w on them,
 * which keeps the cost proportional to the row's nonzeros. That difference
 * is within E = (dim + vsz + 1) eps w2 of the exact mass (w2 and the squares
 * on the row's columns are sums of dim and vsz squares), and cancels in turn
 * when most of the prototype mass lies on the row's columns: with
 * w = (1e8, 1) and x = (1e8, 0), it gives 0 instead of 1. When it is below
 * 2^26 E, the mass is summed directly, in dim operations; otherwise its
 * relative error is at most 2^-26, finer than the float32 data. In particular,
 * an exact match still gives 0, and a prototype off the row's columns by a
 * tiny amount gives that amount.
 */
template<class T>
inline double sparse_sqdist(const float * const vsp, const int * const vind, const size_t vsz,
                            const T * const w, const double w2, const size_t dim)
{
    double nz = 0., wnz = 0.;
    for (size_t j=0; j < vsz; ++j)
    {
        const double wj = w[vind[j]];
        const double e = vsp[j] - wj;
        nz += e * e;
        wnz += wj * wj;
    }
    const double off = w2 - wnz;
    // 2^26 E; a zero prototype (w2 == 0) has no mass to sum
    const double bound = 67108864. * (dim + vsz + 1) * DBL_EPSILON * w2;
    return nz + (off >= bound ? off : offsupport_sqsum(vind, vsz, w, dim));
}


/*
 * Best matching units of the rows of `data` among the nunits prototypes of
 * `codebook` (nunits * dim values), and optionally the second best units.
 *
 * Units are first ranked with w2 - 2 x.w, in double precision (one pass over
 * the codebook, the data being sparse). That score loses the absolute
 * precision of large norms: when the best scores (or, with `second`, the
 * second and third) are closer than its error bound, the row's units are
 * ranked again with sparse_sqdist. dsts receives the squared distance to the
 * best unit (sparse_sqdist), or if !correct that distance minus |x|^2.
 */
template<class T, class D>
void find_bmus(const CSR& data, const T * const codebook, const size_t nunits, const size_t dim,
               size_t * const bmus, D * const dsts, size_t * const second, const bool correct)
{
    const size_t n = data.nrows;
    std::vector<double> w2(nunits);
    for (size_t k=0; k < nunits; ++k)
    {
        const T * const w = codebook + k * dim;
        double sum = 0.;
        for (size_t j=0; j < dim; ++j)
            sum += (double) w[j] * w[j];
        w2[k] = sum;
    }

    std::vector<double> s1(n, DBL_MAX), s2(n, DBL_MAX), s3(n, DBL_MAX);
    std::vector<size_t> b2(n, 0), b3(n, 0);
    std::fill_n(bmus, n, 0);

    for (size_t k=0; k < nunits; ++k)
    {
        const T * const w = codebook + k * dim;
        const double wk2 = w2[k];
// each thread owns its rows
#pragma omp parallel for
        for (int i=0; i < data.nrows; ++i)
        {
            double xw = 0.;
            for (int j=data.indptr[i]; j < data.indptr[i+1]; ++j)
                xw += (double) data.data[j] * w[data.indices[j]];
            const double s = wk2 - 2 * xw;
            if (s < s1[i])
            {
                s3[i] = s2[i]; b3[i] = b2[i];
                s2[i] = s1[i]; b2[i] = bmus[i];
                s1[i] = s; bmus[i] = k;
            }
            else if (s < s2[i])
            {
                s3[i] = s2[i]; b3[i] = b2[i];
                s2[i] = s; b2[i] = k;
            }
            else if (s < s3[i])
            {
                s3[i] = s; b3[i] = k;
            }
        }
    }

    // relative error bound of the scores: sums of at most dim + nnz terms
    const double gamma = 4. * (dim + 4) * DBL_EPSILON;

#pragma omp parallel for
    for (int i=0; i < data.nrows; ++i)
    {
        const int ind = data.indptr[i];
        const size_t vsz = data.indptr[i+1] - ind;
        const float * const vsp = &data.data[ind];
        const int * const vind = &data.indices[ind];

        double x2 = 0.;
        for (size_t j=0; j < vsz; ++j)
            x2 += (double) vsp[j] * vsp[j];

        // the score of unit k is within gamma * (2 w2[k] + x2) of its exact
        // value w2[k] - 2 x.w_k: two scores closer than the sum of their
        // bounds may be in the wrong order
        const double e1 = gamma * (2 * w2[bmus[i]] + x2);
        const double e2 = gamma * (2 * w2[b2[i]] + x2);
        const double e3 = gamma * (2 * w2[b3[i]] + x2);
        const bool tie1 = nunits > 1 && s2[i] - s1[i] <= e1 + e2;
        const bool tie2 = second && nunits > 2 && s3[i] - s2[i] <= e2 + e3;

        double d1;
        if (tie1 || tie2)
        {
            d1 = DBL_MAX;
            double d2 = DBL_MAX;
            size_t k1 = 0, k2 = 0;
            for (size_t k=0; k < nunits; ++k)
            {
                const double d = sparse_sqdist(vsp, vind, vsz, codebook + k * dim, w2[k], dim);
                if (d < d1)
                {
                    d2 = d1; k2 = k1;
                    d1 = d; k1 = k;
                }
                else if (d < d2)
                {
                    d2 = d; k2 = k;
                }
            }
            bmus[i] = k1;
            b2[i] = k2;
        }
        else if (dsts)
            d1 = sparse_sqdist(vsp, vind, vsz, codebook + bmus[i] * dim, w2[bmus[i]], dim);

        if (dsts)
            dsts[i] = (D) (correct ? d1 : d1 - x2);
        if (second)
            second[i] = b2[i];
    }
}

/*
 * Initialize a codebook of `nunits` prototypes of dimension `dim` by sampling
 * observations from `data` using `rng`.
 * When `nunits <= data.nrows`, `nunits` distinct rows are chosen uniformly
 * without replacement (Floyd's algorithm) and randomly placed on the grid.
 * When `nunits > data.nrows`, all rows are used once and remaining units are
 * sampled uniformly with replacement.
 */
template<class T>
void init_codebook_from_data(const CSR& data, T * const codebook,
                             const size_t nunits, const size_t dim,
                             std::mt19937_64& rng)
{
    if (data.nrows <= 0)
        throw std::string("cannot initialize codebook from an empty dataset");

    std::vector<int> chosen;
    chosen.reserve(nunits);

    if (nunits <= (size_t)data.nrows)
    {
        std::unordered_set<int> seen;
        seen.reserve(nunits * 2 + 1);
        for (int i = data.nrows - (int)nunits; i < data.nrows; ++i)
        {
            std::uniform_int_distribution<int> dist(0, i);
            int t = dist(rng);
            if (!seen.insert(t).second)
            {
                seen.insert(i);
                chosen.push_back(i);
            }
            else
            {
                chosen.push_back(t);
            }
        }
    }
    else
    {
        for (int i = 0; i < data.nrows; ++i)
            chosen.push_back(i);
        std::uniform_int_distribution<int> dist(0, data.nrows - 1);
        for (size_t k = (size_t)data.nrows; k < nunits; ++k)
            chosen.push_back(dist(rng));
    }

    // Uniformly permute placement on the 2D grid (portable Fisher-Yates)
    for (size_t i = nunits; i > 1; --i)
    {
        std::uniform_int_distribution<size_t> dist(0, i - 1);
        std::swap(chosen[i - 1], chosen[dist(rng)]);
    }

    std::fill_n(codebook, nunits * dim, T(0));
    for (size_t k = 0; k < nunits; ++k)
    {
        const int r = chosen[k];
        T * const w = codebook + k * dim;
        for (int p = data.indptr[r]; p < data.indptr[r + 1]; ++p)
            w[data.indices[p]] = (T)data.data[p];
    }
}

namespace som {


using label_counter = std::unordered_map<std::string, size_t>;

class Som
{

public:

    // seed < 0: random seed (see make_seed)
    Som(size_t, size_t, size_t, topology=RECT, int=0, long long seed=-1, bool toroidal=false);
    Som(const std::string& filename, topology=RECT, int=0, long long seed=-1, bool toroidal=false);
    ~Som();

    void initFromData(const CSR& data);

    void train(const CSR&, size_t tmax,
               double r0, double a0, double rN=FLT_MIN, double aN=FLT_MIN,
               double stdCoeff=0.3, cooling rc=LINEAR, cooling ac=LINEAR);

    void getBmus(const CSR&, size_t * const bmus, double * const dsts, size_t * const second=NULL, bool correct=false) const;
    Projector<double>* freeze() const { return new Projector<double>(codebook, m_height, m_width, m_dim, m_topo, m_toroidal); }
    double topographicError(size_t * const bmus, size_t * const second, size_t n) const;
    std::vector<label_counter> calibrate(const dataset& dataSet) const;

    // IO gestion
    void dump(const std::string& filename, bool binary=false) const;
    void dumpSparse(const std::string& filename, double=FLT_EPSILON) const;
    void classify(const dataset&, const std::string& filename, bool cnt) const;

    inline size_t getx() const {return m_width;}
    inline size_t gety() const {return m_height;}
    inline size_t getz() const {return m_dim;}
    inline double* _codebookptr() const {return codebook;}

    inline int getverb() const {return m_verbose;}
    inline void setverb(int v) {m_verbose = v;}
    inline topology getTopology() const {return m_topo;}
    inline bool isToroidal() const {return m_toroidal;}

private:

    void init();
    inline double gridDist(int y, int x, int i, int j, double& d2) const;
    void update(const CSR& data, size_t n, size_t k, double r, double a, double s);
    size_t getBmu(const CSR& data, const size_t n, double& d) const;
    void stabilize(size_t k);

    /// attributes

    size_t m_height;      // lig x col = nombre de neurones de la carte
    size_t m_width;
    size_t m_dim;  // taille du vecteur

    topology m_topo;
    bool m_toroidal;
	int m_verbose;

    std::mt19937_64 m_rng;  // codebook init and online sample selection

    double* codebook;
    double* squared_sum;
    double* w_coeff;
    double * wvprod;
};


class BSom
{

public:

    // seed < 0: random seed (see make_seed)
    BSom(size_t, size_t, size_t, topology=RECT, int=0, long long seed=-1, bool toroidal=false);
    BSom(const std::string& filename, topology=RECT, int=0, long long seed=-1, bool toroidal=false);
    ~BSom();

    void initFromData(const CSR& data);

    void train(const CSR&, size_t tcoef,
               float r0, float rN=0.f, float stdCoef=0.3, cooling rc=LINEAR);

    void getBmus(const CSR&, size_t * const bmus, float * const dsts, size_t * const second=NULL, bool correct=false) const;
    Projector<float>* freeze() const { return new Projector<float>(codebook, m_height, m_width, m_dim, m_topo, m_toroidal); }
    double topographicError(size_t * const bmus, size_t * const second, size_t n) const;
    std::vector<label_counter> calibrate(const dataset& dataSet) const;

    // IO gestion
    void dump(const std::string& filename, bool binary=false) const;
    void dumpSparse(const std::string& filename, double=FLT_EPSILON) const;
    void classify(const dataset&, const std::string& filename, bool cnt) const;

    inline size_t getx() const {return m_width;}
    inline size_t gety() const {return m_height;}
    inline size_t getz() const {return m_dim;}
    inline float* _codebookptr() const {return codebook;}

    inline int getverb() const {return m_verbose;}
    inline void setverb(int v) {m_verbose = v;}
    inline topology getTopology() const { return m_topo; }
    inline bool isToroidal() const { return m_toroidal; }

private:

    void init();
    inline double gridDist(int y, int x, int i, int j, double& d2) const;
    void update(const CSR& data, const float r, const float s, size_t * const bmus);
    //size_t getBmu(const sparse_vec& v, float& d) const;
    void trainOneEpoch(const CSR&, float radius, float stdCoef,
                       size_t * const bmus, float * const dsts);

    /// attributes

    size_t m_height;      // lig x col = nombre de neurones de la carte
    size_t m_width;
    size_t m_dim;  // taille du vecteur

    topology m_topo;
    bool m_toroidal;
    int m_verbose;

    std::mt19937_64 m_rng;  // codebook init

    float* codebook;
};


inline double Som::gridDist(int y, int x, int i, int j, double& d2) const
{
    return grid_distance(m_topo, m_toroidal, (int)m_height, (int)m_width, y, x, i, j, d2);
}

inline double BSom::gridDist(int y, int x, int i, int j, double& d2) const
{
    return grid_distance(m_topo, m_toroidal, (int)m_height, (int)m_width, y, x, i, j, d2);
}

}

#endif // SOM_H_INCLUDED
