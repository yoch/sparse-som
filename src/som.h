#ifndef SOM_H_INCLUDED
#define SOM_H_INCLUDED


#include "data.h"
#include <vector>
#include <unordered_map>
#include <string>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <random>
#include <atomic>
#include <istream>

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


// IO block size, in number of float32 values (overridable for tests)
#ifndef SOM_IO_BUFSIZE
#define SOM_IO_BUFSIZE 16777216
#endif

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
                throw incomplete;
        }
        in.clear();
        in.seekg(start);
    }

    std::vector<float> buf(std::min<size_t>(SOM_IO_BUFSIZE, sz));
    std::vector<T> grown;           // only for streams of unknown size
    T * out = sized ? new T[sz] : NULL;
    for (size_t k=0; k < sz; k += buf.size())
    {
        const size_t toread = std::min<size_t>(buf.size(), sz - k);
        in.read((char*) buf.data(), toread * sizeof(float));
        if ((size_t) in.gcount() != toread * sizeof(float))
        {
            delete [] out;
            throw incomplete;
        }
        if (out)
            std::copy(buf.begin(), buf.begin() + toread, out + k);
        else
            grown.insert(grown.end(), buf.begin(), buf.begin() + toread);
    }
    if (!out)
    {
        out = new T[sz];
        std::copy(grown.begin(), grown.end(), out);
    }
    return out;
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


namespace som {

enum topology
{
    RECT=8, HEXA=6, CIRC=4
};

enum cooling
{
    LINEAR=0, EXPONENTIAL=1
};


using label_counter = std::unordered_map<std::string, size_t>;

class Som
{

public:

    // seed < 0: random seed (see make_seed)
    Som(size_t, size_t, size_t, topology=RECT, int=0, long long seed=-1);
    Som(const std::string& filename, topology=RECT, int=0, long long seed=-1);
    ~Som();

    void train(const CSR&, size_t tmax,
               double r0, double a0, double rN=FLT_MIN, double aN=FLT_MIN,
               double stdCoeff=0.3, cooling rc=LINEAR, cooling ac=LINEAR);

    void getBmus(const CSR&, size_t * const bmus, double * const dsts, size_t * const second=NULL, bool correct=false) const;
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
    inline topology getTopology() {return m_topo;}

private:

    void init();
    void setTopology(topology);
    void update(const CSR& data, size_t n, size_t k, double r, double a, double s);
    size_t getBmu(const CSR& data, const size_t n, double& d) const;
    void stabilize(size_t k);

    /// attributes

    size_t m_height;      // lig x col = nombre de neurones de la carte
    size_t m_width;
    size_t m_dim;  // taille du vecteur

    topology m_topo;
	int m_verbose;
    double (*fdist) (int, int, int, int, double&);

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
    BSom(size_t, size_t, size_t, topology=RECT, int=0, long long seed=-1);
    BSom(const std::string& filename, topology=RECT, int=0, long long seed=-1);
    ~BSom();

    void train(const CSR&, size_t tcoef,
               float r0, float rN=0.f, float stdCoef=0.3, cooling rc=LINEAR);

    void getBmus(const CSR&, size_t * const bmus, float * const dsts, size_t * const second=NULL, bool correct=false) const;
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
    inline topology getTopology() { return m_topo; }

private:

    void init();
    void setTopology(topology);
    void update(const CSR& data, const float r, const float s, size_t * const bmus);
    //size_t getBmu(const sparse_vec& v, float& d) const;
    void trainOneEpoch(const CSR&, float radius, float stdCoef,
                       size_t * const bmus, float * const dsts);

    /// attributes

    size_t m_height;      // lig x col = nombre de neurones de la carte
    size_t m_width;
    size_t m_dim;  // taille du vecteur

    topology m_topo;
    int m_verbose;
    double (*fdist) (int, int, int, int, double&);

    std::mt19937_64 m_rng;  // codebook init

    float* codebook;
};

}

#endif // SOM_H_INCLUDED
