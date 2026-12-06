#ifndef PROJECTOR_H_INCLUDED
#define PROJECTOR_H_INCLUDED

// included by som.h, after the grid distances, the codebook IO and the BMU
// search (find_bmus_T) it uses

#include "data.h"
#include "simd_kernels.h"
#include <cstddef>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace som {

// values per read when a projector loads a codebook file (overridable for tests)
#ifndef SOM_PROJ_IO_CHUNK
#define SOM_PROJ_IO_CHUNK 1048576
#endif

/*
 * Read-only frozen projection snapshot of a codebook, in float (as BSom) or
 * double (as Som).
 *
 * Owns an immutable feature-major copy W_T[dim][nunits] of the codebook
 * and the double-precision squared prototype norms w2[0..nunits-1], and
 * finds the BMUs with find_bmus_T (som.h), on the shared SIMD kernels. It is built from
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
        if (data.nrows > 0)
            find_bmus_T(data, m_wt.data(), m_w2.data(), m_nunits, m_dim, bmus, dsts, second, correct);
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
    inline size_t memoryBytes() const { return m_wt.size() * sizeof(T) + m_w2.size() * sizeof(double); }

private:
    size_t m_height;
    size_t m_width;
    size_t m_dim;
    size_t m_nunits;
    topology m_topo;
    bool m_toroidal;
    std::vector<T> m_wt;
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
        som_simd::transpose_block(src, src_stride, nu, nj, m_wt.data() + j0 * m_nunits + u0, m_nunits);
#pragma omp parallel for schedule(static)
        for (ptrdiff_t u = 0; u < (ptrdiff_t)nu; ++u) {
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
            m_wt.assign(sz, T(0));
            m_w2.assign(m_nunits, 0.);
            store(cb.get(), m_dim, 0, m_nunits, 0, m_dim);
            return;
        }

        m_wt.assign(sz, T(0));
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
