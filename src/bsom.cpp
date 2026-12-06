#include "som.h"

#include <stdexcept>

#include <random>
#include <ctime>
#include <cassert>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <iostream>
#include <sstream>
#include <cstdint>
#include <functional>

#if defined(_OPENMP)
    #include <omp.h>
#endif

using namespace std;
using namespace som;

namespace {

// the rows of `data` by column (feature): rows in increasing order
struct CSC
{
    vector<int> colptr;
    vector<int> rows;
    vector<float> vals;

    CSC(const CSR& data, size_t dim) : colptr(dim + 1, 0), rows(data.nnz), vals(data.nnz)
    {
        for (int p = 0; p < data.nnz; ++p)
            ++colptr[data.indices[p] + 1];
        for (size_t d = 0; d < dim; ++d)
            colptr[d + 1] += colptr[d];
        vector<int> next(colptr.begin(), colptr.end() - 1);
        for (int i = 0; i < data.nrows; ++i)
            for (int p = data.indptr[i]; p < data.indptr[i + 1]; ++p)
            {
                const int q = next[data.indices[p]]++;
                rows[q] = i;
                vals[q] = data.data[p];
            }
    }
};

/*
 * Batch update of the feature-major codebook W_T (dim rows of N units):
 *
 *     w_u = sum_n h(bmu_n, u) x_n / sum_n h(bmu_n, u)
 *
 * for each unit u whose denominator is not zero (the others keep their
 * values), with the neighborhood h (in float) of the units within the cutoff
 * (grid distance <= radius + 1, see for_each_unit_within). Both sums are
 * taken in float, in row order, as unit by unit over the rows: per feature,
 * each of the feature's rows adds h x_n to the units around its BMU. The
 * weights h of the units around each BMU are held as lists when the
 * neighborhoods are small, else as dense rows of a matrix, by tiles of 256
 * units (bounded memory), added with som_simd::axpy.
 *
 * Features are processed in parallel by blocks of 256, each by one thread:
 * the result does not depend on the threads. The squared norms of the units
 * are summed into w2 on the way (per block, then the blocks in order).
 */
void update_T(const CSC& csc, const size_t nrows, const size_t height, const size_t width,
              const size_t dim, const topology topo, const bool toroidal,
              const float radius, const float stdCoef, const size_t * const bmus,
              float * const W_T, double * const w2)
{
    const size_t N = height * width;
    // the BMUs ("active" units) and the BMU of each row among them
    vector<int> act_of(N, -1), row_act(nrows);
    vector<size_t> act;
    for (size_t n = 0; n < nrows; ++n)
    {
        if (act_of[bmus[n]] < 0)
            act_of[bmus[n]] = 0;
    }
    for (size_t u = 0; u < N; ++u)
        if (act_of[u] == 0)
        {
            act_of[u] = (int) act.size();
            act.push_back(u);
        }
    for (size_t n = 0; n < nrows; ++n)
        row_act[n] = act_of[bmus[n]];
    const size_t nact = act.size();

    // the units around a BMU and their neighborhood weights h
    const double cutoff = radius + 1;
    auto around = [&](size_t a, const std::function<void(size_t, float)>& f)
    {
        const size_t ua = act[a];
        for_each_unit_within(topo, toroidal, (int) height, (int) width,
                             (int) (ua / width), (int) (ua % width), cutoff,
                             [&](int i, int j, double d2)
        {
            const float h = neighborhood(d2, radius, stdCoef);
            if (h != 0.f)
                f((size_t) i * width + j, h);
        });
    };
    vector<size_t> deg(nact + 1, 0);
    for (size_t a = 0; a < nact; ++a)
        around(a, [&](size_t, float) { ++deg[a + 1]; });
    for (size_t a = 0; a < nact; ++a)
        deg[a + 1] += deg[a];
    const size_t npairs = deg[nact];

    vector<float> denom(N, 0.f);
    const size_t B = 256;
    const size_t nblocks = (dim + B - 1) / B;
    vector<double> w2_blocks(nblocks * N, 0.);

    // units [u0, u0 + ucnt) of feature d: the numerators, from the feature's
    // rows (add(a, x, row) adds h x to the units around BMU a), divided by
    // the denominators
    auto update_feature = [&](size_t d, size_t u0, size_t ucnt,
                              const std::function<void(int, float, float*)>& add)
    {
        float * const row = W_T + d * N;
        for (size_t u = u0; u < u0 + ucnt; ++u)
            if (denom[u] != 0.f)
                row[u] = 0.f;
        for (int p = csc.colptr[d]; p < csc.colptr[d + 1]; ++p)
            add(row_act[csc.rows[p]], csc.vals[p], row);
        for (size_t u = u0; u < u0 + ucnt; ++u)
            if (denom[u] != 0.f)
                row[u] = row[u] / denom[u];
    };
    auto add_w2 = [&](size_t b, size_t u0, size_t ucnt)
    {
        double * const dst = w2_blocks.data() + b * N;
        for (size_t d = b * B; d < min(dim, (b + 1) * B); ++d)
        {
            const float * const row = W_T + d * N;
            for (size_t u = u0; u < u0 + ucnt; ++u)
                dst[u] += (double) row[u] * row[u];
        }
    };

    if (npairs <= nact * N / 4)
    {
        // sparse weights: the units around each BMU
        vector<uint32_t> unit(npairs);
        vector<float> wgt(npairs);
        for (size_t a = 0; a < nact; ++a)
        {
            size_t q = deg[a];
            around(a, [&](size_t u, float h) { unit[q] = (uint32_t) u; wgt[q] = h; ++q; });
        }
        for (size_t n = 0; n < nrows; ++n)
            for (size_t q = deg[row_act[n]]; q < deg[row_act[n] + 1]; ++q)
                denom[unit[q]] += wgt[q];
        const std::function<void(int, float, float*)> add = [&](int a, float x, float * row)
        {
            for (size_t q = deg[a]; q < deg[a + 1]; ++q)
                row[unit[q]] = row[unit[q]] + wgt[q] * x;
        };
#pragma omp parallel for schedule(dynamic, 1)
        for (ptrdiff_t b = 0; b < (ptrdiff_t) nblocks; ++b)
        {
            for (size_t d = b * B; d < min(dim, (b + 1) * B); ++d)
                update_feature(d, 0, N, add);
            add_w2(b, 0, N);
        }
    }
    else
    {
        // dense weights, by tiles of units: M[a][u - u0] = h(a, u)
        const size_t U_TILE = 256;
        vector<float> M(nact * min(U_TILE, N));
        for (size_t u0 = 0; u0 < N; u0 += U_TILE)
        {
            const size_t ucnt = min(U_TILE, N - u0);
            fill(M.begin(), M.end(), 0.f);
            for (size_t a = 0; a < nact; ++a)
                around(a, [&](size_t u, float h)
                {
                    if (u >= u0 && u < u0 + ucnt)
                        M[a * ucnt + (u - u0)] = h;
                });
            for (size_t n = 0; n < nrows; ++n)
                som_simd::axpy(1.f, M.data() + row_act[n] * ucnt, denom.data() + u0, ucnt);
            const std::function<void(int, float, float*)> add = [&](int a, float x, float * row)
            {
                som_simd::axpy(x, M.data() + a * ucnt, row + u0, ucnt);
            };
#pragma omp parallel for schedule(dynamic, 1)
            for (ptrdiff_t b = 0; b < (ptrdiff_t) nblocks; ++b)
            {
                for (size_t d = b * B; d < min(dim, (b + 1) * B); ++d)
                    update_feature(d, u0, ucnt, add);
                add_w2(b, u0, ucnt);
            }
        }
    }

    fill_n(w2, N, 0.);
    for (size_t b = 0; b < nblocks; ++b)
        for (size_t u = 0; u < N; ++u)
            w2[u] += w2_blocks[b * N + u];
}

} // anonymous namespace

#if defined(_MSC_VER)
    using idx_t = int;
#else
    using idx_t = unsigned int;
#endif


//#define HEX_H 0.8660254037844386

//size_t SKIPPED = 0;


BSom::BSom(size_t h, size_t w, size_t d, topology topo, int verbose, long long seed, bool toroidal) :
    m_height(h),
    m_width(w),
    m_dim(d),
    m_topo(topo),
    m_toroidal(toroidal),
    m_verbose(verbose),
    m_rng(make_seed(seed))
{
    check_toroidal_grid(m_topo, m_toroidal, m_height);
    codebook = new float[h*w*d];

    init();
}

BSom::BSom(const std::string& filename, topology topo, int verbose, long long seed, bool toroidal) :
    m_topo(topo),
    m_toroidal(toroidal),
    m_verbose(verbose),
    m_rng(make_seed(seed))
{
    ifstream myfile;
    myfile.open(filename, ios::binary);

    if (!myfile.is_open())
        throw "unable to open " + filename;

    if (m_verbose > 0)
    {
        cout << "loading codebook...";
        cout.flush();
    }

    read_codebook_header(myfile, filename, sizeof(float), m_height, m_width, m_dim);
    check_toroidal_grid(m_topo, m_toroidal, m_height);

    const size_t sz = m_height * m_width * m_dim;

    // the codebook is stored as float32 values
    codebook = read_codebook_values<float>(myfile, sz, filename);

    myfile.close();

    if (m_verbose > 0)
    {
        cout << " OK" << endl;
        if (m_verbose > 1)
        {
            cout << "  dimensions: " << m_height << " x " << m_width << " x " << m_dim << endl;
        }
    }
}

BSom::~BSom()
{
    delete [] codebook;
}

/// init codebook at random
void BSom::init()
{
    // sequential, so that a given seed gives the same codebook whatever the
    // number of threads
    uniform_real_distribution<float> dist(0., 1.);
    const size_t sz = m_height * m_width * m_dim;
    for (size_t k=0; k < sz; ++k)
    {
        codebook[k] = dist(m_rng);
    }
}


void BSom::initFromData(const CSR& data)
{
    init_codebook_from_data(data, codebook, m_height * m_width, m_dim, m_rng);
}

void BSom::getBmus(const CSR& data, size_t * const bmus, float * const dsts, size_t * const second, bool correct) const
{
    find_bmus(data, codebook, m_height * m_width, m_dim, bmus, dsts, second, correct);
}

double BSom::topographicError(size_t * const bmus, size_t * const second, size_t n) const
{
    size_t errors = 0;
#pragma omp parallel for reduction(+: errors)
    for (idx_t k=0; k < (idx_t) n; ++k)
    {
        double d2;
        const int y0 = bmus[k] / m_width,
                  x0 = bmus[k] % m_width,
                  y1 = second[k] / m_width,
                  x1 = second[k] % m_width;
        if (gridDist(y0, x0, y1, x1, d2) > 1)
        {
            errors++;
        }
    }
    //cout << endl << errors << " topographic errors on " << n << " samples" << endl;
    return (double) errors / n;
}

void BSom::train(const CSR& data, size_t tmax,
           float radius0, float radiusN, float stdCoef, cooling rcool)
{
    double tm = 0.;
    float radius;

    if (m_verbose > 0)
    {
        cout << "Start learning..." << endl;

        tm = get_wall_time();
    }

    const size_t nunits = m_height * m_width;
    const size_t n = data.nrows > 0 ? data.nrows : 0;

    // helpers, allocated before the codebook is transposed in place
    const CSC csc(data, m_dim);
    vector<double> w2(nunits);
    vector<size_t> bmus(n);
    vector<float> dsts;
    vector<size_t> second;
    // the diagnostics (QE needs X^2)
    const bool correct = m_verbose > 1 && data._sqsum;
    if (m_verbose > 1)
    {
        dsts.resize(n);
        second.resize(n);
    }

    // The codebook is used feature-major (W_T, dim rows of nunits values):
    // the BMU search reads, and the update writes, one feature at a time.
    // Large codebooks are transposed in place, smaller ones copied.
    FeatureMajor<float> W_T(codebook, nunits, m_dim);
    float * const wt = W_T.data();
    som_simd::col_sqsum(wt, nunits, m_dim, w2.data());

    for (size_t t=1; t<=tmax; ++t)
    {
        // epoch t uses ratio (t-1)/(tmax-1): the first epoch uses r0 and the
        // last one rN; a single epoch is the last one, so it uses rN.
        const float ratio = (tmax > 1) ? (double)(t-1) / (tmax-1) : 1.;

        switch (rcool) {
        case EXPONENTIAL:
            radius = radius0 * powf(radiusN / radius0, ratio);
            break;
        case LINEAR:
        default:
            radius = radiusN + (radius0 - radiusN) * (1. - ratio);
            break;
        }

        if (m_verbose > 1)
        {
            cout << "  epoch " << t << " / " << tmax;
            cout << ", r = " << radius;
        }

        // Searching BMUs
        find_bmus_T(data, wt, w2.data(), nunits, m_dim, bmus.data(),
                    m_verbose > 1 ? dsts.data() : (float*) NULL,
                    m_verbose > 1 ? second.data() : (size_t*) NULL, correct);

        // Update phase
        update_T(csc, n, m_height, m_width, m_dim, m_topo, m_toroidal,
                 radius, stdCoef, bmus.data(), wt, w2.data());

        if (m_verbose > 1)
        {
            // Note: in fact, these are the errors of the previous step (before the update)
            if (correct)
            {
                double Qe = 0;
                for (size_t i=0; i<n; ++i)
                    Qe += sqrt(dsts[i]);
                cout << " - QE: " << Qe / n;
            }
            cout << " - TE: " << topographicError(bmus.data(), second.data(), n);
            cout << endl;
        }
    }

    W_T.restore();

    if (m_verbose > 0)
    {
        tm = get_wall_time() - tm;

        cout << "Finished: elapsed " << tm << "s" << endl;
    }
}

void BSom::dump(const std::string& filename, bool binary) const
{
    ofstream myfile;
    myfile.open(filename, ios::binary);

    if (!myfile.is_open())
        throw "unable to open " + filename;

    myfile << m_height << ' ' << m_width << ' ' << m_dim << '\n';

    if (binary)
    {
        myfile.write((const char*) codebook, m_height * m_width * m_dim * sizeof(*codebook));
    }
    else
    {
        for (size_t k=0; k < m_height*m_width; ++k)
        {
            float * w = codebook + k * m_dim;
            for (size_t i=0; i < m_dim; ++i)
                myfile << w[i] << ' ';
            myfile << '\n';
        }
    }

    myfile.close();
}

/*
void BSom::dumpSparse(const string& filename, double epsilon) const
{
    ofstream myfile;
    myfile.open(filename);

    if (!myfile.is_open())
        throw "unable to open " + filename;

    size_t cnt=0;

    //myfile << '#' << m_height << ' ' << m_width << ' ' << m_dim << endl;
    for (size_t k=0; k < m_height * m_width; ++k)
    {
        float * w = codebook + k * m_dim;
        for (size_t i=0; i < m_dim; ++i)
        {
            if (w[i] > epsilon)
            {
                myfile << i << ':' << w[i] << ' ';
                ++cnt;
            }
        }
        myfile << '\n';
    }

    myfile.close();
    cout << cnt << " values written" << endl;
}
*/

vector<label_counter> BSom::calibrate(const dataset& dataSet) const
{
    size_t * bmus = new size_t[dataSet.nrows];
    float * dsts = new float[dataSet.nrows];

    getBmus(dataSet, bmus, dsts);

    vector<label_counter> mappings = vector<label_counter>(m_height*m_width);
    for (int k=0; k < dataSet.nrows; ++k)
    {
        const size_t kStar = bmus[k];
        mappings[kStar][dataSet.labels[k]]++;
    }

    delete [] bmus;
    delete [] dsts;

    return mappings;
}

void BSom::classify(const dataset& dataSet, const string& filename, bool cnt) const
{
    ofstream myfile;
    myfile.open(filename);

    if (!myfile.is_open())
        throw "unable to open " + filename;

    const vector<label_counter> mappings = calibrate(dataSet);

    myfile << "CLASSES = {\n";
    for (size_t k=0; k < mappings.size(); ++k)
    {
        size_t y = k / m_width, x = k % m_width;
        myfile << " (" << y << ',' << x << "): { ";
        for (auto it = mappings[k].begin(); it != mappings[k].end(); ++it)
        {
            myfile << it->first;
            if (cnt)
            {
                myfile << ':' << it->second;
            }
            myfile << ", ";
        }
        myfile << "},\n";
    }
    myfile << "}\n";

    myfile.close();
}
