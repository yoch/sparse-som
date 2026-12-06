#include "som.h"

#include <stdexcept>

#include <cstdlib>
#include <random>
#include <ctime>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <cfloat>
#include <cmath>
#include <cassert>
#include <sstream>
#include <cstdint>

#if defined(_OPENMP)
    #include <omp.h>
#endif

using namespace std;
using namespace som;

#if defined(_MSC_VER)
    using idx_t = int;
#else
    using idx_t = unsigned int;
#endif


size_t NBSTABLES = 0;
#define EPSILON 1.e-50

//#define HEX_H 0.8660254037844386
#define SQRT2 1.4142135623730951


// IO buffer for writing (64 Mo by default, see SOM_IO_BUFSIZE in som.h)
#define BUFSIZE ((size_t) SOM_IO_BUFSIZE)
static float iobuf[BUFSIZE];


Som::Som(size_t h, size_t w, size_t d, topology topo, int verbose, long long seed, bool toroidal) :
    m_height(h),
    m_width(w),
    m_dim(d),
    m_topo(topo),
    m_toroidal(toroidal),
    m_verbose(verbose),
    m_rng(make_seed(seed))
{
    check_toroidal_grid(m_topo, m_toroidal, m_height);
    codebook = new double[h*w*d];

    // randomly init values
    init();
}

Som::Som(const std::string& filename, topology topo, int verbose, long long seed, bool toroidal) :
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

    read_codebook_header(myfile, filename, sizeof(double), m_height, m_width, m_dim);
    check_toroidal_grid(m_topo, m_toroidal, m_height);

    const size_t sz = m_height * m_width * m_dim;

    // the codebook is stored as float32 values
    codebook = read_codebook_values<double>(myfile, sz, filename);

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

Som::~Som()
{
    delete [] codebook;
}

void Som::init()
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


void Som::initFromData(const CSR& data)
{
    init_codebook_from_data(data, codebook, m_height * m_width, m_dim, m_rng);
}

void Som::getBmus(const CSR& data, size_t * const bmus, double * const dsts, size_t * const second, bool correct) const
{
    find_bmus(data, codebook, m_height * m_width, m_dim, bmus, dsts, second, correct);
}

void Som::train(const CSR& data, size_t tmax,
           double radius0, double alpha0, double radiusN, double alphaN,
           double stdCoeff, cooling rcool, cooling acool)
{
    NBSTABLES = 0;

    // Important: ensure that _sqsum is correctly initialized
    assert (data._sqsum != NULL);

    if (tmax == 0 || data.nrows <= 0)
        return;

    double tm = 0.;

    if (m_verbose > 0)
    {
        cout << "Start learning..." << endl;

        tm = get_wall_time();
    }

    const size_t nunits = m_height * m_width;

    // helpers, allocated before the codebook is transposed in place
    vector<double> squared_sum(nunits);     // {w_k}^2
    vector<double> w_coeff(nunits, 1.);     // unit k is w_coeff[k] times its stored values
    vector<double> wvprod(nunits);          // stored w_k . x of the current sample
    vector<double> upd_coeff(nunits);       // a / w_coeff[k] of the current update

    // The codebook is used feature-major (W_T, dim rows of nunits values): a
    // step reads, then updates, the rows of the sample's features only.
    // Large codebooks are transposed in place, smaller ones copied.
    FeatureMajor<double> W_T(codebook, nunits, m_dim);
    double * const wt = W_T.data();
    som_simd::col_sqsum(wt, nunits, m_dim, squared_sum.data());

    double Qe = 0;
    const size_t percent = max<size_t>(1, tmax / 100);

    uniform_int_distribution<size_t> uidist(0, data.nrows-1);

    for (size_t t=1; t <= tmax; ++t)
    {
        double radius, alpha;
        const double ratio = ((double)t / tmax);

        switch (rcool) {
        case EXPONENTIAL:
            radius = radius0 * pow(radiusN / radius0, ratio);
            break;
        case LINEAR:
        default:
            radius = radiusN + (radius0 - radiusN) * (1. - ratio);
            break;
        }

        switch (acool) {
        case EXPONENTIAL:
            alpha = alpha0 * pow(alphaN / alpha0, ratio);
            break;
        case LINEAR:
        default:
            alpha = alphaN + (alpha0 - alphaN) * (1. - ratio);
            break;
        }

        const size_t n = uidist(m_rng);
        const int ind = data.indptr[n];
        const size_t vsz = data.indptr[n+1] - ind;
        const float * const vsp = &data.data[ind];
        const int * const vind = &data.indices[ind];

        // Get the best match unit, with the fast squared euclidean distance
        // (invariant by v^2): w^2 - 2 w.v
        som_simd::dot(vsp, vind, vsz, wt, nunits, nunits, wvprod.data());
        size_t kStar = 0;
        double dStar = DBL_MAX;
        for (size_t k=0; k < nunits; ++k)
        {
            const double dst = squared_sum[k] - 2 * (wvprod[k] * w_coeff[k]);
            if (dst < dStar)
            {
                kStar = k;
                dStar = dst;
            }
        }

        // Update the units within the cutoff (topology distance <= radius + 1),
        // the same set of units as the batch update: w_{t+1} = b w_t + a v is
        // stored as w_coeff *= b and the stored values += (a / w_coeff) v, one
        // span of consecutive units at a time
        size_t span0 = 0, span1 = 0;
        auto flush = [&]()
        {
            for (size_t it=0; it < vsz && span1 > span0; ++it)
                som_simd::axpy((double) vsp[it], upd_coeff.data() + span0,
                               wt + (size_t) vind[it] * nunits + span0, span1 - span0);
            span0 = span1 = 0;
        };
        for_each_unit_within(m_topo, m_toroidal, (int) m_height, (int) m_width,
                             (int) (kStar / m_width), (int) (kStar % m_width), radius + 1,
                             [&](int i, int j, double d2)
        {
            const size_t idx = i * m_width + j;
            const double h = neighborhood(d2, radius, stdCoeff);
            if (h == 0.)
                return;

            const double a = alpha * h;
            const double b = 1. - a;

            if (b == 0.)
            {
                // w_{t+1} = v exactly; the scaled update would divide by zero
                for (size_t k=0; k < m_dim; ++k)
                    wt[k * nunits + idx] = 0.;
                for (size_t it=0; it < vsz; ++it)
                    wt[(size_t) vind[it] * nunits + idx] = vsp[it];
                w_coeff[idx] = 1.;
                squared_sum[idx] = data._sqsum[n];
                return;
            }

            // calculate and store {w_{t+1}}^2
            squared_sum[idx] = squared(b) * squared_sum[idx] +
                               2 * a * b * w_coeff[idx] * wvprod[idx] +
                               squared(a) * data._sqsum[n];

            w_coeff[idx] *= b;  // do that before using in expression below
            upd_coeff[idx] = a / w_coeff[idx];

            if (span1 != idx)
                flush();
            if (span1 == span0)
                span0 = idx;
            span1 = idx + 1;

            if (w_coeff[idx] < EPSILON)
            {
                // stabilize: apply the coefficient to the stored values
                flush();
                const double c = w_coeff[idx];
                for (size_t k=0; k < m_dim; ++k)
                    wt[k * nunits + idx] *= c;
                w_coeff[idx] = 1.;
                ++NBSTABLES;
            }
        });
        flush();

        if (m_verbose > 1)
        {
            // correct dStar value
            dStar += data._sqsum[n];
            Qe += sqrt(max(0., dStar));
            if (t % percent == 0)
            {
                cout << "  " << t / percent << "% (" << t << " / " << tmax << ")"
                    << " - r = " << radius << ", a = " << alpha
                    << " - approx. QE " << Qe / percent << endl;
                Qe = 0; // reinit Qe count
            }
        }
    }

    // stabilize all units
#pragma omp parallel for schedule(static)
    for (idx_t k=0; k < (idx_t) m_dim; ++k)
    {
        double * const row = wt + (size_t) k * nunits;
        for (size_t u=0; u < nunits; ++u)
            row[u] *= w_coeff[u];
    }
    NBSTABLES += nunits;

    W_T.restore();

    if (m_verbose > 0)
    {
        tm = get_wall_time() - tm;

        cout << "Finished: elapsed : " << tm << "s" << endl;
        if (m_verbose > 1)
        {
            cout << "  coeffs rescaled " << NBSTABLES << " times" << endl;
        }
    }
}

double Som::topographicError(size_t * const bmus, size_t * const second, size_t n) const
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

void Som::dump(const std::string& filename, bool binary) const
{
    ofstream myfile;
    myfile.open(filename, ios::binary);

    if (!myfile.is_open())
        throw "unable to open " + filename;

    myfile << m_height << ' ' << m_width << ' ' << m_dim << '\n';

    if (binary)
    {
        const size_t sz = m_height * m_width * m_dim;
        for (size_t k=0; k < sz; k += BUFSIZE)
        {
            size_t towrite = min<size_t>(BUFSIZE, sz - k);
            copy(codebook + k, codebook + k + towrite, iobuf);
            myfile.write((const char*)iobuf, towrite * sizeof(*iobuf));
        }
    }
    else
    {
        for (size_t k=0; k < m_height*m_width; ++k)
        {
            double *w = codebook + k * m_dim;
            for (size_t i=0; i < m_dim; ++i)
                myfile << w[i] << ' ';
            myfile << '\n';
        }
    }

    myfile.close();
}

/*
void Som::dumpSparse(const string& filename, double epsilon) const
{
    ofstream myfile;
    myfile.open(filename);

    if (!myfile.is_open())
        throw "unable to open " + filename;

    size_t cnt=0;

    //myfile << '#' << m_height << ' ' << m_width << ' ' << m_dim << endl;
    for (size_t k=0; k < m_height*m_width; ++k)
    {
        double *w = codebook + k * m_dim;
        for (size_t i=0; i<m_dim; ++i)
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

vector<label_counter> Som::calibrate(const dataset& dataSet) const
{
    size_t * bmus = new size_t[dataSet.nrows];
    double * dsts = new double[dataSet.nrows];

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

void Som::classify(const dataset& dataSet, const string& filename, bool cnt) const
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
