// Native tests for the CLI data path and codebook IO.
// Build and run with `make test` in src/ (compiled with a tiny IO buffer, so
// that small codebooks span several blocks).

#include "../data.h"
#include "../som.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <iostream>
#include <string>
#include <vector>

using namespace std;

static int failures = 0;

#define CHECK(cond) do { if (!(cond)) { \
    cerr << __FILE__ << ':' << __LINE__ << ": check failed: " #cond << endl; \
    ++failures; } } while (0)

static void write_file(const string& name, const string& content)
{
    ofstream f(name, ios::binary);
    f << content;
}

static string float_str(float v)
{
    char buf[64];
    snprintf(buf, sizeof(buf), "%.9g", v);
    return buf;
}

// dense copy of row n
static vector<double> dense_row(const CSR& m, int n, size_t dim)
{
    vector<double> v(dim, 0.);
    for (int j=m.indptr[n]; j<m.indptr[n+1]; ++j)
        v[m.indices[j]] = m.data[j];
    return v;
}

template<class T>
static double sqdist(const T * w, const vector<double>& v)
{
    double s = 0.;
    for (size_t i=0; i<v.size(); ++i)
        s += (w[i] - v[i]) * (w[i] - v[i]);
    return s;
}

/////////////////////////////// #21: codebook IO ///////////////////////////////

template<class SOM>
static void check_roundtrip(size_t h, size_t w, size_t d)
{
    const string fname = "test_cb.bin";
    SOM a(h, w, d);
    const size_t sz = h * w * d;
    for (size_t k=0; k<sz; ++k)
        a._codebookptr()[k] = 0.1 * k + 1. / 3.;
    a.dump(fname, true);

    SOM b(fname);
    CHECK(b.gety() == h);
    CHECK(b.getx() == w);
    CHECK(b.getz() == d);
    for (size_t k=0; k<sz; ++k)
    {
        // the binary format stores float32 values
        CHECK(b._codebookptr()[k] == (float) a._codebookptr()[k]);
    }
    remove(fname.c_str());
}

template<class SOM>
static void check_load_error(const string& content, const string& expected)
{
    const string fname = "test_bad.bin";
    write_file(fname, content);
    string err;
    try
    {
        SOM s(fname);
    }
    catch(const string& e)
    {
        err = e;
    }
    CHECK(err.find(expected) != string::npos);
    if (err.find(expected) == string::npos)
        cerr << "  got: '" << err << "', expected: '" << expected << "'" << endl;
    remove(fname.c_str());
}

template<class SOM>
static void test_codebook_io()
{
    // SOM_IO_BUFSIZE is 4 floats in this build
    check_roundtrip<SOM>(1, 1, 3);  // single partial block
    check_roundtrip<SOM>(1, 2, 2);  // exactly one block
    check_roundtrip<SOM>(2, 2, 2);  // two full blocks
    check_roundtrip<SOM>(2, 3, 3);  // 18 values: four blocks and a partial one

    string truncated = "2 3 3\n" + string(17 * sizeof(float), '\0');
    check_load_error<SOM>(truncated, "incomplete codebook");
    check_load_error<SOM>("2 3 3\n", "incomplete codebook");
    check_load_error<SOM>("2 x 3\n", "bad header");
    check_load_error<SOM>("0 3 3\n", "bad header");
    check_load_error<SOM>("2 -3 3\n", "bad header");
    // a corrupted header announcing a huge codebook: rejected before allocating
    check_load_error<SOM>("100000 100000 100000\nabcd", "incomplete codebook");
}

template<class SOM>
static void test_seed()
{
    SOM a(3, 2, 5, som::RECT, 0, 42), b(3, 2, 5, som::RECT, 0, 42), c(3, 2, 5, som::RECT, 0, 43);
    SOM r1(3, 2, 5), r2(3, 2, 5);
    bool same_ab = true, same_ac = true, same_r = true;
    for (size_t k=0; k < 30; ++k)
    {
        same_ab &= a._codebookptr()[k] == b._codebookptr()[k];
        same_ac &= a._codebookptr()[k] == c._codebookptr()[k];
        same_r &= r1._codebookptr()[k] == r2._codebookptr()[k];
    }
    CHECK(same_ab);
    CHECK(!same_ac);
    CHECK(!same_r);     // created at the same time, without a seed
}

/////////////////////////////// LIBSVM parser ///////////////////////////////

static void test_parser()
{
    // CRLF line endings, tab separators, blank and comment lines
    write_file("test_parse.txt", "a 0:1 1:2\r\nb\t0:3\t2:1 \r\n\r\n# comment\r\nc \r\n");
    dataset d("test_parse.txt");
    CHECK(d.nrows == 3);
    CHECK(d.ncols == 3);
    CHECK(d.nnz == 4);
    CHECK(d.labels.size() == 3 && d.labels[0] == "a" && d.labels[1] == "b" && d.labels[2] == "c");
    CHECK(d.indptr[1] == 2 && d.indptr[2] == 4 && d.indptr[3] == 4);
    CHECK(d.indices[2] == 0 && d.indices[3] == 2 && d.data[2] == 3.f && d.data[3] == 1.f);
    remove("test_parse.txt");
}

/////////////////////////////// #17: -N normalization ///////////////////////////////

static void test_normalize()
{
    write_file("test_raw.txt",
               "a 0:3 1:4\n"
               "b 0:6 1:8\n"
               "c 2:12 3:5\n"
               "z 1:0\n");

    dataset raw("test_raw.txt");
    raw.normalize();

    // explicit normalization, written with enough digits to round-trip floats
    string normed;
    for (int n=0; n<raw.nrows; ++n)
    {
        normed += raw.labels[n];
        for (int j=raw.indptr[n]; j<raw.indptr[n+1]; ++j)
            normed += " " + to_string(raw.indices[j]) + ":" + float_str(raw.data[j]);
        normed += "\n";
    }
    write_file("test_norm.txt", normed);
    dataset ref("test_norm.txt");

    CHECK(raw.data[0] == 0.6f && raw.data[1] == 0.8f);

    // cached squared norms match the normalized values; zero rows stay zero
    for (int n=0; n<raw.nrows; ++n)
    {
        double s = 0.;
        for (int j=raw.indptr[n]; j<raw.indptr[n+1]; ++j)
            s += (double) raw.data[j] * raw.data[j];
        CHECK(fabs(raw._sqsum[n] - s) < 1e-6);
        CHECK(fabs(raw._sqsum[n] - ref._sqsum[n]) < 1e-6);
    }
    CHECK(raw._sqsum[3] == 0.f && raw.data[raw.indptr[3]] == 0.f);
    CHECK(fabs(raw._sqsum[0] - 1.) < 1e-6);

    // extremes of float32: the norm overflows (3e38) or underflows (1e-45)
    // as a float; both rows are along the diagonal
    {
        write_file("test_ext.txt", "big 0:3e38 1:3e38\ntiny 0:1e-45 1:1e-45\n");
        dataset ext("test_ext.txt");
        ext.normalize();
        for (int j=0; j<4; ++j)
            CHECK(fabs(ext.data[j] - 0.70710678) < 1e-6);
        CHECK(fabs(ext._sqsum[0] - 1.) < 1e-6 && fabs(ext._sqsum[1] - 1.) < 1e-6);
    }

    const size_t dim = raw.ncols;

    // online: same codebook, -N on raw input vs normalized input (rows a and
    // b are equal once normalized, so the random sampling does not matter)
    {
        write_file("test_raw2.txt", "a 0:3 1:4\nb 0:6 1:8\n");
        write_file("test_norm2.txt", "a 0:" + float_str(0.6f) + " 1:" + float_str(0.8f) +
                                     "\nb 0:" + float_str(0.6f) + " 1:" + float_str(0.8f) + "\n");
        dataset r2("test_raw2.txt"), n2("test_norm2.txt");
        r2.normalize();

        const double init[] = {0.9, 0.1,   0.1, 0.9,   1.4, 1.4};
        som::Som s1(3, 1, 2), s2(3, 1, 2);
        copy(init, init + 6, s1._codebookptr());
        copy(init, init + 6, s2._codebookptr());
        s1.train(r2, 4, 0.5, 0.5, 0., 0.1);
        s2.train(n2, 4, 0.5, 0.5, 0., 0.1);
        for (int k=0; k<6; ++k)
            CHECK(fabs(s1._codebookptr()[k] - s2._codebookptr()[k]) < 1e-12);

        size_t bmus[2];
        double dsts[2];
        s1.getBmus(r2, bmus, dsts, NULL, true);
        for (int n=0; n<2; ++n)
        {
            const vector<double> v = dense_row(r2, n, 2);
            size_t best = 0;
            double dbest = 1e300;
            for (size_t k=0; k<3; ++k)
            {
                const double d = sqdist(s1._codebookptr() + 2 * k, v);
                if (d < dbest) { dbest = d; best = k; }
            }
            CHECK(bmus[n] == best);
            CHECK(fabs(dsts[n] - dbest) < 1e-6);
        }
    }

    // batch quantization diagnostics use the cached squared norms
    {
        som::BSom b(1, 2, dim);
        float * cb = b._codebookptr();
        for (size_t i=0; i<2*dim; ++i)
            cb[i] = 0.25f * i;
        vector<size_t> bmus(raw.nrows);
        vector<float> dsts(raw.nrows);
        b.getBmus(raw, bmus.data(), dsts.data(), NULL, true);
        for (int n=0; n<raw.nrows; ++n)
        {
            const vector<double> v = dense_row(raw, n, dim);
            const double d0 = sqdist(cb, v), d1 = sqdist(cb + dim, v);
            CHECK(bmus[n] == (d1 < d0 ? 1u : 0u));
            CHECK(fabs(dsts[n] - min(d0, d1)) < 1e-5);
        }
    }

    remove("test_raw.txt");
    remove("test_norm.txt");
    remove("test_raw2.txt");
    remove("test_norm2.txt");
}


/////////////////////////////// #27: data-based init ///////////////////////////////

template<class SOM>
static void test_init_from_data()
{
    write_file("test_init.txt",
               "a 0:1 2:2\n"
               "b 1:3\n"
               "c 0:4 3:5\n"
               "d 2:6\n");
    dataset ds("test_init.txt");

    // nunits == nrows: all 4 rows sampled distinctly, reproducible with seed
    SOM a(2, 2, ds.ncols, som::RECT, 0, 123);
    SOM b(2, 2, ds.ncols, som::RECT, 0, 123);
    a.initFromData(ds);
    b.initFromData(ds);
    for (size_t k = 0; k < 4 * (size_t)ds.ncols; ++k)
        CHECK(a._codebookptr()[k] == b._codebookptr()[k]);

    // every row of ds appears exactly once in a's codebook
    vector<int> matched(4, 0);
    for (size_t u = 0; u < 4; ++u)
    {
        for (int r = 0; r < 4; ++r)
        {
            const vector<double> v = dense_row(ds, r, ds.ncols);
            if (sqdist(a._codebookptr() + u * ds.ncols, v) == 0.)
                ++matched[r];
        }
    }
    for (int r = 0; r < 4; ++r)
        CHECK(matched[r] == 1);

    // nunits > nrows: every row appears at least once and all units match some row
    SOM big(2, 3, ds.ncols, som::RECT, 0, 99);
    big.initFromData(ds);
    vector<int> matched_big(4, 0);
    for (size_t u = 0; u < 6; ++u)
    {
        bool found = false;
        for (int r = 0; r < 4; ++r)
        {
            const vector<double> v = dense_row(ds, r, ds.ncols);
            if (sqdist(big._codebookptr() + u * ds.ncols, v) == 0.)
            {
                ++matched_big[r];
                found = true;
            }
        }
        CHECK(found);
    }
    for (int r = 0; r < 4; ++r)
        CHECK(matched_big[r] >= 1);

    // empty dataset rejected
    CSR empty;
    string err;
    try { a.initFromData(empty); } catch (const string& e) { err = e; }
    CHECK(err.find("empty") != string::npos);

    remove("test_init.txt");
}

/////////////////////////////// #25: frozen projector ///////////////////////////////

template<class SOM, class D>
static void test_frozen_projector()
{
    write_file("test_proj.txt",
               "a 0:3 1:4\n"
               "b 0:1 2:5\n"
               "c 1:2 3:7\n"
               "d 0:3 1:4\n");
    dataset ds("test_proj.txt");

    SOM s(2, 3, ds.ncols, som::HEXA, 0, 42);
    auto* proj = s.freeze();

    // Exact equivalence with getBmus (both full diagnostics and bmus-only)
    vector<size_t> b_ref(ds.nrows), s_ref(ds.nrows), b_p(ds.nrows), s_p(ds.nrows), b_min(ds.nrows);
    vector<D> d_ref(ds.nrows), d_p(ds.nrows);
    s.getBmus(ds, b_ref.data(), d_ref.data(), s_ref.data(), true);
    proj->getBmus(ds, b_p.data(), d_p.data(), s_p.data(), true);
    proj->getBmus(ds, b_min.data(), (D*)nullptr, nullptr, false);

    for (int i = 0; i < ds.nrows; ++i)
    {
        CHECK(b_p[i] == b_ref[i]);
        CHECK(b_min[i] == b_ref[i]);
        CHECK(s_p[i] == s_ref[i]);
        CHECK(fabs((double)d_p[i] - (double)d_ref[i]) < 1e-6);
    }
    CHECK(fabs(proj->topographicError(b_p.data(), s_p.data(), ds.nrows)
               - s.topographicError(b_ref.data(), s_ref.data(), ds.nrows)) < 1e-12);

    // Immutability: mutating source codebook does NOT affect frozen snapshot
    for (size_t k = 0; k < 6 * (size_t)ds.ncols; ++k)
        s._codebookptr()[k] = 9999.0;

    vector<size_t> b_after(ds.nrows);
    proj->getBmus(ds, b_after.data(), (D*)nullptr, nullptr, false);
    for (int i = 0; i < ds.nrows; ++i)
        CHECK(b_after[i] == b_ref[i]);

    delete proj;
    remove("test_proj.txt");
}

// a projector built from the map, from its codebook in memory and from its
// codebook file gives the same results, with no padding (memoryBytes); the
// file is read by chunks of SOM_PROJ_IO_CHUNK values (tiny in `make test`):
// whole units when dim fits in a chunk, pieces of a unit otherwise
template<class SOM, class T>
static void check_projector_sources(size_t h, size_t w, size_t dim, som::topology topo, bool toroidal)
{
    string content;
    srand(7);
    for (int i = 0; i < 300; ++i) {
        content += "x";
        for (size_t j = 0; j < dim; ++j)
            if (rand() % 4 == 0 || j == (size_t)i % dim)   // at least one value per row
                content += " " + to_string(j) + ":" + float_str((float)(rand() % 1000) / 100.f);
        content += "\n";
    }
    write_file("test_src.txt", content);
    dataset ds("test_src.txt");
    SOM s(h, w, dim, topo, 0, 11, toroidal);
    s.dump("test_src.bin", true);
    SOM loaded("test_src.bin", topo, 0, -1, toroidal);    // float32 values, as in the file

    som::Projector<T>* from_map = loaded.freeze();
    som::Projector<T> from_ptr(loaded._codebookptr(), h, w, dim, topo, toroidal);
    som::Projector<T> from_file("test_src.bin", topo, toroidal);
    som::Projector<float> from_file_f("test_src.bin", topo, toroidal);
    const size_t n = ds.nrows, nunits = h * w;
    CHECK(from_file.memoryBytes() == nunits * dim * sizeof(T) + nunits * sizeof(double));
    CHECK(from_file.gety() == h && from_file.getx() == w && from_file.getz() == dim);
    CHECK(from_file.getTopologyVal() == (int)topo && from_file.isToroidal() == toroidal);

    vector<size_t> b0(n), s0(n), b(n), sec(n);
    vector<T> d0(n), d(n);
    loaded.getBmus(ds, b0.data(), d0.data(), s0.data(), true);
    const double te0 = loaded.topographicError(b0.data(), s0.data(), n);
    const som::Projector<T>* projs[] = {from_map, &from_ptr, &from_file};
    for (const som::Projector<T>* p : projs) {
        p->getBmus(ds, b.data(), d.data(), sec.data(), true);
        for (size_t i = 0; i < n; ++i) {
            CHECK(b[i] == b0[i]);
            CHECK(sec[i] == s0[i]);
            CHECK(fabs((double)d[i] - (double)d0[i]) <= 1e-5 * (1. + fabs((double)d0[i])));
        }
        CHECK(p->topographicError(b.data(), sec.data(), n) == te0);
    }
    // a float projector of the same file: the same winners
    vector<float> df(n);
    from_file_f.getBmus(ds, b.data(), df.data(), sec.data(), true);
    for (size_t i = 0; i < n; ++i)
        CHECK(b[i] == b0[i]);
    delete from_map;
    remove("test_src.txt");
    remove("test_src.bin");
}

template<class SOM, class T>
static void test_projector_sources()
{
    // 81 units: vector blocks of 64, 16 or 8 units and a scalar tail;
    // dim 37 is read by pieces of units, dims 3 and 10 by whole units
    check_projector_sources<SOM, T>(9, 9, 37, som::RECT, false);
    check_projector_sources<SOM, T>(4, 5, 3, som::HEXA, true);
    check_projector_sources<SOM, T>(1, 3, 10, som::CIRC, false);
}

static void test_projector_file_errors()
{
    string err;
    try { som::Projector<float> p("no_such_codebook.bin", som::RECT); }
    catch (const std::runtime_error& e) { err = e.what(); }
    CHECK(err == "unable to open no_such_codebook.bin");

    write_file("test_bad.bin", "2 x 3\n");
    err.clear();
    try { som::Projector<double> p("test_bad.bin", som::RECT); }
    catch (const std::runtime_error& e) { err = e.what(); }
    CHECK(err == "bad header in test_bad.bin");

    // 2 x 2 x 3 values announced, 11 present
    write_file("test_bad.bin", "2 2 3\n" + string(11 * sizeof(float), '\0'));
    err.clear();
    try { som::Projector<float> p("test_bad.bin", som::RECT); }
    catch (const std::runtime_error& e) { err = e.what(); }
    CHECK(err == "incomplete codebook in test_bad.bin");

    // toroidal HEXA needs an even number of rows
    write_file("test_bad.bin", "3 2 1\n" + string(6 * sizeof(float), '\0'));
    err.clear();
    try { som::Projector<float> p("test_bad.bin", som::HEXA, true); }
    catch (const std::invalid_argument& e) { err = e.what(); }
    CHECK(err.find("even number of rows") != string::npos);
    err.clear();
    const float cb[6] = {0, 0, 0, 0, 0, 0};
    try { som::Projector<float> p(cb, 3, 2, 1, som::HEXA, true); }
    catch (const std::invalid_argument& e) { err = e.what(); }
    CHECK(err.find("even number of rows") != string::npos);
    // a map with no unit
    for (size_t h : {0, 1})
    {
        err.clear();
        try { som::Projector<float> p(cb, h, 1 - h, 1, som::RECT); }
        catch (const std::invalid_argument& e) { err = e.what(); }
        CHECK(err == "map height and width must be positive, got " + to_string(h) + " x " + to_string(1 - h));
    }
    remove("test_bad.bin");
}

/////////////////////////////// toroidal topology ///////////////////////////////

static void test_toroidal_distances()
{
    double d2 = 0.;
    // 4x6 grid: opposite edges are at distance 1
    CHECK(fabs(eucdist_toroidal(0, 0, 3, 0, 4, 6, d2) - 1.0) < 1e-12 && fabs(d2 - 1.0) < 1e-12);
    CHECK(fabs(eucdist_toroidal(0, 0, 0, 5, 4, 6, d2) - 1.0) < 1e-12 && fabs(d2 - 1.0) < 1e-12);
    CHECK(fabs(eucdist_toroidal(0, 0, 3, 5, 4, 6, d2) - sqrt(2.0)) < 1e-12 && fabs(d2 - 2.0) < 1e-12);

    CHECK(fabs(rectdist_toroidal(0, 0, 3, 5, 4, 6, d2) - 1.0) < 1e-12 && fabs(d2 - 2.0) < 1e-12);
    CHECK(fabs(rectdist_toroidal(0, 0, 2, 3, 4, 6, d2) - 3.0) < 1e-12 && fabs(d2 - 13.0) < 1e-12);

    // 4x6 HEXA toroidal: every cell must have exactly 6 unit neighbors
    for (int y = 0; y < 4; ++y)
    {
        for (int x = 0; x < 6; ++x)
        {
            int count = 0;
            for (int i = 0; i < 4; ++i)
            {
                for (int j = 0; j < 6; ++j)
                {
                    if (i == y && j == x) continue;
                    double d = eucdist_hexa_toroidal(y, x, i, j, 4, 6, d2);
                    double d_rev = eucdist_hexa_toroidal(i, j, y, x, 4, 6, d2);
                    CHECK(fabs(d - d_rev) < 1e-12);
                    if (d <= 1.0 + 1e-9)
                    {
                        CHECK(fabs(d - 1.0) < 1e-12);
                        ++count;
                    }
                }
            }
            CHECK(count == 6);
        }
    }
}

// a map with no unit is rejected by the constructor, before any allocation
// (the BMU search used to read past an empty codebook)
template<class SOM>
static void test_empty_grid()
{
    const size_t sizes[][2] = {{0, 1}, {1, 0}, {0, 0}};
    for (const auto& hw : sizes)
        for (bool toroidal : {false, true})
        {
            string err;
            try { SOM bad(hw[0], hw[1], 3, som::RECT, 0, 0, toroidal); }
            catch (const std::invalid_argument& e) { err = e.what(); }
            CHECK(err == "map height and width must be positive, got "
                         + to_string(hw[0]) + " x " + to_string(hw[1]));
        }
    SOM one(1, 1, 3);   // the smallest map is still accepted
    CHECK(one.getx() == 1 && one.gety() == 1);
}

template<class SOM>
static void test_toroidal_som_behavior()
{
    // odd-height toroidal HEXA is rejected
    string err;
    try { SOM bad(5, 6, 2, som::HEXA, 0, 0, true); }
    catch (const std::invalid_argument& e) { err = e.what(); }
    CHECK(err.find("even number of rows") != string::npos);

    // 1-row toroidal HEXA is allowed
    SOM row1(1, 4, 2, som::HEXA, 0, 0, true);
    CHECK(row1.isToroidal());

    // topographicError wraps across opposite edges for RECT, CIRC, HEXA
    {
        SOM s(4, 6, 2, som::RECT, 0, 0, true);
        CHECK(s.isToroidal());
        size_t b[3] = {0, 0, 0};            // (0,0)
        size_t sec[3] = {5, 18, 23};        // (0,5), (3,0), (3,5): all RECT neighbors on 4x6 torus
        CHECK(s.topographicError(b, sec, 3) == 0.0);

        SOM sp(4, 6, 2, som::RECT, 0, 0, false);
        CHECK(!sp.isToroidal());
        CHECK(sp.topographicError(b, sec, 3) == 1.0);
    }
    {
        SOM s(4, 6, 2, som::CIRC, 0, 0, true);
        size_t b[2] = {0, 0};
        size_t sec_adj[2] = {5, 18};        // (0,5), (3,0) -> distance 1
        size_t sec_diag[1] = {23};          // (3,5) -> sqrt(2) > 1
        CHECK(s.topographicError(b, sec_adj, 2) == 0.0);
        CHECK(s.topographicError(b, sec_diag, 1) == 1.0);
    }
    {
        SOM s(4, 6, 2, som::HEXA, 0, 0, true);
        // (0,0) wraps vertically to row 3 (odd): (3,5) has x=5.5 -> dx=0.5, dy=1 -> dist=1
        // (3,0) has x=0.5 -> dx=0.5, dy=1 -> dist=1
        size_t b[2] = {0, 0};
        size_t sec[2] = {3 * 6 + 5, 3 * 6 + 0};
        CHECK(s.topographicError(b, sec, 2) == 0.0);
    }
}

static void test_toroidal_online_update_wraps()
{
    write_file("test_tor.txt", "a 0:1 1:2\n");
    dataset d("test_tor.txt");

    // 4x6 RECT toroidal: winner is (0, 0), radius=0.5 -> cutoff=1.5 -> wraps to (0,5), (3,0), (3,5)
    som::Som s(4, 6, 2, som::RECT, 0, 0, true);
    for (size_t k = 0; k < 24; ++k)
    {
        s._codebookptr()[2 * k] = 5.0;
        s._codebookptr()[2 * k + 1] = 5.0;
    }
    s._codebookptr()[0] = 1.0;
    s._codebookptr()[1] = 1.0;

    const double radius = 0.5, stdc = 1.0, alpha = 0.5;
    s.train(d, 1, radius, alpha, radius, alpha, stdc);

    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 6; ++j)
        {
            double d2 = 0.;
            double dist = rectdist_toroidal(0, 0, i, j, 4, 6, d2);
            const size_t k = i * 6 + j;
            const double init0 = (k == 0) ? 1.0 : 5.0;
            const double init1 = (k == 0) ? 1.0 : 5.0;
            double exp0 = init0, exp1 = init1;
            if (dist <= radius + 1.0)
            {
                const double w = alpha * exp(-d2 / (2.0 * radius * stdc * radius * stdc));
                exp0 += w * (1.0 - init0);
                exp1 += w * (2.0 - init1);
            }
            CHECK(fabs(s._codebookptr()[2 * k] - exp0) < 1e-12);
            CHECK(fabs(s._codebookptr()[2 * k + 1] - exp1) < 1e-12);
        }
    }

    // Also verify full-grid wrap (large radius >= H, W) does not double-update any unit
    som::Som s2(4, 4, 2, som::RECT, 0, 0, true);
    for (size_t k = 0; k < 16; ++k)
    {
        s2._codebookptr()[2 * k] = 5.0;
        s2._codebookptr()[2 * k + 1] = 5.0;
    }
    s2._codebookptr()[0] = 1.0;
    s2._codebookptr()[1] = 1.0;
    s2.train(d, 1, 5.0, alpha, 5.0, alpha, stdc);
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            double d2 = 0.;
            rectdist_toroidal(0, 0, i, j, 4, 4, d2);
            const size_t k = i * 4 + j;
            const double init0 = (k == 0) ? 1.0 : 5.0;
            const double init1 = (k == 0) ? 1.0 : 5.0;
            const double w = alpha * exp(-d2 / (2.0 * 5.0 * stdc * 5.0 * stdc));
            CHECK(fabs(s2._codebookptr()[2 * k] - (init0 + w * (1.0 - init0))) < 1e-12);
            CHECK(fabs(s2._codebookptr()[2 * k + 1] - (init1 + w * (2.0 - init1))) < 1e-12);
        }
    }

    remove("test_tor.txt");
}

/////////////////////////////// off-support mass ///////////////////////////////

template<class SOM>
static void test_offsupport_mass()
{
    // w2 - (squares on the row's columns) cancels: (1e8, 1) vs (1e8, 0)
    write_file("test_off.txt", "a 0:100000000\n");
    dataset ds("test_off.txt");
    SOM s(1, 2, 2);
    const double cb[] = {1e8, 1., 1e8, 0.};
    copy(cb, cb + 4, s._codebookptr());
    size_t bmu, second;
    typename std::remove_pointer<decltype(s._codebookptr())>::type dst;
    s.getBmus(ds, &bmu, &dst, &second, true);
    CHECK(bmu == 1 && second == 0 && dst == 0);

    SOM one(1, 1, 2);
    copy(cb, cb + 2, one._codebookptr());
    one.getBmus(ds, &bmu, &dst, NULL, true);
    CHECK(bmu == 0 && dst == 1);
    remove("test_off.txt");

    // a zero prototype: distance |x|^2, no mass outside the row's columns
    const int c0[] = {1};
    const float x0[] = {3.f};
    const double zero[] = {0., 0., 0.};
    CHECK(sparse_sqdist(x0, c0, 1, zero, 0., 3) == 9.);

    // columns in any order
    const int cols[] = {3, 0};
    const double w[] = {1e8, 2., 3., 1e8, 4.};
    CHECK(offsupport_sqsum(cols, 2, w, 5) == 4. + 9. + 16.);
    CHECK(offsupport_sqsum(cols, 0, w, 5) == 2e16 + 4. + 9. + 16.);
}

/////////////////////////////// tiny radius & SIMD determinism ///////////////////////////////

static void test_tiny_final_radius_native()
{
    write_file("test_tiny.txt", "a 0:1 1:0\nb 0:0 1:1\n");
    dataset ds("test_tiny.txt");
    const double radii[3] = {1e-200, 1e-160, 5e-324};
    for (int ri = 0; ri < 3; ++ri)
    {
        som::Som s(3, 4, 2, som::RECT, 0, 7);
        s.train(ds, 20, 2.0, 0.5, radii[ri], 1e-3);
        for (size_t k = 0; k < 24; ++k)
            CHECK(isfinite(s._codebookptr()[k]));

        som::BSom b(3, 4, 2, som::RECT, 0, 7);
        b.train(ds, 3, 2.0f, (float)radii[ri]);
        for (size_t k = 0; k < 24; ++k)
            CHECK(isfinite(b._codebookptr()[k]));
    }
    remove("test_tiny.txt");
}

// InplaceTranspose: forward is the transpose and backward undoes it, for
// shapes and budgets giving one or many panels, with or without a last
// partial panel
template<class T>
static void test_inplace_transpose()
{
    const size_t shapes[][2] = {{1, 1}, {1, 7}, {7, 1}, {2, 2}, {2, 3}, {3, 2}, {5, 17},
                                {17, 5}, {25, 1000}, {1000, 25}, {64, 64}, {33, 97}};
    const size_t budgets[] = {0, 1, 3 * sizeof(T), 40 * sizeof(T), 1000 * sizeof(T), 2u << 20};
    for (const auto& sh : shapes)
        for (size_t budget : budgets)
        {
            const size_t R = sh[0], C = sh[1];
            vector<T> a(R * C), ref(R * C);
            for (size_t i = 0; i < a.size(); ++i)
                a[i] = (T) i;
            for (size_t r = 0; r < R; ++r)
                for (size_t c = 0; c < C; ++c)
                    ref[c * R + r] = a[r * C + c];
            const vector<T> orig = a;
            som_simd::InplaceTranspose<T> tr(R, C, budget);
            tr.forward(a.data());
            CHECK(a == ref);
            tr.backward(a.data());
            CHECK(a == orig);
        }
}

static void test_parser_float_rounding()
{
    // Value near float32 midpoint where decimal->double->float double-rounds wrongly
    write_file("test_round.txt", "a 0:4.20672345161438 +3:1.25\n");
    dataset ds("test_round.txt");
    CHECK(ds.nrows == 1 && ds.nnz == 2);
    CHECK(ds.indices[0] == 0 && ds.indices[1] == 3);
    CHECK(ds.data[0] == strtof("4.20672345161438", NULL));
    CHECK(ds.data[1] == 1.25f);
    remove("test_round.txt");
}

int main()
{
    test_codebook_io<som::Som>();
    test_codebook_io<som::BSom>();
    test_seed<som::Som>();
    test_seed<som::BSom>();
    test_parser();
    test_normalize();
    test_init_from_data<som::Som>();
    test_init_from_data<som::BSom>();
    test_frozen_projector<som::Som, double>();
    test_frozen_projector<som::BSom, float>();
    test_projector_sources<som::Som, double>();
    test_projector_sources<som::BSom, float>();
    test_projector_file_errors();
    test_toroidal_distances();
    test_empty_grid<som::Som>();
    test_empty_grid<som::BSom>();
    test_toroidal_som_behavior<som::Som>();
    test_toroidal_som_behavior<som::BSom>();
    test_toroidal_online_update_wraps();
    test_offsupport_mass<som::Som>();
    test_offsupport_mass<som::BSom>();
    test_tiny_final_radius_native();
    test_parser_float_rounding();
    test_inplace_transpose<float>();
    test_inplace_transpose<double>();

    if (failures)
    {
        cerr << failures << " check(s) failed" << endl;
        return 1;
    }
    cout << "all native tests passed" << endl;
    return 0;
}
