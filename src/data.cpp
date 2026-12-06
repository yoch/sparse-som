#include "data.h"

#include <iostream>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include <cmath>
#include <cassert>
#include <algorithm>
#include <numeric>

using namespace std;


namespace {

// Exact float32 powers of 10: 10^k = 2^k * 5^k, and 5^10 = 9,765,625 < 2^24,
// so every entry in POW10_F[0..10] is represented without rounding in IEEE-754 float32.
static const float POW10_F[11] = {
    1e0f, 1e1f, 1e2f, 1e3f, 1e4f, 1e5f, 1e6f, 1e7f, 1e8f, 1e9f, 1e10f
};

// Fast ASCII float parser that is bit-for-bit identical to strtof on a
// NUL-terminated line: handles exact float32 mantissas (< 2^24) with <= 10
// fractional digits in a single IEEE-754 float32 division (no double rounding),
// and falls back to strtof on all other tokens (exponents, long mantissas,
// leading whitespace, special values, or invalid tokens).
inline bool fast_parse_float(const char* s, const char*& end_out, float& val_out)
{
    if (*s == '\0')
    {
        end_out = s;
        return false;
    }

    const char* p = s;
    bool neg = false;
    if (*p == '-') { neg = true; ++p; }
    else if (*p == '+') { ++p; }

    unsigned long long mant = 0;
    int frac_digits = 0;
    bool has_digit = false;
    bool exact = true;

    while (*p >= '0' && *p <= '9')
    {
        has_digit = true;
        mant = mant * 10ULL + (unsigned long long)(*p - '0');
        if (mant >= (1ULL << 24))
        {
            exact = false;
            break;
        }
        ++p;
    }

    if (exact && *p == '.')
    {
        ++p;
        while (*p >= '0' && *p <= '9')
        {
            has_digit = true;
            ++frac_digits;
            mant = mant * 10ULL + (unsigned long long)(*p - '0');
            if (mant >= (1ULL << 24) || frac_digits > 10)
            {
                exact = false;
                break;
            }
            ++p;
        }
    }

    if (!exact || !has_digit || *p == 'e' || *p == 'E' || *p == 'x' || *p == 'X' || *p == 'p' || *p == 'P')
    {
        // s points into a NUL-terminated line buffer, so strtof never reads past the line.
        char* e = nullptr;
        val_out = strtof(s, &e);
        end_out = e;
        return e != s;
    }

    float f = (float)mant;
    if (frac_digits > 0)
        f /= POW10_F[frac_digits];
    if (neg) f = -f;
    val_out = f;
    end_out = p;
    return true;
}

// Fast ASCII non-negative integer index parser matching strtoul(s, &end, 10)
// cast to int on a NUL-terminated line. Uses the fast path only for 1..9
// decimal digits (guaranteed not to overflow int); falls back to strtoul for
// signs (+ / -), overflow (e.g. huge indices), or invalid tokens so behavior
// and error messages match master identically.
inline bool fast_parse_idx(const char* s, const char*& end_out, int& idx_out)
{
    const char* p = s;
    if (*p >= '0' && *p <= '9')
    {
        unsigned int val = 0;
        int digits = 0;
        while (*p >= '0' && *p <= '9')
        {
            if (digits == 9)
            {
                char* e = nullptr;
                idx_out = (int)strtoul(s, &e, 10);
                end_out = e;
                return e != s;
            }
            val = val * 10U + (unsigned int)(*p - '0');
            if (val != 0) ++digits;
            ++p;
        }
        idx_out = (int)val;
        end_out = p;
        return true;
    }
    char* e = nullptr;
    idx_out = (int)strtoul(s, &e, 10);
    end_out = e;
    return e != s;
}

} // anonymous namespace


/*
 * Scale each row to unit Euclidean norm and refresh the cached squared norms
 * (_sqsum) from the normalized values. Rows of norm zero are left unchanged
 * (their squared norm stays 0).
 */
void CSR::normalize()
{
    assert(_sqsum != NULL);

#pragma omp parallel for
    for (int i=0; i<nrows; ++i)
    {
        if (!(_sqsum[i] > 0.))
            continue;

        // in double: the norm of float data may be out of the float range
        const double norm = std::sqrt(_sqsum[i]);
        double sumOfSquares = 0.;
        for (int j=indptr[i]; j<indptr[i+1]; ++j)
        {
            data[j] = (float) (data[j] / norm);
            sumOfSquares += (double) data[j] * data[j];
        }
        _sqsum[i] = sumOfSquares;
    }
}

void CSR::initSqSum()
{
    if (!_sqsum)
        _sqsum = new double[nrows];

#pragma omp parallel for
    for (int i=0; i < nrows; ++i)
    {
        double sumOfSquares = 0.;
        for (int j=indptr[i]; j<indptr[i+1]; ++j)
        {
            sumOfSquares += (double) data[j] * data[j];
        }
        _sqsum[i] = sumOfSquares;
    }
}


dataset::dataset()
{}

dataset::dataset(const string& filename, int offset)
{
    FILE* fp = fopen(filename.c_str(), "rb");
    if (!fp)
        throw "impossible d'ouvrir le fichier " + string(filename);

    // Estimate reservations from file size when seekable
    if (fseek(fp, 0, SEEK_END) == 0)
    {
        long fsz = ftell(fp);
        if (fsz > 0)
        {
            _data.reserve((size_t)fsz / 12 + 64);
            _indices.reserve((size_t)fsz / 12 + 64);
            _indptr.reserve((size_t)fsz / 512 + 64);
            labels.reserve((size_t)fsz / 512 + 64);
        }
        fseek(fp, 0, SEEK_SET);
    }

    const size_t CHUNK = 1 << 20; // 1 MiB read buffer (+1 byte for NUL terminator)
    vector<char> rbuf(CHUNK + 1);
    string carry;
    size_t nline = 0;
    ncols = 0;  // store maximal indice found

    _indptr.push_back(0);

    // parse_line requires buf[len] == '\0' (guaranteed by callers below).
    auto parse_line = [&](char* buf, size_t len) {
        ++nline;

        // accept CRLF line endings
        if (len > 0 && buf[len - 1] == '\r')
            buf[--len] = '\0';

        if (len == 0)
            return;

        // skip comments
        if (buf[0] == '#')
            return;

        // the label ends at the first space or tab
        const char* s = buf;
        while (*s != '\0' && *s != ' ' && *s != '\t')
            ++s;
        if (*s == '\0' || s == buf)
        {
            fclose(fp);
            throw "no label found. at line: " + to_string(nline);
        }
        else if (s - buf >= 127)
        {
            fclose(fp);
            throw "invalid label (too long). at line: " + to_string(nline);
        }

        // store this label
        labels.emplace_back(buf, (size_t)(s - buf));

        while (*s == ' ' || *s == '\t') ++s;

        // scan values
        while (*s != '#' && *s != '\n' && *s != '\0')
        {
            const char* end = nullptr;
            int idx = 0;

            // get column index
            if (!fast_parse_idx(s, end, idx))
            {
                fclose(fp);
                throw "bad index '" + string(s).substr(0, 8)
                        + "'. at line: " + to_string(nline) + ", col: " + to_string(s - buf + 1);
            }
            if (offset > idx)
            {
                fclose(fp);
                throw "bad index " + to_string(idx) + " for offset " + to_string(offset)
                        + ". at line: " + to_string(nline) + ", col: " + to_string(s - buf + 1);
            }
            s = end;

            // verify separator
            while (*s == ' ' || *s == '\t') ++s;
            if (*s != ':')
            {
                fclose(fp);
                throw "bad separator '" + string(s, 1)
                        + "'. at line: " + to_string(nline) + ", col: " + to_string(s - buf + 1);
            }
            ++s;

            // get value
            float val = 0.f;
            if (!fast_parse_float(s, end, val))
            {
                fclose(fp);
                throw "bad value '" + string(s).substr(0, 8)
                        + "'. at line: " + to_string(nline) + ", col: " + to_string(s - buf + 1);
            }
            s = end;

            idx -= offset;
            if (idx > ncols)
            {
                ncols = idx;
            }

            // prevents unordered row
            if (_data.size() > (size_t)_indptr.back() && idx <= _indices.back())
            {
                fclose(fp);
                throw "unordered or duplicate rows don't allowed."
                        " at line: " + to_string(nline) + ", col: " + to_string(s - buf + 1);
            }

            _data.push_back(val);
            _indices.push_back(idx);

            // skip trailing whitespaces
            while (*s == ' ' || *s == '\t') ++s;
        }

        _indptr.push_back((int)_data.size());
    };

    for (;;)
    {
        size_t nread = fread(rbuf.data(), 1, CHUNK, fp);
        if (nread == 0)
            break;
        rbuf[nread] = '\0';

        char* p = rbuf.data();
        char* end = p + nread;

        if (!carry.empty())
        {
            char* nl = (char*)memchr(p, '\n', (size_t)(end - p));
            if (nl)
            {
                carry.append(p, (size_t)(nl - p));
                parse_line(&carry[0], carry.size());
                carry.clear();
                p = nl + 1;
            }
            else
            {
                carry.append(p, (size_t)(end - p));
                continue;
            }
        }

        while (p < end)
        {
            char* nl = (char*)memchr(p, '\n', (size_t)(end - p));
            if (nl)
            {
                *nl = '\0';
                parse_line(p, (size_t)(nl - p));
                p = nl + 1;
            }
            else
            {
                carry.assign(p, (size_t)(end - p));
                break;
            }
        }
    }

    if (!carry.empty())
    {
        parse_line(&carry[0], carry.size());
    }

    fclose(fp);

    // store the pointers
    data = _data.data();
    indices = _indices.data();
    indptr = _indptr.data();

    // set additional values
    ++ncols;    // convert max indice to ncols
    nrows = (int)_indptr.size() - 1;
    nnz = (int)_data.size();

    // After all, init X^2
    initSqSum();
}
