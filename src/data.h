#ifndef DATA_H_INCLUDED
#define DATA_H_INCLUDED



#include <vector>
#include <string>


struct CSR
{
    // non-owning view on CSR arrays, plus an owned cache of squared row norms
    CSR() :
        data(nullptr), indices(nullptr), indptr(nullptr),
        nrows(0), ncols(0), nnz(0), _sqsum(nullptr)
    {}

    CSR(const CSR&) = delete;               // _sqsum is owned
    CSR& operator=(const CSR&) = delete;

    ~CSR()
    {
        if (_sqsum) delete [] _sqsum;
    }

    void initSqSum();
    void normalize();

    float * data;
    int * indices;
    int * indptr;
    int nrows;
    int ncols;
    int nnz;
    double * _sqsum; // to store X^2 (double: squares of float32 values are exact)
};


class dataset : public CSR
{
public:

    dataset();
    dataset(const std::string& filename, int offset=0);     // load from filename
    dataset(const dataset&) = delete;                       // disable copy
    dataset& operator=(const dataset&) = delete;            // disable assignment

    std::vector<std::string> labels;

private:
    std::vector<float> _data;
    std::vector<int> _indices;
    std::vector<int> _indptr;
};


#endif // DATA_H_INCLUDED
