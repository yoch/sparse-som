#include <cerrno>
#include "../data.h"
#include "../som.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <exception>
#include <cfloat>
#include <unistd.h> // getopt


using namespace std;


// option checks: explicit, so that they are kept with -DNDEBUG
#define REQUIRE(cond) do { if (!(cond)) { \
    cerr << "invalid option -" << (char) opt << (optarg ? string(" ") + optarg : string()) << endl; \
    usage(argv[0]); } } while (0)

static void usage(const char* name)
{
    cerr << "Usage: " << name << endl
        << "\t-i infile        input file at libsvm sparse format" << endl
        << "\t-y nrows         number of rows in the codebook" << endl
        << "\t-x ncols         number of columns in the codebook" << endl
        << "\t[ -d dim ]       force the dimension of codebook's vectors" << endl
        << "\t[ -u ]           one based column indices (default is zero based)" << endl
        << "\t[ -N ]           normalize the input vectors" << endl
        << "\t[ -l cb ]        load codebook from binary file" << endl
        << "\t[ -o|O cb ]      output codebook to filename (o:binary, O:text)" << endl
        << "\t[ -c|C cl ]      output classification (c:without counts, C:with counts)" << endl
        << "\t[ -n neig ]      neighborhood topology: 4=circ, 6=hexa, 8=rect (default 8)" << endl
        << "\t[ -W ]           toroidal (wrap-around) grid; not stored in the codebook:" << endl
        << "\t                 give it again with -l (hexa needs an even nrows)" << endl
        << "\t[ -t n | -T e ]  number of training iterations or epochs (epoch = nrows)" << endl
        << "\t[ -r r0 -R rN ]  radius at start and end (default r=(x+y)/2, R=0.5;" << endl
        << "\t                 toroidal: r=max(x,y)/2, at least 1)" << endl
        << "\t[ -a a0 -A aN ]  learning rate at start and end (default a=0.5, A=1.e-37)" << endl
        << "\t[ -H rCool ]     radius cooling: 0=linear, 1=exponential (default 0)" << endl
        << "\t[ -h aCool ]     alpha cooling: 0=linear, 1=exponential (default 0)" << endl
        << "\t[ -s stdCf ]     sigma = radius * stdCf (default 0.3)" << endl
        << "\t[ -I ]           initialize codebook by sampling input observations" << endl
        << "\t[ -S seed ]      random seed (non-negative integer)" << endl
        << "\t[ -v ]           increase verbosity level (default 0, max 2)" << endl;
    exit(-1);
}

static int run(int argc, char *argv[])
{
    int x=-1, y=-1, d=-1, tmax=-1, tcoef=-1, n;
    double r0=-1, rN=FLT_MIN, a0=0.5, aN=FLT_MIN, sc=0.3;
    som::topology neigh = som::RECT;
    som::cooling acool=som::LINEAR, rcool=som::LINEAR;
    string filename, codebookfile, classfile, loadfile;
    char outType=0, classType=0;
    bool normalize = false, zerobased = true, load=false, sample_init=false, toroidal=false;
    long long seed = -1;
    int verbose=0;
    double wtime=0;

    // Pase command line arguments
    int opt;
    while ((opt = getopt(argc, argv, "i:o:O:l:C:c:x:y:d:t:T:r:R:a:A:s:n:h:H:NuIS:Wv")) != -1)
    {
        switch (opt) {
        case 'i':   // infile
            filename = optarg;
            break;
        case 'u':
            zerobased = false;
            break;
        case 'o':   // dump codebook
        case 'O':
            outType = opt;
            codebookfile = optarg;
            break;
        case 'l':
            load = true;
            loadfile = optarg;
            break;
        case 'c':	// dump classification
        case 'C':
            classType = opt;
            classfile = optarg;
            break;
        case 'x':
            x = atoi(optarg);
            REQUIRE(x>0);
            break;
        case 'y':
            y = atoi(optarg);
            REQUIRE(y>0);
            break;
        case 'd':
            d = atoi(optarg);
            REQUIRE(d>0);
            break;
        case 't':   // Tmax
            REQUIRE(tcoef==-1);
            tmax = atoi(optarg);
            REQUIRE(tmax>0);
            break;
        case 'T':   // epochs
            REQUIRE(tmax==-1);
            tcoef = atoi(optarg);
            REQUIRE(tcoef>0);
            break;
        case 'n':   // neighborhood
            n = atoi(optarg);
            REQUIRE(n==4 || n==6 || n==8);
            neigh = static_cast<som::topology>(n);
            break;
        case 'r':   // radius0
            r0 = atof(optarg);
            REQUIRE(r0>0);
            break;
        case 'R':   // radiusN
            rN = atof(optarg);
            REQUIRE(rN>0);
            break;
        case 'a':   // alpha0
            a0 = atof(optarg);
            REQUIRE(a0>0 && a0<=1);
            break;
        case 'A':   // alphaN
            aN = atof(optarg);
            REQUIRE(aN>0 && aN<1);
            break;
        case 's':   // std coeff
            sc = atof(optarg);
            REQUIRE(sc >= 0.05 && sc <= 1);
            break;
        case 'H':   // radius cooling
            n = atoi(optarg);
            REQUIRE(n==0 || n==1);
            rcool = static_cast<som::cooling>(n);
            break;
        case 'h':   // alpha cooling
            n = atoi(optarg);
            REQUIRE(n==0 || n==1);
            acool = static_cast<som::cooling>(n);
            break;
        case 'N':
            normalize = true;
            break;
        case 'I':
            sample_init = true;
            break;
        case 'S': {
            char* end = nullptr;
            errno = 0;
            seed = strtoll(optarg, &end, 10);
            REQUIRE(end != optarg && *end == '\0' && errno != ERANGE && seed >= 0);
            break;
        }
        case 'W':
            toroidal = true;
            break;
        case 'v':   // verbose
            verbose++;
            break;
        default: /* '?' */
            usage(argv[0]);
        }
    }

    if ((x==-1 || y==-1) && !load)
    {
        usage(argv[0]);
    }
    if (load && sample_init)
    {
        cerr << "cannot combine -l and -I" << endl;
        return -1;
    }

    if ((r0 != -1 && r0 <= rN) || (a0 <= aN))
    {
        cerr << "bad parameters" << endl;
        return -1;
    }

    if (verbose > 0)
    {
        cout << "Loading dataset... ";
        cout.flush();

        wtime = get_wall_time();
    }

    dataset dataSet(filename, zerobased ? 0 : 1);
    if (d != -1 && d < dataSet.ncols)
        throw "dimension " + to_string(d) + " (-d) is smaller than the number of columns of "
              + filename + " (" + to_string(dataSet.ncols) + ")";

/*
    catch(string& err)
    {
        //cout << endl;
        cerr << err << endl;
        return -1;
    }
*/

    if (verbose > 0)
    {
        wtime = get_wall_time() - wtime;

        cout << "OK (" << wtime << "s)" << endl;
        if (verbose > 1)
        {
            cout << "  " << dataSet.nrows << " rows" << endl;
            cout << "  " << dataSet.ncols << " cols" << endl;
            cout << "  " << dataSet.nnz << " nnz" << endl;
        }
    }

    // normalize vectors
    if (normalize)
    {
        if (verbose > 0)
        {
            cout << "Normalize the dataset... ";
            cout.flush();
        }
        dataSet.normalize();
        if (verbose > 0)
        {
            cout << "OK" << endl;
        }
    }

    if (tmax==-1)
    {
        tmax = ((tcoef==-1) ? 10 : tcoef) * dataSet.nrows;
    }


    som::Som som = load ?
                som::Som(loadfile, neigh, verbose, seed, toroidal) :
                som::Som(y, x, d == -1 ? dataSet.ncols : d, neigh, verbose, seed, toroidal);
    if (sample_init)
        som.initFromData(dataSet);

    if (som.getz() < (size_t) dataSet.ncols)
        throw "codebook dimension " + to_string(som.getz()) + " of " + loadfile
              + " is smaller than the number of columns of " + filename
              + " (" + to_string(dataSet.ncols) + ")";

    if (r0==-1)
    {
        // on a torus, no unit is farther than max(x,y)/2 along an axis: a
        // larger radius would update the whole map almost uniformly
        r0 = toroidal ? std::max(1.f, (float) std::max(som.getx(), som.gety()) / 2)
                      : (float) (som.getx() + som.gety()) / 2;
    }

    som.train(dataSet, tmax, r0, a0, rN, aN, sc, rcool, acool);

    // codebook output
    if (!codebookfile.empty())
    {
        if (verbose > 0)
        {
            cout << " writing codebook to " << codebookfile << " ...";
            cout.flush();
        }

        try
        {
            if (outType == 'o')
            {
                som.dump(codebookfile, true);
            }
            if (outType == 'O')
            {
                som.dump(codebookfile, false);
            }
        }
        catch(string& err)
        {
            //cout << endl;
            cerr << err << endl;
            return -1;
        }
        
        if (verbose > 0)
        {
            cout << " OK" << endl;
        }
    }

    // classification output
    if (!classfile.empty())
    {
        if (verbose > 0)
        {
            cout << " writing classification to " << classfile << " ...";
            cout.flush();
        }

        try
        {
            bool count = (classType=='C');
            som.classify(dataSet, classfile, count);
        }
        catch(string& err)
        {
            //cout << endl;
            cerr << err << endl;
            return -1;
        }

        if (verbose > 0)
        {
            cout << " OK" << endl;
        }
    }

    return 0 ;
}

int main(int argc, char *argv[])
{
    try
    {
        return run(argc, argv);
    }
    catch(const string& err)
    {
        cerr << err << endl;
        return -1;
    }
    catch(const exception& err)
    {
        cerr << "error: " << err.what() << endl;
        return -1;
    }
}
