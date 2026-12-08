# sparse-som

[![PyPI](https://img.shields.io/pypi/v/sparse-som.svg)](https://pypi.org/project/sparse-som/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/yoch/sparse-som/blob/master/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5220%2F0006499500540063-blue.svg)](https://doi.org/10.5220/0006499500540063)

Efficient implementation of the Self-Organizing Map (SOM, Kohonen map) for sparse, high-dimensional data (e.g. text),
with command-line tools (C++) and a Python package.

This program uses an algorithm especially intended for sparse data,
which is much faster than the classical one on very sparse datasets
(time complexity depends on non-zero values only).

#### Main features

- Highly optimized for sparse data (LIBSVM format).
- Support both online and batch SOM algorithms.
- Parallel batch implementation (OpenMP).
- Linux, macOS and Windows (Python package).
- [Python](https://pypi.org/project/sparse-som/) support.

## Build

The simplest way to build the cli tools from the main directory : `cd src && make all`.
After the compilation terminates, the resulting executables may be found in the `build` directory.

GCC is recommended, but you can use another compiler if you want. C++11 support is required.
OpenMP support is required to take advantage of parallelism (sparse-bsom): the Makefiles detect
it (`-fopenmp`, or Apple clang with Homebrew's `libomp` on macOS: `brew install libomp`), and build
sequential code without it. Set `OMPFLAGS` to override, e.g. `make all OMPFLAGS=-fopenmp`.
The CLI tools need a POSIX system (Linux, macOS); the Python package also builds on Windows (MSVC).


## Install

#### CLI

No install required.

#### Python

To install the python version, simply run `pip install sparse-som`.
On Linux (x86_64, aarch64), `pip` installs a binary wheel that needs no compiler (from version 0.7.0).
Elsewhere it builds from source: see the Python package's README for the platforms covered, and for the compiler and OpenMP requirements.


## Usage

### CLI

#### sparse-som

To use the *online* version :

```
Usage: sparse-som
        -i infile        input file at libsvm sparse format
        -y nrows         number of rows in the codebook
        -x ncols         number of columns in the codebook
        [ -d dim ]       force the dimension of codebook's vectors
        [ -u ]           one based column indices (default is zero based)
        [ -N ]           normalize the input vectors
        [ -l cb ]        load codebook from binary file
        [ -o|O cb ]      output codebook to filename (o:binary, O:text)
        [ -c|C cl ]      output classification (c:without counts, C:with counts)
        [ -n neig ]      neighborhood topology: 4=circ, 6=hexa, 8=rect (default 8)
        [ -W ]           toroidal (wrap-around) grid; not stored in the codebook:
                         give it again with -l (hexa needs an even nrows)
        [ -t n | -T e ]  number of training iterations or epochs (epoch = nrows)
        [ -r r0 -R rN ]  radius at start and end (default r=(x+y)/2, R=0.5;
                         toroidal: r=max(x,y)/2, at least 1)
        [ -a a0 -A aN ]  learning rate at start and end (default a=0.5, A=1.e-37)
        [ -H rCool ]     radius cooling: 0=linear, 1=exponential (default 0)
        [ -h aCool ]     alpha cooling: 0=linear, 1=exponential (default 0)
        [ -s stdCf ]     sigma = radius * stdCf (default 0.3)
        [ -I ]           initialize codebook by sampling input observations
        [ -S seed ]      random seed (non-negative integer)
        [ -v ]           increase verbosity level (default 0, max 2)
```

#### sparse-bsom

To use the *batch* version :

```
Usage: sparse-bsom
        -i infile        input file at libsvm sparse format
        -y nrows         number of rows in the codebook
        -x ncols         number of columns in the codebook
        [ -d dim ]       force the dimension of codebook's vectors
        [ -u ]           one based column indices (default is zero based)
        [ -N ]           normalize the input vectors
        [ -l cb ]        load codebook from binary file
        [ -o|O cb ]      output codebook to filename (o:binary, O:text)
        [ -c|C cl ]      output classification (c:without counts, C:with counts)
        [ -n neig ]      neighborhood topology: 4=circ, 6=hexa, 8=rect (default 8)
        [ -W ]           toroidal (wrap-around) grid; not stored in the codebook:
                         give it again with -l (hexa needs an even nrows)
        [ -T epoc ]      number of epochs (default 10)
        [ -r r0 -R rN ]  radius at start and end (default r=(x+y)/2, R=0.5;
                         toroidal: r=max(x,y)/2, at least 1)
        [ -H rCool ]     radius cooling: 0=linear, 1=exponential (default 0)
        [ -s stdCf ]     sigma = radius * stdCf (default 0.3)
        [ -I ]           initialize codebook by sampling input observations
        [ -S seed ]      random seed (non-negative integer)
        [ -v ]           increase verbosity level (default 0, max 2)
```

To control the number of threads used by OpenMP, set the `OMP_NUM_THREADS` variable to the desired value, for example :

```
OMP_NUM_THREADS=4 sparse-bsom ...
```

If undefined one thread per CPU is used.

The results do not depend on the number of threads, nor on the vector instructions (AVX-512, AVX2 or scalar, picked at run time; `SPARSE_SOM_SIMD=scalar` or `avx2` restricts them).

### Python


```python
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.datasets import load_digits
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sparse_som import *

# Load some dataset
dataset = load_digits()

# convert to sparse CSR format
X = csr_matrix(dataset.data, dtype=np.float32)

# setup SOM dimensions
H, W = 12, 15   # Network height and width
_, N = X.shape  # Nb. features (vectors dimension)

################ Simple usage ################

# setup SOM network
som = Som(H, W, N, topology.HEXA) # , verbose=True
print(som.nrows, som.ncols, som.dim)

# reinit the codebook (not needed)
som.codebook = np.random.rand(H, W, N).\
                    astype(som.codebook.dtype, copy=False)

# train the SOM
som.train(X)

# get bmus for the data
bmus = som.bmus(X)

################ Use classifier ################

# hold out a test set: the calibration labels must not be used to evaluate
X_train, X_test, y_train, y_test = train_test_split(
    X, dataset.target, test_size=0.3, stratify=dataset.target, random_state=0)

# setup SOM classifier (using batch SOM)
cls = SomClassifier(BSom, H, W, N)

# train SOM and do calibration (one label per training row)
cls.fit(X_train, labels=y_train)

print('Quantization Error: %2.4f' % cls.quant_error)
print('Topographic  Error: %2.4f' % cls.topog_error)

# per-unit calibration purity on the training data (not a predictive score)
print('Mean unit purity: %2.4f' % cls.get_precision()[cls.histogram() > 0].mean())

# predictive quality, on held-out data (unit without label -> -1)
y_pred = cls.predict(X_test, unkown=-1)
print('='*50)
print(classification_report(y_test, y_pred, zero_division=0))
```

Other examples are available in the `python/examples` directory. Among them, [`news20_neighborhood_benchmark.py`](python/examples/news20_neighborhood_benchmark.py) measures how much class information the neighboring cells of a `BSom` map keep on held-out `news20` documents when the winning cell is masked, against shuffled grids and K-means neighborhoods with a similar number of candidate documents ([results](python/examples/news20_neighborhood_benchmark.md)).

### Interactive demo: molecular fingerprint atlas

[**Explore the atlas**](https://yoch.github.io/sparse-som/molecular-atlas/): a CPU-trained `12×15` toroidal `BSom` map of 3,073 standardized **ChEMBL_37** clinical small molecules (2048-bit Morgan fingerprints), built by the `pages` workflow. [`demo/molecular-atlas/README.md`](demo/molecular-atlas/README.md) gives the dataset provenance, the held-out exact Tanimoto recall@k benchmarks and the regeneration command:

```bash
python3 demo/molecular-atlas/build_atlas.py
```


## Documentation

### CLI

#### Files Format

Input files must be at LIBSVM format.

```
<label> <index1>:<value1> <index2>:<value2> ...
.
.
.
```

Each line contains an instance and is ended by a '\n' character. The pair `<index>:<value>` gives a feature (attribute) value: `<index>` is an integer starting from 0 and `<value>` is a real number. Indices must be in ASCENDING order. Labels in the file are only used for network calibration. If they are unknown, just fill the first column with any numbers.


#### Numerical precision

Data are read as float32 (about 7 significant digits). Best matching units are found with the fast formula `|w|^2 - 2 x.w + |x|^2`, then units too close to tell apart with it are compared again with a direct distance, so an exact match gives a zero quantization error. The Python `activation_map` does the same for the closest units of each sample. See the [precision notes](https://sparse-som.readthedocs.io/en/latest/#precision).

#### Frozen projection (Python)

`bmus` recomputes the norms of all the prototypes at each call, so projecting samples one at a time on a large map is slow. `som.freeze()` returns a read-only `FrozenProjector` that caches them with a transposed copy of the codebook: `proj.bmus(x)` gives the same results as `som.bmus(x)`, in microseconds instead of milliseconds for a single sample. The snapshot is not affected by later changes or training of the map, and uses as much memory as the codebook. A projector can also be built without a map, from a codebook array (`FrozenProjector(codebook, topol)`) or from a codebook file written by the CLI tools (`FrozenProjector.from_file(path, topol)`), which is read by chunks so that the codebook is never held twice in memory. See the [frozen projection notes](https://sparse-som.readthedocs.io/en/latest/#frozen).


### Python documentation

The python documentation can be found at: https://sparse-som.readthedocs.io/en/latest/


### API

The C++ API is not public yet, because things still may change.


## How to cite this work

Citation metadata is also available in [`CITATION.cff`](CITATION.cff).

```
@InProceedings{melka-mariage:ijcci17,
  author={Melka, Josu{\'e} and Mariage, Jean-Jacques},
  title={Efficient Implementation of Self-Organizing Map for Sparse Input Data},
  booktitle={Proceedings of the 9th International Joint Conference on Computational Intelligence: IJCCI},
  volume={1},
  month={November},
  year={2017},
  address={Funchal, Madeira, Portugal},
  pages={54-63},
  publisher={SciTePress},
  organization={INSTICC},
  doi={10.5220/0006499500540063},
  isbn={978-989-758-274-5},
  url={http://www.ai.univ-paris8.fr/~jmelka/IJCCI_2017_20.pdf}
}
```

```
@Inbook{Melka2019,
    author    = "Melka, Josu{\'e} and Mariage, Jean-Jacques",
    editor    = "Sabourin, Christophe and Merelo, Juan Julian and Madani, Kurosh and Warwick, Kevin",
    title     = "Adapting Self-Organizing Map Algorithm to Sparse Data",
    bookTitle = "Computational Intelligence: 9th International Joint Conference, IJCCI 2017 Funchal-Madeira, Portugal, November 1-3, 2017 Revised Selected Papers",
    year      = "2019",
    publisher = "Springer International Publishing",
    address   = "Cham",
    pages     = "139--161",
    isbn      = "978-3-030-16469-0",
    doi       = "10.1007/978-3-030-16469-0_8",
    url       = "https://doi.org/10.1007/978-3-030-16469-0_8"
}
```

