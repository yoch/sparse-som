# Changelog

## 0.7.0

Changes since 0.6.2 (tag `0.6.2`, commit `51a766b`).

### Installation

- **Binary wheels for Linux** (#31): x86_64 and aarch64, glibc 2.28 or later (manylinux_2_28), CPython 3.9 to 3.14.
  - They need no compiler: the OpenMP runtime (GCC's libgomp) is bundled.
  - They work with numpy 1.x and 2.x.
  - Each wheel runs the test suite when it is built. After a plain `pip install` in containers without a compiler, the x86_64 wheels and the oldest and newest aarch64 ones (Python 3.9 and 3.14) run it again.
  - Other platforms build from the source distribution.
- **macOS** (#3): Apple clang builds with Homebrew's OpenMP runtime (`brew install libomp`). Without it, the package builds without parallelism and warns.
- **Windows** (#11): MSVC builds, with OpenMP 2.0.
- `SPARSE_SOM_OPENMP=0` builds without OpenMP.

### New

- **Reproducible maps** (#27):
  - `seed=` on `Som` and `BSom` seeds the initial codebook;
  - `init_from_data()` and `train(..., init=...)` start from data-based prototypes;
  - the CLI takes a seed too.
- **Toroidal grids** (#36): `toroidal=True` wraps the grid around its edges, for every topology. A toroidal HEXA map needs an even number of rows, or a single row.
- **`FrozenProjector`** (#25): low-latency projection of single queries and small batches on a trained codebook. It comes from `som.freeze()`, a NumPy array or a codebook file.
- **Faster BMU search and training** (#39):
  - feature-major kernels;
  - the vector instructions (scalar, AVX2 or AVX-512) are picked at run time on x86-64;
  - the results are bit-identical whatever the instruction set and the number of threads.

  `SPARSE_SOM_SIMD=scalar` or `avx2` restricts the instruction set.

### Changed results

These fixes change some results compared with 0.6.2.

- **HEXA grids** have six equidistant neighbors again (#14).
- **U-matrix:** the edge distances are correct, and it follows the map's topology (#13).
- **BMU ranking:**
  - units too close to tell apart with the fast distance formula are ranked again with a direct distance (#22);
  - the online codebook keeps double precision for that ranking;
  - the quantization error is that direct distance.
- **`activation_map`:** exact distances for the closest units, computed by chunks of stored values (#24, PR #33 and #38).
  - The documentation now gives its actual axis order and memory cost.
  - The prototype mass outside a sample's columns is summed directly when it cancels (PR #37).
- **Edge cases in training:**
  - a one-epoch batch training gives a finite, defined update (#15);
  - a final neighborhood radius of zero is handled, online and batch (#16).

### Fixed

- **Input validation:**
  - maps with zero height or width raise `ValueError` instead of crashing (PR #43);
  - feature dimensions are checked at the Python boundary, before any native call (#19).
- **Inputs and outputs:**
  - CSR inputs are canonicalized in a private copy; the caller's matrix is never modified (#18);
  - NumPy views of a codebook keep its native owner alive (#20).
- **`SomClassifier`:** it validates its calibration labels (#23).
- **CLI:**
  - it refreshes the cached row norms after normalizing its input (#17);
  - each binary codebook read stays within the current block (#21).

### Repository, outside the package

- [Molecular atlas](https://yoch.github.io/sparse-som/molecular-atlas/) (#12): a CPU-trained toroidal map of ChEMBL fingerprints, compared with PCA-2D and UMAP-2D views.
- [Exact similarity search](https://yoch.github.io/sparse-som/molecular-search/) over the same catalogue, with an [exploratory profile](https://yoch.github.io/sparse-som/molecular-search/exploratory/).
- `python/examples/news20_neighborhood_benchmark.py` (#28): how much class information survives in neighboring cells of a news20 map.
- **CI:**
  - every pull request tests Linux (Python 3.9 to 3.14, numpy<2, a build without OpenMP), Windows, the native library and CLI, and the docs;
  - macOS, the news20 example and the wheels run for releases.
