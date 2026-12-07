# distutils: language = c++
# cython: language_level=3, boundscheck=False

cimport cython
cimport numpy as np
from cython cimport view
from libcpp cimport bool
from libcpp.string cimport string
import math
import os
import numpy as np
import scipy.sparse

try:
    from sklearn.metrics.pairwise import pairwise_distances
except ImportError:
    HAS_SKLEARN = False
else:
    HAS_SKLEARN = True


np.import_array()


cdef extern from *:
    """
    #if defined(_OPENMP)
    #define SPARSE_SOM_HAS_OPENMP 1
    #else
    #define SPARSE_SOM_HAS_OPENMP 0
    #endif
    """
    int SPARSE_SOM_HAS_OPENMP

# whether the extension was built with OpenMP (parallel batch algorithm)
_HAS_OPENMP = SPARSE_SOM_HAS_OPENMP != 0


cdef extern from "lib/data.h":
    cdef cppclass CSR:
        CSR()
        void initSqSum()
        float * data
        int * indices
        int * indptr
        int nrows
        int ncols
        int nnz
        double * _sqsum


cdef extern from "lib/som.h":
    double c_eucdist "eucdist" (int, int, int, int, double&)
    double c_eucdist_hexa "eucdist_hexa" (int, int, int, int, double&)
    double c_rectdist "rectdist" (int, int, int, int, double&)
    double c_eucdist_toroidal "eucdist_toroidal" (int, int, int, int, int, int, double&)
    double c_eucdist_hexa_toroidal "eucdist_hexa_toroidal" (int, int, int, int, int, int, double&)
    double c_rectdist_toroidal "rectdist_toroidal" (int, int, int, int, int, int, double&)


_INT32_MAX = np.iinfo(np.int32).max


def _canonical_csr(X, dim):
    """\
    Return `X` as a canonical CSR matrix (sorted indices, no duplicates), with
    the values in the dtype of `X`.

    `X` itself is returned when it is already canonical; otherwise a private
    copy is made, and `X` is never modified. Duplicates are summed in the
    original dtype, as scipy does (e.g. a logical OR for booleans, exact
    float64 sums), before any conversion.
    Raise if `X` is not sparse or if its number of columns is not `dim`.
    """
    if not scipy.sparse.issparse(X):
        raise TypeError("data must be a scipy.sparse matrix, got %s" % type(X).__name__)
    if X.ndim != 2:
        raise ValueError("data must be 2D, got shape %r" % (X.shape,))
    if X.shape[1] != dim:
        raise ValueError("data has %d features (columns), but the map expects %d"
                         % (X.shape[1], dim))
    if X.format != 'csr':
        X = X.tocsr()
    if X.shape[0] > _INT32_MAX or X.nnz > _INT32_MAX:
        raise ValueError("data is too large: at most %d rows and %d non-zeros are supported"
                         % (_INT32_MAX, _INT32_MAX))
    if not X.has_canonical_format:
        X = X.copy()
        # sorts the indices and sums duplicates, in place on the private copy
        X.sum_duplicates()
    return X


def _working_csr(X, dim):
    """\
    Return a CSR matrix the native code can read: float32 data, int32 sorted
    and unique indices, contiguous arrays (see :func:`_canonical_csr`).

    `X` itself is returned when it is already in that form (fast path);
    otherwise the arrays are converted, and `X` is never modified.
    """
    X = _canonical_csr(X, dim)
    if (X.dtype == np.float32
            and X.indices.dtype == np.int32 and X.indptr.dtype == np.int32
            and X.data.flags.c_contiguous and X.indices.flags.c_contiguous
            and X.indptr.flags.c_contiguous):
        return X
    indices = np.ascontiguousarray(X.indices, dtype=np.int32)
    indptr = np.ascontiguousarray(X.indptr, dtype=np.int32)
    W = scipy.sparse.csr_matrix(
        (np.ascontiguousarray(X.data, dtype=np.float32), indices, indptr),
        shape=X.shape, copy=False)
    # the constructor may choose another index dtype
    W.indices = indices
    W.indptr = indptr
    return W


cdef void _csr_view(CSR* csr, W):
    """\
    Point `csr` to the arrays of `W` (from :func:`_working_csr`); the caller
    must keep `W` alive while `csr` is used.
    """
    cdef np.ndarray data = W.data
    cdef np.ndarray indices = W.indices
    cdef np.ndarray indptr = W.indptr
    csr.data = <float*> np.PyArray_DATA(data)
    csr.indices = <int*> np.PyArray_DATA(indices)
    csr.indptr = <int*> np.PyArray_DATA(indptr)
    csr.nrows = W.shape[0]
    csr.ncols = W.shape[1]
    csr.nnz = W.nnz


cdef np.ndarray _owned_view(object owner, void* ptr, int typenum, size_t y, size_t x, size_t z):
    """\
    A (y, x, z) array on native memory, whose base is `owner`: `owner` (and
    its memory) stays alive as long as the array or any view of it exists.
    """
    cdef np.npy_intp shape[3]
    shape[0] = y
    shape[1] = x
    shape[2] = z
    cdef np.ndarray arr = np.PyArray_SimpleNewFromData(3, shape, typenum, ptr)
    np.set_array_base(arr, owner)
    return arr


def _grid_distance(topol, int y, int x, int i, int j, bool toroidal=False, int h=0, int w=0):
    """\
    Distance between units (y, x) and (i, j) on the map grid, as used by the
    training cutoff and the topographic error, and the squared distance used
    by the Gaussian neighborhood weight: ``(dist, d2)``. On a toroidal grid,
    `h` and `w` are the grid height and width.
    """
    cdef double d2 = 0
    cdef double d
    if toroidal and (h <= 0 or w <= 0):
        raise ValueError("a toroidal grid distance needs the grid size, got %dx%d" % (h, w))
    if toroidal:
        if topol == topology.CIRC:
            d = c_eucdist_toroidal(y, x, i, j, h, w, d2)
        elif topol == topology.HEXA:
            d = c_eucdist_hexa_toroidal(y, x, i, j, h, w, d2)
        else:
            d = c_rectdist_toroidal(y, x, i, j, h, w, d2)
    else:
        if topol == topology.CIRC:
            d = c_eucdist(y, x, i, j, d2)
        elif topol == topology.HEXA:
            d = c_eucdist_hexa(y, x, i, j, d2)
        else:
            d = c_rectdist(y, x, i, j, d2)
    return d, d2


def _neighbor_offsets(topol, int row):
    """\
    Offsets (dy, dx) of the grid neighbors of a unit in row `row`: the units
    at grid distance 1 for the topology (see :func:`_grid_distance`).
    """
    if topol == topology.CIRC:
        return ((-1, 0), (1, 0), (0, -1), (0, 1))
    if topol == topology.HEXA:
        # staggered rows: odd rows are shifted half a cell to the right
        s = row & 1
        return ((0, -1), (0, 1), (-1, s - 1), (-1, s), (1, s - 1), (1, s))
    return ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _umatrix(som):
    """\
    U-matrix: for each unit, the mean Euclidean distance between its
    prototype and the prototypes of its grid neighbors (see
    :func:`_neighbor_offsets`); 0 for a unit without neighbors (1x1 map).
    Supports both planar and toroidal grids.
    """
    cb = som.codebook       # a view: no copy of the codebook
    H, W = cb.shape[0], cb.shape[1]
    total = np.zeros((H, W))
    count = np.zeros((H, W))
    topol = som.topol
    toroidal = som.toroidal
    if not toroidal:
        for y in range(H):
            for dy, dx in _neighbor_offsets(topol, y):
                if dy < 0 or (dy == 0 and dx < 0):
                    continue
                i = y + dy
                x0, x1 = max(0, -dx), min(W, W - dx)
                if i >= H or x0 >= x1:
                    continue
                diff = np.subtract(cb[y, x0:x1], cb[i, x0 + dx:x1 + dx], dtype=np.float64)
                dst = np.sqrt(np.einsum('ij,ij->i', diff, diff))
                total[y, x0:x1] += dst
                count[y, x0:x1] += 1
                total[i, x0 + dx:x1 + dx] += dst
                count[i, x0 + dx:x1 + dx] += 1
    else:
        xs = np.arange(W)
        for y in range(H):
            seen = set()
            for dy, dx in _neighbor_offsets(topol, y):
                i = (y + dy) % H
                dx_mod = dx % W
                # skip self-edges and duplicate wrapped edges on small grids (1xW, Hx1, 2x2)
                if i == y and dx_mod == 0:
                    continue
                if (i, dx_mod) in seen:
                    continue
                seen.add((i, dx_mod))
                js = (xs + dx_mod) % W
                diff = np.subtract(cb[y, xs], cb[i, js], dtype=np.float64)
                dst = np.sqrt(np.einsum('ij,ij->i', diff, diff))
                total[y, xs] += dst
                count[y, xs] += 1
    umat = np.zeros((H, W))
    np.divide(total, count, out=umat, where=count > 0)
    return umat


# float64 values per work block of activation_map (32 MiB)
_ACT_BLOCK = 1 << 22


def _row_sqnorms(X):
    "Squared norms of the rows of a CSR matrix, in float64."
    rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
    v = X.data.astype(np.float64)
    return np.bincount(rows, v * v, minlength=X.shape[0])


def _sq_identity(codebook, w2, X, x2):
    """\
    |w|^2 - 2 x.w + |x|^2 between the rows of `codebook` (nunits, dim) and of
    the CSR matrix `X`, in float64, as a (nunits, nsamples) array.
    """
    X = X.astype(np.float64)
    d2 = np.empty((codebook.shape[0], X.shape[0]))
    step = max(1, _ACT_BLOCK // max(1, codebook.shape[1]))
    for u in range(0, codebook.shape[0], step):
        W = codebook[u:u + step].astype(np.float64)
        d2[u:u + step] = np.asarray(X.dot(W.T)).T
    d2 *= -2
    d2 += w2[:, np.newaxis]
    d2 += x2[np.newaxis, :]
    np.clip(d2, 0, None, out=d2)
    return d2


def _direct_sqdist(codebook, w2, X, units, rows):
    """\
    Squared distances between the units `units` of `codebook` and the rows
    `rows` of the canonical CSR matrix X (pairwise): the sum, over the row's
    columns, of (x_j - w_j)^2, plus the unit's mass outside those columns.
    Unlike the identity, it cancels no large terms on the row's columns.

    The mass outside is w2 minus the squares on the row's columns, within
    E = (dim + nnz + 1) eps w2 of the exact value; when it is not above
    2^26 E (most of the mass on the row's columns), it is summed directly,
    as in the native code.

    The pairs are taken in chunks of at most _ACT_BLOCK stored values (at
    least one pair): on a degenerate codebook every unit is close to the
    best one, and all pairs at once would hold nunits copies of the block.
    """
    starts = X.indptr[rows]
    lengths = X.indptr[rows + 1] - starts
    ends = np.cumsum(lengths)
    out = np.empty(len(rows))
    a = 0
    while a < len(rows):
        b = int(np.searchsorted(ends, ends[a] - lengths[a] + _ACT_BLOCK, side='right'))
        b = min(max(b, a + 1), a + _ACT_BLOCK)
        out[a:b] = _direct_sqdist_chunk(codebook, w2, X, units[a:b], starts[a:b], lengths[a:b])
        a = b
    return out


def _direct_sqdist_chunk(codebook, w2, X, units, starts, lengths):
    pair = np.repeat(np.arange(len(units)), lengths)
    elem = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths - starts, lengths)
    w = codebook[units[pair], X.indices[elem]].astype(np.float64)
    e = X.data[elem].astype(np.float64) - w
    nz = np.bincount(pair, e * e, minlength=len(units))
    wnz = np.bincount(pair, w * w, minlength=len(units))
    wu2 = w2[units]
    off = wu2 - wnz
    bound = 2. ** 26 * (codebook.shape[1] + lengths + 1) * np.finfo(np.float64).eps * wu2
    for p in np.flatnonzero(off < bound):     # a zero unit (bound 0) is skipped
        wp = codebook[units[p]].astype(np.float64)
        wp[X.indices[starts[p]:starts[p] + lengths[p]]] = 0
        off[p] = np.dot(wp, wp)
    return nz + off


def _activation_map(codebook, data, dtype):
    """\
    Euclidean distances between the units of `codebook` and the rows of the
    canonical CSR matrix `data`, as a (nunits, nsamples) array of `dtype`.

    The identity |w|^2 - 2 x.w + |x|^2 is computed in float64: by
    scikit-learn when available (straight into the result), otherwise by
    blocks of samples and of units. Its error grows with the squared norms:
    for each sample, the units within that error of the closest one (the
    closest one included) get the direct distance instead, as in bmus.
    """
    codebook = codebook.reshape(-1, codebook.shape[-1])
    nunits, dim = codebook.shape
    n = data.shape[0]
    w2 = np.empty(nunits)
    step = max(1, _ACT_BLOCK // max(1, dim))
    for u in range(0, nunits, step):
        W = codebook[u:u + step].astype(np.float64)
        w2[u:u + step] = np.einsum('ij,ij->i', W, W)
    x2 = _row_sqnorms(data)
    # relative error bound of the float64 identity, as in the native code;
    # with scikit-learn, the distances are rounded to `dtype`, which adds a
    # relative error rel to their squares
    gamma = 4. * (dim + 4) * np.finfo(np.float64).eps
    if HAS_SKLEARN:
        out = pairwise_distances(codebook, data, metric='euclidean', n_jobs=-1)
        if out.dtype != dtype:
            out = out.astype(dtype)
        rel = 4 * np.finfo(dtype).eps
    else:
        out = np.empty((nunits, n), dtype=dtype)
        rel = 0.
    squared = not HAS_SKLEARN       # the blocks hold squared distances
    wmax = 2 * gamma * w2.max() if nunits else 0.
    step = max(1, _ACT_BLOCK // max(1, nunits))
    for s in range(0, n, step):
        X = data[s:s + step]
        m = X.shape[0]
        xs2 = x2[s:s + m]
        d = _sq_identity(codebook, w2, X, xs2) if squared else out[:, s:s + m]
        # unit k is close to the best unit b if d2[k] - d2[b] <= err[k] + err[b],
        # with err[k] = gamma (2 w2[k] + x2) + rel d2[k]: one pass over the
        # block with the largest w2, then the exact test on the units it keeps
        dbest = d.min(axis=0).astype(np.float64)
        rhs = (dbest if squared else dbest * dbest) * (1 + rel) + wmax + 2 * gamma * xs2
        bound = (rhs + wmax) / (1 - rel)
        if not squared:
            bound = np.sqrt(bound)
        bound = np.nextafter(bound.astype(d.dtype), np.inf)
        units, rows = np.nonzero(d <= bound[np.newaxis, :])
        dk = d[units, rows].astype(np.float64)
        if not squared:
            dk *= dk
        keep = dk * (1 - rel) - 2 * gamma * w2[units] <= rhs[rows]
        units, rows = units[keep], rows[keep]
        if squared:
            np.sqrt(d, out=d)
            out[:, s:s + m] = d
        out[units, s + rows] = np.sqrt(_direct_sqdist(codebook, w2, X, units, rows))
    return out


def _seed(seed):
    if seed is None:
        return -1
    seed = int(seed)
    if not 0 <= seed < 2 ** 63:
        raise ValueError("seed must be in [0, 2**63), got %r" % seed)
    return seed


def _check_finite(**params):
    for name, value in params.items():
        if not math.isfinite(value):
            raise ValueError("%s must be finite, got %r" % (name, value))


def _check_schedule(name, v0, vN, cool):
    _check_finite(**{name + '0': v0, name + 'N': vN})
    if v0 < 0 or vN < 0:
        raise ValueError("%s0 and %sN must be non-negative, got %r and %r" % (name, name, v0, vN))
    if cool == cooling.EXPONENTIAL and (v0 <= 0 or vN <= 0):
        raise ValueError("exponential cooling needs %s0 > 0 and %sN > 0, got %r and %r"
                         % (name, name, v0, vN))


cdef extern from "lib/som.h" namespace "som":
    cpdef enum cooling:
        LINEAR = 0
        EXPONENTIAL = 1

    cpdef enum topology:
        RECT = 8
        HEXA = 6
        CIRC = 4

    cdef cppclass _ProjectorF "som::Projector<float>":
        _ProjectorF(const float *, size_t, size_t, size_t, topology, bool) except +
        _ProjectorF(const string&, topology, bool) except +
        void getBmus(const CSR&, size_t *, float *, size_t *, bool)
        double topographicError(const size_t *, const size_t *, size_t)
        size_t getx()
        size_t gety()
        size_t getz()
        int getTopologyVal()
        bool isToroidal()
        size_t memoryBytes()

    cdef cppclass _ProjectorD "som::Projector<double>":
        _ProjectorD(const double *, size_t, size_t, size_t, topology, bool) except +
        _ProjectorD(const string&, topology, bool) except +
        void getBmus(const CSR&, size_t *, double *, size_t *, bool)
        double topographicError(const size_t *, const size_t *, size_t)
        size_t getx()
        size_t gety()
        size_t getz()
        int getTopologyVal()
        bool isToroidal()
        size_t memoryBytes()

    cdef cppclass _BSom "som::BSom":
        _BSom(size_t, size_t, size_t, topology, int, long long, bool) except +
        void initFromData(const CSR&) except +
        void train(const CSR&, size_t, float, float, float, cooling) except +
        void getBmus(const CSR&, size_t *, float *, size_t *, bool)
        _ProjectorF* freeze()
        double topographicError(size_t * const bmus, size_t * const second, size_t n)
        size_t getx()
        size_t gety()
        size_t getz()
        float * _codebookptr()
        int getverb()
        void setverb(int)
        topology getTopology()
        bool isToroidal()

    cdef cppclass _Som "som::Som":
        _Som(size_t, size_t, size_t, topology, int, long long, bool) except +
        void initFromData(const CSR&) except +
        void train(const CSR&, size_t, double, double, double, double, double, cooling, cooling) except +
        void getBmus(const CSR&, size_t *, double *, size_t *, bool)
        _ProjectorD* freeze()
        double topographicError(size_t * const bmus, size_t * const second, size_t n)
        size_t getx()
        size_t gety()
        size_t getz()
        double * _codebookptr()
        int getverb()
        void setverb(int)
        topology getTopology()
        bool isToroidal()


cdef class BSom:
    """\
    Uses the batch algorithm and can take advantage
    from multi-core processors to learn efficiently.

    :param h: the network height (at least 1, `ValueError` otherwise)
    :type h: int
    :param w: the network width (at least 1, `ValueError` otherwise)
    :type w: int
    :param d: the dimension of input vectors
    :type d: int
    :param topol: the network topology (see :ref:`topologies`)
    :type topol: :const:`topology.RECT`, :const:`topology.HEXA` or :const:`topology.CIRC`
    :param verbose: verbosity parameter
    :type verbose: int (0..2)
    :param seed: seed of the map's random generator (initial codebook, also
        when sampled by :meth:`init_from_data`),
        for reproducible results; `None` (default) draws a fresh seed
    :type seed: int or None
    :param toroidal: wrap the grid around its edges (see :ref:`toroidal`);
        a toroidal HEXA map needs an even number of rows, or a single row
        (`ValueError` otherwise)
    :type toroidal: bool
    """

    cdef _BSom * c_som
    cdef dict __dict__
    cdef object __weakref__

    def __cinit__(self, size_t h, size_t w, size_t d, topology topol=topology.RECT, int verbose=0, seed=None, bool toroidal=False):
        self.c_som = new _BSom(h, w, d, topol, verbose, _seed(seed), toroidal)

    def __dealloc__(self):
        del self.c_som

    def init_from_data(self, data):
        """\
        Initialize the codebook by sampling observations from `data` using the
        map's random generator (reproducible with `seed`).

        When ``nrows * ncols <= data.shape[0]``, distinct rows are sampled
        without replacement; otherwise all rows are used once and remaining
        units are sampled with replacement.
        """
        W = _working_csr(data, self.c_som.getz())
        if W.shape[0] == 0:
            raise ValueError("cannot initialize codebook from an empty dataset")
        cdef CSR m
        _csr_view(&m, W)
        self.c_som.initFromData(m)

    def train(self, data, size_t epochs=10, float r0=0, float rN=0.5, float std=0.3, cooling cool=cooling.LINEAR, init=None):
        """\
        Train the network with data.

        Epoch ``t`` (from 1 to `epochs`) uses the radius given by the cooling
        schedule at ratio ``(t-1) / (epochs-1)``: the first epoch uses `r0`
        and the last one `rN`. A single epoch is the last one: it uses `rN`.
        ``epochs=0`` leaves the codebook unchanged. See :ref:`neighborhood`.

        :param data: sparse input matrix with :attr:`dim` columns (ideally :class:`csr_matrix` of `numpy.single`)
        :type data: :class:`scipy.sparse.spmatrix`
        :param epochs: number of epochs
        :type epochs: int
        :param r0: radius at the first epoch (0: half the smallest map side)
        :type r0: float
        :param rN: radius at the last epoch; 0 is allowed with linear cooling
            (each unit then moves to the mean of the samples it wins)
        :type rN: float
        :param std: the Gaussian width is ``sigma = radius * std``
        :type std: float
        :param cool: cooling strategy (exponential cooling needs ``rN > 0``)
        :type cool: :const:`cooling.LINEAR` or :const:`cooling.EXPONENTIAL`
        :param init: `None` (default) to train from the current codebook, or
            ``'sample'`` to first call :meth:`init_from_data` on `data`
        :type init: str or None
        """
        if r0 == 0:
            r0 = min(self.c_som.gety(), self.c_som.getx()) / 2
        _check_schedule('r', r0, rN, cool)
        _check_finite(std=std)
        if std < 0:
            raise ValueError("std must be non-negative, got %r" % std)
        W = _working_csr(data, self.c_som.getz())
        cdef CSR m
        if init is not None and init != 'sample':
            raise ValueError("init must be None or 'sample', got %r" % (init,))
        _csr_view(&m, W)
        if init == 'sample':
            if W.shape[0] == 0:
                raise ValueError("cannot initialize codebook from an empty dataset")
            self.c_som.initFromData(m)
        self.c_som.train(m, epochs, r0, rN, std, cool)

    def _to_bmus(self, bmus):
        YX = np.unravel_index(bmus, (self.nrows, self.ncols))
        return np.vstack(YX).transpose()

    def bmus(self, data, tg_error=False, qt_error=False):
        """\
        Return the best match units for data.

        :param data: sparse input matrix with :attr:`dim` columns (ideally a
            canonical :class:`csr_matrix` of `numpy.single`; other inputs are
            converted to a private copy, `data` is never modified)
        :type data: :class:`scipy.sparse.spmatrix`
        :param tg_error: indicates whether to calculate the topographic error (default: `False`)
        :type tg_error: bool
        :param qt_error: indicates whether to calculate the quantization error (default: `False`)
        :type qt_error: bool
        :returns: an array of the bmus coordinates (y,x)
        :rtype: 2D :class:`numpy.ndarray`

        Units too close to tell apart with the fast distance formula are
        ranked again with a direct distance, and the quantization error is
        that direct distance (see :ref:`precision`). The data are used as
        float32.
        """
        W = _working_csr(data, self.c_som.getz())
        cdef CSR m
        _csr_view(&m, W)
        cdef np.ndarray[size_t, ndim=1] bmus = np.empty(m.nrows, dtype=np.uintp)
        cdef np.ndarray[float, ndim=1] mdst
        cdef np.ndarray[size_t, ndim=1] seconds
        cdef float* dsts_ptr = NULL
        cdef size_t* sec_ptr = NULL
        if qt_error:
            mdst = np.empty(m.nrows, dtype=np.single)
            dsts_ptr = <float*> mdst.data
        if tg_error:
            seconds = np.empty(m.nrows, dtype=np.uintp)
            sec_ptr = <size_t*> seconds.data
        self.c_som.getBmus(m, <size_t*> bmus.data, dsts_ptr, sec_ptr, <bint> qt_error)
        if tg_error:
            self.topographic_error = self._topographic_error(bmus, seconds, bmus.shape[0])
        else:
            self.topographic_error = None
        if qt_error:
            self.quantization_error = np.sqrt(mdst, out=mdst).mean()
        else:
            self.quantization_error = None
        return self._to_bmus(bmus)

    def freeze(self):
        """\
        Return an immutable :class:`FrozenProjector` snapshot of this map for
        low-latency single-query and small-batch projection.

        Subsequent writes to ``self.codebook`` or calls to :meth:`train` do not
        affect the returned projector. The projector holds its own copy of the
        codebook (as much memory as the map's codebook, see :ref:`frozen`).
        """
        cdef FrozenProjector proj = FrozenProjector.__new__(FrozenProjector)
        proj.c_proj_f = self.c_som.freeze()
        proj.c_proj_d = NULL
        return proj

    def _bmus_and_seconds(self, data):
        W = _working_csr(data, self.c_som.getz())
        cdef CSR m
        _csr_view(&m, W)
        # important: initialize X^2 because we want correct mdst as result
        m.initSqSum()
        cdef np.ndarray[size_t, ndim=1] bmus = np.empty(m.nrows, dtype=np.uintp)
        cdef np.ndarray[float, ndim=1] mdst = np.empty(m.nrows, dtype=np.single)
        cdef np.ndarray[size_t, ndim=1] seconds = np.empty(m.nrows, dtype=np.uintp)
        self.c_som.getBmus(m, <size_t*> bmus.data, <float*> mdst.data, <size_t*> seconds.data, True)
        return bmus, seconds, mdst

    def _topographic_error(self, np.ndarray[size_t, ndim=1] bmus, np.ndarray[size_t, ndim=1] seconds, int nsamples):
        return self.c_som.topographicError(<size_t*> bmus.data, <size_t*> seconds.data, nsamples)

    def activation_map(self, data):
        """\
        Return the Euclidean distance between each codebook unit and each data
        sample.

        The result has shape ``(nunits, nsamples)`` with
        ``nunits = nrows * ncols``: entry ``[k, n]`` is the distance between
        sample ``n`` and the unit at grid position
        ``np.unravel_index(k, (nrows, ncols))``, i.e. row ``k // ncols`` and
        column ``k % ncols``. Use ``.T`` for a ``(nsamples, nunits)`` layout,
        or ``.reshape(nrows, ncols, -1)`` for a per-cell layout.

        This materializes all the unit-sample distances in a dense array
        (``nunits * nsamples`` values, e.g. 8 bytes each for the online
        :class:`Som`): for large inputs, process the samples in chunks, or use
        :meth:`bmus` which only keeps the best units.

        The distances come from ``|w|^2 - 2 x.w + |x|^2`` in float64 (with
        work blocks of at most 32 MiB); for each sample, the closest unit and the
        units too close to it for that formula get a direct distance, as in
        :meth:`bmus` (see :ref:`precision`). The result is in the common
        precision of the codebook and the data.

        :param data: sparse input matrix with :attr:`dim` columns
        :type data: :class:`scipy.sparse.spmatrix`
        :returns: the distances, with shape ``(nunits, nsamples)``
        :rtype: 2D :class:`numpy.ndarray`
        """
        # canonical (scipy may canonicalize a matrix in place), in a precision
        # at least that of the codebook and of the data
        X = _canonical_csr(data, self.c_som.getz())
        cb = self.codebook
        dtype = np.result_type(cb.dtype, X.dtype)
        if X.dtype != dtype:
            X = X.astype(dtype)
        return _activation_map(cb, X, dtype)

    @property
    def topol(self):
        return self.c_som.getTopology()

    @property
    def toroidal(self):
        """Whether the grid wraps around its edges (see :ref:`toroidal`)."""
        return self.c_som.isToroidal()

    @property
    def codebook(self):
        """\
        The codebook, as a ``(nrows, ncols, dim)`` array of `numpy.single`.

        This is a view of the internal codebook, not a copy: writing to it
        (or to any slice of it) changes the map, and the map's memory stays
        alive as long as the array or a view of it exists. Use ``.copy()``
        for an independent snapshot. Assigning an array to this attribute
        copies its values into the map.

        :rtype: 3D :class:`numpy.ndarray`
        """
        return _owned_view(self, <void*> self.c_som._codebookptr(), np.NPY_FLOAT,
                           self.c_som.gety(), self.c_som.getx(), self.c_som.getz())

    @codebook.setter
    def codebook(self, arr):
        shape = (self.c_som.gety(), self.c_som.getx(), self.c_som.getz())
        arr = np.asarray(arr)
        if arr.shape != shape:
            raise ValueError("codebook shape must be %r, got %r" % (shape, arr.shape))
        self.codebook[...] = arr

    @property
    def umatrix(self):
        """\
        The U-matrix: for each unit, the mean Euclidean distance between its
        prototype and the prototypes of its grid neighbors, as defined by the
        map topology (see :ref:`topologies`): 4 neighbors for CIRC, 8 for
        RECT, 6 for HEXA, fewer on the edges of a planar map (a toroidal map has
        no edges, see :ref:`toroidal`). A map with a single unit gives 0.

        :returns: the network U-matrix, with shape ``(nrows, ncols)``.
        :rtype: 2D :class:`numpy.ndarray`
        """
        return _umatrix(self)

    @property
    def nrows(self):
        """\
        :returns: the number of rows in the network.
        :rtype: int
        """
        return self.c_som.gety()

    @property
    def ncols(self):
        """\
        :returns: the number of columns in the network.
        :rtype: int
        """
        return self.c_som.getx()

    @property
    def dim(self):
        """\
        :returns: the dimension of the input vectors.
        :rtype: int
        """
        return self.c_som.getz()

    @property
    def verbose(self):
        return self.c_som.getverb()

    @verbose.setter
    def verbose(self, int v):
        self.c_som.setverb(v)


cdef class Som:
    """\
    Uses the SD-SOM algorithm (online learning).

    :param h: the network height (at least 1, `ValueError` otherwise)
    :type h: int
    :param w: the network width (at least 1, `ValueError` otherwise)
    :type w: int
    :param d: the dimension of input vectors
    :type d: int
    :param topol: the network topology (see :ref:`topologies`)
    :type topol: :const:`topology.RECT`, :const:`topology.HEXA` or :const:`topology.CIRC`
    :param verbose: verbosity parameter
    :type verbose: int (0..2)
    :param seed: seed of the map's random generator (initial codebook, also when sampled by
        :meth:`init_from_data`, and order of the training samples),
        for reproducible results; `None` (default) draws a fresh seed
    :type seed: int or None
    :param toroidal: wrap the grid around its edges (see :ref:`toroidal`);
        a toroidal HEXA map needs an even number of rows, or a single row
        (`ValueError` otherwise)
    :type toroidal: bool
    """

    cdef _Som * c_som
    cdef dict __dict__
    cdef object __weakref__

    def __cinit__(self, size_t h, size_t w, size_t d, topology topol=topology.RECT, int verbose=0, seed=None, bool toroidal=False):
        self.c_som = new _Som(h, w, d, topol, verbose, _seed(seed), toroidal)

    def __dealloc__(self):
        del self.c_som

    def init_from_data(self, data):
        """\
        Initialize the codebook by sampling observations from `data` using the
        map's random generator (reproducible with `seed`).

        When ``nrows * ncols <= data.shape[0]``, distinct rows are sampled
        without replacement; otherwise all rows are used once and remaining
        units are sampled with replacement.
        """
        W = _working_csr(data, self.c_som.getz())
        if W.shape[0] == 0:
            raise ValueError("cannot initialize codebook from an empty dataset")
        cdef CSR m
        _csr_view(&m, W)
        self.c_som.initFromData(m)

    def train(self, data, tmax=None, r0=None, a0=0.5, rN=0.5, aN=1.e-10, std=0.3, rcool=cooling.LINEAR, acool=cooling.LINEAR, init=None):
        """\
        Train the network with data.

        Iteration ``t`` (from 1 to `tmax`) uses the radius and learning rate
        given by their cooling schedules at ratio ``t / tmax``: the last
        iteration uses `rN` and `aN`. See :ref:`neighborhood`.

        :param data: sparse input matrix with :attr:`dim` columns (ideally :class:`csr_matrix` of `numpy.single`)
        :type data: :class:`scipy.sparse.spmatrix`
        :param tmax: number of iterations (default: 10 times the number of samples)
        :type tmax: int
        :param r0: radius at the first iteration (default: half the smallest map side)
        :type r0: float
        :param a0: learning-rate at the first iteration
        :type a0: float
        :param rN: radius at the last iteration; 0 is allowed with linear
            cooling (only the winner is then updated)
        :type rN: float
        :param aN: learning-rate at the last iteration
        :type aN: float
        :param std: the Gaussian width is ``sigma = radius * std``
        :type std: float
        :param rcool: radius cooling strategy (exponential cooling needs ``rN > 0``)
        :type rcool: :const:`cooling.LINEAR` or :const:`cooling.EXPONENTIAL`
        :param acool: alpha cooling strategy (exponential cooling needs ``aN > 0``)
        :type acool: :const:`cooling.LINEAR` or :const:`cooling.EXPONENTIAL`
        :param init: `None` (default) to train from the current codebook, or
            ``'sample'`` to first call :meth:`init_from_data` on `data`
        :type init: str or None
        """
        if r0 is None:
            r0 = min(self.c_som.gety(), self.c_som.getx()) / 2
        if tmax is None:
            tmax = 10 * data.shape[0]
        _check_schedule('r', r0, rN, rcool)
        _check_schedule('a', a0, aN, acool)
        _check_finite(std=std)
        if std < 0:
            raise ValueError("std must be non-negative, got %r" % std)
        W = _working_csr(data, self.c_som.getz())
        if tmax > 0 and W.shape[0] == 0:
            raise ValueError("cannot train on an empty dataset")
        cdef CSR m
        if init is not None and init != 'sample':
            raise ValueError("init must be None or 'sample', got %r" % (init,))
        _csr_view(&m, W)
        if init == 'sample':
            if W.shape[0] == 0:
                raise ValueError("cannot initialize codebook from an empty dataset")
            self.c_som.initFromData(m)
        # important: initialize X^2
        m.initSqSum()
        self.c_som.train(m, tmax, r0, a0, rN, aN, std, rcool, acool)

    def _to_bmus(self, bmus):
        YX = np.unravel_index(bmus, (self.nrows, self.ncols))
        return np.vstack(YX).transpose()

    def bmus(self, data, tg_error=False, qt_error=False):
        """\
        Return the best match units for data.

        :param data: sparse input matrix with :attr:`dim` columns (ideally a
            canonical :class:`csr_matrix` of `numpy.single`; other inputs are
            converted to a private copy, `data` is never modified)
        :type data: :class:`scipy.sparse.spmatrix`
        :param tg_error: indicates whether to calculate the topographic error (default: `False`)
        :type tg_error: bool
        :param qt_error: indicates whether to calculate the quantization error (default: `False`)
        :type qt_error: bool
        :returns: an array of the bmus coordinates (y,x)
        :rtype: 2D :class:`numpy.ndarray`

        Units too close to tell apart with the fast distance formula are
        ranked again with a direct distance, and the quantization error is
        that direct distance (see :ref:`precision`). The data are used as
        float32.
        """
        W = _working_csr(data, self.c_som.getz())
        cdef CSR m
        _csr_view(&m, W)
        cdef np.ndarray[size_t, ndim=1] bmus = np.empty(m.nrows, dtype=np.uintp)
        cdef np.ndarray[double, ndim=1] mdst
        cdef np.ndarray[size_t, ndim=1] seconds
        cdef double* dsts_ptr = NULL
        cdef size_t* sec_ptr = NULL
        if qt_error:
            mdst = np.empty(m.nrows, dtype=np.double)
            dsts_ptr = <double*> mdst.data
        if tg_error:
            seconds = np.empty(m.nrows, dtype=np.uintp)
            sec_ptr = <size_t*> seconds.data
        self.c_som.getBmus(m, <size_t*> bmus.data, dsts_ptr, sec_ptr, <bint> qt_error)
        if tg_error:
            self.topographic_error = self._topographic_error(bmus, seconds, bmus.shape[0])
        else:
            self.topographic_error = None
        if qt_error:
            self.quantization_error = np.sqrt(mdst, out=mdst).mean()
        else:
            self.quantization_error = None
        return self._to_bmus(bmus)

    def freeze(self):
        """\
        Return an immutable :class:`FrozenProjector` snapshot of this map for
        low-latency single-query and small-batch projection.

        Subsequent writes to ``self.codebook`` or calls to :meth:`train` do not
        affect the returned projector. The projector holds its own copy of the
        codebook (as much memory as the map's codebook, see :ref:`frozen`).
        """
        cdef FrozenProjector proj = FrozenProjector.__new__(FrozenProjector)
        proj.c_proj_f = NULL
        proj.c_proj_d = self.c_som.freeze()
        return proj

    def _bmus_and_seconds(self, data):
        W = _working_csr(data, self.c_som.getz())
        cdef CSR m
        _csr_view(&m, W)
        # important: initialize X^2 because we want correct mdst as result
        m.initSqSum()
        cdef np.ndarray[size_t, ndim=1] bmus = np.empty(m.nrows, dtype=np.uintp)
        cdef np.ndarray[double, ndim=1] mdst = np.empty(m.nrows, dtype=np.double)
        cdef np.ndarray[size_t, ndim=1] seconds = np.empty(m.nrows, dtype=np.uintp)
        self.c_som.getBmus(m, <size_t*> bmus.data, <double*> mdst.data, <size_t*> seconds.data, True)
        return bmus, seconds, mdst

    def _topographic_error(self, np.ndarray[size_t, ndim=1] bmus, np.ndarray[size_t, ndim=1] seconds, int nsamples):
        return self.c_som.topographicError(<size_t*> bmus.data, <size_t*> seconds.data, nsamples)

    def activation_map(self, data):
        """\
        Return the Euclidean distance between each codebook unit and each data
        sample.

        The result has shape ``(nunits, nsamples)`` with
        ``nunits = nrows * ncols``: entry ``[k, n]`` is the distance between
        sample ``n`` and the unit at grid position
        ``np.unravel_index(k, (nrows, ncols))``, i.e. row ``k // ncols`` and
        column ``k % ncols``. Use ``.T`` for a ``(nsamples, nunits)`` layout,
        or ``.reshape(nrows, ncols, -1)`` for a per-cell layout.

        This materializes all the unit-sample distances in a dense array
        (``nunits * nsamples`` values, e.g. 8 bytes each for the online
        :class:`Som`): for large inputs, process the samples in chunks, or use
        :meth:`bmus` which only keeps the best units.

        The distances come from ``|w|^2 - 2 x.w + |x|^2`` in float64 (with
        work blocks of at most 32 MiB); for each sample, the closest unit and the
        units too close to it for that formula get a direct distance, as in
        :meth:`bmus` (see :ref:`precision`). The result is in the common
        precision of the codebook and the data.

        :param data: sparse input matrix with :attr:`dim` columns
        :type data: :class:`scipy.sparse.spmatrix`
        :returns: the distances, with shape ``(nunits, nsamples)``
        :rtype: 2D :class:`numpy.ndarray`
        """
        # canonical (scipy may canonicalize a matrix in place), in a precision
        # at least that of the codebook and of the data
        X = _canonical_csr(data, self.c_som.getz())
        cb = self.codebook
        dtype = np.result_type(cb.dtype, X.dtype)
        if X.dtype != dtype:
            X = X.astype(dtype)
        return _activation_map(cb, X, dtype)

    @property
    def topol(self):
        return self.c_som.getTopology()

    @property
    def toroidal(self):
        """Whether the grid wraps around its edges (see :ref:`toroidal`)."""
        return self.c_som.isToroidal()

    @property
    def codebook(self):
        """\
        The codebook, as a ``(nrows, ncols, dim)`` array of `numpy.double`.

        This is a view of the internal codebook, not a copy: writing to it
        (or to any slice of it) changes the map, and the map's memory stays
        alive as long as the array or a view of it exists. Use ``.copy()``
        for an independent snapshot. Assigning an array to this attribute
        copies its values into the map.

        :rtype: 3D :class:`numpy.ndarray`
        """
        return _owned_view(self, <void*> self.c_som._codebookptr(), np.NPY_DOUBLE,
                           self.c_som.gety(), self.c_som.getx(), self.c_som.getz())

    @codebook.setter
    def codebook(self, arr):
        shape = (self.c_som.gety(), self.c_som.getx(), self.c_som.getz())
        arr = np.asarray(arr)
        if arr.shape != shape:
            raise ValueError("codebook shape must be %r, got %r" % (shape, arr.shape))
        self.codebook[...] = arr

    @property
    def umatrix(self):
        """\
        The U-matrix: for each unit, the mean Euclidean distance between its
        prototype and the prototypes of its grid neighbors, as defined by the
        map topology (see :ref:`topologies`): 4 neighbors for CIRC, 8 for
        RECT, 6 for HEXA, fewer on the edges of a planar map (a toroidal map has
        no edges, see :ref:`toroidal`). A map with a single unit gives 0.

        :returns: the network U-matrix, with shape ``(nrows, ncols)``.
        :rtype: 2D :class:`numpy.ndarray`
        """
        return _umatrix(self)

    @property
    def nrows(self):
        """\
        :returns: the number of rows in the network.
        :rtype: int
        """
        return self.c_som.gety()

    @property
    def ncols(self):
        """\
        :returns: the number of columns in the network.
        :rtype: int
        """
        return self.c_som.getx()

    @property
    def dim(self):
        """\
        :returns: the dimension of the input vectors.
        :rtype: int
        """
        return self.c_som.getz()

    @property
    def verbose(self):
        return self.c_som.getverb()

    @verbose.setter
    def verbose(self, int v):
        self.c_som.setverb(v)


cdef class FrozenProjector:
    """\
    FrozenProjector(codebook, topol=topology.RECT, toroidal=False)

    Read-only projector of samples onto a fixed codebook, for fast
    single-query and small-batch BMU projection (see :ref:`frozen`).

    It holds its own transposed copy of the codebook and the prototype norms,
    in an immutable private buffer: later changes to the source cannot make
    it stale. It is built:

    - from a map, with :meth:`Som.freeze` or :meth:`BSom.freeze`;
    - from a codebook array, with this constructor;
    - from a codebook file, with :meth:`from_file`, without loading the
      codebook first.

    :param codebook: the prototypes, an array of shape (nrows, ncols, dim);
        float32 values are kept in float32 (as :class:`BSom`), any other real
        type is converted to float64 (as :class:`Som`)
    :param topol: the topology of the map's grid
    :type topol: topology
    :param toroidal: whether the grid wraps around its edges (see
        :ref:`toroidal`)
    """

    cdef _ProjectorF* c_proj_f
    cdef _ProjectorD* c_proj_d
    cdef dict __dict__
    cdef object __weakref__

    def __cinit__(self):
        self.c_proj_f = NULL
        self.c_proj_d = NULL

    def __dealloc__(self):
        self._release()

    cdef _release(self):
        if self.c_proj_f != NULL:
            del self.c_proj_f
            self.c_proj_f = NULL
        if self.c_proj_d != NULL:
            del self.c_proj_d
            self.c_proj_d = NULL

    def __init__(self, codebook, topol=topology.RECT, toroidal=False):
        cb = np.asarray(codebook)
        if cb.dtype.kind not in 'biuf':
            raise TypeError('codebook must hold real numbers, got dtype %s' % cb.dtype)
        if cb.ndim != 3 or 0 in cb.shape:
            raise ValueError('codebook must be a non-empty (nrows, ncols, dim) array, got shape %s'
                             % (cb.shape,))
        topol = topology(topol)
        cdef np.ndarray[float, ndim=3, mode='c'] cf
        cdef np.ndarray[double, ndim=3, mode='c'] cd
        self._release()
        if cb.dtype == np.float32:
            cf = np.ascontiguousarray(cb)
            self.c_proj_f = new _ProjectorF(&cf[0, 0, 0], cb.shape[0], cb.shape[1], cb.shape[2],
                                            topol, <bint> toroidal)
        else:
            cd = np.ascontiguousarray(cb, dtype=np.float64)
            self.c_proj_d = new _ProjectorD(&cd[0, 0, 0], cb.shape[0], cb.shape[1], cb.shape[2],
                                            topol, <bint> toroidal)

    @classmethod
    def from_file(cls, filename, topol=topology.RECT, toroidal=False, dtype=np.float32):
        """\
        Build a projector from a codebook file, as written by the CLI tools
        (``-o``) or ``dump`` in C++, reading it by chunks straight into the
        projector: the codebook is never held twice in memory.

        The file stores float32 values; with ``dtype=np.float64`` they are
        stored as float64, as :class:`Som` would load them.

        :param filename: path of the codebook file
        :param topol: the topology of the map's grid (not stored in the file)
        :type topol: topology
        :param toroidal: whether the grid wraps around its edges (not stored
            in the file either)
        :param dtype: ``np.float32`` (default) or ``np.float64``
        :raises OSError: if the file cannot be opened, or has a bad header or
            fewer values than its header announces
        """
        dtype = np.dtype(dtype)
        if dtype not in (np.float32, np.float64):
            raise ValueError('dtype must be float32 or float64, got %s' % dtype)
        topol = topology(topol)
        cdef string path = os.fsencode(filename)
        cdef FrozenProjector proj = FrozenProjector.__new__(FrozenProjector)
        try:
            if dtype == np.float32:
                proj.c_proj_f = new _ProjectorF(path, topol, <bint> toroidal)
            else:
                proj.c_proj_d = new _ProjectorD(path, topol, <bint> toroidal)
        except RuntimeError as e:
            raise OSError(str(e)) from None
        return proj

    def _to_bmus(self, bmus):
        YX = np.unravel_index(bmus, (self.nrows, self.ncols))
        return np.vstack(YX).transpose()

    def bmus(self, data, tg_error=False, qt_error=False):
        """\
        Project sparse rows onto the frozen map, computing only requested
        outputs (``tg_error`` and/or ``qt_error``).
        """
        W = _working_csr(data, self.dim)
        cdef CSR m
        _csr_view(&m, W)
        cdef np.ndarray[size_t, ndim=1] bmus = np.empty(m.nrows, dtype=np.uintp)
        cdef np.ndarray[size_t, ndim=1] seconds
        cdef size_t* sec_ptr = NULL
        if tg_error:
            seconds = np.empty(m.nrows, dtype=np.uintp)
            sec_ptr = <size_t*> seconds.data

        cdef np.ndarray[float, ndim=1] mdst_f
        cdef np.ndarray[double, ndim=1] mdst_d
        cdef float* dsts_f = NULL
        cdef double* dsts_d = NULL

        if self.c_proj_f != NULL:
            if qt_error:
                mdst_f = np.empty(m.nrows, dtype=np.single)
                dsts_f = <float*> mdst_f.data
            self.c_proj_f.getBmus(m, <size_t*> bmus.data, dsts_f, sec_ptr, <bint> qt_error)
            self.topographic_error = self.c_proj_f.topographicError(<size_t*> bmus.data, sec_ptr, m.nrows) if tg_error else None
            self.quantization_error = np.sqrt(mdst_f, out=mdst_f).mean() if qt_error else None
        else:
            if qt_error:
                mdst_d = np.empty(m.nrows, dtype=np.double)
                dsts_d = <double*> mdst_d.data
            self.c_proj_d.getBmus(m, <size_t*> bmus.data, dsts_d, sec_ptr, <bint> qt_error)
            self.topographic_error = self.c_proj_d.topographicError(<size_t*> bmus.data, sec_ptr, m.nrows) if tg_error else None
            self.quantization_error = np.sqrt(mdst_d, out=mdst_d).mean() if qt_error else None

        return self._to_bmus(bmus)

    @property
    def nrows(self):
        return self.c_proj_f.gety() if self.c_proj_f != NULL else self.c_proj_d.gety()

    @property
    def ncols(self):
        return self.c_proj_f.getx() if self.c_proj_f != NULL else self.c_proj_d.getx()

    @property
    def dim(self):
        return self.c_proj_f.getz() if self.c_proj_f != NULL else self.c_proj_d.getz()

    @property
    def topol(self):
        cdef int v = self.c_proj_f.getTopologyVal() if self.c_proj_f != NULL else self.c_proj_d.getTopologyVal()
        return topology(v)

    @property
    def toroidal(self):
        """Whether the grid of the source map wraps around its edges (see :ref:`toroidal`)."""
        return self.c_proj_f.isToroidal() if self.c_proj_f != NULL else self.c_proj_d.isToroidal()

    @property
    def memory_bytes(self):
        return self.c_proj_f.memoryBytes() if self.c_proj_f != NULL else self.c_proj_d.memoryBytes()
