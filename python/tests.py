import pytest
import numpy as np
import scipy.sparse as sp
from sparse_som import *



@pytest.fixture
def random_matrix():
    return sp.random(200, 1000, density=0.01, format='csr', dtype='f')


#TODO: these tests are non-fail tests only, add functional tests


########################## SOM ##########################

def test_som_creation():
    som = Som(10, 15, 1000)
    assert som.nrows == 10
    assert som.ncols == 15
    assert som.dim == 1000

def test_som_codebook_getter():
    som = Som(10, 15, 1000)
    assert som.codebook.shape == (10, 15, 1000)

def test_som_codebook_setter():
    som = Som(10, 15, 1000)
    cb = np.random.rand(10, 15, 1000)
    som.codebook = cb
    assert np.array_equal(som.codebook, cb)

@pytest.mark.parametrize("std", [0.3, 0.5, 1.])
@pytest.mark.parametrize("r0,rN", [(15, 0.5), (10, 0)])
@pytest.mark.parametrize("a0,aN", [(1, 0), (0.5, 0.0001)])
def test_som_train(random_matrix, std, r0, rN, a0, aN):
    n, d = random_matrix.shape
    som = Som(10, 15, d)
    som.train(random_matrix, tmax=n * 10, std=std, r0=r0, rN=rN, a0=a0, aN=aN)

@pytest.mark.parametrize("topol", [topology.RECT, topology.HEXA])
def test_som_train_topol(random_matrix, topol):
    n, d = random_matrix.shape
    som = Som(10, 15, d, topol=topol)
    som.train(random_matrix, tmax=n * 10)

@pytest.mark.parametrize("epochs", [0, 1, 10])
def test_som_train_epochs(random_matrix, epochs):
    n, d = random_matrix.shape
    tmax = n * epochs
    som = Som(10, 15, d)
    som.train(random_matrix, tmax=tmax)

@pytest.mark.parametrize("rcool", [cooling.LINEAR, cooling.EXPONENTIAL])
@pytest.mark.parametrize("acool", [cooling.LINEAR, cooling.EXPONENTIAL])
def test_som_train_cooling(random_matrix, rcool, acool):
    n, d = random_matrix.shape
    som = Som(10, 15, d)
    som.train(random_matrix, tmax=n * 10, rcool=rcool, acool=acool)

def test_som_bmus(random_matrix):
    n, d = random_matrix.shape
    som = Som(10, 15, d)
    som.train(random_matrix, tmax=n * 5)
    assert som.bmus(random_matrix).shape == (n, 2)

def test_som_umatrix(random_matrix):
    n, d = random_matrix.shape
    som = Som(10, 15, d)
    som.train(random_matrix, tmax=n * 5)
    assert som.umatrix.shape == (10, 15)

def test_som_activation_map(random_matrix):
    n, d = random_matrix.shape
    som = Som(10, 15, d)
    som.train(random_matrix, tmax=n * 5)
    activation = som.activation_map(random_matrix)
    assert activation.shape == (10 * 15, n)

########################## BSOM ##########################

def test_bsom_creation():
    som = BSom(10, 15, 1000)
    assert som.nrows == 10
    assert som.ncols == 15
    assert som.dim == 1000

def test_bsom_codebook_getter():
    som = BSom(10, 15, 1000)
    assert som.codebook.shape == (10, 15, 1000)

def test_bsom_codebook_setter():
    som = BSom(10, 15, 1000)
    cb = np.random.rand(10, 15, 1000).astype('f')
    som.codebook = cb
    assert np.array_equal(som.codebook, cb)

@pytest.mark.parametrize("std", [0.3, 0.5, 1.])
@pytest.mark.parametrize("r0,rN", [(15, 0.5), (10, 0)])
def test_bsom_train(random_matrix, std, r0, rN):
    n, d = random_matrix.shape
    som = BSom(10, 15, d)
    som.train(random_matrix, epochs=10, std=std, r0=r0, rN=rN)

@pytest.mark.parametrize("epochs", [0, 1, 10])
def test_bsom_train_epochs(random_matrix, epochs):
    n, d = random_matrix.shape
    som = BSom(10, 15, d)
    som.train(random_matrix, epochs=epochs)

@pytest.mark.parametrize("topol", [topology.RECT, topology.HEXA])
def test_bsom_train_topol(random_matrix, topol):
    n, d = random_matrix.shape
    som = BSom(10, 15, d, topol=topol)
    som.train(random_matrix, epochs=10)

@pytest.mark.parametrize("cool", [cooling.LINEAR, cooling.EXPONENTIAL])
def test_bsom_train_cooling(random_matrix, cool):
    n, d = random_matrix.shape
    som = BSom(10, 15, d)
    som.train(random_matrix, epochs=10, cool=cool)

def test_bsom_bmus(random_matrix):
    n, d = random_matrix.shape
    som = BSom(10, 15, d)
    som.train(random_matrix, epochs=5)
    assert som.bmus(random_matrix).shape == (n, 2)

def test_bsom_umatrix(random_matrix):
    n, d = random_matrix.shape
    som = BSom(10, 15, d)
    som.train(random_matrix, epochs=5)
    assert som.umatrix.shape == (10, 15)

def test_bsom_activation_map(random_matrix):
    n, d = random_matrix.shape
    som = BSom(10, 15, d)
    som.train(random_matrix, epochs=5)
    activation = som.activation_map(random_matrix)
    assert activation.shape == (10 * 15, n)

#TODO: test classifier as well

from sklearn.metrics import f1_score

@pytest.fixture(scope="module")
def digits():
    from sklearn.datasets import load_digits
    digits = load_digits()
    digits.data = sp.csr_matrix(digits.data)
    return digits


@pytest.mark.parametrize("cls", [Som, BSom])
def test_som_classifier_fit(digits, cls):
    _, d = digits.data.shape
    clf = SomClassifier(cls, 5, 6, d)
    clf.fit(digits.data, digits.target)
    assert clf.classifier is not None
    assert clf.quant_error is not None
    assert clf.topog_error is not None

@pytest.mark.filterwarnings('ignore:F-score') #UndefinedMetricWarning: F-score is ill-defined and being set to 0.0 in labels with no predicted samples.
@pytest.mark.parametrize("cls", [Som, BSom])
def test_som_classifier_fit_and_predict(digits, cls):
    _, d = digits.data.shape
    clf = SomClassifier(cls, 9, 11, d)
    clf.fit(digits.data[:1000], digits.target[:1000])
    y = clf.predict(digits.data[1000:], unkown=-1)
    assert f1_score(digits.target[1000:], y, average='weighted') >= 0.85    #usually, this shouldn't fail

@pytest.mark.filterwarnings('ignore:F-score') #UndefinedMetricWarning: F-score is ill-defined and being set to 0.0 in labels with no predicted samples.
@pytest.mark.parametrize("cls", [Som, BSom])
def test_som_classifier_fit_predict(digits, cls):
    _, d = digits.data.shape
    clf = SomClassifier(cls, 9, 11, d)
    y = clf.fit_predict(digits.data, digits.target, unkown=-1)
    # scored on the calibration data itself: this only checks fit_predict
    assert f1_score(digits.target, y, average='weighted') >= 0.85    #usually, this shouldn't fail

@pytest.mark.parametrize("cls", [Som, BSom])
def test_som_classifier_get_precision(digits, cls):
    _, d = digits.data.shape
    clf = SomClassifier(cls, 5, 6, d)
    clf.fit(digits.data, digits.target)
    prec = clf.get_precision()

@pytest.mark.parametrize("cls", [Som, BSom])
def test_som_classifier_histogram(digits, cls):
    n, d = digits.data.shape
    clf = SomClassifier(cls, 5, 6, d)
    clf.fit(digits.data, digits.target)
    hist = clf.histogram()
    assert hist.sum() == n


########################## activation map ##########################

@pytest.mark.parametrize('cls', [Som, BSom])
def test_activation_map_without_sklearn(random_matrix, monkeypatch, cls):
    from sparse_som import som as som_module
    n, d = random_matrix.shape
    som = cls(10, 15, d)
    expected = som.activation_map(random_matrix)
    monkeypatch.setattr(som_module, 'HAS_SKLEARN', False)
    activation = som.activation_map(random_matrix)
    assert activation.shape == (10 * 15, n)
    np.testing.assert_allclose(activation, expected, rtol=1e-4, atol=1e-4)


def test_activation_map_keeps_codebook_shape(random_matrix):
    n, d = random_matrix.shape
    som = Som(10, 15, d)
    som.activation_map(random_matrix)
    assert som.codebook.shape == (10, 15, d)


def test_version_matches_metadata():
    from importlib.metadata import version
    import sparse_som
    assert sparse_som.__version__ == version('sparse_som')


########################## references ##########################

import gc
import math
import weakref

from sparse_som import som as som_module

ENGINES = [Som, BSom]
TOPOLOGIES = [topology.CIRC, topology.RECT, topology.HEXA]


def _dtype(cls):
    return np.float64 if cls is Som else np.float32


def _make(cls, codebook, topol=topology.RECT):
    codebook = np.asarray(codebook, dtype=_dtype(cls))
    som = cls(*codebook.shape, topol=topol)
    som.codebook = codebook
    return som


def ref_grid_distance(topol, y, x, i, j):
    """Independent implementation of the documented grid geometry."""
    if topol == topology.HEXA:
        # staggered rows: odd rows shifted half a cell to the right
        xa, xb = x + 0.5 * (y % 2), j + 0.5 * (i % 2)
        d2 = ((i - y) * math.sqrt(3) / 2) ** 2 + (xb - xa) ** 2
        return math.sqrt(d2), d2
    d2 = (i - y) ** 2 + (j - x) ** 2
    if topol == topology.CIRC:
        return math.sqrt(d2), d2
    return max(abs(i - y), abs(j - x)), d2


def ref_neighbors(topol, H, W, y, x):
    return {(i, j) for i in range(H) for j in range(W)
            if (i, j) != (y, x) and ref_grid_distance(topol, y, x, i, j)[0] <= 1 + 1e-9}


def ref_umatrix(codebook, topol):
    H, W = codebook.shape[:2]
    umat = np.zeros((H, W))
    for y in range(H):
        for x in range(W):
            nb = ref_neighbors(topol, H, W, y, x)
            if nb:
                umat[y, x] = np.mean([np.linalg.norm(codebook[y, x].astype(float) - codebook[i, j])
                                      for i, j in nb])
    return umat


def ref_bmus(codebook, X):
    flat = codebook.reshape(-1, codebook.shape[-1]).astype(float)
    d2 = ((X[:, None, :] - flat[None, :, :]) ** 2).sum(axis=-1)
    order = np.argsort(d2, axis=1, kind='stable')
    return order[:, 0], order[:, 1], np.sqrt(d2[np.arange(len(X)), order[:, 0]])


def ref_weight(d2, radius, std):
    sigma = radius * std
    if sigma <= 0:
        return 1. if d2 == 0 else 0.
    return math.exp(-d2 / (2 * sigma ** 2))


def ref_batch_update(codebook, X, radius, std, topol):
    """One batch update at `radius`, as documented."""
    H, W, D = codebook.shape
    bmus, _, _ = ref_bmus(codebook, X)
    new = codebook.reshape(-1, D).astype(float).copy()
    for k in range(H * W):
        y, x = divmod(k, W)
        num, den = np.zeros(D), 0.
        for n, b in enumerate(bmus):
            i, j = divmod(int(b), W)
            dist, d2 = ref_grid_distance(topol, y, x, i, j)
            if dist > radius + 1:
                continue
            h = ref_weight(d2, radius, std)
            num += h * X[n]
            den += h
        if den > 0:
            new[k] = num / den
    return new.reshape(H, W, D)


########################## U-matrix (#13) ##########################

@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('cb, expected', [
    # 4 neighbors: each corner has one neighbor at distance 1 and one at 100
    ([[[0], [100]], [[1], [101]]], [[50.5, 50.5], [50.5, 50.5]]),
    ([[[0], [1]], [[100], [101]]], [[50.5, 50.5], [50.5, 50.5]]),   # transpose
    ([[[0], [1], [3]]], [[1, 1.5, 2]]),                               # single row
    ([[[0]], [[1]], [[3]]], [[1], [1.5], [2]]),                       # single column
    ([[[7, 1]]], [[0]]),                                              # isolated cell
])
def test_umatrix_circ_explicit(cls, cb, expected):
    som = _make(cls, cb, topology.CIRC)
    umat = som.umatrix
    assert isinstance(umat, np.ndarray)
    np.testing.assert_allclose(umat, expected)


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('topol', TOPOLOGIES)
@pytest.mark.parametrize('shape', [(2, 2), (1, 4), (4, 1), (1, 1), (5, 6), (6, 5)])
def test_umatrix_matches_neighbor_reference(cls, topol, shape):
    rng = np.random.RandomState(sum(shape) + int(topol))
    cb = rng.rand(*shape, 3).astype(_dtype(cls))
    som = _make(cls, cb, topol)
    np.testing.assert_allclose(som.umatrix, ref_umatrix(cb, topol), rtol=1e-6)


def test_umatrix_rect_and_hexa_values():
    cb = np.array([[[0], [100]], [[1], [101]]], dtype=float)
    # RECT: the diagonal is a neighbor too
    np.testing.assert_allclose(_make(Som, cb, topology.RECT).umatrix,
                               [[(100 + 1 + 101) / 3, (100 + 1 + 99) / 3],
                                [(1 + 100 + 99) / 3, (100 + 1 + 101) / 3]])
    # HEXA: (0, 0) touches (1, 0) but not (1, 1); (1, 0) (odd row) touches (0, 0) and (0, 1)
    np.testing.assert_allclose(_make(Som, cb, topology.HEXA).umatrix,
                               [[(100 + 1) / 2, (100 + 99 + 1) / 3],
                                [(1 + 99 + 100) / 3, (1 + 100) / 2]])


@pytest.mark.parametrize('topol', TOPOLOGIES)
@pytest.mark.parametrize('row', [0, 1, 2, 3])
def test_umatrix_neighbors_follow_native_geometry(topol, row):
    H, W, x = 4, 5, 2
    expected = {(i, j) for i in range(H) for j in range(W) if (i, j) != (row, x)
                and som_module._grid_distance(topol, row, x, i, j)[0] <= 1}
    offsets = som_module._neighbor_offsets(topol, row)
    got = {(row + dy, x + dx) for dy, dx in offsets
           if 0 <= row + dy < H and 0 <= x + dx < W}
    assert got == expected


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('topol', TOPOLOGIES)
def test_umatrix_sees_horizontal_boundaries(cls, topol):
    cb = np.zeros((3, 4, 2), dtype=_dtype(cls))
    before = _make(cls, cb, topol).umatrix
    cb[:, 2:, 0] = 10     # a vertical boundary between columns 1 and 2
    after = _make(cls, cb, topol).umatrix
    assert np.all(after[:, 1:3] > before[:, 1:3])


########################## HEXA geometry (#14) ##########################

@pytest.mark.parametrize('topol', TOPOLOGIES)
def test_grid_distance_matches_reference_and_is_symmetric(topol):
    H, W = 5, 6
    for y in range(H):
        for x in range(W):
            for i in range(H):
                for j in range(W):
                    d, d2 = som_module._grid_distance(topol, y, x, i, j)
                    rd, rd2 = ref_grid_distance(topol, y, x, i, j)
                    assert d == pytest.approx(rd, abs=1e-12)
                    assert d2 == pytest.approx(rd2, abs=1e-12)
                    assert (d, d2) == som_module._grid_distance(topol, i, j, y, x)


@pytest.mark.parametrize('y, x', [(2, 2), (2, 3), (1, 2), (3, 3)])   # both row parities
def test_hexa_interior_has_six_unit_neighbors(y, x):
    dists = sorted(som_module._grid_distance(topology.HEXA, y, x, i, j)[0]
                   for i in range(6) for j in range(6) if (i, j) != (y, x))
    assert dists[:6] == pytest.approx([1.0] * 6, abs=1e-12)
    assert dists[6] > 1.5


@pytest.mark.parametrize('y, x, count', [
    (0, 0, 2), (0, 2, 4), (0, 4, 3),     # top row (even)
    (1, 0, 5), (1, 4, 3),                # odd row: left edge, right edge
    (2, 0, 3), (2, 4, 5),                # even row: left edge, right edge
    (4, 0, 2), (4, 4, 3),                # bottom row (even)
])
def test_hexa_edge_neighbor_counts(y, x, count):
    H, W = 5, 5
    nb = [(i, j) for i in range(H) for j in range(W) if (i, j) != (y, x)
          and som_module._grid_distance(topology.HEXA, y, x, i, j)[0] <= 1]
    assert len(nb) == count


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('bmu, second, error', [
    ((2, 2), (2, 1), 0), ((2, 2), (2, 3), 0),
    ((2, 2), (1, 1), 0), ((2, 2), (1, 2), 0), ((2, 2), (3, 1), 0), ((2, 2), (3, 2), 0),
    ((2, 2), (1, 3), 1), ((2, 2), (3, 3), 1), ((2, 2), (2, 4), 1), ((2, 2), (0, 2), 1),
    ((1, 2), (0, 2), 0), ((1, 2), (0, 3), 0), ((1, 2), (2, 2), 0), ((1, 2), (2, 3), 0),
    ((1, 2), (0, 1), 1), ((1, 2), (2, 1), 1),
])
def test_hexa_topographic_error_pairs(cls, bmu, second, error):
    W = 5
    som = cls(5, W, 1, topol=topology.HEXA)
    b = np.array([bmu[0] * W + bmu[1]], dtype=np.uintp)
    s = np.array([second[0] * W + second[1]], dtype=np.uintp)
    assert som._topographic_error(b, s, 1) == error
    assert som._topographic_error(s, b, 1) == error


########################## batch schedule (#15) ##########################

def _batch_fixture(topol=topology.RECT):
    cb = np.array([[[0.0, 0.0], [1.0, 0.1]],
                   [[0.1, 1.0], [0.9, 0.8]]], dtype=np.float32)
    X = np.array([[0.1, 0.0], [0.9, 0.2], [0.0, 0.9], [1.0, 1.0], [0.8, 0.7]])
    return cb, X


@pytest.mark.parametrize('cool', [cooling.LINEAR, cooling.EXPONENTIAL])
@pytest.mark.parametrize('topol', TOPOLOGIES)
def test_bsom_one_epoch_uses_final_radius(cool, topol):
    cb, X = _batch_fixture()
    som = _make(BSom, cb, topol)
    som.train(sp.csr_matrix(X, dtype=np.float32), epochs=1, r0=3, rN=0.7, std=0.5, cool=cool)
    expected = ref_batch_update(cb, X, 0.7, 0.5, topol)
    assert np.all(np.isfinite(som.codebook))
    np.testing.assert_allclose(som.codebook, expected, rtol=1e-5, atol=1e-6)
    bmus, _, _ = ref_bmus(som.codebook, X)
    np.testing.assert_array_equal(som.bmus(sp.csr_matrix(X)),
                                  np.column_stack(np.unravel_index(bmus, (2, 2))))


@pytest.mark.parametrize('cool', [cooling.LINEAR, cooling.EXPONENTIAL])
def test_bsom_two_epochs_use_both_endpoints(cool):
    cb, X = _batch_fixture()
    som = _make(BSom, cb)
    som.train(sp.csr_matrix(X, dtype=np.float32), epochs=2, r0=3, rN=0.7, std=0.5, cool=cool)
    expected = ref_batch_update(ref_batch_update(cb, X, 3, 0.5, topology.RECT), X, 0.7, 0.5, topology.RECT)
    np.testing.assert_allclose(som.codebook, expected, rtol=1e-5, atol=1e-6)


def test_bsom_zero_epochs_is_noop():
    cb, X = _batch_fixture()
    som = _make(BSom, cb)
    som.train(sp.csr_matrix(X, dtype=np.float32), epochs=0)
    np.testing.assert_array_equal(som.codebook, cb)


########################## zero radius (#16) ##########################

@pytest.mark.parametrize('topol', TOPOLOGIES)
def test_bsom_zero_final_radius(topol):
    # unit (0, 1) wins nothing: an empty cell keeps its prototype
    cb = np.array([[[0.0, 0.0], [5.0, 5.0], [1.0, 0.0]]], dtype=np.float32)
    X = np.array([[0.1, 0.1], [0.0, 0.2], [1.0, 0.1]])
    som = _make(BSom, cb, topol)
    som.train(sp.csr_matrix(X, dtype=np.float32), epochs=1, r0=2, rN=0)
    np.testing.assert_allclose(som.codebook, [[[0.05, 0.15], [5, 5], [1.0, 0.1]]], rtol=1e-6)
    np.testing.assert_allclose(som.codebook, ref_batch_update(cb, X, 0, 0.3, topol), rtol=1e-6)


def test_bsom_zero_radius_multiple_epochs():
    cb, X = _batch_fixture()
    som = _make(BSom, cb)
    som.train(sp.csr_matrix(X, dtype=np.float32), epochs=4, r0=2, rN=0)
    assert np.all(np.isfinite(som.codebook))
    som.bmus(sp.csr_matrix(X), qt_error=True)
    assert np.isfinite(som.quantization_error)


@pytest.mark.parametrize('topol', TOPOLOGIES)
@pytest.mark.parametrize('alpha', [0.5, 1.0])
def test_som_zero_radius_last_update(topol, alpha):
    # a single sample: the last update (radius rN=0) only moves the winner
    cb = np.array([[[0.0, 0.0], [2.0, 2.0]], [[4.0, 0.0], [3.0, 3.0]]])
    som = _make(Som, cb, topol)
    som.train(sp.csr_matrix([[1.0, 0.5]], dtype=np.float32), tmax=1, r0=2, rN=0, a0=alpha, aN=alpha)
    expected = cb.copy()
    expected[0, 0] += alpha * (np.array([1.0, 0.5]) - cb[0, 0])
    np.testing.assert_allclose(som.codebook, expected, rtol=1e-12, atol=1e-12)


def test_som_zero_radius_isolated_winner_and_finite():
    som = _make(Som, [[[0.0, 0.0]]])        # 1x1 map: the winner has no neighbor
    X = sp.csr_matrix([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    som.train(X, tmax=50, r0=0, rN=0, a0=0.5, aN=0.01)
    assert np.all(np.isfinite(som.codebook))
    som2 = Som(3, 4, 2)
    som2.train(X, tmax=200, rN=0)
    assert np.all(np.isfinite(som2.codebook))
    som2.bmus(X, qt_error=True)
    assert np.isfinite(som2.quantization_error)


@pytest.mark.parametrize('cls', ENGINES)
def test_exponential_cooling_rejects_zero_radius(cls):
    som = cls(2, 2, 2)
    cb = som.codebook.copy()
    X = sp.csr_matrix(np.eye(2), dtype=np.float32)
    with pytest.raises(ValueError, match='exponential'):
        if cls is Som:
            som.train(X, tmax=10, rN=0, rcool=cooling.EXPONENTIAL)
        else:
            som.train(X, epochs=2, rN=0, cool=cooling.EXPONENTIAL)
    np.testing.assert_array_equal(som.codebook, cb)


def test_som_exponential_alpha_rejects_zero():
    with pytest.raises(ValueError, match='exponential'):
        Som(2, 2, 2).train(sp.csr_matrix(np.eye(2)), tmax=10, aN=0, acool=cooling.EXPONENTIAL)


########################## CSR canonicalization (#18) ##########################

def _variants():
    """Equivalent CSR representations of the same dense matrix."""
    dense = np.array([[2.0, 0.0, 1.0], [0.0, 3.0, 0.0], [1.0, 1.0, 0.0]])
    canonical = sp.csr_matrix(dense, dtype=np.float32)
    # row 0: 1 + 1 at column 0, 0.5 + 0.5 at column 2
    duplicate = sp.csr_matrix((np.array([1, 1, 0.5, 0.5, 3, 1, 1], dtype=np.float64),
                               np.array([0, 0, 2, 2, 1, 0, 1]),
                               np.array([0, 4, 5, 7])), shape=(3, 3))
    unsorted = sp.csr_matrix((np.array([1, 2, 3, 1, 1], dtype=np.float32),
                              np.array([2, 0, 1, 1, 0]),
                              np.array([0, 2, 3, 5])), shape=(3, 3))
    return dense, {'canonical': canonical, 'duplicate': duplicate, 'unsorted': unsorted,
                   'csc': canonical.tocsc(), 'float64': sp.csr_matrix(dense)}


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('kind', ['canonical', 'duplicate', 'unsorted', 'csc', 'float64'])
def test_equivalent_csr_inputs(cls, kind):
    dense, variants = _variants()
    X = variants[kind]
    before = {name: getattr(X, name).copy() for name in ('data', 'indices', 'indptr')}
    dtype = X.dtype
    cb = np.array([[[3, 0, 0], [0, 3, 0]], [[1, 1, 0.5], [2, 0, 1]]], dtype=_dtype(cls))
    som = _make(cls, cb)
    bmus = som.bmus(X, qt_error=True)
    rb, _, rd = ref_bmus(cb, dense)
    np.testing.assert_array_equal(bmus, np.column_stack(np.unravel_index(rb, (2, 2))))
    assert som.quantization_error == pytest.approx(rd.mean(), rel=1e-5)
    np.testing.assert_allclose(som.activation_map(X).T.min(axis=1), rd, rtol=1e-5, atol=1e-6)
    # the caller's matrix is untouched
    assert X.dtype == dtype
    for name, arr in before.items():
        np.testing.assert_array_equal(getattr(X, name), arr)
    # training does not modify it either
    som.train(X, **({'tmax': 5} if cls is Som else {'epochs': 1}))
    assert X.dtype == dtype
    for name, arr in before.items():
        np.testing.assert_array_equal(getattr(X, name), arr)


def test_scalar_duplicate_contributions():
    one = sp.csr_matrix(np.array([[2.0]], dtype=np.float32))
    dup = sp.csr_matrix((np.array([1.0, 1.0], dtype=np.float32), np.array([0, 0]), np.array([0, 2])),
                        shape=(1, 1))
    for cls in ENGINES:
        som = _make(cls, [[[3.0]]])
        som.bmus(one, qt_error=True)
        q1 = som.quantization_error
        som.bmus(dup, qt_error=True)
        assert q1 == pytest.approx(1.0) and som.quantization_error == pytest.approx(1.0)


def test_working_csr_fast_path_and_copies():
    _, variants = _variants()
    X = variants['canonical']
    assert som_module._working_csr(X, 3) is X
    for kind in ('duplicate', 'unsorted', 'csc', 'float64'):
        W = som_module._working_csr(variants[kind], 3)
        assert W is not variants[kind]
        assert W.dtype == np.float32 and W.indices.dtype == np.int32 and W.indptr.dtype == np.int32
        assert W.has_canonical_format
    with pytest.raises(TypeError):
        som_module._working_csr(np.ones((2, 3)), 3)


########################## dimension checks (#19) ##########################

@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('ncols', [3, 5, 6])
def test_dimension_mismatch(cls, ncols):
    som = cls(2, 2, 4)
    cb = som.codebook.copy()
    X = sp.random(5, ncols, density=0.5, format='csr', dtype='f', random_state=0)
    if ncols > 4:
        X = sp.hstack([X[:, :4], sp.csr_matrix((5, ncols - 4), dtype='f')], format='csr')  # unused trailing columns
    data = X.data.copy()
    msg = r'%d features .* expects 4' % ncols
    with pytest.raises(ValueError, match=msg):
        som.train(X)
    with pytest.raises(ValueError, match=msg):
        som.bmus(X)
    with pytest.raises(ValueError, match=msg):
        som.activation_map(X)
    np.testing.assert_array_equal(som.codebook, cb)
    np.testing.assert_array_equal(X.data, data)
    clf = SomClassifier(cls, 2, 2, 4)
    with pytest.raises(ValueError, match=msg):
        clf.fit(X, list(range(5)))
    assert clf.classifier is None


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('h,w', [(0, 1), (1, 0), (0, 0)])
@pytest.mark.parametrize('toroidal', [False, True])
def test_empty_grid_rejected(cls, h, w, toroidal):
    # a map with no unit used to crash the BMU search (SIGSEGV)
    msg = r'map height and width must be positive, got %d x %d' % (h, w)
    with pytest.raises(ValueError, match=msg):
        cls(h, w, 1, toroidal=toroidal)
    clf = SomClassifier(cls, h, w, 1)
    with pytest.raises(ValueError, match=msg):
        clf.fit(sp.csr_matrix(np.ones((2, 1), dtype=np.float32)), [0, 1])


@pytest.mark.parametrize('cls', ENGINES)
def test_one_unit_grid(cls):
    som = cls(1, 1, 1)
    np.testing.assert_array_equal(som.bmus(sp.csr_matrix(np.ones((2, 1), dtype=np.float32))), [[0, 0], [0, 0]])


@pytest.mark.parametrize('cls', ENGINES)
def test_classifier_predict_dimension_mismatch(cls):
    X = sp.random(8, 4, density=0.5, format='csr', dtype='f', random_state=0)
    clf = SomClassifier(cls, 2, 2)
    clf.fit(X, [0, 1] * 4)
    with pytest.raises(ValueError, match='5 features'):
        clf.predict(sp.csr_matrix((3, 5), dtype='f'))
    assert clf.predict(X).shape == (8,)


########################## codebook ownership (#20) ##########################

@pytest.mark.parametrize('cls', ENGINES)
def test_codebook_view_keeps_model_alive(cls):
    som = cls(3, 4, 5)
    ref = weakref.ref(som)
    cb = som.codebook
    assert cb.base is som
    cb[0, 0, 0] = 42
    assert som.codebook[0, 0, 0] == 42          # write-through
    som.codebook[1, 2, 3] = 7
    assert cb[1, 2, 3] == 7
    row = cb[1]                                 # a slice keeps the owner too
    expected = row.copy()
    del som, cb
    gc.collect()
    assert ref() is not None
    for _ in range(50):                         # churn allocations
        cls(3, 4, 5).codebook[...] = 0
    np.testing.assert_array_equal(row, expected)
    del row
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize('cls', ENGINES)
def test_codebook_setter(cls):
    som = cls(2, 3, 4)
    with pytest.raises(ValueError):
        som.codebook = np.zeros((3, 2, 4))
    arr = np.arange(24.).reshape(2, 3, 4)
    som.codebook = arr[:, :, :]
    som.codebook = np.asfortranarray(arr)
    np.testing.assert_array_equal(som.codebook, arr)
    assert som.codebook.dtype == _dtype(cls)


########################## online BMU precision (#22) ##########################

def test_som_bmus_double_precision():
    som = _make(Som, [[[1.0001], [1.0]]])
    X = sp.csr_matrix([[1.0]], dtype=np.float32)
    bmus, seconds, dsts = som._bmus_and_seconds(X)
    assert bmus[0] == 1 and seconds[0] == 0
    assert np.sqrt(dsts[0]) == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_array_equal(som.bmus(X), [[0, 1]])


def test_som_bmus_close_matches_against_reference():
    cb = np.array([[[1.0002, 0.5], [1.0, 0.5001], [1.0001, 0.4999], [0.9998, 0.5]]])
    X = np.array([[1.0, 0.5], [1.0002, 0.5], [0.9998, 0.5]], dtype=np.float32)
    som = _make(Som, cb)
    bmus, seconds, dsts = som._bmus_and_seconds(sp.csr_matrix(X))
    rb, rs, rd = ref_bmus(cb, X.astype(float))
    np.testing.assert_array_equal(bmus, rb)
    np.testing.assert_array_equal(seconds, rs)
    np.testing.assert_allclose(np.sqrt(dsts), rd, atol=1e-6)


@pytest.mark.parametrize('cls', ENGINES)
def test_bmus_exact_tie_keeps_lowest_index(cls):
    som = _make(cls, [[[3.0], [1.0], [1.0], [0.0]]])
    bmus, seconds, _ = som._bmus_and_seconds(sp.csr_matrix([[1.0]], dtype=np.float32))
    assert bmus[0] == 1 and seconds[0] == 2


########################## classifier calibration (#23) ##########################

def _labels_iter(n):
    return (i % 2 for i in range(n))


@pytest.mark.parametrize('labels', [[0, 1, 0], list(range(12)), _labels_iter(3), _labels_iter(12)])
def test_classifier_requires_one_label_per_row(labels):
    X = sp.random(10, 4, density=0.5, format='csr', dtype='f', random_state=0)
    clf = SomClassifier(BSom, 2, 2)
    with pytest.raises(ValueError, match='labels for 10 samples'):
        clf.fit(X, labels)
    assert clf.classifier is None


def test_classifier_accepts_iterable_labels():
    X = sp.random(10, 4, density=0.5, format='csr', dtype='f', random_state=0)
    clf = SomClassifier(BSom, 2, 2)
    clf.fit(X, _labels_iter(10))
    assert clf.histogram().sum() == 10


def test_classifier_held_out_deterministic():
    # 1x3 map with fixed prototypes 0, 5, 10 (no training: epochs=0)
    clf = SomClassifier(BSom, 1, 3, 1)
    clf.som.codebook = np.array([[[0.0], [5.0], [10.0]]])
    X_train = sp.csr_matrix(np.array([[0], [0.2], [1], [5], [6], [4]], dtype=np.float32))
    y_train = [0, 0, 1, 1, 1, 1]
    clf.fit(X_train, y_train, epochs=0)
    np.testing.assert_allclose(clf.som.codebook.ravel(), [0, 5, 10])
    # per-unit calibration purity; unit (0, 2) won no calibration sample
    np.testing.assert_allclose(clf.get_precision(), [[2 / 3, 1, 0]])

    X_test = sp.csr_matrix(np.array([[0], [0.5], [1], [1.2], [0.1], [2.0], [5], [9.5]], dtype=np.float32))
    y_true = np.array([0, 0, 0, 1, 0, 0, 1, 1])
    y_pred = clf.predict(X_test, unkown=-1)
    np.testing.assert_array_equal(y_pred, [0, 0, 0, 0, 0, 0, 1, -1])

    score = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    # class 0: P=5/6, R=1 -> F1=10/11 (support 5); class 1: P=1, R=1/3 -> F1=1/2 (support 3)
    assert score == pytest.approx((5 * 10 / 11 + 3 * 0.5) / 8)
    # imbalanced: the supports come from y_true, so reversing the arguments changes the metric
    reversed_score = f1_score(y_pred, y_true, average='weighted', zero_division=0)
    assert reversed_score != pytest.approx(score)


########################## activation map layout (#24) ##########################

@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('sklearn', [True, False])
def test_activation_map_layout(cls, sklearn, monkeypatch):
    if not sklearn:
        monkeypatch.setattr(som_module, 'HAS_SKLEARN', False)
    rng = np.random.RandomState(1)
    H, W, D, N = 2, 3, 5, 4
    cb = rng.rand(H, W, D).astype(_dtype(cls))
    X = sp.random(N, D, density=0.6, format='csr', dtype='f', random_state=2)
    act = _make(cls, cb).activation_map(X)
    assert act.shape == (H * W, N)
    dense = X.toarray()
    for k in range(H * W):
        y, x = np.unravel_index(k, (H, W))
        assert (y, x) == (k // W, k % W)
        for n in range(N):
            expected = np.linalg.norm(cb[y, x].astype(float) - dense[n])
            assert act[k, n] == pytest.approx(expected, rel=1e-5, abs=1e-6)
    np.testing.assert_allclose(act.reshape(H, W, N)[1, 2], act[1 * W + 2])


########################## review follow-ups ##########################

@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('sklearn', [True, False])
@pytest.mark.parametrize('kind', ['duplicate', 'unsorted', 'float64'])
def test_activation_map_does_not_modify_input(cls, sklearn, kind, monkeypatch):
    monkeypatch.setattr(som_module, 'HAS_SKLEARN', sklearn)
    dense, variants = _variants()
    X = variants[kind]
    before = {name: getattr(X, name).copy() for name in ('data', 'indices', 'indptr')}
    cb = np.array([[[3, 0, 0], [0, 3, 0]], [[1, 1, 0.5], [2, 0, 1]]], dtype=_dtype(cls))
    act = _make(cls, cb).activation_map(X)
    expected = np.sqrt(((cb.reshape(-1, 3)[:, None, :].astype(float) - dense[None]) ** 2).sum(-1))
    np.testing.assert_allclose(act, expected, rtol=1e-5, atol=1e-6)
    for name, arr in before.items():
        np.testing.assert_array_equal(getattr(X, name), arr)


@pytest.mark.parametrize('cls', ENGINES)
def test_seed(cls):
    np.testing.assert_array_equal(cls(3, 4, 5, seed=7).codebook, cls(3, 4, 5, seed=7).codebook)
    assert not np.array_equal(cls(3, 4, 5, seed=7).codebook, cls(3, 4, 5, seed=8).codebook)
    # without a seed, maps created at the same time differ
    assert not np.array_equal(cls(3, 4, 5).codebook, cls(3, 4, 5).codebook)
    with pytest.raises(ValueError):
        cls(2, 2, 2, seed=-1)


def test_som_seed_reproducible_training():
    X = sp.random(30, 6, density=0.5, format='csr', dtype='f', random_state=0)
    a, b = Som(3, 3, 6, seed=1), Som(3, 3, 6, seed=1)
    a.train(X, tmax=200)
    b.train(X, tmax=200)
    np.testing.assert_array_equal(a.codebook, b.codebook)
    assert 'seed' in SomClassifier(Som, 2, 2, seed=3).params()


@pytest.mark.parametrize('param', ['r0', 'rN', 'a0', 'aN', 'std'])
@pytest.mark.parametrize('value', [float('nan'), float('inf')])
def test_som_rejects_non_finite_parameters(param, value):
    som = Som(2, 2, 2)
    cb = som.codebook.copy()
    with pytest.raises(ValueError, match='finite'):
        som.train(sp.csr_matrix(np.eye(2)), tmax=5, **{param: value})
    np.testing.assert_array_equal(som.codebook, cb)


@pytest.mark.parametrize('param', ['r0', 'rN', 'std'])
def test_bsom_rejects_non_finite_parameters(param):
    som = BSom(2, 2, 2)
    with pytest.raises(ValueError, match='finite'):
        som.train(sp.csr_matrix(np.eye(2)), epochs=2, **{param: float('nan')})


@pytest.mark.parametrize('topol', TOPOLOGIES)
@pytest.mark.parametrize('radius', [0.9, 1.6])
def test_som_online_cutoff_matches_batch(topol, radius):
    # one update at a constant radius: every unit within the cutoff
    # (topology distance <= radius + 1) moves, as in the batch update
    H, W, std, alpha = 5, 5, 1.0, 0.5
    cb = np.full((H, W, 2), 5.0)
    cb[2, 2] = [1.0, 1.0]
    x = np.array([1.0, 2.0])
    som = _make(Som, cb, topol)
    som.train(sp.csr_matrix([x], dtype=np.float32), tmax=1, r0=radius, rN=radius,
              a0=alpha, aN=alpha, std=std)
    expected = cb.copy()
    for i in range(H):
        for j in range(W):
            dist, d2 = ref_grid_distance(topol, 2, 2, i, j)
            if dist <= radius + 1:
                expected[i, j] += alpha * ref_weight(d2, radius, std) * (x - cb[i, j])
    np.testing.assert_allclose(som.codebook, expected, rtol=1e-12, atol=1e-12)


########################## second review follow-ups ##########################

def test_som_exact_match_has_zero_quantization_error():
    # large values: x^2 is not representable in float32
    som = _make(Som, [[[20005.0], [40010.0]]])
    X = sp.csr_matrix(np.array([[20005.0], [40010.0], [30000.0]], dtype=np.float32))
    bmus, _, dsts = som._bmus_and_seconds(X)
    np.testing.assert_array_equal(bmus, [0, 1, 0])
    np.testing.assert_allclose(np.sqrt(dsts), [0.0, 0.0, 9995.0], atol=1e-6)
    som.bmus(X[:1], qt_error=True)
    assert som.quantization_error == 0.0


@pytest.mark.parametrize('cls', ENGINES)
def test_boolean_duplicates_match_scipy_semantics(cls):
    # two True at the same index are one active bit, as in X.toarray()
    dup = sp.csr_matrix((np.array([True, True]), np.array([0, 0]), np.array([0, 2])), shape=(1, 1))
    assert dup.toarray()[0, 0] == 1
    data, indices = dup.data.copy(), dup.indices.copy()
    som = _make(cls, [[[1.0], [2.0]]])
    for X in (dup, dup.tocoo(), sp.csr_matrix(dup.toarray())):
        np.testing.assert_array_equal(som.bmus(X), [[0, 0]])
        np.testing.assert_allclose(som.activation_map(X).ravel(), [0, 1])
    np.testing.assert_array_equal(dup.data, data)
    np.testing.assert_array_equal(dup.indices, indices)


@pytest.mark.parametrize('cls', ENGINES)
def test_float64_duplicates_summed_before_conversion(cls):
    # 1e8 + 1 - 1e8 = 1 in float64, but 0 once converted to float32
    X = sp.csr_matrix((np.array([1e8, 1.0, -1e8]), np.array([0, 0, 0]), np.array([0, 3])), shape=(1, 1))
    som = _make(cls, [[[0.0], [1.0]]])
    np.testing.assert_array_equal(som.bmus(X), [[0, 1]])
    np.testing.assert_array_equal(som.bmus(X.tocoo()), [[0, 1]])


@pytest.mark.parametrize('sklearn', [True, False])
def test_som_activation_map_keeps_float64(sklearn, monkeypatch):
    monkeypatch.setattr(som_module, 'HAS_SKLEARN', sklearn)
    som = _make(Som, [[[1.0], [1.00000004]]])
    act = som.activation_map(sp.csr_matrix(np.array([[1.00000004]])))
    assert act.dtype == np.float64
    assert act.ravel().argmin() == 1
    np.testing.assert_allclose(act.ravel(), [4e-8, 0], atol=1e-8)


@pytest.mark.parametrize('sklearn', [True, False])
def test_bsom_activation_map_float64_data(sklearn, monkeypatch):
    # float64 data against float32 prototypes: the squares of the prototypes
    # are taken in float64 too
    monkeypatch.setattr(som_module, 'HAS_SKLEARN', sklearn)
    som = _make(BSom, [[[100.0], [100.01]]])
    x = float(som.codebook[0, 1, 0])        # the stored float32 value
    act = som.activation_map(sp.csr_matrix(np.array([[x]], dtype=np.float64)))
    assert act.dtype == np.float64
    assert act.ravel().argmin() == 1
    np.testing.assert_allclose(act.ravel(), [x - float(som.codebook[0, 0, 0]), 0], atol=1e-9)


@pytest.mark.parametrize('value', [20003.0, float(np.float32(0.9))])
def test_bsom_exact_match_has_zero_quantization_error(value):
    som = _make(BSom, [[[value], [2 * value]]])
    X = sp.csr_matrix(np.array([[value]], dtype=np.float32))
    np.testing.assert_array_equal(som.bmus(X, qt_error=True), [[0, 0]])
    assert som.quantization_error == 0.0


@pytest.mark.parametrize('cls', ENGINES)
def test_close_candidates_ranked_exactly(cls):
    # |x|^2 = 1e16: w^2 - 2 x.w cannot tell distances 1 and 0 apart
    big = 1e8 if cls is Som else 2.0 ** 26     # exact as float32 for BSom
    step = 1.0 if cls is Som else 8.0          # float32 spacing at 2^26
    som = _make(cls, [[[big + step], [big], [big + 2 * step]]])
    X = sp.csr_matrix(np.array([[big]], dtype=np.float64))
    bmus, seconds, dsts = som._bmus_and_seconds(X)
    np.testing.assert_array_equal(bmus, [1])
    np.testing.assert_array_equal(seconds, [0])
    assert dsts[0] == 0.0
    som.bmus(X, qt_error=True)
    assert som.quantization_error == 0.0


########################## activation map precision ##########################

@pytest.mark.parametrize('sklearn', [True, False])
def test_activation_map_large_norms(sklearn, monkeypatch):
    # |x|^2 = 1e16: the identity cannot tell distances 1 and 0 apart
    monkeypatch.setattr(som_module, 'HAS_SKLEARN', sklearn)
    som = _make(Som, [[[1e8 + 1], [1e8], [1e8 + 2]]])
    X = sp.csr_matrix(np.array([[1e8]]))
    act = som.activation_map(X)
    np.testing.assert_array_equal(act.ravel(), [1, 0, 2])
    assert act.ravel().argmin() == np.ravel_multi_index(som.bmus(X)[0], (som.nrows, som.ncols))


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('sklearn', [True, False])
def test_activation_map_exact_matches(cls, sklearn, monkeypatch):
    # samples identical to prototypes, in dimension 1000
    monkeypatch.setattr(som_module, 'HAS_SKLEARN', sklearn)
    som = cls(4, 4, 1000, seed=0)
    X = sp.csr_matrix(som.codebook.reshape(16, -1)[:5])
    act = som.activation_map(X)
    np.testing.assert_array_equal(np.diag(act[:5]), 0)
    np.testing.assert_array_equal(act.argmin(axis=0), np.arange(5))


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('sklearn', [True, False])
@pytest.mark.parametrize('block', [1, 7, 1 << 21])
def test_activation_map_blocks(cls, sklearn, block, monkeypatch):
    monkeypatch.setattr(som_module, 'HAS_SKLEARN', sklearn)
    monkeypatch.setattr(som_module, '_ACT_BLOCK', block)
    rng = np.random.RandomState(3)
    cb = rng.rand(3, 4, 6).astype(_dtype(cls))
    dense = sp.random(11, 6, density=0.5, random_state=4).toarray()
    dense[2] = 0                                # an empty row
    X = sp.csr_matrix(dense)
    act = _make(cls, cb).activation_map(X)
    expected = np.sqrt(((cb.reshape(-1, 6)[:, None, :].astype(float) - X.toarray()[None]) ** 2).sum(-1))
    assert act.dtype == np.result_type(cb.dtype, X.dtype)
    np.testing.assert_allclose(act, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('sklearn', [True, False])
def test_activation_map_agrees_with_bmus(cls, sklearn, monkeypatch):
    monkeypatch.setattr(som_module, 'HAS_SKLEARN', sklearn)
    X = sp.random(300, 40, density=0.2, format='csr', dtype='f', random_state=5)
    som = cls(6, 7, 40, seed=1)
    bmus = som.bmus(X)
    act = som.activation_map(X)
    np.testing.assert_array_equal(act.argmin(axis=0), bmus[:, 0] * som.ncols + bmus[:, 1])
    som.bmus(X, qt_error=True)
    assert act.min(axis=0).mean() == pytest.approx(som.quantization_error, rel=1e-6)


def test_activation_map_empty_input():
    som = BSom(2, 3, 4, seed=0)
    assert som.activation_map(sp.csr_matrix((0, 4), dtype='f')).shape == (6, 0)


# the prototype mass outside the row's columns, w2 minus the squares on them,
# cancels when most of the mass is on the row's columns: (big, step) vs (big, 0)
OFF_SUPPORT_CASES = [(1e8, 1.0), (1.0, 2.0 ** -28)]


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('big,step', OFF_SUPPORT_CASES)
def test_off_support_mass_ranks_exact_match_first(cls, big, step):
    som = _make(cls, [[[big, step], [big, 0.0]]])
    X = sp.csr_matrix(np.array([[big, 0.0]], dtype=np.float32))
    np.testing.assert_array_equal(som.bmus(X, qt_error=True), [[0, 1]])
    assert som.quantization_error == 0.0


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('big,step', OFF_SUPPORT_CASES)
def test_off_support_mass_in_quantization_error(cls, big, step):
    som = _make(cls, [[[big, step]]])
    X = sp.csr_matrix(np.array([[big, 0.0]], dtype=np.float32))
    som.bmus(X, qt_error=True)
    assert som.quantization_error == step


def test_umatrix_bounded_memory():
    import tracemalloc
    som = BSom(24, 24, 4096, seed=0)
    tracemalloc.start()
    umat = som.umatrix
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # works on one row of edges at a time (float64), never on a copy of the codebook
    row_bytes = som.ncols * som.dim * 8
    assert peak < 4 * row_bytes
    assert peak < som.codebook.nbytes / 4
    np.testing.assert_allclose(umat, ref_umatrix(som.codebook, topology.RECT), rtol=1e-6)


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('rN', [1e-200, 1e-160, 5e-324])
def test_tiny_final_radius(cls, rN):
    X = sp.csr_matrix(np.eye(2), dtype=np.float32)
    som = cls(2, 2, 2, seed=0)
    if cls is Som:
        som.train(X, tmax=20, rN=rN)
    else:
        som.train(X, epochs=3, rN=rN)
    assert np.all(np.isfinite(som.codebook))


def test_classifier_reads_at_most_one_extra_label():
    consumed = []

    def labels():
        for i in range(10 ** 6):
            consumed.append(i)
            yield 0

    X = sp.random(5, 3, density=0.5, format='csr', dtype='f', random_state=0)
    with pytest.raises(ValueError, match='more than 5 labels for 5 samples'):
        SomClassifier(BSom, 2, 2).fit(X, labels())
    assert len(consumed) == 6


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('big,step', [(1e8, 1.0), (1.0, 2.0 ** -28)])
@pytest.mark.parametrize('sklearn', [True, False])
def test_activation_map_off_support_mass(cls, big, step, sklearn, monkeypatch):
    # w2 minus the squares on the row's columns cancels: summed directly
    from sparse_som import som as som_module
    if not sklearn:
        monkeypatch.setattr(som_module, 'HAS_SKLEARN', False)
    som = cls(1, 2, 2)
    som.codebook = np.array([[[big, step], [big, 0.0]]])
    X = sp.csr_matrix(np.array([[big, 0.0]], dtype=np.float32))
    np.testing.assert_array_equal(som.activation_map(X).ravel(), [step, 0.0])


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('sklearn', [True, False])
@pytest.mark.parametrize('block', [1, 5, 64])
def test_activation_map_degenerate_codebook_chunks(cls, sklearn, block, monkeypatch):
    # identical units: every unit is close to the best one, so every pair
    # takes the direct distance, by chunks of at most `block` stored values
    monkeypatch.setattr(som_module, 'HAS_SKLEARN', sklearn)
    monkeypatch.setattr(som_module, '_ACT_BLOCK', block)
    X = sp.random(40, 30, density=0.3, format='csr', dtype='f', random_state=6)
    X[3] = 0                                    # an empty row
    X.eliminate_zeros()
    proto = np.random.RandomState(7).rand(30)
    som = _make(cls, np.tile(proto, (3, 4, 1)).astype(_dtype(cls)))
    act = som.activation_map(X)
    expected = np.sqrt(((X.toarray() - som.codebook[0, 0].astype(float)) ** 2).sum(-1))
    np.testing.assert_allclose(act, np.tile(expected, (12, 1)), rtol=1e-6, atol=1e-6)


def test_activation_map_degenerate_codebook_bounded_memory(monkeypatch):
    import tracemalloc
    monkeypatch.setattr(som_module, 'HAS_SKLEARN', False)
    monkeypatch.setattr(som_module, '_ACT_BLOCK', 1 << 14)
    X = sp.random(2000, 400, density=0.1, format='csr', dtype='f', random_state=8)
    som = BSom(5, 5, 400, seed=0)
    som.codebook = np.ones((5, 5, 400), dtype=np.float32)
    tracemalloc.start()
    act = som.activation_map(X)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # a block of 655 rows has 25 x 26000 stored values in direct distances,
    # ~ 30 MB in all the pairs at once; a chunk of 2^14 values takes ~ 1 MB
    assert peak < act.nbytes + (4 << 20)
    np.testing.assert_allclose(act[0], np.sqrt(((X.toarray() - 1.) ** 2).sum(-1)), rtol=1e-6)


########################## data-based initialization (#27) ##########################

@pytest.mark.parametrize('cls', ENGINES)
def test_init_from_data_distinct_and_reproducible(cls):
    X = sp.csr_matrix(np.array([
        [1.0, 0.0, 2.0, 0.0],
        [0.0, 3.0, 0.0, 0.0],
        [4.0, 0.0, 0.0, 5.0],
        [0.0, 0.0, 6.0, 0.0],
    ], dtype=np.float32))
    a = cls(2, 2, 4, seed=123)
    b = cls(2, 2, 4, seed=123)
    a.init_from_data(X)
    b.init_from_data(X)
    np.testing.assert_array_equal(a.codebook, b.codebook)
    # Every row of X appears exactly once among the 4 prototypes
    rows = {tuple(r) for r in X.toarray().astype(_dtype(cls))}
    protos = {tuple(p) for p in a.codebook.reshape(-1, 4)}
    assert protos == rows


@pytest.mark.parametrize('cls', ENGINES)
def test_init_from_data_more_units_than_samples(cls):
    X = sp.csr_matrix(np.eye(3, dtype=np.float32))
    som = cls(2, 3, 3, seed=7)
    som.init_from_data(X)
    rows = {tuple(r) for r in X.toarray().astype(_dtype(cls))}
    protos = [tuple(p) for p in som.codebook.reshape(-1, 3)]
    assert set(protos) == rows


@pytest.mark.parametrize('cls', ENGINES)
def test_train_init_sample_option(cls):
    X = sp.random(40, 8, density=0.4, format='csr', dtype='f', random_state=0)
    a = cls(2, 3, 8, seed=11)
    b = cls(2, 3, 8, seed=11)
    a.init_from_data(X)
    if cls is Som:
        a.train(X, tmax=50)
        b.train(X, tmax=50, init='sample')
    else:
        a.train(X, epochs=3)
        b.train(X, epochs=3, init='sample')
    np.testing.assert_array_equal(a.codebook, b.codebook)
    with pytest.raises(ValueError, match='init'):
        b.train(X, **({'tmax': 1, 'init': 'invalid'} if cls is Som else {'epochs': 1, 'init': 'invalid'}))


@pytest.mark.parametrize('cls', ENGINES)
def test_init_from_data_empty_rejected(cls):
    empty = sp.csr_matrix((0, 4), dtype=np.float32)
    with pytest.raises(ValueError, match='empty'):
        cls(2, 2, 4, seed=0).init_from_data(empty)
########################## frozen projector (#25) ##########################

@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('topol', TOPOLOGIES)
def test_frozen_projector_equivalence_and_isolation(cls, topol):
    X = sp.random(60, 20, density=0.3, format='csr', dtype='f', random_state=0)
    som = cls(3, 4, 20, topol=topol, seed=42)
    proj = som.freeze()
    assert proj.nrows == 3 and proj.ncols == 4 and proj.dim == 20 and proj.topol == topol
    assert proj.memory_bytes > 0

    ref_bmus = som.bmus(X, tg_error=True, qt_error=True)
    ref_te, ref_qe = som.topographic_error, som.quantization_error

    # Full diagnostics match exactly
    p_bmus = proj.bmus(X, tg_error=True, qt_error=True)
    np.testing.assert_array_equal(p_bmus, ref_bmus)
    assert proj.topographic_error == pytest.approx(ref_te, abs=1e-12)
    assert proj.quantization_error == pytest.approx(ref_qe, rel=1e-6, abs=1e-6)

    # Single-row queries without diagnostics match bulk projection
    p_bmus_min = proj.bmus(X)
    np.testing.assert_array_equal(p_bmus_min, ref_bmus)
    assert proj.topographic_error is None and proj.quantization_error is None
    for i in range(10):
        np.testing.assert_array_equal(proj.bmus(X[i:i+1]), ref_bmus[i:i+1])

    # Mutating writable codebook view, setter, or retraining cannot stale the frozen snapshot
    som.codebook[0, 0, 0] = 1e6
    som.codebook = np.zeros_like(som.codebook)
    if cls is Som:
        som.train(X, tmax=50)
    else:
        som.train(X, epochs=2)
    np.testing.assert_array_equal(proj.bmus(X), ref_bmus)

    # A codebook is required
    with pytest.raises(TypeError):
        FrozenProjector()


def _write_codebook(path, cb):
    # the binary codebook format of the CLI tools: a text header, then float32 values
    with open(path, 'wb') as f:
        f.write(('%d %d %d\n' % cb.shape).encode())
        f.write(np.ascontiguousarray(cb, dtype=np.float32).tobytes())


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('topol', TOPOLOGIES)
@pytest.mark.parametrize('toroidal', [False, True])
def test_frozen_projector_from_codebook_and_file(cls, topol, toroidal, tmp_path):
    # 81 units (SIMD blocks and a scalar tail), codebook values exact in float32
    X = sp.random(200, 30, density=0.3, format='csr', dtype='f', random_state=4)
    rows = 10 if topol == topology.HEXA and toroidal else 9
    som = cls(rows, 9, 30, topol=topol, toroidal=toroidal, seed=5)
    som.codebook = som.codebook.astype(np.float32)
    ref = som.freeze()
    ref_bmus = ref.bmus(X, tg_error=True, qt_error=True)
    path = tmp_path / 'cb.bin'
    _write_codebook(path, som.codebook)
    dtype = _dtype(cls)
    projs = [FrozenProjector(som.codebook, topol, toroidal),
             FrozenProjector.from_file(path, topol, toroidal, dtype=dtype),
             FrozenProjector.from_file(str(path), topol=topol, toroidal=toroidal, dtype=dtype)]
    nunits = rows * 9
    for proj in projs:
        assert (proj.nrows, proj.ncols, proj.dim) == (rows, 9, 30)
        assert proj.topol == topol and proj.toroidal == toroidal
        # no padding: the transposed codebook and one float64 norm per unit
        assert proj.memory_bytes == nunits * 30 * np.dtype(dtype).itemsize + nunits * 8
        np.testing.assert_array_equal(proj.bmus(X, tg_error=True, qt_error=True), ref_bmus)
        assert proj.topographic_error == ref.topographic_error
        assert proj.quantization_error == ref.quantization_error
    # float32 from the file by default, whatever the engine
    f32 = FrozenProjector.from_file(path, topol, toroidal)
    assert f32.memory_bytes == nunits * 30 * 4 + nunits * 8
    np.testing.assert_array_equal(f32.bmus(X), ref_bmus)


def test_frozen_projector_codebook_types():
    cb = np.arange(24).reshape(2, 3, 4)
    proj = FrozenProjector(cb)                   # integers: float64
    assert proj.memory_bytes == 6 * 4 * 8 + 6 * 8 and proj.topol == topology.RECT
    assert not proj.toroidal
    assert FrozenProjector(cb.astype(np.float32)).memory_bytes == 6 * 4 * 4 + 6 * 8
    # non-contiguous input is copied
    t = np.asfortranarray(cb.astype(np.float64))
    X = sp.csr_matrix(np.array([[0, 0, 0, 0], [12, 13, 14, 15]], dtype=np.float32))
    np.testing.assert_array_equal(FrozenProjector(t).bmus(X), [[0, 0], [1, 0]])
    with pytest.raises(ValueError, match='shape'):
        FrozenProjector(cb.reshape(6, 4))
    with pytest.raises(ValueError, match='shape'):
        FrozenProjector(np.zeros((2, 0, 3)))
    with pytest.raises(TypeError, match='real numbers'):
        FrozenProjector(cb.astype(complex))
    with pytest.raises(ValueError, match='even number of rows'):
        FrozenProjector(np.zeros((3, 2, 1)), topology.HEXA, toroidal=True)


def test_frozen_projector_file_errors(tmp_path):
    with pytest.raises(OSError, match='unable to open'):
        FrozenProjector.from_file(tmp_path / 'missing.bin')
    bad = tmp_path / 'bad.bin'
    bad.write_bytes(b'2 x 3\n')
    with pytest.raises(OSError, match='bad header'):
        FrozenProjector.from_file(bad)
    bad.write_bytes(b'2 2 3\n' + bytes(11 * 4))
    with pytest.raises(OSError, match='incomplete codebook'):
        FrozenProjector.from_file(bad)
    bad.write_bytes(b'3 2 1\n' + bytes(6 * 4))
    with pytest.raises(ValueError, match='even number of rows'):
        FrozenProjector.from_file(bad, topology.HEXA, toroidal=True)
    with pytest.raises(ValueError, match='dtype'):
        FrozenProjector.from_file(bad, dtype=np.int32)


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('big,step', [(1e8, 1.0), (1.0, 2.0 ** -28)])
def test_frozen_projector_off_support_mass(cls, big, step):
    # w2 minus the squares on the row's columns cancels: summed directly
    X = sp.csr_matrix(np.array([[big, 0.0]], dtype=np.float32))
    som = cls(1, 2, 2)
    som.codebook = np.array([[[big, step], [big, 0.0]]])
    proj = som.freeze()
    np.testing.assert_array_equal(proj.bmus(X, qt_error=True), [[0, 1]])
    assert proj.quantization_error == 0.0
    one = cls(1, 1, 2)
    one.codebook = np.array([[[big, step]]])
    proj = one.freeze()
    proj.bmus(X, qt_error=True)
    assert proj.quantization_error == step


########################## toroidal topology ##########################

def ref_toroidal_grid_distance(topol, H, W, y, x, i, j):
    dy = min(abs(i - y), H - abs(i - y))
    if topol == topology.HEXA:
        xa, xb = x + 0.5 * (y % 2), j + 0.5 * (i % 2)
        dx_raw = abs(xb - xa)
        dx = min(dx_raw, W - dx_raw)
        d2 = (dy * math.sqrt(3) / 2) ** 2 + dx ** 2
        return math.sqrt(d2), d2
    dx = min(abs(j - x), W - abs(j - x))
    d2 = dy ** 2 + dx ** 2
    if topol == topology.CIRC:
        return math.sqrt(d2), d2
    return max(dy, dx), d2


def ref_toroidal_umatrix(codebook, topol):
    H, W = codebook.shape[:2]
    umat = np.zeros((H, W))
    for y in range(H):
        for x in range(W):
            nb = {(i, j) for i in range(H) for j in range(W)
                  if (i, j) != (y, x) and ref_toroidal_grid_distance(topol, H, W, y, x, i, j)[0] <= 1 + 1e-9}
            if nb:
                umat[y, x] = np.mean([np.linalg.norm(codebook[y, x].astype(float) - codebook[i, j])
                                      for i, j in nb])
    return umat


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('topol', TOPOLOGIES)
def test_toroidal_property_and_umatrix(cls, topol):
    rng = np.random.RandomState(int(topol) + 11)
    for shape in [(4, 6), (2, 2), (1, 4), (1, 1)]:
        cb = rng.rand(*shape, 3).astype(_dtype(cls))
        som = cls(*cb.shape, topol=topol, toroidal=True)
        assert som.toroidal is True
        som.codebook = cb
        np.testing.assert_allclose(som.umatrix, ref_toroidal_umatrix(cb, topol), rtol=1e-6)


@pytest.mark.parametrize('cls', ENGINES)
def test_toroidal_hexa_rejects_odd_height(cls):
    with pytest.raises(ValueError, match='even number of rows .*got 5'):
        cls(5, 6, 4, topol=topology.HEXA, toroidal=True)
    assert cls(1, 4, 4, topol=topology.HEXA, toroidal=True).toroidal is True


@pytest.mark.parametrize('cls', ENGINES)
def test_toroidal_topographic_error_wraps(cls):
    som = cls(4, 6, 2, topol=topology.RECT, toroidal=True)
    b = np.array([0, 0, 0], dtype=np.uintp)
    s = np.array([5, 18, 23], dtype=np.uintp)
    assert som._topographic_error(b, s, 3) == 0.0
    planar = cls(4, 6, 2, topol=topology.RECT, toroidal=False)
    assert planar.toroidal is False
    assert planar._topographic_error(b, s, 3) == 1.0


@pytest.mark.parametrize('topol', TOPOLOGIES)
def test_toroidal_grid_distance_matches_reference(topol):
    H, W = 4, 6
    for y in range(H):
        for x in range(W):
            for i in range(H):
                for j in range(W):
                    d, d2 = som_module._grid_distance(topol, y, x, i, j, True, H, W)
                    rd, rd2 = ref_toroidal_grid_distance(topol, H, W, y, x, i, j)
                    assert d == pytest.approx(rd, abs=1e-12)
                    assert d2 == pytest.approx(rd2, abs=1e-12)


def test_toroidal_grid_distance_needs_grid_size():
    with pytest.raises(ValueError, match='grid size'):
        som_module._grid_distance(topology.RECT, 0, 0, 2, 3, True)


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('topol', TOPOLOGIES)
def test_frozen_projector_toroidal(cls, topol):
    # the topographic error uses the wrapped grid distance of the source map
    X = sp.random(80, 6, density=0.5, format='csr', dtype='f', random_state=2)
    som = cls(4, 6, 6, topol=topol, toroidal=True, seed=3)
    som.train(X, 2)
    proj = som.freeze()
    assert proj.toroidal is True and cls(2, 2, 6).freeze().toroidal is False
    bmus = som.bmus(X, tg_error=True, qt_error=True)
    np.testing.assert_array_equal(proj.bmus(X, tg_error=True, qt_error=True), bmus)
    assert proj.topographic_error == som.topographic_error
    # units at opposite edges are neighbors on the torus only
    som2 = cls(4, 6, 2, topol=topol, toroidal=True)
    cb = np.full((4, 6, 2), 100.0)
    cb[0, 0] = [1, 0]
    cb[0, 5] = [0.9, 0]
    som2.codebook = cb
    flat = cls(4, 6, 2, topol=topol)
    flat.codebook = cb
    x = sp.csr_matrix(np.array([[1.0, 0.0]], dtype=np.float32))
    p2, f2 = som2.freeze(), flat.freeze()
    p2.bmus(x, tg_error=True)
    f2.bmus(x, tg_error=True)
    assert p2.topographic_error == 0.0 and f2.topographic_error == 1.0


########################## BMU search paths and SIMD levels ##########################

# the scores w2 - 2 x.w are computed unit by unit (direct), or on a transposed
# codebook row by row (rowwise) or by blocks of rows (blocked: at least 64 rows
# and 32 units); all must give the same results
BMU_PATHS = [5, 20, 300]


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('nrows', BMU_PATHS)
def test_precision_invariants_on_all_paths(cls, nrows):
    # 36 units with norms around big: exact match ranked first with QE 0, and
    # the second unit (one step away) re-ranked exactly against the others
    H, W = 6, 6
    big = 1e8 if cls is Som else 2.0 ** 26
    step = 1.0 if cls is Som else 8.0
    cb = np.zeros((H, W, 2))
    cb[:, :, 0] = big + (np.arange(H * W).reshape(H, W) + 2) * step
    cb[1, 1] = [big, 0.0]           # unit 7: exact match
    cb[2, 2] = [big + step, 0.0]    # unit 14: second best
    som = _make(cls, cb.astype(_dtype(cls)))
    X = sp.csr_matrix(np.tile([big, 0.0], (nrows, 1)))
    bmus, seconds, dsts = som._bmus_and_seconds(X)
    assert np.all(bmus == 7) and np.all(seconds == 14) and np.all(dsts == 0.0)
    som.bmus(X, qt_error=True)
    assert som.quantization_error == 0.0


@pytest.mark.parametrize('cls', ENGINES)
@pytest.mark.parametrize('nrows', BMU_PATHS)
def test_exact_matches_in_high_dimension_on_all_paths(cls, nrows):
    # rows equal to prototypes, in dimension 20003, and twin prototypes (one
    # value apart by one float step): each row finds its own prototype
    rng = np.random.RandomState(nrows)
    D = 20003
    cb = np.zeros((6, 6, D), dtype=_dtype(cls))
    flat = cb.reshape(36, D)
    for u in range(36):
        cols = rng.choice(D, 400, replace=False)
        flat[u, cols] = (rng.rand(400) * 1e3).astype(np.float32)    # exact in the float32 rows
    flat[35] = flat[34]
    j = np.flatnonzero(flat[34])[0]
    flat[35, j] = np.nextafter(np.float32(flat[34, j]), np.float32(np.inf))
    som = _make(cls, cb)
    units = np.arange(nrows) % 36
    X = sp.csr_matrix(som.codebook.reshape(36, D)[units].astype(np.float32))
    bmus, seconds, dsts = som._bmus_and_seconds(X)
    np.testing.assert_array_equal(bmus, units)
    np.testing.assert_array_equal(dsts, 0.0)
    twin = units >= 34
    np.testing.assert_array_equal(seconds[twin], 69 - units[twin])


_LEVEL_SCRIPT = r"""
import sys, hashlib, numpy as np, scipy.sparse as sp
from sparse_som import Som, BSom, FrozenProjector, topology
h = hashlib.sha256()
for n, D, dens in ((20, 40, 0.3), (300, 500, 0.05)):
    X = sp.random(n, D, density=dens, format='csr', dtype=np.float32, random_state=n)
    for cls in (Som, BSom):
        for topol, toroidal in ((topology.RECT, False), (topology.HEXA, True), (topology.CIRC, True)):
            som = cls(6, 6, D, topol=topol, toroidal=toroidal, seed=42)
            if cls is Som:
                som.train(X, tmax=3 * n, r0=3, rN=0.5)
            else:
                som.train(X, epochs=3, r0=3, rN=0.5)
            h.update(som.codebook.tobytes())
            for a in som._bmus_and_seconds(X):
                h.update(np.ascontiguousarray(a).tobytes())
            proj = FrozenProjector(som.codebook, topol, toroidal)
            h.update(proj.bmus(X, tg_error=True, qt_error=True).tobytes())
            h.update(np.array([proj.quantization_error, proj.topographic_error]).tobytes())
print(h.hexdigest())
"""


def test_simd_levels_and_threads_bit_identical():
    # SPARSE_SOM_SIMD is read once per process: one process per level
    import os, subprocess, sys
    digests = {}
    for level in ('scalar', 'avx2', 'avx512'):
        for threads in ('1', '2', '4'):
            env = dict(os.environ, SPARSE_SOM_SIMD=level, OMP_NUM_THREADS=threads)
            out = subprocess.run([sys.executable, '-c', _LEVEL_SCRIPT], env=env,
                                 check=True, capture_output=True, text=True)
            digests[level, threads] = out.stdout.strip()
    assert len(set(digests.values())) == 1, digests
