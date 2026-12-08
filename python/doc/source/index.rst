.. sparse_som documentation master file, created by
   sphinx-quickstart on Sun Nov 27 18:35:44 2016.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

.. meta::
   :description: sparse-som: efficient Self-Organizing Map (SOM, Kohonen map) for sparse, high-dimensional data (e.g. text) in Python, with online and batch (OpenMP) algorithms.
   :keywords: self-organizing map, SOM, Kohonen, sparse data, libsvm, OpenMP, clustering, unsupervised learning, Python

************************
sparse-som documentation
************************

Python package for the efficient Self-Organizing Map (SOM, Kohonen map)
implementation of sparse-som, intended for sparse, high-dimensional data
(e.g. text).

* Install: ``pip install sparse-som`` (`PyPI <https://pypi.org/project/sparse-som/>`_):
  a binary wheel on Linux x86_64 and aarch64 (glibc 2.28 or later, CPython 3.9 to 3.14),
  with the OpenMP runtime bundled; elsewhere a build from source, which needs a C++11 compiler
  (see the `README <https://github.com/yoch/sparse-som/tree/master/python#install>`_)
* Source code and issue tracker: `GitHub <https://github.com/yoch/sparse-som>`_
* Paper: `Efficient Implementation of Self-Organizing Map for Sparse Input Data
  <https://doi.org/10.5220/0006499500540063>`_ (IJCCI 2017)


.. toctree::
   :maxdepth: 2

Module contents
===============


.. automodule:: sparse_som


enums
-----

.. autoclass:: sparse_som.cooling

    .. autoattribute:: sparse_som.cooling.LINEAR
    .. autoattribute:: sparse_som.cooling.EXPONENTIAL


.. autoclass:: sparse_som.topology

    .. autoattribute:: sparse_som.topology.CIRC
    .. autoattribute:: sparse_som.topology.HEXA
    .. autoattribute:: sparse_som.topology.RECT


classes
-------

*Self-Organizing Maps wrappers for python, intended for sparse input data.*

.. autoclass:: sparse_som.BSom
    :members: codebook, nrows, ncols, dim, umatrix

    .. automethod:: train(data, epochs=10, r0=0, rN=0.5, std=0.3, cool=cooling.LINEAR)
    .. automethod:: bmus(data, tg_error=False, qt_error=False)
    .. automethod:: activation_map(data)
    .. automethod:: freeze()


.. autoclass:: sparse_som.Som
    :members: codebook, nrows, ncols, dim, umatrix

    .. automethod:: train(data, tmax=None, r0=None, a0=0.5, rN=0.5, aN=1e-10, std=0.3, rcool=cooling.LINEAR, acool=cooling.LINEAR)
    .. automethod:: bmus(data, tg_error=False, qt_error=False)
    .. automethod:: activation_map(data)
    .. automethod:: freeze()


.. autoclass:: sparse_som.FrozenProjector
    :members: nrows, ncols, dim, topol, toroidal, memory_bytes

    .. automethod:: bmus(data, tg_error=False, qt_error=False)
    .. automethod:: from_file(filename, topol=topology.RECT, toroidal=False, dtype=np.float32)


Conventions
===========


.. _topologies:

Map topologies
--------------

A unit is addressed by its grid position ``(row, column)``; its flat index
(as in :meth:`~sparse_som.Som.activation_map`) is ``row * ncols + column``.
The topology sets the grid distance between two units, used by training, by
the topographic error (the best and second-best units are adjacent when their
grid distance is at most 1) and by the U-matrix (each unit is compared with
the units at grid distance 1):

* :const:`~sparse_som.topology.CIRC`: Euclidean distance on a square grid;
  4 neighbors (up, down, left, right).
* :const:`~sparse_som.topology.RECT` (default): Chebyshev distance on a
  square grid; 8 neighbors (diagonals included).
* :const:`~sparse_som.topology.HEXA`: hexagonal grid with staggered rows. Odd
  rows are shifted half a cell to the right and rows are ``sqrt(3)/2`` apart,
  so that the 6 neighbors of an interior unit are all at distance 1: in its
  own row ``(r, c-1)`` and ``(r, c+1)``; in rows ``r-1`` and ``r+1``, the
  columns ``c-1`` and ``c`` for an even row ``r``, and the columns ``c`` and
  ``c+1`` for an odd row ``r``.

Units on the edges of the map have fewer neighbors; a map with a single unit
has none (its U-matrix value is 0).


.. _toroidal:

Toroidal maps
-------------

With ``toroidal=True`` (``-W`` on the command line), the grid wraps around
its edges: the last row is next to the first one, and the last column next
to the first one. Along each axis, the offset between two units is the
shorter of the direct and the wrapped one, and the topology distance above
is computed from those offsets. Every unit then has the same number of
neighbors, for training, the topographic error and the U-matrix; on very
small grids (one or two rows or columns), a neighbor reached both directly
and around the edge counts once.

HEXA rows are staggered, so a toroidal HEXA map needs an even number of rows
(or a single row): with an odd number, the last row would have the same
offset as the first one, and the alternation of offsets would break across
the wrapped edge.

No unit is farther than about half the map along an axis: on the command
line, the default initial radius of a toroidal map is ``max(x, y) / 2`` (at
least 1) instead of ``(x + y) / 2``. The codebook files do not store the
topology: give ``-W`` (and ``-n``) again when loading a toroidal codebook
with ``-l``.


.. _neighborhood:

Neighborhood
------------

When a sample is won by the unit ``b``, a unit ``u`` is updated with the
Gaussian weight ``h = exp(-d2 / (2 sigma^2))``, with
``sigma = radius * std``, where ``d2`` is the squared *Euclidean* distance
between ``u`` and ``b`` in grid coordinates (for :const:`RECT` too: a
diagonal neighbor has ``d2 = 2``; for :const:`HEXA`, in the staggered
coordinates above).

Only units close enough to the winner are updated (cutoff): in both engines,
the units whose topology distance (above) to the winner is at most
``radius + 1``. For :const:`RECT`, this is the square of half-width
``floor(radius + 1)`` around the winner.

A zero radius (or ``std=0``) is the limit of the Gaussian: the winner gets
weight 1 and the other units weight 0. It is allowed as final radius ``rN``
with linear cooling; exponential cooling requires ``r0 > 0`` and ``rN > 0``
(and ``a0 > 0``, ``aN > 0`` for the online learning rate).


.. _initialization:

Initialization and reproducibility
----------------------------------

By default, a new map draws its prototypes uniformly in ``[0, 1)``. A map
can instead start from training observations:
:meth:`~sparse_som.Som.init_from_data` (or ``train(..., init='sample')``,
or ``-I`` on the command line) copies ``nrows * ncols`` distinct rows of the
data, drawn uniformly and placed at random on the grid. With fewer rows than
units, every row is used once and the remaining units get rows drawn with
replacement. Distinct rows are not necessarily distinct vectors, and
identical prototypes make the best matching unit search a little slower
(every sample has tied candidates).

On high-dimensional sparse data, uniform prototypes are all far from the data
and one unit wins every sample at first. Sampled prototypes avoid that
collapse: on ``news20.scale`` (5 seeds), a batch map labels held-out
documents more accurately after the same training (about +7 points with an
8x8 map, +9 points with 15x20), with a similar topographic error. The online
map gains less.

The ``seed`` argument (``-S`` on the command line) seeds the map's random
generator, which draws the initial codebook, the sampled rows and, for the
online :class:`~sparse_som.Som`, the order of the training samples. With
the same seed, data and parameters, a given build gives the same codebook
whatever the number of OpenMP threads. Builds with different C++ standard
libraries (e.g. libstdc++, libc++, MSVC) may give different codebooks: their
random distributions differ.

Nor do the results depend on the vector instructions: the distance and update
kernels are picked at run time (AVX-512, AVX2 or scalar) and sum in the same
order on every path, without fused multiply-adds (the package and the
command-line tools are built with ``-ffp-contract=off``). The environment
variable ``SPARSE_SOM_SIMD`` (``scalar`` or ``avx2``), read once per process,
restricts the instruction set, e.g. to check this.


.. _precision:

Numerical precision
-------------------

Both engines read the data as float32 (``numpy.single``): other inputs are
first canonicalized in their own dtype (duplicates summed), then converted.
Values with more than about 7 significant digits are rounded, e.g. integers
above ``2**24``. The online :class:`~sparse_som.Som` stores its codebook in
float64, the batch :class:`~sparse_som.BSom` in float32.

Distances use the identity ``|x - w|^2 = |w|^2 - 2 x.w + |x|^2``, which only
needs the nonzero values of a sample. Its rounding error grows with the
squared norms, not with the distance: for norms around ``1e8`` in float64, a
distance of 1 cannot be told from 0.

* :meth:`~sparse_som.Som.bmus` ranks the units with that identity in float64,
  then ranks again, with a direct distance, the units closer than its error
  bound. The quantization error is that direct distance (an exact match
  gives 0). The direct distance sums ``(x_j - w_j)^2`` over the nonzero
  columns of the sample, plus the prototype mass outside them, taken as
  ``|w|^2`` minus the squares on those columns; when that difference could
  lose more than ``2^-26`` of its value (most of the prototype mass on the
  sample's columns), the mass outside is summed directly, which costs one
  pass over the prototype.
* :meth:`~sparse_som.Som.activation_map` computes the identity in float64,
  then gives the same direct distance to the closest unit of each sample and
  to the units within the error bound of it. It works on the data in their
  own precision: for float64 values that float32 rounds, its closest unit
  may differ from the one :meth:`~sparse_som.Som.bmus` finds on the rounded
  data. Distances to the other units keep the identity's error, small
  relative to them.
* The online training ranks the units with the identity only.


.. _frozen:

Frozen projection
-----------------

:meth:`~sparse_som.Som.bmus` computes the squared norms of all the
prototypes at each call, which costs ``nrows * ncols * dim`` operations
whatever the number of samples: projecting one sample at a time on a large
map is slow. :meth:`~sparse_som.Som.freeze` returns a
:class:`~sparse_som.FrozenProjector`, a read-only snapshot that keeps those
norms and a transposed copy of the codebook, so a call only reads the
codebook columns of the nonzero features of its samples::

    proj = som.freeze()
    bmu = proj.bmus(x)      # x: a 1-row CSR matrix

Its :meth:`~sparse_som.FrozenProjector.bmus` gives the same units, second
units and errors as the map's (:ref:`precision`). On ``news20.scale``
(62061 features), one sample takes a few microseconds instead of several
milliseconds on an 8x8 map, and about 35 microseconds instead of 0.2 s on a
40x40 map.

The snapshot is independent of the map: later writes to
:attr:`~sparse_som.Som.codebook` or training do not change it, and it stays
valid after the map is deleted. Freeze the map again to project with the
new codebook. It uses as much memory as the codebook itself (float64 for
:class:`~sparse_som.Som`, float32 for :class:`~sparse_som.BSom`) plus one
float64 norm per unit (see
:attr:`~sparse_som.FrozenProjector.memory_bytes`), on top of the map's own
codebook while both exist.

A projector does not need a map. It can be built from a codebook array of
shape ``(nrows, ncols, dim)``, kept in float32 if it is float32 and
converted to float64 otherwise, or from a codebook file written by the
command-line tools, read by chunks straight into the projector, so that the
codebook is never held twice in memory::

    proj = FrozenProjector(codebook, topology.HEXA)
    proj = FrozenProjector.from_file('codebook.bin', topology.HEXA)

The file does not store the topology nor whether the map is toroidal: give
them as for the map, as they are used by the topographic error.


Submodules
==========


sparse_som.classifier module
----------------------------


.. autoclass:: sparse_som.SomClassifier
    :members:

    .. automethod:: __init__



Indices and tables
==================

* :ref:`genindex`
* :ref:`search`
