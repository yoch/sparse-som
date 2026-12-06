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

* Install: ``pip install sparse-som`` (`PyPI <https://pypi.org/project/sparse-som/>`_)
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


.. autoclass:: sparse_som.Som
    :members: codebook, nrows, ncols, dim, umatrix

    .. automethod:: train(data, tmax=None, r0=None, a0=0.5, rN=0.5, aN=1e-10, std=0.3, rcool=cooling.LINEAR, acool=cooling.LINEAR)
    .. automethod:: bmus(data, tg_error=False, qt_error=False)
    .. automethod:: activation_map(data)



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


.. _neighborhood:

Neighborhood
------------

When a sample is won by the unit ``b``, a unit ``u`` is updated with the
Gaussian weight ``h = exp(-d2 / (2 sigma^2))``, with
``sigma = radius * std``, where ``d2`` is the squared *Euclidean* distance
between ``u`` and ``b`` in grid coordinates (for :const:`RECT` too: a
diagonal neighbor has ``d2 = 2``; for :const:`HEXA`, in the staggered
coordinates above).

Only units close enough to the winner are considered (cutoff):

* batch (:class:`~sparse_som.BSom`): units whose topology distance (above) to
  the winner is at most ``radius + 1``;
* online (:class:`~sparse_som.Som`): units inside the square window of
  half-width ``floor(radius)`` rows and columns around the winner, and whose
  topology distance to the winner is at most ``radius + 1``. For
  :const:`RECT` this is the ``(2 floor(radius) + 1)`` square.

A zero radius (or ``std=0``) is the limit of the Gaussian: the winner gets
weight 1 and the other units weight 0. It is allowed as final radius ``rN``
with linear cooling; exponential cooling requires ``r0 > 0`` and ``rN > 0``
(and ``a0 > 0``, ``aN > 0`` for the online learning rate).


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
