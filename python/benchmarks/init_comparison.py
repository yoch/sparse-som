"""\
Compare the uniform and the data-sampled initializations of the codebook (#27).

usage: python init_comparison.py DATA.libsvm [--seeds 5] [--test-size 0.2]

For each configuration and seed, on a stratified train/test split (split seed
42): occupied cells (distinct winners of the training samples) at
initialization and after training, quantization and topographic errors on the
test set, accuracy of the winning cell's majority label, accuracy of a vote of
the 4 grid neighbors of the winning cell (the cell itself masked), and training
time. Prints mean and standard deviation over the seeds.

Needs scikit-learn (data loading and split). Timings depend on the build and
on OMP_NUM_THREADS.
"""
import argparse
import time

import numpy as np
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import train_test_split

from sparse_som import BSom, Som

CONFIGS = [  # name, class, rows, cols, training budget in epochs
    ('BSom 8x8, 8 epochs', BSom, 8, 8, 8),
    ('BSom 15x20, 8 epochs', BSom, 15, 20, 8),
    ('Som 8x8, 2 epochs', Som, 8, 8, 2),
]


def winners(som, X):
    bmus = som.bmus(X)
    return bmus[:, 0] * som.ncols + bmus[:, 1]


def label_counts(cells, y, nunits, nclasses):
    counts = np.zeros((nunits, nclasses))
    np.add.at(counts, (cells, y), 1)
    return counts


def neighbor_vote(counts, cells, nrows, ncols):
    """Majority label of the 4 grid neighbors of each cell (cell masked)."""
    pred = np.full(len(cells), -1)
    for n, c in enumerate(cells):
        i, j = divmod(c, ncols)
        votes = np.zeros(counts.shape[1])
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            a, b = i + di, j + dj
            if 0 <= a < nrows and 0 <= b < ncols:
                votes += counts[a * ncols + b]
        if votes.any():
            pred[n] = votes.argmax()
    return pred


def run(cls, nrows, ncols, epochs, init, seed, Xtr, ytr, Xte, yte, nclasses):
    som = cls(nrows, ncols, Xtr.shape[1], seed=seed)
    if init == 'sample':
        som.init_from_data(Xtr)
    cells0 = len(np.unique(winners(som, Xtr)))
    t = time.perf_counter()
    if cls is Som:
        som.train(Xtr, tmax=epochs * Xtr.shape[0])
    else:
        som.train(Xtr, epochs=epochs)
    elapsed = time.perf_counter() - t
    ctr = winners(som, Xtr)
    counts = label_counts(ctr, ytr, nrows * ncols, nclasses)
    bmus = som.bmus(Xte, tg_error=True, qt_error=True)
    cte = bmus[:, 0] * ncols + bmus[:, 1]
    occupied = counts.sum(axis=1) > 0
    cell_pred = np.where(occupied[cte], counts[cte].argmax(axis=1), -1)
    return {
        'cells init': cells0,
        'cells final': len(np.unique(ctr)),
        'QE test': som.quantization_error,
        'TE test': som.topographic_error,
        'acc cell': np.mean(cell_pred == yte),
        'acc 4 neighbors': np.mean(neighbor_vote(counts, cte, nrows, ncols) == yte),
        'time (s)': elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('data')
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--test-size', type=float, default=0.2)
    args = parser.parse_args()

    X, y = load_svmlight_file(args.data, dtype=np.float32)
    _, y = np.unique(y, return_inverse=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=args.test_size,
                                          stratify=y, random_state=42)
    nclasses = y.max() + 1
    print('%s: %d train, %d test, %d features, %d classes; seeds 0..%d\n'
          % (args.data, Xtr.shape[0], Xte.shape[0], X.shape[1], nclasses, args.seeds - 1))

    keys = ['cells init', 'cells final', 'QE test', 'TE test', 'acc cell', 'acc 4 neighbors', 'time (s)']
    print('| configuration | init | ' + ' | '.join(keys) + ' |')
    print('|---|---|' + '---|' * len(keys))
    for name, cls, nrows, ncols, epochs in CONFIGS:
        for init in ('uniform', 'sample'):
            res = [run(cls, nrows, ncols, epochs, init, s, Xtr, ytr, Xte, yte, nclasses)
                   for s in range(args.seeds)]
            cells = []
            for k in keys:
                v = np.array([r[k] for r in res], dtype=float)
                if k.startswith('acc'):
                    cells.append('%.2f %% ± %.2f' % (100 * v.mean(), 100 * v.std()))
                elif k.startswith('cells'):
                    cells.append('%.1f / %d' % (v.mean(), nrows * ncols))
                elif k == 'time (s)':
                    cells.append('%.3f' % np.median(v))
                else:
                    cells.append('%.4f ± %.4f' % (v.mean(), v.std()))
            print('| %s | %s | %s |' % (name, init, ' | '.join(cells)), flush=True)


if __name__ == '__main__':
    main()
