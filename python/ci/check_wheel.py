"""Check an installed sparse_som binary wheel, in an environment without a compiler.

    python check_wheel.py [--no-compiler]

Run it outside the source tree, so that the installed package is imported. It
checks that:

- with --no-compiler: no C or C++ compiler is on PATH, so the wheel was not
  built here, from the sdist;
- sparse_som is imported from site-packages, its version is the one in the
  wheel metadata, and its extension was built with OpenMP;
- on Linux, the copy of the OpenMP runtime that auditwheel bundled in
  sparse_som.libs is the one loaded for the extension (other packages, such as
  scikit-learn, may load their own copy too);
- both engines (Som and BSom) and FrozenProjector train and project a small
  sparse data set. Their best matching units match a direct numpy computation
  in float64, apart from near ties. The quantization error matches numpy too;
- the results are bit-identical with 1 and 4 OpenMP threads, and with the
  scalar and the automatically selected SIMD kernels.

Exit status 0 when every check passes.
"""
import hashlib
import os
import shutil
import subprocess
import sys

COMPILERS = ('cc', 'gcc', 'c++', 'g++', 'clang', 'clang++')

# One process per setting: OMP_NUM_THREADS and SPARSE_SOM_SIMD are read once.
RUN = r"""
import hashlib, numpy as np, scipy.sparse as sp
from sparse_som import Som, BSom, FrozenProjector, topology
h = hashlib.sha256()
X = sp.random(400, 300, density=0.05, format='csr', dtype=np.float32, random_state=7)
for cls in (Som, BSom):
    for topol, toroidal in ((topology.RECT, False), (topology.HEXA, True)):
        som = cls(8, 8, 300, topol=topol, toroidal=toroidal, seed=3)
        if cls is Som:
            som.train(X, tmax=4 * 400, r0=4, rN=0.5)
        else:
            som.train(X, epochs=4, r0=4, rN=0.5)
        h.update(som.codebook.tobytes())
        h.update(som.bmus(X, qt_error=True).tobytes())
        proj = FrozenProjector(som.codebook, topol, toroidal)
        h.update(proj.bmus(X, tg_error=True, qt_error=True).tobytes())
print(h.hexdigest())
"""


def fail(msg):
    print('FAIL', msg)
    sys.exit(1)


def ok(msg):
    print('ok  ', msg)


def digest(**env):
    out = subprocess.run([sys.executable, '-c', RUN], env=dict(os.environ, **env),
                         capture_output=True, text=True)
    if out.returncode != 0:
        fail(f'the run with {env} exited with status {out.returncode}:\n{out.stderr}')
    return out.stdout.strip()


def main():
    if '--no-compiler' in sys.argv[1:]:
        found = {c: shutil.which(c) for c in COMPILERS if shutil.which(c)}
        if found:
            fail(f'compilers on PATH: {found}')
        ok('no C or C++ compiler on PATH')

    from importlib.metadata import version
    import numpy as np
    import scipy.sparse as sp
    import sparse_som
    from sparse_som import BSom, FrozenProjector, Som, som as ext

    where = os.path.dirname(sparse_som.__file__)
    if 'site-packages' not in where and 'dist-packages' not in where:
        fail(f'sparse_som imported from {where}, not from an installed package')
    ok(f'sparse_som {sparse_som.__version__} from {where}')
    if sparse_som.__version__ != version('sparse_som'):
        fail(f"__version__ {sparse_som.__version__} != metadata {version('sparse_som')}")
    ok('__version__ matches the installed metadata')
    if not ext._HAS_OPENMP:
        fail('the extension was built without OpenMP')
    ok('extension built with OpenMP')

    if sys.platform.startswith('linux'):
        with open('/proc/self/maps') as f:
            gomp = sorted({os.path.realpath(line.split()[-1]) for line in f if 'libgomp' in line})
        # /proc/self/maps lists resolved paths: resolve the package's too
        libs = os.path.realpath(os.path.join(os.path.dirname(where), 'sparse_som.libs'))
        if not gomp:
            fail('no libgomp loaded')
        ours = [p for p in gomp if p.startswith(libs + os.sep)]
        if not ours:
            fail(f'libgomp loaded from {gomp}, none from the bundled {libs}')
        ok(f'OpenMP runtime bundled in the wheel and loaded: {[os.path.basename(p) for p in ours]}'
           + (f' (other copies loaded by other packages: {len(gomp) - len(ours)})' if len(gomp) > len(ours) else ''))

    # numerical smoke test against numpy, in float64
    X = sp.random(400, 300, density=0.05, format='csr', dtype=np.float32, random_state=7)
    Xd = X.toarray().astype(np.float64)
    for cls in (Som, BSom):
        som = cls(8, 8, 300, seed=3)
        if cls is Som:
            som.train(X, tmax=4 * 400, r0=4, rN=0.5)
        else:
            som.train(X, epochs=4, r0=4, rN=0.5)
        W = som.codebook.reshape(-1, 300).astype(np.float64)
        if not np.isfinite(W).all():
            fail(f'{cls.__name__}: non-finite codebook')
        d2 = ((Xd[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)
        best = d2.argmin(axis=1)
        srt = np.sort(d2, axis=1)
        clear = (srt[:, 1] - srt[:, 0]) > 1e-4 * np.maximum(srt[:, 0], 1e-12)
        for name, engine in ((cls.__name__, som), ('FrozenProjector', FrozenProjector(som.codebook))):
            yx = engine.bmus(X, qt_error=True)
            got = yx[:, 0] * 8 + yx[:, 1]
            bad = np.flatnonzero(clear & (got != best))
            if bad.size:
                fail(f'{name} trained by {cls.__name__}: {bad.size} BMUs differ from numpy, rows {bad[:5]}')
            qe = np.sqrt(d2[np.arange(len(got)), got]).mean()
            if not np.isclose(engine.quantization_error, qe, rtol=1e-4):
                fail(f'{name} trained by {cls.__name__}: quantization error {engine.quantization_error} != numpy {qe}')
            ok(f'{name} trained by {cls.__name__}: {clear.sum()} clear BMUs and the quantization error match numpy')

    ref = digest(OMP_NUM_THREADS='1', SPARSE_SOM_SIMD='scalar')
    for threads in ('1', '4'):
        for simd in ('scalar', ''):
            env = {'OMP_NUM_THREADS': threads}
            if simd:
                env['SPARSE_SOM_SIMD'] = simd
            if digest(**env) != ref:
                fail(f'results differ with OMP_NUM_THREADS={threads}, SPARSE_SOM_SIMD={simd or "(auto)"}')
    ok(f'bit-identical with 1 and 4 threads, scalar and automatic SIMD kernels ({ref[:12]})')
    print('all wheel checks passed')


if __name__ == '__main__':
    main()
