import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
from setuptools import setup, Extension


DESCRIPTION = 'Self-Organizing Maps for sparse inputs in python'

# README.md sits next to this file and ships in the sdist (see MANIFEST.in);
# fall back to the short description if it is missing.
try:
    with io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'README.md'), encoding='utf-8') as f:
        LONG_DESCRIPTION = f.read()
except IOError:
    LONG_DESCRIPTION = DESCRIPTION


# Cython and numpy are build requirements (see pyproject.toml); som.cpp is
# always generated from som.pyx, so it is never stale for the running Python.
from Cython.Build import build_ext


def read_version():
    # sparse_som/__init__.py is the single version source; it cannot be
    # imported here, since it needs the compiled extension.
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sparse_som', '__init__.py')
    with io.open(path, encoding='utf-8') as f:
        return re.search(r"^__version__ = '([^']+)'", f.read(), re.M).group(1)


def _openmp_candidates():
    """(compile args, link args) to try, in order, with a unix-like compiler."""
    yield ['-fopenmp'], ['-fopenmp']                       # GCC, LLVM clang
    # Apple clang: OpenMP through the preprocessor, with Homebrew's libomp
    prefixes = []
    try:
        prefixes.append(subprocess.check_output(['brew', '--prefix', 'libomp'],
                                                stderr=subprocess.DEVNULL, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    prefixes += ['/opt/homebrew/opt/libomp', '/usr/local/opt/libomp']
    for prefix in prefixes:
        if prefix and os.path.isdir(prefix):
            yield (['-Xpreprocessor', '-fopenmp', '-I' + os.path.join(prefix, 'include')],
                   ['-L' + os.path.join(prefix, 'lib'), '-lomp'])


OPENMP_TEST = """\
#include <omp.h>
#include <vector>
int sparse_som_omp_probe() { std::vector<int> v(omp_get_max_threads()); return v.empty() ? 1 : 0; }
"""


def _check_flags(compiler, cflags, ldflags):
    """\
    Whether `compiler` compiles and links a C++ OpenMP module with these
    flags, with the same C++ compiler and linker as the extension: a shared
    object, as an executable link may target other architectures (universal2
    CFLAGS on macOS) than the extension link does.
    """
    from setuptools.errors import CompileError, LinkError
    tmp = tempfile.mkdtemp()
    try:
        src = os.path.join(tmp, 'omp_test.cpp')
        with open(src, 'w') as f:
            f.write(OPENMP_TEST)
        objs = compiler.compile([src], output_dir=tmp, extra_postargs=['-std=c++11'] + cflags)
        compiler.link_shared_object(objs, os.path.join(tmp, 'omp_test.so'),
                                    extra_postargs=ldflags, target_lang='c++')
        return True
    except (CompileError, LinkError, OSError):
        return False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


extensions = [
    Extension(
        'sparse_som.som',
        sources=[
            'sparse_som/som.pyx',
            'sparse_som/lib/som.cpp',
            'sparse_som/lib/bsom.cpp',
            'sparse_som/lib/data.cpp',
        ],
        include_dirs=['sparse_som/'],
        language='c++',
        #define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
    )
]


class NumpyBuildExt(build_ext):
    """\
    build_ext with numpy headers, and OpenMP when the compiler supports it.

    Set SPARSE_SOM_OPENMP=0 to build without OpenMP (sequential code).
    """
    def build_extensions(self):
        import numpy
        use_openmp = os.environ.get('SPARSE_SOM_OPENMP', '1').strip().lower() not in ('0', 'no', 'false', 'off')
        if self.compiler.compiler_type == 'msvc':
            cflags, ldflags = ['/std:c++14'], []
            if use_openmp:
                cflags.append('/openmp')        # OpenMP 2.0
        else:
            # no fused multiply-add: the same results whatever the SIMD level
            cflags, ldflags = ['-std=c++11', '-ffp-contract=off'], []
            if use_openmp:
                for omp_cflags, omp_ldflags in _openmp_candidates():
                    if _check_flags(self.compiler, omp_cflags, omp_ldflags):
                        cflags += omp_cflags
                        ldflags += omp_ldflags
                        break
                else:
                    use_openmp = False
                    print('warning: no OpenMP support found for this compiler: building '
                          'sparse_som without parallelism (on macOS: brew install libomp)',
                          file=sys.stderr)
            if not use_openmp:
                cflags.append('-Wno-unknown-pragmas')
        for ext in self.extensions:
            ext.include_dirs.append(numpy.get_include())
            ext.extra_compile_args = cflags + list(ext.extra_compile_args or [])
            ext.extra_link_args = ldflags + list(ext.extra_link_args or [])
        build_ext.build_extensions(self)


setup(
  name = 'sparse_som',
  packages = ['sparse_som'],
  version = read_version(),
  description = DESCRIPTION,
  long_description = LONG_DESCRIPTION,
  long_description_content_type = 'text/markdown',
  author = 'J. Melka',
  url = 'https://github.com/yoch/sparse-som',
  project_urls = {
    'Documentation': 'https://sparse-som.readthedocs.io',
    'Source': 'https://github.com/yoch/sparse-som',
    'Issues': 'https://github.com/yoch/sparse-som/issues',
    'Paper': 'https://doi.org/10.5220/0006499500540063',
  },
  keywords = [
    'self-organizing-map', 'som', 'kohonen', 'sparse', 'libsvm',
    'openmp', 'clustering', 'unsupervised-learning',
  ],
  ext_modules = extensions,
  cmdclass = {'build_ext': NumpyBuildExt},
  license = 'GPL3',
  classifiers=[
    'Development Status :: 4 - Beta',
    'Intended Audience :: Science/Research',
    'License :: OSI Approved :: GNU General Public License v3 (GPLv3)',
    'Operating System :: POSIX',
    'Operating System :: MacOS',
    'Operating System :: Microsoft :: Windows',
    'Programming Language :: C++',
    'Programming Language :: Python :: 3',
    'Topic :: Scientific/Engineering :: Information Analysis',
    'Topic :: Scientific/Engineering :: Visualization'
  ],
  python_requires = '>=3.9',
  install_requires=['numpy', 'scipy']
)
