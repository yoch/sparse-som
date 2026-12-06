#!/bin/sh
# Print the flags enabling OpenMP with the C++ compiler $1 (default c++):
# -fopenmp (GCC, LLVM clang), else Apple clang with Homebrew's libomp,
# else nothing (sequential build, with a warning).
CXX=${1:-c++}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf '#include <omp.h>\nint main() { return omp_get_max_threads() > 0 ? 0 : 1; }\n' > "$tmp/t.cpp"

try() {
    if $CXX "$tmp/t.cpp" "$@" -o "$tmp/t" >/dev/null 2>&1; then
        echo "$*"
        exit 0
    fi
}

try -fopenmp
for prefix in "$(brew --prefix libomp 2>/dev/null)" /opt/homebrew/opt/libomp /usr/local/opt/libomp; do
    if [ -n "$prefix" ] && [ -d "$prefix" ]; then
        try -Xpreprocessor -fopenmp -I"$prefix/include" -L"$prefix/lib" -lomp
    fi
done
echo "warning: no OpenMP support found for $CXX, building without parallelism (on macOS: brew install libomp)" >&2
echo "-Wno-unknown-pragmas"
