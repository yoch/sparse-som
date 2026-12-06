#!/bin/sh
# CLI checks: invalid options and inputs end with an error message, not a crash.
# usage: test_cli.sh BUILDDIR
set -u
B=$(cd "$1" && pwd)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cd "$T"
fails=0

# expect_error "message part" command...
# Returns 1 on failure, as the caller may run in a subshell (end of a pipe):
# callers count failures with `|| fails=$((fails+1))`.
expect_error() {
    msg=$1; shift
    if "$@" >out.txt 2>&1; then
        echo "FAIL (exit 0): $*"; return 1
    elif ! grep -q -- "$msg" out.txt; then
        echo "FAIL (no '$msg'): $*"; cat out.txt; return 1
    fi
}
check() { "$@" || fails=$((fails+1)); }

printf 'a 0:1 1:2 2:3\r\nb\t0:2\t1:1\r\n' > in.txt
printf '1 1 1\n\000\000\000\077' > small.bin
printf '2 2 3\nabcd' > truncated.bin

for cli in sparse-som sparse-bsom; do
    "$B/$cli" -i in.txt -y 2 -x 2 -o cb.bin >out.txt 2>&1 || { echo "FAIL: $cli on CRLF input"; cat out.txt; fails=$((fails+1)); }
    check expect_error "codebook dimension 1" "$B/$cli" -i in.txt -l small.bin
    check expect_error "smaller than the number of columns" "$B/$cli" -i in.txt -y 2 -x 2 -d 2
    check expect_error "invalid option -n" "$B/$cli" -i in.txt -y 2 -x 2 -n 5
    check expect_error "invalid option -x" "$B/$cli" -i in.txt -y 2 -x 0
    check expect_error "invalid option -R" "$B/$cli" -i in.txt -y 2 -x 2 -R -1
    check expect_error "incomplete codebook" "$B/$cli" -i in.txt -l truncated.bin
    # codebooks read from a pipe (no seeking)
    # no training (sparse-bsom), or a negligible one (sparse-som always trains,
    # in a random order): the output is the loaded codebook
    if [ $cli = sparse-som ]; then keep="-a 1e-30 -A 1e-31"; else keep="-T 0"; fi
    cat cb.bin | "$B/$cli" -i in.txt -l /dev/stdin $keep -o piped.bin >out.txt 2>&1 \
        || { echo "FAIL: $cli loading a codebook from a pipe"; cat out.txt; fails=$((fails+1)); }
    "$B/$cli" -i in.txt -l cb.bin $keep -o direct.bin >/dev/null 2>&1
    cmp -s piped.bin direct.bin \
        || { echo "FAIL: $cli piped codebook differs from the file one"; fails=$((fails+1)); }
    cat truncated.bin | expect_error "incomplete codebook" "$B/$cli" -i in.txt -l /dev/stdin \
        || fails=$((fails+1))
    printf '100000 100000 100000\nabcd' | expect_error "incomplete codebook" "$B/$cli" -i in.txt -l /dev/stdin \
        || fails=$((fails+1))
    check expect_error "bad header" "$B/$cli" -i in.txt -l in.txt
    # #27: reproducible -S seed and -I data-based init
    "$B/$cli" -i in.txt -y 2 -x 1 -I -S 42 -o s1.bin >/dev/null 2>&1 \
        || { echo "FAIL: $cli with -I -S 42"; fails=$((fails+1)); }
    "$B/$cli" -i in.txt -y 2 -x 1 -I -S 42 -o s2.bin >/dev/null 2>&1 \
        || { echo "FAIL: $cli repeat with -I -S 42"; fails=$((fails+1)); }
    cmp -s s1.bin s2.bin \
        || { echo "FAIL: $cli -I -S 42 not reproducible"; fails=$((fails+1)); }
    check expect_error "invalid option -S" "$B/$cli" -i in.txt -y 2 -x 2 -S -1
    check expect_error "invalid option -S" "$B/$cli" -i in.txt -y 2 -x 2 -S 99999999999999999999
    check expect_error "cannot combine -l and -I" "$B/$cli" -i in.txt -l cb.bin -I
    "$B/$cli" -i in.txt -y 4 -x 4 -W -o cb_tor.bin >out.txt 2>&1 || { echo "FAIL: $cli toroidal RECT"; cat out.txt; fails=$((fails+1)); }
    "$B/$cli" -i in.txt -y 4 -x 4 -n 6 -W -o cb_tor_hex.bin >out.txt 2>&1 || { echo "FAIL: $cli toroidal HEXA"; cat out.txt; fails=$((fails+1)); }
    check expect_error "even number of rows" "$B/$cli" -i in.txt -y 3 -x 4 -n 6 -W
    # toroidal default radius is max(x,y)/2 (here 3 for 4x6), at least 1
    "$B/$cli" -i in.txt -y 4 -x 6 -W -S 7 -o tr_def.bin >/dev/null 2>&1 \
        && "$B/$cli" -i in.txt -y 4 -x 6 -W -S 7 -r 3 -o tr_r3.bin >/dev/null 2>&1 \
        && cmp -s tr_def.bin tr_r3.bin \
        || { echo "FAIL: $cli toroidal default radius"; fails=$((fails+1)); }
    "$B/$cli" -i in.txt -y 1 -x 1 -W -o tr_1x1.bin >out.txt 2>&1 \
        || { echo "FAIL: $cli toroidal 1x1"; cat out.txt; fails=$((fails+1)); }
    "$B/$cli" -i in.txt -l cb_tor_hex.bin -n 6 -W -o tr_reload.bin >out.txt 2>&1 \
        || { echo "FAIL: $cli reloading a toroidal codebook"; cat out.txt; fails=$((fails+1)); }
    "$B/$cli" -i in.txt -y 3 -x 2 -o odd.bin >/dev/null 2>&1
    check expect_error "even number of rows" "$B/$cli" -i in.txt -l odd.bin -n 6 -W
done


# Parser edge cases: missing values, huge/negative/plus indices, bad tokens, 1 MiB chunk edge
printf '1 3:\n2 4:1\n' > p_missingval.txt
printf '1 3: \r\n2 4:1\r\n' > p_missingval_crlf.txt
printf '1 3:\n' > p_missinglast.txt
printf '1 99999999999999999999:1\n' > p_hugeidx.txt
printf '1 -3:1\n' > p_negidx.txt
printf '1 +3:1\n' > p_plusidx.txt
printf '1 0:abc\n' > p_badval.txt
printf '1 0:1.5e\n' > p_badexp.txt
# 1 MiB file ending exactly with "1 3:\n" at the 1048576-byte chunk boundary
python3 -c '
row = b"1 0:1\n"
tail = b"1 3:\n"
n = (1048576 - len(tail)) // len(row)
rem = 1048576 - len(tail) - n * len(row)
with open("p_chunkedge.txt", "wb") as f:
    f.write(row * (n - 1))
    f.write(b"1 0:1" + b"1" * rem + b"\n" + tail)
' 2>/dev/null || true

for cli in sparse-som sparse-bsom; do
    check expect_error "bad value ''" "$B/$cli" -i p_missingval.txt -y 1 -x 1
    check expect_error "bad value ' '" "$B/$cli" -i p_missingval_crlf.txt -y 1 -x 1
    check expect_error "bad value ''" "$B/$cli" -i p_missinglast.txt -y 1 -x 1
    check expect_error "bad index -1" "$B/$cli" -i p_hugeidx.txt -y 1 -x 1
    check expect_error "bad index -3" "$B/$cli" -i p_negidx.txt -y 1 -x 1
    check expect_error "bad value 'abc'" "$B/$cli" -i p_badval.txt -y 1 -x 1
    check expect_error "bad index 'e'" "$B/$cli" -i p_badexp.txt -y 1 -x 1
    "$B/$cli" -i p_plusidx.txt -y 1 -x 1 -o plus.bin >out.txt 2>&1 \
        || { echo "FAIL: $cli rejected +3:1"; cat out.txt; fails=$((fails+1)); }
    if [ -f p_chunkedge.txt ]; then
        check expect_error "bad value ''" "$B/$cli" -i p_chunkedge.txt -y 1 -x 1
    fi
done

if [ $fails -ne 0 ]; then
    echo "$fails CLI check(s) failed"
    exit 1
fi
echo "all CLI tests passed"
