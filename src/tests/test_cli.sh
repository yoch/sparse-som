#!/bin/sh
# CLI checks: invalid options and inputs end with an error message, not a crash.
# usage: test_cli.sh BUILDDIR
set -u
B=$(cd "$1" && pwd)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cd "$T"
fails=0

expect_error() {    # expect_error "message part" command...
    msg=$1; shift
    if "$@" >out.txt 2>&1; then
        echo "FAIL (exit 0): $*"; fails=$((fails+1))
    elif ! grep -q -- "$msg" out.txt; then
        echo "FAIL (no '$msg'): $*"; cat out.txt; fails=$((fails+1))
    fi
}

printf 'a 0:1 1:2 2:3\r\nb\t0:2\t1:1\r\n' > in.txt
printf '1 1 1\n\000\000\000\077' > small.bin
printf '2 2 3\nabcd' > truncated.bin

for cli in sparse-som sparse-bsom; do
    "$B/$cli" -i in.txt -y 2 -x 2 -o cb.bin >out.txt 2>&1 || { echo "FAIL: $cli on CRLF input"; cat out.txt; fails=$((fails+1)); }
    expect_error "codebook dimension 1" "$B/$cli" -i in.txt -l small.bin
    expect_error "smaller than the number of columns" "$B/$cli" -i in.txt -y 2 -x 2 -d 2
    expect_error "invalid option -n" "$B/$cli" -i in.txt -y 2 -x 2 -n 5
    expect_error "invalid option -x" "$B/$cli" -i in.txt -y 2 -x 0
    expect_error "invalid option -R" "$B/$cli" -i in.txt -y 2 -x 2 -R -1
    expect_error "incomplete codebook" "$B/$cli" -i in.txt -l truncated.bin
    # codebooks read from a pipe (no seeking)
    cat cb.bin | "$B/$cli" -i in.txt -l /dev/stdin -O piped.txt >out.txt 2>&1 \
        || { echo "FAIL: $cli loading a codebook from a pipe"; cat out.txt; fails=$((fails+1)); }
    "$B/$cli" -i in.txt -l cb.bin -O direct.txt >/dev/null 2>&1
    [ "$(head -1 piped.txt)" = "$(head -1 direct.txt)" ] || { echo "FAIL: $cli piped codebook header"; fails=$((fails+1)); }
    cat truncated.bin | expect_error "incomplete codebook" "$B/$cli" -i in.txt -l /dev/stdin
    printf '100000 100000 100000\nabcd' | expect_error "incomplete codebook" "$B/$cli" -i in.txt -l /dev/stdin
    expect_error "bad header" "$B/$cli" -i in.txt -l in.txt
done

if [ $fails -ne 0 ]; then
    echo "$fails CLI check(s) failed"
    exit 1
fi
echo "all CLI tests passed"
