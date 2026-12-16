#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
# run.sh NAME MODEL.onnx GOLDEN.txt OUTDIR [ARGS...] - one model of `make c-test` (ARGS: more
# arguments of fixfold c, such as --stream):
#
#   fixfold c MODEL.onnx --out OUTDIR/NAME           net.c, net.h, fixfold_ops.h (Gen.C), in the
#                                                    format of GOLDEN.txt (its frac and bits lines)
#   CC -Werror ... check.c net.c, run on GOLDEN.txt       native
#   CC -DFIXFOLD_STATE='static _Thread_local' threads.c   4 threads at once, native
#   CXX link.cpp + net.o (CC), first vector of GOLDEN.txt  C++ (net.h's extern "C"), if CXX is found
#   CROSS_CC -static ..., run under QEMU on GOLDEN.txt    aarch64 (the Raspberry Pi), if both exist
#
# Environment: RUN (fixfold command), CC, CXX (empty or not found: C++ skipped), CROSS_CC,
# QEMU (empty: aarch64 skipped).
# Prints one line per target; exit status 1 if any check fails.
set -eu
name=$1 model=$2 golden=$3 out=$4/$1
shift 4
here=$(dirname "$0")
flags="-O2 -std=c11 -Wall -Wextra -Wpedantic -Werror"
mkdir -p "$out"

frac=$(awk '$1 == "frac" { print $2; exit }' "$golden")
bits=$(awk '$1 == "bits" { print $2; exit }' "$golden")
$RUN c "$model" --out "$out" --frac "${frac:-8}" --bits "${bits:-16}" "$@" > "$out.log" 2>&1 || { cat "$out.log"; exit 1; }
status=0

# result TARGET COMMAND...: one line with the checker's output; a failed run without output gives
# its exit status instead (the checkers print their own error messages to stderr)
result() {
  t=$1
  shift
  if r=$("$@"); then
    echo "$name $t $r"
  else
    e=$?
    echo "$name $t ${r:-no result (exit status $e)}  FAIL"
    status=1
  fi
}

# shellcheck disable=SC2086 # flags are words
if $CC $flags -I"$out" -o "$out/check" "$here/check.c" "$out/net.c"; then
  result "native: " "$out/check" "$golden"
else
  echo "$name native:  build failed  FAIL"
  status=1
fi

# shellcheck disable=SC2086
if $CC $flags "-DFIXFOLD_STATE=static _Thread_local" -pthread -I"$out" -o "$out/threads" "$here/threads.c" "$out/net.c"; then
  result "threads:" "$out/threads" "$golden"
else
  echo "$name threads: build failed  FAIL"
  status=1
fi

if [ -n "${CXX:-}" ] && command -v "${CXX%% *}" > /dev/null 2>&1; then
  # shellcheck disable=SC2086
  if $CC $flags -c -o "$out/net.o" "$out/net.c" \
     && $CXX -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror -I"$out" -o "$out/link" "$here/link.cpp" "$out/net.o"; then
    result "c++:    " "$out/link" "$golden"
  else
    echo "$name c++:     build failed  FAIL"
    status=1
  fi
fi

if [ -n "${CROSS_CC:-}" ] && [ -n "${QEMU:-}" ]; then
  # shellcheck disable=SC2086
  if $CROSS_CC $flags -static -I"$out" -o "$out/check-a64" "$here/check.c" "$out/net.c"; then
    result "aarch64:" "$QEMU" "$out/check-a64" "$golden"
  else
    echo "$name aarch64: build failed  FAIL"
    status=1
  fi
fi
exit $status
