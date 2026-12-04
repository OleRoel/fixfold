#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
# run.sh SRC_DIR GOLDEN.txt OUT_DIR - `make pi-webcam-test` (SRC_DIR: the sources of `make
# pi-webcam`, network included):
#
#   test_frame.c           frame.c, digit.c and the network on synthetic webcam frames (CC)
#   pi_webcam -r           the program on a frame written by test_frame: the digit test_frame got
#   the same, aarch64      CROSS_CC -static under QEMU (the Raspberry Pi), if both are set
#
# Environment: CC, CROSS_CC, QEMU. Exit status 1 if a check fails.
set -eu
src=$1 golden=$2 out=$3
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
flags="-std=c11 -O2 -Wall -Wextra -Werror"
fail=0

check() { # LABEL TEST_FRAME PI_WEBCAM [RUNNER]
  label=$1 tf=$2 pw=$3 runner=${4:-}
  $runner "$tf" "$golden" "$out" || fail=1
  want=$(cat "$out/frame.digit")
  got=$($runner "$pw" -r "$out/frame.yuyv" -s 640x480 | cut -c1)
  if [ "$got" = "$want" ]; then echo "$label pi_webcam -r: digit $got, as test_frame"
  else echo "$label pi_webcam -r: digit '$got', test_frame $want  FAIL"; fail=1; fi
}

# shellcheck disable=SC2086 # flags: several words
${CC:-cc} $flags -I"$src" -o "$out/test_frame" "$here/test_frame.c" "$src/frame.c" "$src/digit.c" "$src/net.c" -lm
check native: "$out/test_frame" "$out/pi_webcam"

if [ -n "${CROSS_CC:-}" ] && [ -n "${QEMU:-}" ]; then
  # shellcheck disable=SC2086
  $CROSS_CC $flags -static -I"$src" -o "$out/test_frame-a64" "$here/test_frame.c" "$src/frame.c" "$src/digit.c" "$src/net.c" -lm
  check aarch64: "$out/test_frame-a64" "$out/pi_webcam-aarch64" "$QEMU"
else
  echo "aarch64: SKIPPED (CROSS_CC='${CROSS_CC:-}' QEMU='${QEMU:-}')"
fi
exit $fail
