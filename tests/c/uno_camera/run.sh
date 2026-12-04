#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
# run.sh SKETCH_DIR GOLDEN.txt OUT_DIR - `make uno-camera-test` (SKETCH_DIR holds the network of
# `make uno-camera`):
#
#   test_digit.c       digit.c and the network on synthetic camera frames of GOLDEN.txt's MNIST
#                      images (CC); writes two frames and what the sketch should print for them
#   build_uno.sh       the sketch for an Arduino Uno, as the Arduino IDE builds it (fixfold-avr
#                      container, Debian's arduino-core-avr)
#   sim_camera.c       the sketch in simavr with a simulated camera module, once per frame: its
#                      preview and result line must equal test_digit's
#
# Environment: CC, PODMAN, AVR_IMAGE. Exit status 1 if a check fails.
set -eu
sketch=$1 golden=$2 out=$3
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out/sim"
out=$(cd "$out" && pwd) sketch=$(cd "$sketch" && pwd)

${CC:-cc} -std=c11 -O2 -Wall -Wextra -Werror -I"$sketch" -o "$out/test_digit" \
  "$here/test_digit.c" "$sketch/digit.c" "$sketch/net.c" -lm
"$out/test_digit" "$golden" "$out/sim"

# shellcheck disable=SC2016 # expanded in the container
"$PODMAN" run --rm -v "$here:/t:ro,Z" -v "$sketch:/s:ro,Z" -v "$out:/w:Z" "$AVR_IMAGE" sh -c '
  set -e
  /t/build_uno.sh /s /w/uno | sed "s/^/uno_camera sketch: /"
  gcc -O2 -Wall -Wextra -Werror -o /w/sim_camera /t/sim_camera.c -lsimavr -lelf
  for k in 0 1; do /w/sim_camera /w/uno/uno_camera.elf /w/sim/frame_$k.bin 2 400000000 > /w/sim_$k.out 2> /w/sim_$k.err \
    || { cat /w/sim_$k.err; exit 1; }; done'

fail=0
for k in 0 1; do
  # the second result (the first comes before the sketch has read the p): it and the 28 preview
  # rows above it, without the time
  tr -d '\r' < "$out/sim_$k.out" | awk '{ l[NR] = $0 } /^([0-9][ ?]|-  \()/ && ++n == 2 { for (i = NR - 28; i <= NR; i++) print l[i] }' \
    | sed -E 's/, [0-9]+ ms\)$//' > "$out/got_$k.txt"
  ms=$(tr -d '\r' < "$out/sim_$k.out" | sed -nE 's/^[0-9][ ?].*, ([0-9]+) ms\)$/\1/p' | head -1)
  if cmp -s "$out/sim/expect_$k.txt" "$out/got_$k.txt"; then
    echo "uno_camera frame $k in simavr: preview and result as on the PC ($(tail -1 "$out/got_$k.txt" | cut -d'(' -f1)), $ms ms; $(sed 's/^sim_camera: //' "$out/sim_$k.err")"
  else
    echo "uno_camera frame $k in simavr: differs from the PC  FAIL"; diff "$out/sim/expect_$k.txt" "$out/got_$k.txt" | head -10; fail=1
  fi
done
exit $fail
