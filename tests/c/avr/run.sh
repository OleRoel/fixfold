#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
# run.sh NAME MODEL.onnx GOLDEN.txt OUTDIR MCU [ARGS...] - one model of `make c-avr-test` (ARGS:
# more arguments of fixfold c, such as --stream):
#
#   fixfold c MODEL.onnx --out OUTDIR/NAME        net.c, net.h, fixfold_ops.h, in the format of
#                                                 GOLDEN.txt (its frac and bits lines)
#   awk -f golden2c.awk GOLDEN.txt                golden_avr.h: the vectors in flash
#   avr-gcc -mmcu=MCU -Os -std=gnu11 -Werror      check_avr.c + net.c, in the fixfold-avr container
#                                                 (-Os as the Arduino IDE; net.c raises itself to -O3)
#   OUTDIR/sim (sim.c) on the firmware            the result line, flash and RAM use
#
# Environment: RUN (fixfold command), PODMAN, AVR_IMAGE (the container, built by the Makefile;
# OUTDIR/sim must exist), GOLDEN_MAX (only the first N vectors: they go into flash; 0 = all). Prints one line; exit status 1 if the check fails.
set -eu
name=$1 model=$2 golden=$3 dir=$4 mcu=$5
shift 5
out=$dir/$name
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"

frac=$(awk '$1 == "frac" { print $2; exit }' "$golden")
bits=$(awk '$1 == "bits" { print $2; exit }' "$golden")
$RUN c "$model" --out "$out" --frac "${frac:-8}" --bits "${bits:-16}" "$@" > "$out.log" 2>&1 || { cat "$out.log"; exit 1; }
awk -f "$here/golden2c.awk" -v max="${GOLDEN_MAX:-0}" "$golden" > "$out/golden_avr.h"

# shellcheck disable=SC2016 # expanded in the container
if r=$("$PODMAN" run --rm -v "$here:/t:ro,Z" -v "$(cd "$dir" && pwd):/w:Z" -w "/w/$name" "$AVR_IMAGE" sh -c '
       avr-gcc -mmcu='"$mcu"' -Os -std=gnu11 -Wall -Wextra -Werror -I. -o check.elf /t/check_avr.c net.c 2> build.log \
         || { echo "build failed: $(grep -m1 -E "error" build.log)"; exit 1; }
       mem=$(avr-size -A check.elf | awk "\$1 == \".text\" { t = \$2 } \$1 == \".data\" { d = \$2 } \$1 == \".bss\" { b = \$2 }
              END { printf \"flash %d B, static RAM %d B\", t + d, d + b }")
       ../sim check.elf '"$mcu"' 2000000000 > sim.out 2>&1; st=$?
       res=$(grep -v "^Loaded " sim.out) # simavr loading the ELF
       [ $st = 0 ] && echo "$res, $mem" || { echo "${res:-no result} (exit status $st; $mem)"; exit 1; }' 2>&1); then
  echo "$name $mcu: $r"
else
  echo "$name $mcu: $r  FAIL"
  exit 1
fi
