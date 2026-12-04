#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
# build_uno.sh SKETCH_DIR OUT_DIR - builds examples/uno_camera for an Arduino Uno as the Arduino
# IDE does (the compiler flags of arduino-core-avr's platform.txt: -Os, -flto, gnu11 / gnu++11),
# with Debian's arduino-core-avr; the sketch's own files with -Wall -Wextra -Werror. Runs in the
# fixfold-avr container. Writes OUT_DIR/uno_camera.elf and prints flash and static RAM.
set -eu
sketch=$1 out=$2
core=/usr/share/arduino/hardware/arduino/avr
mkdir -p "$out/core"
common="-mmcu=atmega328p -DF_CPU=16000000L -DARDUINO=10819 -DARDUINO_AVR_UNO -DARDUINO_ARCH_AVR
        -I$core/cores/arduino -I$core/variants/standard -Os -g -ffunction-sections -fdata-sections -flto"
cflags="$common -std=gnu11 -fno-fat-lto-objects"
cxxflags="$common -std=gnu++11 -fpermissive -fno-exceptions -fno-threadsafe-statics -Wno-error=narrowing"
for f in "$core"/cores/arduino/*.c; do avr-gcc $cflags -w -c "$f" -o "$out/core/$(basename "$f").o"; done
for f in "$core"/cores/arduino/*.cpp; do avr-g++ $cxxflags -w -c "$f" -o "$out/core/$(basename "$f").o"; done
for f in "$core"/cores/arduino/*.S; do avr-gcc $common -x assembler-with-cpp -c "$f" -o "$out/core/$(basename "$f").o"; done
# the IDE's .ino -> .cpp: Arduino.h first (the sketch declares its functions before their use)
{ echo '#include <Arduino.h>'; echo '#line 1 "uno_camera.ino"'; cat "$sketch/uno_camera.ino"; } > "$out/uno_camera.cpp"
avr-g++ $cxxflags -I"$sketch" -Wall -Wextra -Werror -c "$out/uno_camera.cpp" -o "$out/uno_camera.o"
avr-gcc $cflags -I"$sketch" -Wall -Wextra -Werror -c "$sketch/digit.c" -o "$out/digit.o"
avr-gcc $cflags -I"$sketch" -Wall -Wextra -Werror -c "$sketch/net.c" -o "$out/net.o"
avr-gcc -mmcu=atmega328p -Os -g -flto -fuse-linker-plugin -Wl,--gc-sections -o "$out/uno_camera.elf" \
  "$out/uno_camera.o" "$out/digit.o" "$out/net.o" "$out"/core/*.o -lm
avr-size -A "$out/uno_camera.elf" | awk '$1 == ".text" { t = $2 } $1 == ".data" { d = $2 } $1 == ".bss" { b = $2 }
  END { printf "flash %d of 32256 B, static RAM %d of 2048 B\n", t + d, d + b; exit (t + d > 32256 || d + b > 2048) }'
