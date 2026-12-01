#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
# install-test.sh - runs inside a fresh arm64 Debian container (tests/c/install.sh, make
# c-install-test): what someone rebuilding the C target does on a Raspberry Pi (Raspberry Pi OS
# is Debian-based).
#
# /src (read-only) holds what a release would ship, no GHC and no fixfold: check.c and
# models/<name>/{net.c,net.h,fixfold_ops.h,golden.txt}. Installs build-essential, compiles every model with
# Debian's own gcc and checks it against its golden file (check.c: hash, every output, argmax).
set -eu
echo "== $(. /etc/os-release; echo "$PRETTY_NAME"), $(uname -m)"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq build-essential > /dev/null
echo "gcc: $(gcc --version | head -1)"
cp -r /src /work
cd /work
fail=0
for d in models/*/; do
  m=$(basename "$d")
  # a model that does not build is reported, and the others are still tested
  if ! gcc -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -I"$d" -o "$d/check" check.c "$d/net.c" 2> "$d/cc.log"; then
    echo "$m: build failed  FAIL"
    head -20 "$d/cc.log"
    fail=1
    continue
  fi
  if r=$("$d/check" "$d/golden.txt" 2>&1); then echo "$m: $r"; else echo "$m: ${r:-no result}  FAIL"; fail=1; fi
done
if [ $fail = 0 ]; then echo "install test: PASS"; else echo "install test: FAIL"; exit 1; fi
