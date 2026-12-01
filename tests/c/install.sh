#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
# install.sh - `make c-install-test`: the install steps on a fresh Raspberry Pi, in arm64 Debian
# containers (podman --arch arm64; needs qemu-user-static on an x86 host).
#
# Bundles what `make c-test` generated (DIR/<name>/net.c, net.h, fixfold_ops.h and the model's golden file,
# from C_MODELS) with tests/c/check.c into DIR/bundle, then runs tests/c/install-test.sh in a
# fresh debian:<release> container for every release in C_DEBIAN, the bundle mounted read-only.
#
# Environment: C_DIR, C_MODELS (name:model:golden; an empty golden means C_DIR/golden_<name>.txt),
# both required (`make c-install-test` sets them); C_DEBIAN (default trixie bookworm), PODMAN
# (default podman). Exit status 1 if any release fails; a failed release shows the end of its
# output (apt, compiler and checker messages).
set -eu
here=$(dirname "$0")
: "${C_DIR:?set C_DIR (the output of make c-test, e.g. build/c)}"
: "${C_MODELS:?set C_MODELS (name:model:golden ..., as in the Makefile)}"
C_DEBIAN=${C_DEBIAN:-trixie bookworm}
PODMAN=${PODMAN:-podman}
bundle="${C_DIR:?}/bundle"
command -v "$PODMAN" > /dev/null || { echo "c-install-test: needs $PODMAN"; exit 1; }

rm -rf "${C_DIR:?}/bundle"
mkdir -p "$bundle/models"
cp "$here/check.c" "$here/install-test.sh" "$bundle/"
for e in $C_MODELS; do
  n=${e%%:*}
  r=${e#*:}
  g=${r#*:}
  [ -n "$g" ] || g=$C_DIR/golden_$n.txt
  mkdir -p "$bundle/models/$n"
  cp "$C_DIR/$n/net.c" "$C_DIR/$n/net.h" "$C_DIR/$n/fixfold_ops.h" "$bundle/models/$n/"
  cp "$g" "$bundle/models/$n/golden.txt"
done
echo "bundle: $(du -sh "$bundle" | cut -f1) in $bundle (generated C, check.c, golden files; no GHC)"

src=$(cd "$bundle" && pwd)
fail=0
for d in $C_DEBIAN; do
  if out=$("$PODMAN" run --rm --arch arm64 -v "$src:/src:ro,Z" "docker.io/library/debian:$d" sh /src/install-test.sh 2>&1); then
    status=ok
  else
    status=FAIL
    fail=1
  fi
  if [ $status = ok ]; then
    # the test's own lines, without podman's and apt's progress
    printf '%s\n' "$out" | grep -E '^(== |gcc: |[a-z0-9_]+: hash |install test: )'
  else
    printf '%s\n' "$out" | tail -40
    echo "debian:$d: FAIL"
  fi
done
if [ $fail = 0 ]; then echo "c-install-test: PASS ($C_DEBIAN)"; else echo "c-install-test: FAIL"; exit 1; fi
