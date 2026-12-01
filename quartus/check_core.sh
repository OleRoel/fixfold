#!/bin/sh
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
# Standalone synthesis + fit + timing of a Clash-generated design on the
# DE25-Nano's Agilex 5 (no HPS, virtual pins): ALMs, DSP blocks, block memory
# and setup slack at 100 MHz of the design alone.
#
# Usage: quartus/check_core.sh VHDL-DIR TOP-ENTITY [WORK-DIR]
#   e.g. quartus/check_core.sh build/vhdl/Net.topEntity net build/core_check
set -eu
VHDL_DIR=$(realpath "$1")
TOP=$2
WORK=${3:-build/core_check}
mkdir -p "$WORK"
cd "$WORK"

{
  echo 'set_global_assignment -name FAMILY "Agilex 5"'
  echo 'set_global_assignment -name DEVICE A5EB013BB23BE4SCS'
  echo "set_global_assignment -name TOP_LEVEL_ENTITY $TOP"
  echo 'set_global_assignment -name VHDL_INPUT_VERSION VHDL_2008'
  echo 'set_global_assignment -name SDC_FILE core.sdc'
  echo 'set_instance_assignment -name VIRTUAL_PIN ON -to *'
  for f in "$VHDL_DIR"/*_types.vhdl; do echo "set_global_assignment -name VHDL_FILE $f"; done
  for f in "$VHDL_DIR"/*.vhdl; do
    case "$f" in *_types.vhdl) ;; *) echo "set_global_assignment -name VHDL_FILE $f" ;; esac
  done
} > core_check.qsf
echo 'PROJECT_REVISION = "core_check"' > core_check.qpf
cat > core.sdc <<'SDC'
create_clock -name clk -period 10.000 [get_ports clk]
derive_clock_uncertainty
SDC

quartus_syn core_check | grep -E "^Error|successful|unsuccessful"
quartus_fit core_check | grep -E "^Error|successful|unsuccessful"
quartus_sta core_check | grep -E "^Error|Worst-case (setup|hold) slack|successful"
grep -E "Logic utilization|M20K|DSP Blocks|Total RAM Blocks|Total block memory" output_files/core_check.fit.summary 2>/dev/null || \
  grep -E "Logic utilization|M20K|DSP|block memory" core_check.fit.summary 2>/dev/null || true
