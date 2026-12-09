#!/bin/bash

#PLEASE PUT THEM ON hw/system/spatz_cluster/bin

# Build and run one benchmark on the Verilator model.
# Usage: ./comp_and_run.sh <benchmark> [vlen]
#   e.g. ./comp_and_run.sh aldo-learn_M0          runs bin/spatz_cluster.vlt (last build)
#        ./comp_and_run.sh aldo-learn_M0 1024     runs bin/spatz_cluster.vlen1024.vlt
#        ./comp_and_run.sh aldo-learn_M0 128.fpu2 runs bin/spatz_cluster.vlen128.fpu2.vlt
# Simulators per VLEN are built with ./build_vlt.sh <vlen>.
set -e

BIN_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD="$BIN_DIR/../sw/build"

# Print available benchmark names (used by tab completion)
if [ "$1" = "--list" ]; then
  make -C "$BUILD" help 2>/dev/null \
    | sed -n 's/^\.\.\. test-spatzBenchmarks-//p'
  exit 0
fi

if [ -z "$1" ]; then
  echo "usage: $0 <benchmark>   (press TAB to list them, or run $0 --list)"
  exit 1
fi

TARGET="test-spatzBenchmarks-$1"

# Pick the simulator before compiling anything, so a missing one fails fast
if [ -n "$2" ]; then
  SIM="spatz_cluster.vlen$2.vlt"
else
  SIM="spatz_cluster.vlt"
fi
if [ ! -x "$BIN_DIR/$SIM" ]; then
  echo "no simulator $SIM, build it with: ./build_vlt.sh ${2%%.*}"
  echo "available:"
  ls "$BIN_DIR" | grep '^spatz_cluster\..*vlt$' | sed 's/^/  /'
  exit 1
fi

make -C "$BUILD" "$TARGET"
cd "$BIN_DIR"
./"$SIM" "$BUILD/spatzBenchmarks/$TARGET"
