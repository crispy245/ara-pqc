#!/bin/bash

#PLEASE PUT THEM ON hw/system/spatz_cluster/bin

# Build the Verilator model for one VLEN and keep it as bin/spatz_cluster.<tag>.vlt
#
# Usage: ./build_vlt.sh <vlen>              e.g. ./build_vlt.sh 1024
#        N_FPU=2 ./build_vlt.sh 128         override the FU count (needed for small VLENs)
#
# The cfg is BASE_CFG with only vlen (and n_fpu/n_ipu, if given) changed. It is
# written to bin/cfg/ and passed to make via SPATZ_CLUSTER_CFG_PATH, so cfg/
# stays untouched. Only the requested VLEN is built.
set -e

BASE_CFG=spatz_cluster.default.dram.hjson   # every VLEN is built from this one

BIN_DIR="$(cd "$(dirname "$0")" && pwd)"
CLUSTER_DIR="$BIN_DIR/.."

VLEN="$1"
case "$VLEN" in
  64|128|256|512|1024|2048) ;;
  *) echo "usage: $0 <vlen>   (64, 128, 256, 512, 1024 or 2048)"; exit 1 ;;
esac

TAG="vlen$VLEN"
[ -n "$N_FPU" ] && TAG="$TAG.fpu$N_FPU"
[ -n "$N_IPU" ] && TAG="$TAG.ipu$N_IPU"

mkdir -p "$BIN_DIR/cfg"
CFG="$BIN_DIR/cfg/spatz_cluster.$TAG.hjson"

# Write the cfg, and refuse VLENs the VRF can't be built for:
# NrWordsPerVector = VLEN / (N_FU * ELEN) must be a whole number >= 1.
python3 - "$CLUSTER_DIR/cfg/$BASE_CFG" "$CFG" "$VLEN" "$N_FPU" "$N_IPU" <<'EOF'
import sys, json, jstyleson
src, dst, vlen, n_fpu, n_ipu = sys.argv[1:6]
d = jstyleson.load(open(src))
c = d["cluster"]
c["vlen"] = int(vlen)
if n_fpu: c["n_fpu"] = int(n_fpu)
if n_ipu: c["n_ipu"] = int(n_ipu)

isa_ext = c["cores"][0]["isa"].split("_")[0][4:]   # "rv32imafd" -> "imafd"
elen = 64 if c.get("spatz_fpu", True) and "d" in isa_ext else 32
n_fu = max(c["n_fpu"], c["n_ipu"])
word = n_fu * elen
if int(vlen) % word:
    sys.exit(f"VLEN={vlen} won't work: the VRF word is N_FU*ELEN = {n_fu}*{elen} = {word} bits,\n"
             f"and VLEN must be a multiple of it (at least {word}). Use fewer FUs, e.g.:\n"
             f"  N_FPU={max(1, int(vlen) // elen)} ./build_vlt.sh {vlen}")

json.dump(d, open(dst, "w"), indent=2)
print(f"cfg: {dst}  (VLEN {vlen}, {c['n_fpu']} FPU, {c['n_ipu']} IPU, ELEN {elen})")
EOF

cd "$CLUSTER_DIR"
# -B only on generate: on the vlt target it would re-download fesvr (and break device.h again)
make -B generate SPATZ_CLUSTER_CFG_PATH="$CFG"
make bin/spatz_cluster.vlt SPATZ_CLUSTER_CFG_PATH="$CFG"
cp bin/spatz_cluster.vlt "bin/spatz_cluster.$TAG.vlt"
echo "built: bin/spatz_cluster.$TAG.vlt"
