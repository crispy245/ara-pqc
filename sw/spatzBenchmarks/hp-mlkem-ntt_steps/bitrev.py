#!/usr/bin/env python3
"""Print bit-reversal indices.  Usage: python3 bitrev.py [bits] (default 8 -> 256 entries)"""
import sys

bits = int(sys.argv[1]) if len(sys.argv) > 1 else 8
n = 1 << bits


def bitrev(i, bits):
    return int(f"{i:0{bits}b}"[::-1], 2)


rev = [bitrev(i, bits) for i in range(n)]

print(f"{bits}-bit bit reversal ({n} entries):\n")
for row in range(0, n, 16):
    print(", ".join(f"{x:3d}" for x in rev[row:row + 16]))
