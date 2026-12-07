#!/usr/bin/env python3
"""
snapshot_to_csv.py - turn the raw ADC buffer dumped by "make snapshot"
into snapshot.csv (sample, time_ms, counts, millivolts).

Usage:  python3 snapshot_to_csv.py snapshot.bin [VDD_mV]
Only uses the Python standard library. If matplotlib happens to be
installed it also saves snapshot.png.
"""
import struct
import sys

SAMPLE_RATE = 16000

path = sys.argv[1] if len(sys.argv) > 1 else "snapshot.bin"
vdd_mv = float(sys.argv[2]) if len(sys.argv) > 2 else 3300.0

with open(path, "rb") as f:
    raw = f.read()

n = len(raw) // 2
samples = struct.unpack("<%dh" % n, raw[: n * 2])     # little-endian int16

with open("snapshot.csv", "w") as f:
    f.write("sample,time_ms,counts,millivolts\n")
    for i, c in enumerate(samples):
        f.write("%d,%.4f,%d,%.1f\n" % (i, i * 1000.0 / SAMPLE_RATE, c, c * vdd_mv / 2048))

mean = sum(samples) / n
print("Saved snapshot.csv: %d samples (%.1f ms)" % (n, n * 1000.0 / SAMPLE_RATE))
print("  min %d  max %d  mean %.1f counts  (%.1f mV)"
      % (min(samples), max(samples), mean, mean * vdd_mv / 2048))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = [i * 1000.0 / SAMPLE_RATE for i in range(n)]
    plt.figure(figsize=(10, 4))
    plt.plot(t, samples)
    plt.xlabel("time (ms)")
    plt.ylabel("ADC counts (-2048..2047)")
    plt.title("ADC snapshot")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("snapshot.png", dpi=120)
    print("Saved snapshot.png")
except ImportError:
    print("(matplotlib not installed - open snapshot.csv in Numbers/Excel to plot)")
