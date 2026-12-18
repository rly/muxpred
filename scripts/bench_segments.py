"""Compress every one-second chunk of the given int16 .npy segments (shape (T, C)) with muxpred, check the exact round
trip, and print the compression ratio (all bytes counted) and single-threaded encode and decode throughput.

    python scripts/bench_segments.py [--layout np1] [--rate 30000] SEGMENT.npy ...

With --layout np1, every chunk is also decoded by muxpred.reference.
"""
import argparse
import time

import numpy as np

import muxpred
from muxpred import reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("segments", nargs="+")
    ap.add_argument("--layout", default=None, choices=["np1"],
                    help="np1 for the Neuropixels 1.0 model (default: the per-channel model)")
    ap.add_argument("--rate", type=int, default=30000, help="rows per chunk")
    a = ap.parse_args()
    raw = comp = te = td = td4 = 0
    for fn in a.segments:
        x = np.load(fn)
        for i in range(x.shape[0] // a.rate):
            c = np.ascontiguousarray(x[i * a.rate:(i + 1) * a.rate])
            t0 = time.perf_counter()
            b = muxpred.encode(c, a.layout)
            t1 = time.perf_counter()
            y = muxpred.decode(b)
            t2 = time.perf_counter()
            y4 = muxpred.decode(b, nthreads=4)
            t3 = time.perf_counter()
            if not (np.array_equal(y, c) and np.array_equal(y4, c)):
                raise AssertionError(f"round trip failed: {fn} chunk {i}")
            if a.layout == "np1" and not np.array_equal(reference.decode(b), c):
                raise AssertionError(f"reference decoder disagrees: {fn} chunk {i}")
            raw += c.nbytes
            comp += len(b)
            te += t1 - t0
            td += t2 - t1
            td4 += t3 - t2
    print(f"{raw / 1e6:.0f} MB: ratio {raw / comp:.4f}, encode {raw / te / 1e6:.1f} MB/s, "
          f"decode {raw / td / 1e6:.1f} MB/s (1 thread), {raw / td4 / 1e6:.1f} MB/s (4 threads)")


if __name__ == "__main__":
    main()
