"""Lossless codecs for chunks of multichannel extracellular recordings, int16 of shape (time, channels).

`encode` uses the multichannel Neuropixels 1.0 codec (`muxpred.np1`) when `layout="np1"` and the per-channel codec
(`muxpred.perchannel`) otherwise. `decode` reads either format.

Before either codec runs, each channel whose values in the chunk all share a common step g > 1 (all values equal
r modulo g) is replaced by (x - r) / g, and g and r are stored, so that recordings written at a coarser resolution
than their integer type are coded at that resolution.
"""
import struct

import numpy as np

from . import np1, perchannel

__all__ = ["encode", "decode", "np1", "perchannel"]

STEP_MAGIC = b"MXs"


def common_step(x):
    """Per channel, the largest g such that every value is congruent to the first modulo g (1 for constant
    channels), and the remainder r = x[0] mod g."""
    d = np.abs(x.astype(np.int64) - x[:1].astype(np.int64))
    g = np.gcd.reduce(d, axis=0)
    g[g == 0] = 1
    r = np.mod(x[0].astype(np.int64), g)
    return g, r


def encode(x, layout=None):
    """Encode a (T, C) int16 chunk. layout="np1" selects the Neuropixels 1.0 multichannel model, which requires
    C = 384 and only compresses well if the channels follow the Neuropixels 1.0 ADC multiplexing."""
    if layout not in (None, "np1"):
        raise ValueError(f"unknown layout {layout!r}")
    inner = np1.encode if layout == "np1" else perchannel.encode
    x = np.ascontiguousarray(x)
    if x.dtype != np.int16 or x.ndim != 2:
        raise ValueError(f"expected 2D int16 data, got {x.dtype} {x.shape}")
    g, r = common_step(x)
    if np.all(g == 1):
        return inner(x)
    q = ((x.astype(np.int64) - r) // g).astype(np.int16)
    C = x.shape[1]
    return (STEP_MAGIC + struct.pack("<H", C) + g.astype("<u2").tobytes() + r.astype("<u2").tobytes() +
            inner(q))


def decode(buf, nthreads=1):
    tag = bytes(buf[:3])
    if tag == STEP_MAGIC:
        (C,) = struct.unpack_from("<H", buf, 3)
        g = np.frombuffer(buf, "<u2", C, 5).astype(np.int64)
        r = np.frombuffer(buf, "<u2", C, 5 + 2 * C).astype(np.int64)
        q = decode(memoryview(buf)[5 + 4 * C:], nthreads)
        return (q.astype(np.int64) * g + r).astype(np.int16)
    if tag == np1.MAGIC:
        return np1.decode(buf, nthreads)
    if tag == perchannel.MAGIC:
        return perchannel.decode(buf, nthreads)
    raise ValueError("not a muxpred stream")
