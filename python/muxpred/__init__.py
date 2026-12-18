"""Lossless codecs for chunks of multichannel extracellular recordings, int16 of shape (time, channels).

`encode` uses the multichannel Neuropixels 1.0 codec (`muxpred.np1`) when `layout="np1"` and the per-channel codec
(`muxpred.perchannel`) otherwise. `decode` reads either format.
"""
from . import np1, perchannel

__all__ = ["encode", "decode", "np1", "perchannel"]


def encode(x, layout=None):
    """Encode a (T, C) int16 chunk. layout="np1" selects the Neuropixels 1.0 multichannel model, which requires
    C = 384 and only compresses well if the channels follow the Neuropixels 1.0 ADC multiplexing."""
    if layout == "np1":
        return np1.encode(x)
    if layout is not None:
        raise ValueError(f"unknown layout {layout!r}")
    return perchannel.encode(x)


def decode(buf, nthreads=1):
    tag = bytes(buf[:3])
    if tag == np1.MAGIC:
        return np1.decode(buf, nthreads)
    if tag == perchannel.MAGIC:
        return perchannel.decode(buf, nthreads)
    raise ValueError("not a muxpred stream")
