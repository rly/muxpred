"""Codec for one chunk of any multichannel int16 recording, shape (T, C): stage 1 of `muxpred.np1` only.

Each channel is predicted from its own past with an integer LPC filter (Q12 coefficients fitted per chunk), and the
residuals are coded by one adaptive range coder per channel, as in `muxpred.np1`. Prediction is in int64, so the
round trip is exact for any int16 input.
"""
import struct

import numpy as np
import pcodec

from . import common
from ._lib import lib
from .np1 import fit_lpc

Q = common.Q
MAGIC = b"MX\x02"
HDR = "<IHBI"        # T, C, order, length of the side information
# Coefficients of smooth, oversampled signals such as LFP reach magnitudes above 8 (2**15 in Q12). Prediction is in
# int64, so coefficients up to 2**24 in Q12 (magnitude 4096) cannot overflow it for any order up to 255.
COEF_LIMIT = (1 << 24) - 1


def encode(x, order=16):
    x = np.ascontiguousarray(x)
    if x.dtype != np.int16 or x.ndim != 2:
        raise ValueError(f"expected 2D int16 data, got {x.dtype} {x.shape}")
    T, C = x.shape
    coef = fit_lpc(x, order, COEF_LIMIT)
    r = np.empty((T, C), np.int64)
    m = np.empty((T, C), np.int64)
    chans = np.arange(C, dtype=np.int32)
    n_one = np.array([C], np.int32)
    lib.npx_residuals(x.ctypes.data, T, C, coef.ctypes.data, order, Q, chans.ctypes.data, n_one.ctypes.data, 1,
                      r.ctypes.data, m.ctypes.data)
    rside, body = common.encode_residuals(np.ascontiguousarray(r.T))
    side = pcodec.standalone.simple_compress(np.concatenate([coef.ravel(), rside]).astype(np.int32),
                                             pcodec.ChunkConfig())
    return MAGIC + struct.pack(HDR, T, C, order, len(side)) + side + body


def decode(buf, nthreads=1):
    if bytes(buf[:3]) != MAGIC:
        raise ValueError("not a muxpred per-channel stream")
    T, C, order, nside = struct.unpack_from(HDR, buf, 3)
    h = 3 + struct.calcsize(HDR)
    side = pcodec.standalone.simple_decompress(bytes(buf[h:h + nside])).astype(np.int64)
    coef = np.ascontiguousarray(side[:C * order].reshape(C, order))
    body = np.frombuffer(buf, np.uint8, offset=h + nside)
    e_cm = common.decode_residuals(side[C * order:C * order + 3 * C], body, C, T, nthreads)
    e = np.ascontiguousarray(e_cm.T)
    gain = np.zeros(C, np.int64)
    chans = np.arange(C, dtype=np.int32)
    n_one = np.array([C], np.int32)
    x = np.empty((T, C), np.int16)
    r = np.empty((T, C), np.int64)
    lib.npx_decode(e.ctypes.data, T, C, coef.ctypes.data, order, Q, gain.ctypes.data, common.Q2, chans.ctypes.data,
                   n_one.ctypes.data, 1, x.ctypes.data, r.ctypes.data)
    return x
