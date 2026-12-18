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

Q, INC = common.Q, common.INC
MAGIC = b"MX\x02"
HDR = "<IHBI"        # T, C, order, length of the side information


def encode(x, order=16):
    x = np.ascontiguousarray(x)
    if x.dtype != np.int16 or x.ndim != 2:
        raise ValueError(f"expected 2D int16 data, got {x.dtype} {x.shape}")
    T, C = x.shape
    coef = fit_lpc(x, order)
    r = np.empty((T, C), np.int64)
    m = np.empty((T, C), np.int64)
    chans = np.arange(C, dtype=np.int32)
    n_one = np.array([C], np.int32)
    lib.npx_residuals(x.ctypes.data, T, C, coef.ctypes.data, order, Q, chans.ctypes.data, n_one.ctypes.data, 1,
                      r.ctypes.data, m.ctypes.data)
    e_cm = np.ascontiguousarray(r.T)
    sig_q = common.robust_width_q(e_cm)
    init = common.gauss_init(sig_q)
    out = np.empty(e_cm.size * 5 + 4096, np.uint8)
    lens = np.empty(C, np.int64)
    n = lib.rc_encode(e_cm.ctypes.data, C, T, 1, init.ctypes.data, INC, out.ctypes.data, out.size, lens.ctypes.data)
    if n <= 0:
        raise RuntimeError("range coder output buffer too small")
    side = pcodec.standalone.simple_compress(np.concatenate([coef.ravel(), sig_q, lens]).astype(np.int32),
                                             pcodec.ChunkConfig())
    return MAGIC + struct.pack(HDR, T, C, order, len(side)) + side + out[:n].tobytes()


def decode(buf, nthreads=1):
    if bytes(buf[:3]) != MAGIC:
        raise ValueError("not a muxpred per-channel stream")
    T, C, order, nside = struct.unpack_from(HDR, buf, 3)
    h = 3 + struct.calcsize(HDR)
    side = pcodec.standalone.simple_decompress(bytes(buf[h:h + nside])).astype(np.int64)
    coef = np.ascontiguousarray(side[:C * order].reshape(C, order))
    sig_q = side[C * order:C * order + C]
    lens = np.ascontiguousarray(side[C * order + C:C * order + 2 * C])
    body = np.frombuffer(buf, np.uint8, offset=h + nside)
    init = common.gauss_init(sig_q)
    e_cm = np.empty((C, T), np.int32)
    lib.rc_decode_fast(body.ctypes.data, lens.ctypes.data, C, T, init.ctypes.data, INC, e_cm.ctypes.data, nthreads)
    e = np.ascontiguousarray(e_cm.T, dtype=np.int64)
    gain = np.zeros(C, np.int64)
    chans = np.arange(C, dtype=np.int32)
    n_one = np.array([C], np.int32)
    x = np.empty((T, C), np.int16)
    r = np.empty((T, C), np.int64)
    lib.npx_decode(e.ctypes.data, T, C, coef.ctypes.data, order, Q, gain.ctypes.data, common.Q2, chans.ctypes.data,
                   n_one.ctypes.data, 1, x.ctypes.data, r.ctypes.data)
    return x
