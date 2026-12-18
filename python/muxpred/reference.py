"""Straightforward implementation of the Neuropixels 1.0 format of `muxpred.np1`, used to check it.

The encoder fits each channel's weights with numpy least squares on explicit design matrices, and the decoder
undoes the prediction one sample and one channel at a time in int64 arithmetic (c/npxpred.c). For data whose
values stay within the int32 range during prediction (any 10-bit data), these produce and accept the same streams as
`muxpred.np1`. The least-squares solutions can differ in the last rounding step from `np1.encode`, so the two
encoders need not produce identical bytes.
"""
import struct

import numpy as np
import pcodec

from . import common, np1
from ._lib import lib

NC, Q, Q2, INC = common.NC, common.Q, common.Q2, common.INC


def fit_lpc(x, order):
    coef = np.zeros((x.shape[1], order), dtype=np.int64)
    for c in range(x.shape[1]):
        s = x[:, c].astype(np.float64)
        X = np.stack([s[order - 1 - k:len(s) - 1 - k] for k in range(order)], axis=1)
        coef[c] = np.clip(np.round(np.linalg.lstsq(X, s[order:], rcond=None)[0] * (1 << Q)), -32768, 32767)
    return coef


def lagged(v, lag):
    if lag == 0:
        return v
    out = np.zeros_like(v)
    out[lag:] = v[:-lag]
    return out


def encode(x, order=16, rows=2, lags=3):
    x = np.ascontiguousarray(x, dtype=np.int16)
    T, C = x.shape
    if C != NC:
        raise ValueError(f"expected {NC} channels, got {C}")
    coef = fit_lpc(x, order)
    r = np.empty((T, C), dtype=np.int64)
    m = np.empty((T, C), dtype=np.int64)
    lib.npx_residuals(x.ctypes.data, T, C, coef.ctypes.data, order, Q, common.SLOT_CHANS.ctypes.data,
                      common.SLOT_N.ctypes.data, 12, r.ctypes.data, m.ctypes.data)
    toff, tch, tlag = common.taps(rows, lags)
    wm = np.zeros(C, dtype=np.int64)
    tw = np.zeros(len(tch), dtype=np.int64)
    e = np.empty_like(r)
    for c in range(C):
        js = range(toff[c], toff[c + 1])
        F = np.stack([m[:, c]] + [lagged(r[:, tch[j]], tlag[j]) for j in js], axis=1)
        w = np.linalg.lstsq(F.astype(np.float64), r[:, c].astype(np.float64), rcond=None)[0]
        wi = np.clip(np.round(w * (1 << Q2)), -32768, 32767).astype(np.int64)
        wm[c] = wi[0]
        tw[toff[c]:toff[c + 1]] = wi[1:]
        e[:, c] = r[:, c] - ((F @ wi + (1 << (Q2 - 1))) >> Q2)
    e_cm = np.ascontiguousarray(e.T)
    sig_q = common.robust_width_q(e_cm)
    init = common.gauss_init(sig_q)
    out = np.empty(e_cm.size * 5 + 4096, dtype=np.uint8)
    lens = np.empty(C, dtype=np.int64)
    n = lib.rc_encode(e_cm.ctypes.data, C, T, 1, init.ctypes.data, INC, out.ctypes.data, out.size, lens.ctypes.data)
    if n <= 0:
        raise RuntimeError("range coder output buffer too small")
    side = pcodec.standalone.simple_compress(
        np.concatenate([coef.ravel(), wm, tw, sig_q, lens]).astype(np.int32), pcodec.ChunkConfig())
    return np1.MAGIC + struct.pack(np1.HDR, T, C, order, rows, lags, 1, len(side)) + side + out[:n].tobytes()


def decode(buf):
    p = np1.parse(buf)
    T, C, order = p["T"], p["C"], p["order"]
    toff, tch, tlag = common.taps(p["rows"], p["lags"])
    coef = np.ascontiguousarray(p["coef"])
    wm = np.ascontiguousarray(p["wm"])
    tw = np.ascontiguousarray(p["tw"])
    init = common.gauss_init(p["sig_q"])
    e_cm = np.empty((C, T), dtype=np.int64)
    body = p["body"]
    lib.rc_decode(body.ctypes.data, p["lens"].ctypes.data, C, T, 1, init.ctypes.data, INC, e_cm.ctypes.data)
    e = np.ascontiguousarray(e_cm.T)
    x = np.empty((T, C), dtype=np.int16)
    r = np.empty((T, C), dtype=np.int64)
    lib.npx_decode2(e.ctypes.data, T, C, coef.ctypes.data, order, Q, wm.ctypes.data, toff.ctypes.data,
                    tch.ctypes.data, tlag.ctypes.data, tw.ctypes.data, Q2, common.SLOT_CHANS.ctypes.data,
                    common.SLOT_N.ctypes.data, 12, x.ctypes.data, r.ctypes.data)
    return x
