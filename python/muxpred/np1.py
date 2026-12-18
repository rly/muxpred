"""Multichannel codec for one chunk of a Neuropixels 1.0 recording, shape (T, 384), int16.

Stage 1 predicts each channel from its own past with an integer LPC filter of order `order` (Q12 coefficients).
Stage 2 predicts each channel's stage-1 residual from the mean residual of the previous ADC time slot, from the
residuals of channels within `rows` probe rows at lags 0..`lags` (lag 0 only for channels decoded earlier in the
same sample, slot by slot), and from its own residual at lags 1..`lags` (Q8 weights). Weights of both stages are
fitted by least squares for each chunk. The final residuals are coded by one adaptive range coder per channel whose
counts start from a Gaussian of the channel's robust width. Side information (coefficients, weights, widths and
stream lengths) is stored with pcodec.

All prediction arithmetic is modulo 2^32 (see c/npxfast.c), so the round trip is exact for any int16 input. For
10-bit data no intermediate value leaves the int32 range, so the arithmetic equals the int64 arithmetic of
`muxpred.reference`, and each decodes the other's streams.
"""
import functools
import struct

import numpy as np
import pcodec

from . import common
from ._lib import lib

NC, Q, Q2, INC = common.NC, common.Q, common.Q2, common.INC
NK, NB = 24, 16      # the decoder's block-transposed layout: 16 blocks of 24 channels
MAGIC = b"MX\x01"
HDR = "<IHBBBBI"     # T, C, order, rows, lags, nctx (always 1), length of the side information


def fit_lpc(x, P):
    """Integer LPC coefficients (Q12) of order P for every channel of x (T, C), from the normal equations."""
    T, C = x.shape
    D = np.empty((C, P), np.int64)
    B = np.empty((C, P), np.int64)
    lib.npx_lpc_stats(x.ctypes.data, T, C, P, D.ctypes.data, B.ctypes.data)
    xf = x.astype(np.float64)
    G = np.empty((C, P, P))
    G[:, 0, :] = D
    # The Gram matrix is Toeplitz up to edge terms, so each row follows from the one above it.
    for i in range(P - 1):
        j = np.arange(i, P - 1)
        G[:, i + 1, j + 1] = G[:, i, j] + xf[P - 2 - i][:, None] * xf[P - 2 - j].T - xf[T - 2 - i][:, None] * xf[T - 2 - j].T
    iu = np.triu_indices(P, 1)
    G[:, iu[1], iu[0]] = G[:, iu[0], iu[1]]
    G[:, np.arange(P), np.arange(P)] += 1e-9 * np.trace(G, axis1=1, axis2=2)[:, None] + 1e-9
    a = np.linalg.solve(G, B.astype(np.float64)[:, :, None])[:, :, 0]
    return np.clip(np.round(a * (1 << Q)), -32768, 32767).astype(np.int64)


@functools.lru_cache(maxsize=None)
def feature_index(rows, lags):
    """Per channel, the stage-2 features (slot mean, then the taps of common.taps) padded to a common count: the
    neighbor offset and lag of each tap, and a validity mask."""
    toff, tch, tlag = common.taps(rows, lags)
    nf = int(np.max(np.diff(toff)))
    off = np.zeros((NC, nf), np.int64)
    lag = np.zeros((NC, nf), np.int64)
    ok = np.zeros((NC, nf), bool)
    for c in range(NC):
        n = toff[c + 1] - toff[c]
        off[c, :n] = tch[toff[c]:toff[c + 1]] - c
        lag[c, :n] = tlag[toff[c]:toff[c + 1]]
        ok[c, :n] = True
    return toff, tch, tlag, off, lag, ok


def fit_stage2(r, m, rows, lags):
    """Stage-2 weights (Q8) from the normal equations, whose statistics come from full-chunk cross-correlations of
    the stage-1 residuals r and slot means m."""
    T, C = r.shape
    R, L = 2 * rows, lags
    toff, tch, tlag, off, lag, ok = feature_index(rows, lags)
    h, w = L, 2 * R
    rp = np.zeros((T + 2 * h, C + 2 * w))
    rp[h:h + T, w:w + C] = r
    mp = m.astype(np.float64)
    XC = np.empty((C, 2 * R + 1, 2 * L + 1))
    MC = np.empty((C, 2 * R + 1, L + 1))
    MM = np.empty(C)
    lib.npx_s2_stats(rp.ctypes.data, h, w, mp.ctypes.data, T, C, R, L, XC.ctypes.data, MC.ctypes.data,
                     MM.ctypes.data)
    c = np.arange(C)[:, None, None]
    a = c + off[:, :, None]                       # channel of feature f
    b = c + off[:, None, :]                       # channel of feature g
    d = lag[:, :, None] - lag[:, None, :]         # sum_u r_a(u) r_b(u + d)
    lo = np.minimum(a, b)
    swap = b < a
    dd = np.where(swap, -d, d)
    okp = ok[:, :, None] & ok[:, None, :]
    lo_c = np.clip(lo, 0, C - 1)
    Gt = np.where(okp, XC[lo_c, np.abs(b - a), dd + L], 0.0)
    nf = off.shape[1] + 1
    G = np.zeros((C, nf, nf))
    G[:, 1:, 1:] = Gt
    gm = np.where(ok, MC[np.arange(C)[:, None], off + R, lag], 0.0)
    G[:, 0, 1:] = gm
    G[:, 1:, 0] = gm
    G[:, 0, 0] = MM
    rhs = np.zeros((C, nf))
    rhs[:, 0] = MC[:, R, 0]
    row = np.clip(np.where(off >= 0, np.arange(C)[:, None], np.arange(C)[:, None] + off), 0, C - 1)
    rhs[:, 1:] = np.where(ok, XC[row, np.abs(off), np.where(off >= 0, -lag, lag) + L], 0.0)
    pad = np.concatenate([np.zeros((C, 1), bool), ~ok], axis=1)
    G[pad] = 0
    G[:, np.arange(nf), np.arange(nf)] += np.where(pad, 1.0, 0.0)
    G[:, np.arange(nf), np.arange(nf)] += 1e-9 * np.trace(G, axis1=1, axis2=2)[:, None] + 1e-9
    wts = np.linalg.solve(G, rhs[:, :, None])[:, :, 0]
    wi = np.clip(np.round(wts * (1 << Q2)), -32768, 32767).astype(np.int64)
    wm = wi[:, 0].copy()
    tw = wi[:, 1:][ok]
    return wm, tw, toff, tch, tlag


def encode(x, order=16, rows=2, lags=3):
    """Encode one chunk x of shape (T, 384), int16, to bytes."""
    x = np.ascontiguousarray(x)
    if x.dtype != np.int16 or x.ndim != 2 or x.shape[1] != NC:
        raise ValueError(f"expected int16 data of shape (T, {NC}), got {x.dtype} {x.shape}")
    T, C = x.shape
    coef = fit_lpc(x, order)
    r = np.empty((T, C), np.int32)
    m = np.empty((T, C), np.int32)
    coef32 = coef.astype(np.int32)
    lib.npx_s1_resid(x.ctypes.data, T, C, coef32.ctypes.data, order, Q, r.ctypes.data, m.ctypes.data)
    wm, tw, toff, tch, tlag = fit_stage2(r, m, rows, lags)
    e = np.empty_like(r)
    wm32, tw32 = wm.astype(np.int32), tw.astype(np.int32)
    lib.npx_s2_resid(r.ctypes.data, m.ctypes.data, T, C, wm32.ctypes.data, toff.ctypes.data, tch.ctypes.data,
                     tlag.ctypes.data, tw32.ctypes.data, Q2, e.ctypes.data)
    e_cm = np.ascontiguousarray(e.T, dtype=np.int64)
    sig_q = common.robust_width_q(e_cm)
    init = common.gauss_init(sig_q)
    out = np.empty(e_cm.size * 5 + 4096, np.uint8)
    lens = np.empty(C, np.int64)
    n = lib.rc_encode(e_cm.ctypes.data, C, T, 1, init.ctypes.data, INC, out.ctypes.data, out.size, lens.ctypes.data)
    if n <= 0:
        raise RuntimeError("range coder output buffer too small")
    side = pcodec.standalone.simple_compress(
        np.concatenate([coef.ravel(), wm, tw, sig_q, lens]).astype(np.int32), pcodec.ChunkConfig())
    return MAGIC + struct.pack(HDR, T, C, order, rows, lags, 1, len(side)) + side + out[:n].tobytes()


def parse(buf):
    """Header fields, side information arrays, and the range-coded body of an encoded chunk."""
    if bytes(buf[:3]) != MAGIC:
        raise ValueError("not a muxpred Neuropixels 1.0 stream")
    T, C, order, rows, lags, nctx, nside = struct.unpack_from(HDR, buf, 3)
    if C != NC or nctx != 1:
        raise ValueError(f"unsupported stream: C={C}, nctx={nctx}")
    h = 3 + struct.calcsize(HDR)
    side = pcodec.standalone.simple_decompress(bytes(buf[h:h + nside])).astype(np.int64)
    ntaps = len(common.taps(rows, lags)[1])
    i = 0
    coef = side[i:i + C * order].reshape(C, order); i += C * order
    wm = side[i:i + C]; i += C
    tw = side[i:i + ntaps]; i += ntaps
    sig_q = side[i:i + C]; i += C
    lens = np.ascontiguousarray(side[i:i + C])
    body = np.frombuffer(buf, np.uint8, offset=h + nside)
    return dict(T=T, C=C, order=order, rows=rows, lags=lags, coef=coef, wm=wm, tw=tw, sig_q=sig_q, lens=lens,
                body=body)


@functools.lru_cache(maxsize=None)
def block_taps(rows, lags):
    """Taps per block position k for the block-transposed decoder, and for every stored tap (in common.taps order)
    the flat index of its weight in the (24, J, 16) weight array."""
    toff, tch, tlag = common.taps(rows, lags)
    lists = []
    for k in range(NK):
        c = NK + k                                  # a channel of block 1, where every offset lies on the probe
        lst = []
        for o in range(-2 * rows, 2 * rows + 1):
            for lg in range(lags + 1):
                if (o == 0 and lg == 0) or (lg == 0 and common.POS[c + o] > common.POS[c]):
                    continue
                lst.append((o, lg))
        lists.append(lst)
    J = max(len(lst) for lst in lists)
    ntap = np.array([len(lst) for lst in lists], np.int32)
    tk = np.zeros((NK, J), np.int32)
    tdb = np.zeros((NK, J), np.int32)
    tl = np.zeros((NK, J), np.int32)
    pos = {}
    for k, lst in enumerate(lists):
        for j, (o, lg) in enumerate(lst):
            tk[k, j], tdb[k, j], tl[k, j] = (k + o) % NK, (k + o) // NK, lg
            pos[(k, o, lg)] = j
    dest = np.empty(len(tch), np.int64)
    for c in range(NC):
        b, k = divmod(c, NK)
        for i in range(toff[c], toff[c + 1]):
            j = pos[(k, int(tch[i]) - c, int(tlag[i]))]
            dest[i] = (k * J + j) * NB + b
    return ntap, tk, tdb, tl, J, dest


def to_block(a):
    """(..., 384) in channel order -> (..., 24, 16) block-transposed."""
    return np.ascontiguousarray(np.swapaxes(a.reshape(a.shape[:-1] + (NB, NK)), -1, -2))


def decode(buf, nthreads=1):
    """Decode one chunk; the range decoder splits the channel streams across nthreads threads."""
    p = parse(buf)
    T, C, order = p["T"], p["C"], p["order"]
    ntap, tk, tdb, tl, J, dest = block_taps(p["rows"], p["lags"])
    init = common.gauss_init(p["sig_q"])
    e_cm = np.empty((C, T), np.int32)
    body = p["body"]
    lib.rc_decode_fast(body.ctypes.data, p["lens"].ctypes.data, C, T, init.ctypes.data, INC, e_cm.ctypes.data,
                       nthreads)
    eb = np.ascontiguousarray(e_cm.reshape(NB, NK, T).transpose(2, 1, 0))
    coefb = np.ascontiguousarray(p["coef"].reshape(NB, NK, order).transpose(1, 2, 0)).astype(np.int32)
    wmb = to_block(p["wm"]).astype(np.int32)
    twb = np.zeros(NK * J * NB, np.int32)
    twb[dest] = p["tw"]
    xb = np.empty((T, NK, NB), np.int16)
    lib.npx_decode3(eb.ctypes.data, T, coefb.ctypes.data, order, Q, wmb.ctypes.data, ntap.ctypes.data,
                    tk.ctypes.data, tdb.ctypes.data, tl.ctypes.data, twb.ctypes.data, J, Q2, xb.ctypes.data)
    return np.ascontiguousarray(xb.transpose(0, 2, 1)).reshape(T, C)
