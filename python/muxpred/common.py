"""Constants and helpers shared by the encoders and decoders."""
import numpy as np

from ._lib import lib

NC = 384            # channels of a Neuropixels 1.0 probe
Q, Q2 = 12, 8       # fixed-point fractional bits of the stage-1 (LPC) and stage-2 coefficients
K = 192             # range-coder alphabet: zigzag values 0..190 and an escape symbol
PRIOR_WEIGHT = 30000
INC = 8
MAX_LOW_BITS = 15   # most low bits of a residual that are stored raw

# Neuropixels 1.0 multiplexing: 32 ADCs, each converting 12 channels in turn. Channel c is on ADC
# floor(c / 24) * 2 + c % 2, and the channels of one ADC are converted in increasing index order, so channel c is
# converted in time slot (c % 24) // 2.
ADC = np.floor(np.arange(NC) / 24).astype(int) * 2 + np.arange(NC) % 2
SLOT = np.zeros(NC, dtype=int)
for _a in np.unique(ADC):
    SLOT[ADC == _a] = np.arange(12)
SLOT_CHANS = np.concatenate([np.flatnonzero(SLOT == s) for s in range(12)]).astype(np.int32)
SLOT_N = np.array([np.sum(SLOT == s) for s in range(12)], dtype=np.int32)
POS = np.empty(NC, dtype=int)   # decoding position of each channel within a sample
POS[SLOT_CHANS] = np.arange(NC)


def taps(rows, lags):
    """Stage-2 tap layout (neighbor channel, lag) for every channel, deterministic from (rows, lags).

    Channel c uses channels c - 2 rows .. c + 2 rows at lags 0..lags, except itself at lag 0 and channels that are
    decoded after c within the same sample at lag 0."""
    off, ch, lag = [0], [], []
    for c in range(NC):
        for o in range(-2 * rows, 2 * rows + 1):
            nb = c + o
            if nb < 0 or nb >= NC:
                continue
            for lg in range(0, lags + 1):
                if (o == 0 and lg == 0) or (lg == 0 and POS[nb] > POS[c]):
                    continue
                ch.append(nb)
                lag.append(lg)
        off.append(len(ch))
    return np.array(off, np.int32), np.array(ch, np.int32), np.array(lag, np.int32)


def robust_width_q(e_cm):
    """One byte per channel: the robust standard deviation of the residuals, in units of 1/8."""
    return np.clip(np.round(1.4826 * np.median(np.abs(e_cm), axis=1) * 8), 1, 255).astype(np.int64)


def gauss_init(sig_q):
    """Initial range-coder counts per channel: a discretized Gaussian of width sig_q / 8 over the zigzag values,
    plus a small count for the escape symbol."""
    sig = np.maximum(sig_q, 1) / 8
    u = np.arange(K - 1)
    val = np.where(u % 2 == 0, u // 2, -(u + 1) // 2)
    p = np.exp(-0.5 * (val[None, :] / sig[:, None]) ** 2)
    p = np.concatenate([p, np.full((len(sig), 1), 1e-4)], axis=1)
    p /= p.sum(1, keepdims=True)
    return np.maximum(1, np.round(p * PRIOR_WEIGHT)).astype(np.uint32)


def low_bits(e_cm):
    """Number of low bits per channel that are stored raw, chosen so that the remaining high part has a robust
    width between 4 and 8 (0 for channels narrower than 8)."""
    s = 1.4826 * np.median(np.abs(e_cm), axis=1)
    k = np.floor(np.log2(np.maximum(s, 1) / 4)).astype(np.int64)
    return np.clip(k, 0, MAX_LOW_BITS)


def _pack_low(lo, k):
    """Pack the k low bits of every value of lo (n, T), little-endian within each value, into bytes."""
    b = np.unpackbits(lo.astype("<u2").view(np.uint8).reshape(lo.shape[0], -1, 2), axis=2, bitorder="little")
    return np.packbits(b[:, :, :k], axis=None, bitorder="little").tobytes()


def _unpack_low(buf, n, T, k):
    bits = np.unpackbits(np.frombuffer(buf, np.uint8), bitorder="little")[:n * T * k].reshape(n, T, k)
    return (bits.astype(np.int64) << np.arange(k)).sum(axis=2)


def encode_residuals(e_cm):
    """Code residuals (C, T): each channel's value is split into a high part, coded by an adaptive range coder per
    channel, and k raw low bits. Returns the per-channel side information (widths, k, stream lengths) and the body:
    the range-coded streams followed by the packed low bits, channels grouped by k."""
    C, T = e_cm.shape
    k = low_bits(e_cm)
    hi = np.ascontiguousarray(e_cm >> k[:, None])
    sig_q = robust_width_q(hi)
    init = gauss_init(sig_q)
    out = np.empty(hi.size * 5 + 4096, np.uint8)
    lens = np.empty(C, np.int64)
    n = lib.rc_encode(hi.ctypes.data, C, T, 1, init.ctypes.data, INC, out.ctypes.data, out.size, lens.ctypes.data)
    if n <= 0:
        raise RuntimeError("range coder output buffer too small")
    body = [out[:n].tobytes()]
    for j in range(1, MAX_LOW_BITS + 1):
        sel = np.flatnonzero(k == j)
        if len(sel):
            body.append(_pack_low(e_cm[sel] & ((1 << j) - 1), j))
    return np.concatenate([sig_q, k, lens]), b"".join(body)


def decode_residuals(side, body, C, T, nthreads=1, reference=False):
    """Inverse of encode_residuals; returns int64 residuals (C, T). With reference=True the single-stream range
    decoder of rc_decode is used, otherwise the interleaved, threaded one."""
    sig_q, k, lens = side[:C], side[C:2 * C], np.ascontiguousarray(side[2 * C:3 * C])
    init = gauss_init(sig_q)
    if reference:
        hi = np.empty((C, T), np.int64)
        lib.rc_decode(body.ctypes.data, lens.ctypes.data, C, T, 1, init.ctypes.data, INC, hi.ctypes.data)
    else:
        hi32 = np.empty((C, T), np.int32)
        lib.rc_decode_fast(body.ctypes.data, lens.ctypes.data, C, T, init.ctypes.data, INC, hi32.ctypes.data,
                           nthreads)
        hi = hi32.astype(np.int64)
    e = hi << k[:, None]
    pos = int(lens.sum())
    for j in range(1, MAX_LOW_BITS + 1):
        sel = np.flatnonzero(k == j)
        if len(sel):
            nb = (len(sel) * T * j + 7) // 8
            e[sel] += _unpack_low(body[pos:pos + nb], len(sel), T, j)
            pos += nb
    return e
