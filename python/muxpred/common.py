"""Constants and helpers shared by the encoders and decoders."""
import numpy as np

NC = 384            # channels of a Neuropixels 1.0 probe
Q, Q2 = 12, 8       # fixed-point fractional bits of the stage-1 (LPC) and stage-2 coefficients
K = 192             # range-coder alphabet: zigzag values 0..190 and an escape symbol
PRIOR_WEIGHT = 30000
INC = 8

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
