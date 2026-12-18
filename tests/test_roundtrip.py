import numpy as np
import pytest

import muxpred
from muxpred import common, np1, perchannel, reference


def np1_like(T=6000, seed=0):
    """10-bit data with per-channel AR(2) noise plus a common signal that each channel samples at its ADC time slot,
    which is the structure the Neuropixels 1.0 model predicts."""
    rng = np.random.default_rng(seed)
    C = common.NC
    w = rng.normal(0, 6, (T, C))
    own = np.zeros((T, C))
    for t in range(2, T):
        own[t] = 1.2 * own[t - 1] - 0.4 * own[t - 2] + w[t]
    fine = np.cumsum(rng.normal(0, 3, T * 13 + 13))
    fine -= np.convolve(fine, np.ones(301) / 301, mode="same")
    cm = fine[np.arange(T)[:, None] * 13 + common.SLOT[None, :]]
    return np.clip(np.round(own + cm), -512, 511).astype(np.int16)


@pytest.fixture(scope="module")
def chunk():
    return np1_like()


def test_np1_roundtrip(chunk):
    b = np1.encode(chunk)
    assert np.array_equal(np1.decode(b), chunk)
    assert np.array_equal(np1.decode(b, nthreads=3), chunk)


def rail_to_rail(T, C, seed):
    """Random full-range values, with a square wave between the int16 limits on the first channels, whose
    prediction residuals at each edge are about 2^16 and do not fit in int16."""
    rng = np.random.default_rng(seed)
    x = rng.integers(-32768, 32768, (T, C), dtype=np.int16)
    square = np.where((np.arange(T) // 50) % 2 == 0, 32767, -32768).astype(np.int16)
    x[:, :min(C, 3)] = square[:, None]
    return x


def test_np1_full_int16_range():
    x = rail_to_rail(500, common.NC, 1)
    assert np.array_equal(np1.decode(np1.encode(x)), x)


def test_reference_decoder_reads_np1_streams(chunk):
    assert np.array_equal(reference.decode(np1.encode(chunk)), chunk)


def test_np1_decoder_reads_reference_streams(chunk):
    x = chunk[:1500]
    assert np.array_equal(np1.decode(reference.encode(x)), x)


def test_np1_uses_the_slot_structure(chunk):
    """The multichannel stage must remove the common signal that the per-channel model cannot predict."""
    assert len(np1.encode(chunk)) < 0.9 * len(perchannel.encode(chunk))


@pytest.mark.parametrize("C", [1, 7, 64])
def test_perchannel_roundtrip(C):
    rng = np.random.default_rng(C)
    x = np.cumsum(rng.integers(-40, 41, (4000, C)), axis=0).astype(np.int16)
    b = muxpred.encode(x)
    assert np.array_equal(muxpred.decode(b), x)
    assert np.array_equal(muxpred.decode(b, nthreads=3), x)


def test_perchannel_full_int16_range():
    x = rail_to_rail(1000, 5, 2)
    assert np.array_equal(muxpred.decode(muxpred.encode(x)), x)


def test_decode_dispatches_on_format(chunk):
    assert np.array_equal(muxpred.decode(muxpred.encode(chunk, "np1")), chunk)
    with pytest.raises(ValueError):
        muxpred.decode(b"XX\x01" + bytes(40))


def test_np1_rejects_wrong_channel_count():
    with pytest.raises(ValueError):
        np1.encode(np.zeros((100, 383), np.int16))


def test_wide_residuals_are_coded_efficiently():
    """Residuals much wider than the range coder's alphabet must not be coded as escapes: white noise with a
    standard deviation of 200 has an entropy of about 9.7 bits per sample, a ratio of about 1.65."""
    rng = np.random.default_rng(3)
    x = np.round(rng.normal(0, 200, (6000, 8))).astype(np.int16)
    b = muxpred.encode(x)
    assert np.array_equal(muxpred.decode(b), x)
    assert x.nbytes / len(b) > 1.55


def test_np1_wide_residuals(chunk):
    x = (chunk.astype(np.int32) * 40).astype(np.int16)
    b = np1.encode(x)
    assert np.array_equal(np1.decode(b), x)
    assert np.array_equal(reference.decode(b), x)


@pytest.mark.parametrize("layout", [None, "np1"])
def test_common_step_is_removed(chunk, layout):
    """Values stored at a coarser step than one (here 4, with a different offset per channel and one constant
    channel) must cost about as much as the unscaled values."""
    x = chunk[:3000].astype(np.int32)
    y = x * 4 + (np.arange(x.shape[1]) % 4)
    y[:, 5] = 77
    y = y.astype(np.int16)
    b = muxpred.encode(y, layout)
    assert np.array_equal(muxpred.decode(b), y)
    assert len(b) < 1.05 * len(muxpred.encode(chunk[:3000], layout))


def test_perchannel_predicts_steep_lowpass_signals():
    """Noise low-passed by a steep filter, as LFP is before downsampling, has order-16 LPC coefficients up to about
    10 in magnitude. With the coefficients clipped to the int16 range (magnitude 8 in Q12), the ratio is about 1.3."""
    rng = np.random.default_rng(4)
    n = np.arange(-50, 51)
    h = 0.3 * np.sinc(0.3 * n) * np.hamming(101)
    w = rng.normal(0, 1, (5100, 4))
    y = np.stack([np.convolve(w[:, c], h, mode="valid") for c in range(4)], axis=1)
    x = np.ascontiguousarray(np.round(y * 1300 / y.std()).astype(np.int16))
    b = muxpred.encode(x)
    assert np.array_equal(muxpred.decode(b), x)
    assert x.nbytes / len(b) > 2.4
