# muxpred

Lossless compression of multichannel extracellular recordings (int16, time × channels) by linear prediction and adaptive range coding, with a model of how a Neuropixels 1.0 probe samples its channels.

A Neuropixels 1.0 probe converts its 384 channels with 32 ADCs. In every 33 µs sample period, each ADC samples 12 AP-band channels one after another and then one LF-band channel, so the period has 13 slots, about 2.6 µs apart (SpikeGLX and probeinterface document the same order). Noise that is common to many channels (reference noise, amplifier noise) is therefore sampled at 12 slightly different times by the AP-band channels of different slots, and neighboring sites share part of their noise. muxpred's Neuropixels 1.0 model predicts each sample from its own channel's past and from samples of neighboring channels and of the previous ADC slot that a decoder has already reconstructed. On the two IBL recordings below, this made the compressed data 5.6% smaller than with muxpred's per-channel model.

On the AP band of two IBL Neuropixels 1.0 recordings (DANDI 000409, 60 one-second chunks of 384 channels) in the benchmark of [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression), on one thread of an Apple M1 Pro:

| Codec | Compression ratio | Encode (MB/s) | Decode (MB/s) |
|---|---|---|---|
| pcodec level 8, channel-major¹ | 3.49 | 144 | 773 |
| WavPack level 3, lossless | 3.46 | 51 | 75 |
| muxpred, per-channel model | 3.55 | 33 | 71 |
| **muxpred, Neuropixels 1.0 model** | **3.76** | **17** | **87** |

The ratio is the total size of the chunks divided by their total compressed size, and the speeds are the total size divided by the total time.

¹ The pcodec times include the transposes to and from channel-major order.

Results on more recordings are on the [benchmark page](https://rly.github.io/ephys-lossless-compression/), and the benchmark harness is in [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression).

This is preliminary work from December 2026. It has been tested on macOS on Apple silicon and on Linux with gcc on arm64 and on x86-64 (the latter emulated, so its speed has not been measured), and a stream encoded on any of these decodes to the same values on the others. The format may change, and no decoder other than this one has been written from the format's description.

muxpred and the code and text of this repository were written with Claude Opus 5.5 (Anthropic), an AI model, under the direction of Ryan Ly.

## How it works

Each chunk (for example one second of all channels) is compressed on its own.

0. **Common step.** If every value of a channel equals r + g·q for some step g > 1 (for example data stored in units smaller than the converter's step), the channel is divided by g before prediction, and g and r are stored in the chunk header.
1. **Per-channel prediction.** Each channel is predicted from its previous 16 samples with integer coefficients (12 fractional bits) fitted to the chunk by least squares. The coefficients of the per-channel model can reach a magnitude of 4096, because smooth signals such as downsampled LFP need coefficients above 10. In the Neuropixels 1.0 model they are limited to the int16 range, a magnitude of 8.
2. **Multichannel prediction (Neuropixels 1.0 model only).** The residual of step 1 is predicted again from residuals that a decoder already has: the mean residual of the previous ADC slot at the same sample, the residuals of channels within two probe rows at the same sample (only those decoded earlier, slot by slot) and at the previous three samples, and the channel's own residuals at the previous three samples. The weights (8 fractional bits) are fitted to the chunk by least squares, separately for every channel.
3. **Entropy coding.** Each channel's final residuals are zigzag-mapped and coded with an adaptive range coder. Its counts start from a discretized Gaussian whose width is stored in one byte per channel, so the coder is efficient from the first sample. For channels whose residuals are wide (a robust standard deviation of 8 or more), the lowest k bits of each residual, which are close to uniformly distributed, are stored raw, and only the remaining high part is range coded, with k chosen so that the high part has a width between 4 and 8. Values beyond the 191 most common are coded with an escape symbol followed by the value in 32 bits.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/muxpred-slots-dark.png"><img src="docs/muxpred-slots.png" alt="The first 48 sites of a Neuropixels 1.0 probe colored by the time slot in which each is converted, next to the 13 slots of one 33 µs sample period (12 for AP-band channels and one for an LF-band channel)." width="800"></picture>

The order in which the first 48 sites of a Neuropixels 1.0 probe are converted. Each of the 32 ADCs converts 12 AP-band channels one after another in every sample period, followed by one LF-band channel, so the two channels of a probe row share a slot and the order restarts every 12 rows. Step 2 uses this order to predict from channels converted in the previous slot.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/muxpred-stages-dark.png"><img src="docs/muxpred-stages.png" alt="Residuals of 8 neighboring channels over 5 ms and histograms of the residuals of all 384 channels over one second, after step 1 and after step 2, with the order-0 entropy of the samples and of each residual." width="800"></picture>

Residuals of 8 neighboring channels over 5 ms, and histograms of the values of all 384 channels over one second of an IBL Neuropixels 1.0 AP-band recording (DANDI 000409), after step 1 and after step 2. The outline in each histogram shows the values before that step. The order-0 entropy is 5.04 bits per sample for the samples, 4.52 after step 1 and 4.29 after step 2, and after range coding this second is stored in 4.32 bits per sample. The figures are made from the benchmark page of [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression) by its `scripts/readme_figures.py`.

The coefficients, weights, widths, numbers of raw low bits and per-channel stream lengths are stored at the start of each chunk, compressed with pcodec. All bytes count toward the ratios above.

Prediction arithmetic is integer and identical in the encoder and decoder. The fast Neuropixels 1.0 path computes in int32 with wraparound, so the round trip is exact for any int16 input. For 10-bit data no intermediate value wraps, and the fast path produces and accepts the same streams as the slower reference implementation in `muxpred.reference`, which computes in int64.

The decoder of the Neuropixels 1.0 model processes the 16 channels that share a position within a 24-channel group together, which the compiler vectorizes, and decodes four channel streams at a time to overlap the range decoder's dependency chains. The range decoder can split the channels across threads.

## Contents

- `c/npxfast.c`: least-squares statistics, the encoder's residuals, and the vectorized decoder of the Neuropixels 1.0 model.
- `c/npxpred.c`: the reference int64 predictor and decoders (also the per-channel model's predictor and decoder).
- `c/rc.c`: the adaptive range coder and the multithreaded decoder.
- `python/muxpred/`: `np1` (the Neuropixels 1.0 model), `perchannel` (the per-channel model for any channel count), `reference`, and `encode` and `decode` functions that choose between them.
- `scripts/bench_segments.py`: compresses one-second chunks of `.npy` segments, checks every round trip, and reports ratio and speed.

## Build and use

```bash
./build.sh
pip install -e .
pytest tests
```

```python
import muxpred
buf = muxpred.encode(chunk, layout="np1")   # chunk: int16, shape (T, 384), Neuropixels 1.0 channel order
assert (muxpred.decode(buf) == chunk).all()
buf = muxpred.encode(chunk)                  # per-channel model, any number of channels
```

## Limitations

- **The multichannel model is specific to Neuropixels 1.0.** It assumes 384 channels in the probe's channel order and its ADC multiplexing (channel c in slot (c mod 24) // 2), and data of other shapes get the per-channel model only. In the benchmark of [ephys-lossless-compression](https://github.com/rly/ephys-lossless-compression) it also raised the ratio of a Neuropixels Ultra recording, whose converters are multiplexed in the same way (3.89 compared with 3.77 per channel), and of a Neuropixels 2.0 recording, whose converters are multiplexed differently (3.68 compared with 3.49). Generalizing the multichannel stage (to Neuropixels 2.0, to Intan headstages, or to neighbors learned from the data) is future work.
- **Encoding is slow.** The least-squares fits run in Python with numpy for each chunk.
- **Decoding is slower than Blosc2 or pcodec.** The adaptive range decoder is the bottleneck.
- **Untested on Windows and on native x86-64 hardware.** On arm64, the range decoder's symbol search uses NEON intrinsics, and elsewhere it uses a scalar search that gives the same results. On Apple silicon the scalar search decodes about 8% more slowly on one thread and as fast on four.
- **Grids that are not a common step are not detected.** Data whose values lie on a scaled grid that does not divide all values exactly (such as Allen Institute LF-band files) compress better with pcodec.
- **Experimental format.** The stream format may change and has no version field beyond its 3-byte tag.

## Tests

`tests/test_roundtrip.py` checks exact round trips on synthetic Neuropixels-like data and on full-scale int16 data (including residuals beyond the int16 range, which exercise the escape codes), decoding with several threads, that the fast and reference implementations decode each other's streams, that the multichannel model compresses data with a shared slot-sampled signal better than the per-channel model, that wide residuals are coded at close to their entropy, that a common step is removed, and that a steeply low-passed signal, whose predictor needs coefficients above 8, is predicted well. Each check was confirmed to fail when the code it covers was broken: stage-2 weights set to zero, a changed fixed-point scale in the fast path only, the escape code's high 16 bits dropped, no raw low bits, the low bits unpacked in the wrong order, the common step left in place, and the per-channel coefficients clipped to the int16 range.

## License

BSD 3-Clause.
