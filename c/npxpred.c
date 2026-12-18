/* Lossless predictor for chunks of shape (T, C), int16, time-major, one sample and one channel at a time. The
   per-channel model uses stage 1 alone (npx_residuals, and npx_decode with all gains 0) for any C, and
   muxpred.reference decodes the Neuropixels 1.0 model with npx_decode2, below, to check the fast kernels in npxfast.c.

   Stage 1: per-channel linear prediction of order P with integer coefficients in Q`q`:
            r[t,c] = x[t,c] - ((sum_k coef[c,k] * x[t-1-k,c] + 2^(q-1)) >> q), with x before the chunk taken as 0.
   Stage 2: common mode from the previous ADC slot, which a decoder has already reconstructed:
            m[t,s] = (sum of r[t,c] over channels c in slot s-1 + n/2) / n (floor), and for slot 0 the same over slot
            11 at t-1 (0 at t = 0); e[t,c] = r[t,c] - ((gain[c] * m[t,slot(c)] + 2^(gq-1)) >> gq).
   All arithmetic is in int64 with arithmetic right shifts, so the decoder reproduces it exactly. */
#include <stdint.h>
#include <stdlib.h>

static int64_t slot_mean(const int64_t *row, const int32_t *chans, int n) {
  int64_t s = 0;
  for (int i = 0; i < n; ++i) s += row[chans[i]];
  /* floor division with rounding to nearest, ties up */
  int64_t num = 2 * s + n, den = 2 * (int64_t) n;
  return num >= 0 ? num / den : -((-num + den - 1) / den);
}

/* Encoder: x (T, C) int16 -> r (T, C) and m (T, C) (the common-mode estimate applied to each channel). */
void npx_residuals(const int16_t *x, int64_t T, int32_t C, const int64_t *coef, int32_t P, int32_t q,
                   const int32_t *slot_chans, const int32_t *slot_n, int32_t nslots, int64_t *r, int64_t *m) {
  for (int64_t t = 0; t < T; ++t) {
    for (int32_t c = 0; c < C; ++c) {
      int64_t acc = 0;
      for (int32_t k = 0; k < P; ++k) {
        int64_t tt = t - 1 - k;
        if (tt >= 0) acc += coef[c * P + k] * x[tt * C + c];
      }
      r[t * C + c] = x[t * C + c] - ((acc + (1LL << (q - 1))) >> q);
    }
  }
  int32_t maxn = 0;
  for (int s = 0; s < nslots; ++s) if (slot_n[s] > maxn) maxn = slot_n[s];
  for (int64_t t = 0; t < T; ++t) {
    int32_t off = 0;
    for (int s = 0; s < nslots; ++s) {
      int64_t est = 0;
      if (s > 0) {
        int32_t poff = off - slot_n[s - 1];
        est = slot_mean(r + t * C, slot_chans + poff, slot_n[s - 1]);
      } else if (t > 0) {
        int32_t poff = 0;
        for (int k = 0; k < nslots - 1; ++k) poff += slot_n[k];
        est = slot_mean(r + (t - 1) * C, slot_chans + poff, slot_n[nslots - 1]);
      }
      for (int i = 0; i < slot_n[s]; ++i) m[t * C + slot_chans[off + i]] = est;
      off += slot_n[s];
    }
  }
}

/* Decoder: e (T, C) -> x (T, C) int16, undoing stage 2 then stage 1 one sample at a time. */
void npx_decode(const int64_t *e, int64_t T, int32_t C, const int64_t *coef, int32_t P, int32_t q,
                const int64_t *gain, int32_t gq, const int32_t *slot_chans, const int32_t *slot_n, int32_t nslots,
                int16_t *x, int64_t *r) {
  int32_t last_off = 0;
  for (int k = 0; k < nslots - 1; ++k) last_off += slot_n[k];
  for (int64_t t = 0; t < T; ++t) {
    int32_t off = 0;
    for (int s = 0; s < nslots; ++s) {
      int64_t est = 0;
      if (s > 0) est = slot_mean(r + t * C, slot_chans + off - slot_n[s - 1], slot_n[s - 1]);
      else if (t > 0) est = slot_mean(r + (t - 1) * C, slot_chans + last_off, slot_n[nslots - 1]);
      for (int i = 0; i < slot_n[s]; ++i) {
        int32_t c = slot_chans[off + i];
        int64_t rv = e[t * C + c] + ((gain[c] * est + (1LL << (gq - 1))) >> gq);
        r[t * C + c] = rv;
        int64_t acc = 0;
        for (int32_t k = 0; k < P; ++k) {
          int64_t tt = t - 1 - k;
          if (tt >= 0) acc += coef[c * P + k] * x[tt * C + c];
        }
        x[t * C + c] = (int16_t) (rv + ((acc + (1LL << (q - 1))) >> q));
      }
      off += slot_n[s];
    }
  }
}

/* Decoder with a multichannel second stage. For channel c, the stage-2 prediction is
     p2 = (wm[c] * m[t,slot(c)] + sum_j w[j] * r[t - lag[j], ch[j]] + 2^(q2-1)) >> q2
   over taps j in tap_off[c] .. tap_off[c+1]-1, where a tap with lag 0 refers to a channel decoded earlier at the
   same sample (slot by slot, ascending channel index within a slot), and r before the chunk is 0.
   Then r[t,c] = e[t,c] + p2 and x[t,c] = r[t,c] + LPC prediction. */
void npx_decode2(const int64_t *e, int64_t T, int32_t C, const int64_t *coef, int32_t P, int32_t q,
                 const int64_t *wm, const int32_t *tap_off, const int32_t *tap_ch, const int32_t *tap_lag,
                 const int64_t *tap_w, int32_t q2, const int32_t *slot_chans, const int32_t *slot_n, int32_t nslots,
                 int16_t *x, int64_t *r) {
  int32_t last_off = 0;
  for (int k = 0; k < nslots - 1; ++k) last_off += slot_n[k];
  for (int64_t t = 0; t < T; ++t) {
    int32_t off = 0;
    for (int s = 0; s < nslots; ++s) {
      int64_t est = 0;
      if (s > 0) est = slot_mean(r + t * C, slot_chans + off - slot_n[s - 1], slot_n[s - 1]);
      else if (t > 0) est = slot_mean(r + (t - 1) * C, slot_chans + last_off, slot_n[nslots - 1]);
      for (int i = 0; i < slot_n[s]; ++i) {
        int32_t c = slot_chans[off + i];
        int64_t acc2 = wm[c] * est;
        for (int32_t j = tap_off[c]; j < tap_off[c + 1]; ++j) {
          int64_t tt = t - tap_lag[j];
          if (tt >= 0) acc2 += tap_w[j] * r[tt * C + tap_ch[j]];
        }
        int64_t rv = e[t * C + c] + ((acc2 + (1LL << (q2 - 1))) >> q2);
        r[t * C + c] = rv;
        int64_t acc = 0;
        for (int32_t k = 0; k < P; ++k) {
          int64_t tt = t - 1 - k;
          if (tt >= 0) acc += coef[c * P + k] * x[tt * C + c];
        }
        x[t * C + c] = (int16_t) (rv + ((acc + (1LL << (q - 1))) >> q));
      }
      off += slot_n[s];
    }
  }
}
