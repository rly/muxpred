/* Fast kernels for the multichannel Neuropixels 1.0 codec (384 channels, 16 blocks of 24 channels).

   Encoder statistics for the least-squares fits, the encoder's stage-2 residual, and a decoder that works on the
   block-transposed layout (T, 24, 16): element [t][k][b] is channel 24 b + k. In that layout the 16 channels that
   share a position k in their block are contiguous, and the channel at offset o from channel 24 b + k is
   [(k + o) mod 24][b + floor((k + o) / 24)], so every neighbor tap is a contiguous run of 16 values. Lanes b = -1
   and b = 16 are kept at zero, which makes taps that point past either end of the probe contribute nothing.

   All prediction arithmetic (sums of products, rounding shifts, residuals) is done modulo 2^32 on int32 values,
   identically in the encoder and the decoder, so the round trip is exact for any int16 input. For 10-bit data no
   intermediate value leaves the int32 range. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NK 24
#define NB 16
#define LANES 18

/* Wrapping int32 helpers: multiply-add and arithmetic shift on the two's-complement value. */
static inline int32_t wmul(int32_t a, int32_t b) { return (int32_t) ((uint32_t) a * (uint32_t) b); }
static inline int32_t wadd(int32_t a, int32_t b) { return (int32_t) ((uint32_t) a + (uint32_t) b); }
static inline int32_t wsub(int32_t a, int32_t b) { return (int32_t) ((uint32_t) a - (uint32_t) b); }

static inline int64_t round_mean(int64_t s, int64_t n) {
  int64_t num = 2 * s + n, den = 2 * n;
  return num >= 0 ? num / den : -((-num + den - 1) / den);
}

/* Stage-1 normal-equation statistics, per channel c (out arrays (C, P)):
     D[c][j] = sum_{t=P}^{T-1} x[t-1][c] x[t-1-j][c],   B[c][j] = sum_{t=P}^{T-1} x[t][c] x[t-1-j][c]. */
void npx_lpc_stats(const int16_t *x, int64_t T, int32_t C, int32_t P, int64_t *D, int64_t *B) {
  enum { CB = 32 };
  int64_t d[64][CB], bb[64][CB];
  for (int32_t c0 = 0; c0 < C; c0 += CB) {
    int32_t n = C - c0 < CB ? C - c0 : CB;
    memset(d, 0, sizeof d);
    memset(bb, 0, sizeof bb);
    for (int64_t t = P; t < T; ++t) {
      const int16_t *x0 = x + t * C + c0, *x1 = x + (t - 1) * C + c0;
      for (int32_t j = 0; j < P; ++j) {
        const int16_t *xj = x + (t - 1 - j) * C + c0;
        for (int32_t i = 0; i < CB; ++i) {
          int32_t v = i < n ? xj[i] : 0;
          d[j][i] += (int32_t) (i < n ? x1[i] : 0) * v;
          bb[j][i] += (int32_t) (i < n ? x0[i] : 0) * v;
        }
      }
    }
    for (int32_t i = 0; i < n; ++i)
      for (int32_t j = 0; j < P; ++j) { D[(c0 + i) * P + j] = d[j][i]; B[(c0 + i) * P + j] = bb[j][i]; }
  }
}

/* Stage-2 normal-equation statistics. rp is (T + 2 h, C + 2 w) doubles holding the stage-1 residual r at rows
   h.., columns w.., zero elsewhere (h >= L, w >= 2 R); mp is (T, C) doubles holding each channel's slot mean.
   Out, per channel c:
     XC[c][o][d + L] = sum_u r[u][c] r[u + d][c + o]          o = 0 .. 2R,  d = -L .. L
     MC[c][o + R][l] = sum_u m[u][c] r[u - l][c + o]          o = -R .. R,  l = 0 .. L
     MM[c]           = sum_u m[u][c]^2                                                  */
void npx_s2_stats(const double *rp, int32_t h, int32_t w, const double *mp, int64_t T, int32_t C, int32_t R,
                  int32_t L, double *XC, double *MC, double *MM) {
  enum { CB = 16 };
  int32_t W = C + 2 * w, NO = 2 * R + 1, ND = 2 * L + 1, NL = L + 1;
  double *xc = calloc((size_t) (2 * R + 1) * ND * CB, sizeof(double));
  double *mc = calloc((size_t) NO * NL * CB, sizeof(double));
  double mm[CB];
  for (int32_t c0 = 0; c0 < C; c0 += CB) {
    int32_t n = C - c0 < CB ? C - c0 : CB;
    memset(xc, 0, sizeof(double) * (2 * R + 1) * ND * CB);
    memset(mc, 0, sizeof(double) * NO * NL * CB);
    memset(mm, 0, sizeof mm);
    for (int64_t u = 0; u < T; ++u) {
      const double *ru = rp + (u + h) * W + w + c0;
      const double *mu = mp + u * C + c0;
      for (int32_t o = 0; o <= 2 * R; ++o)
        for (int32_t d = -L; d <= L; ++d) {
          const double *rv = rp + (u + h + d) * W + w + c0 + o;
          double *a = xc + ((size_t) o * ND + d + L) * CB;
          for (int32_t i = 0; i < CB; ++i) a[i] += ru[i] * rv[i];
        }
      for (int32_t o = -R; o <= R; ++o)
        for (int32_t l = 0; l <= L; ++l) {
          const double *rv = rp + (u + h - l) * W + w + c0 + o;
          double *a = mc + ((size_t) (o + R) * NL + l) * CB;
          for (int32_t i = 0; i < CB; ++i) a[i] += (i < n ? mu[i] : 0.0) * rv[i];
        }
      for (int32_t i = 0; i < n; ++i) mm[i] += mu[i] * mu[i];
    }
    for (int32_t i = 0; i < n; ++i) {
      int32_t c = c0 + i;
      for (int32_t o = 0; o <= 2 * R; ++o)
        for (int32_t d = 0; d < ND; ++d) XC[((size_t) c * (2 * R + 1) + o) * ND + d] = xc[((size_t) o * ND + d) * CB + i];
      for (int32_t o = 0; o < NO; ++o)
        for (int32_t l = 0; l < NL; ++l) MC[((size_t) c * NO + o) * NL + l] = mc[((size_t) o * NL + l) * CB + i];
      MM[c] = mm[i];
    }
  }
  free(xc);
  free(mc);
}

/* Encoder stage 1 (modulo 2^32): r[t][c] = x[t][c] - ((sum_k coef[c][k] x[t-1-k][c] + 2^(q-1)) >> q), x before the
   chunk taken as 0, and m[t][c] = the slot mean (rounded mean of the previous slot's r at t, or of slot 11 at t - 1
   for slot 0, 0 at t = 0). x, r, m are (T, C) in channel order; slot(c) = (c mod 24) / 2. */
void npx_s1_resid(const int16_t *x, int64_t T, int32_t C, const int32_t *coef, int32_t P, int32_t q, int32_t *r,
                  int32_t *m) {
  const int32_t h1 = 1 << (q - 1);
  for (int64_t t = 0; t < T; ++t)
    for (int32_t c = 0; c < C; ++c) {
      int32_t acc = 0;
      for (int32_t k = 0; k < P && k < t; ++k) acc = wadd(acc, wmul(coef[c * P + k], x[(t - 1 - k) * C + c]));
      r[t * C + c] = wsub(x[t * C + c], wadd(acc, h1) >> q);
    }
  int32_t nb = C / NK;
  for (int64_t t = 0; t < T; ++t)
    for (int32_t s = 0; s < 12; ++s) {
      int32_t est = 0;
      if (s > 0 || t > 0) {
        const int32_t *row = r + (s > 0 ? t : t - 1) * C;
        int32_t k0 = s > 0 ? 2 * s - 2 : 22;
        int64_t sum = 0;
        for (int32_t b = 0; b < nb; ++b) sum += (int64_t) row[b * NK + k0] + row[b * NK + k0 + 1];
        est = (int32_t) round_mean(sum, 2 * nb);
      }
      for (int32_t b = 0; b < nb; ++b) { m[t * C + b * NK + 2 * s] = est; m[t * C + b * NK + 2 * s + 1] = est; }
    }
}

/* Encoder stage 2 (modulo 2^32): e[t][c] = r[t][c] - ((wm[c] m[t][c] + sum_j w[j] r[t - lag[j]][ch[j]] + 2^(q2-1))
   >> q2), with r before the chunk taken as 0. r, m, e are (T, C). */
void npx_s2_resid(const int32_t *r, const int32_t *m, int64_t T, int32_t C, const int32_t *wm,
                  const int32_t *tap_off, const int32_t *tap_ch, const int32_t *tap_lag, const int32_t *tap_w,
                  int32_t q2, int32_t *e) {
  const int32_t h2 = 1 << (q2 - 1);
  for (int64_t t = 0; t < T; ++t)
    for (int32_t c = 0; c < C; ++c) {
      int32_t acc = wmul(wm[c], m[t * C + c]);
      for (int32_t j = tap_off[c]; j < tap_off[c + 1]; ++j) {
        int64_t tt = t - tap_lag[j];
        if (tt >= 0) acc = wadd(acc, wmul(tap_w[j], r[tt * C + tap_ch[j]]));
      }
      e[t * C + c] = wsub(r[t * C + c], wadd(acc, h2) >> q2);
    }
}

/* Decoder on the block-transposed layout.
   e     (T, 24, 16) int32 stage-2 residuals
   coef  (24, P, 16) int32 stage-1 coefficients (Q q)
   wm    (24, 16) int32 slot-mean weights (Q q2)
   ntap  (24) number of taps for position k; tap_k, tap_db, tap_lag (24, J): tap j of position k reads the residual
         at position tap_k, block offset tap_db (-1, 0, 1), lag tap_lag; tw (24, J, 16) int32 weights (Q q2), zero
         where the neighbor lies outside the probe
   x     (T, 24, 16) int16 output.
   Decoding order at each sample: ADC slot s = 0..11 (positions 2 s and 2 s + 1), position 2 s before 2 s + 1. The
   slot mean for slot s is the rounded mean of the 32 residuals of slot s - 1 at t (slot 11 at t - 1 for s = 0). */
void npx_decode3(const int32_t *e, int64_t T, const int32_t *coef, int32_t P, int32_t q, const int32_t *wm,
                 const int32_t *ntap, const int32_t *tap_k, const int32_t *tap_db, const int32_t *tap_lag,
                 const int32_t *tw, int32_t J, int32_t q2, int16_t *x) {
  uint32_t R[4][NK][LANES];
  memset(R, 0, sizeof R);
  const uint32_t h1 = 1u << (q - 1), h2 = 1u << (q2 - 1);
  for (int64_t t = 0; t < T; ++t) {
    uint32_t (*Rt)[LANES] = R[t & 3];
    for (int32_t s = 0; s < 12; ++s) {
      uint32_t est = 0;
      if (s > 0 || t > 0) {
        uint32_t (*Rs)[LANES] = s > 0 ? Rt : R[(t - 1) & 3];
        int32_t k0 = s > 0 ? 2 * s - 2 : 22;
        int64_t sum = 0;
        for (int32_t b = 0; b < NB; ++b) sum += (int64_t) (int32_t) Rs[k0][1 + b] + (int32_t) Rs[k0 + 1][1 + b];
        est = (uint32_t) round_mean(sum, 2 * NB);
      }
      for (int32_t k = 2 * s; k < 2 * s + 2; ++k) {
        uint32_t acc[NB];
        const uint32_t *wmk = (const uint32_t *) wm + k * NB;
        for (int32_t b = 0; b < NB; ++b) acc[b] = wmk[b] * est + h2;
        for (int32_t j = 0; j < ntap[k]; ++j) {
          int32_t i = k * J + j;
          const uint32_t *src = &R[(t - tap_lag[i]) & 3][tap_k[i]][1 + tap_db[i]];
          const uint32_t *w = (const uint32_t *) tw + (int64_t) i * NB;
          for (int32_t b = 0; b < NB; ++b) acc[b] += w[b] * src[b];
        }
        const uint32_t *ek = (const uint32_t *) e + (t * NK + k) * NB;
        uint32_t rv[NB];
        for (int32_t b = 0; b < NB; ++b) {
          rv[b] = ek[b] + (uint32_t) ((int32_t) acc[b] >> q2);
          Rt[k][1 + b] = rv[b];
        }
        uint32_t a1[NB];
        for (int32_t b = 0; b < NB; ++b) a1[b] = h1;
        int32_t imax = t < P ? (int32_t) t : P;
        const uint32_t *ck = (const uint32_t *) coef + (int64_t) k * P * NB;
        for (int32_t i = 0; i < imax; ++i) {
          const int16_t *xp = x + ((t - 1 - i) * NK + k) * NB;
          const uint32_t *ci = ck + i * NB;
          for (int32_t b = 0; b < NB; ++b) a1[b] += ci[b] * (uint32_t) (int32_t) xp[b];
        }
        int16_t *xo = x + (t * NK + k) * NB;
        for (int32_t b = 0; b < NB; ++b) xo[b] = (int16_t) (rv[b] + (uint32_t) ((int32_t) a1[b] >> q));
      }
    }
  }
}
