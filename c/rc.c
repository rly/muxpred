/* Adaptive order-0 range coding of integer residuals, one independent stream per channel.

   Each residual is zigzag-mapped to u >= 0. Values u < K-1 are coded as symbol u with an adaptive frequency table;
   larger values are coded as the escape symbol K-1 followed by u - (K-1) in two uniform 16-bit pieces. With
   nctx > 1, one table per context is kept, the context being the size of |e[t-1]| + |e[t-2]| bucketed by fixed
   thresholds. Each channel's table starts from init[c] (K counts, for example a discretized Gaussian the encoder
   chose from one stored width per channel) and adapts as symbols are coded, adding `inc` per symbol and halving
   all counts when the total would exceed 2^16.

   The range coder is Subbotin's carryless coder with 32-bit low and range. */
#include <stdint.h>
#include <string.h>

#define K 192
#define LIMIT (1u << 16)
#define TOP (1u << 24)
#define BOT (1u << 16)
#define MAXCTX 4

typedef struct { uint32_t f[K]; uint32_t tot; } model_t;

static void model_init(model_t *m, const uint32_t *init) {
  m->tot = 0;
  for (int i = 0; i < K; ++i) { m->f[i] = init[i] ? init[i] : 1; m->tot += m->f[i]; }
}
static void model_update(model_t *m, int s, uint32_t inc) {
  m->f[s] += inc; m->tot += inc;
  if (m->tot > LIMIT - inc) {
    m->tot = 0;
    for (int i = 0; i < K; ++i) { m->f[i] = (m->f[i] + 1) >> 1; m->tot += m->f[i]; }
  }
}

typedef struct { uint32_t low, range; uint8_t *p; uint8_t *end; } enc_t;
static void enc_put(enc_t *e, uint32_t cum, uint32_t freq, uint32_t tot) {
  e->range /= tot; e->low += cum * e->range; e->range *= freq;
  while ((e->low ^ (e->low + e->range)) < TOP || (e->range < BOT && ((e->range = -e->low & (BOT - 1)), 1))) {
    if (e->p < e->end) *e->p = (uint8_t) (e->low >> 24);
    e->p++; e->low <<= 8; e->range <<= 8;
  }
}
static void enc_flush(enc_t *e) {
  for (int i = 0; i < 4; ++i) { if (e->p < e->end) *e->p = (uint8_t) (e->low >> 24); e->p++; e->low <<= 8; }
}

typedef struct { uint32_t low, range, code; const uint8_t *p, *end; } dec_t;
static uint8_t dec_byte(dec_t *d) { return d->p < d->end ? *d->p++ : 0; }
static void dec_init(dec_t *d, const uint8_t *p, const uint8_t *end) {
  d->low = 0; d->range = 0xFFFFFFFFu; d->code = 0; d->p = p; d->end = end;
  for (int i = 0; i < 4; ++i) d->code = (d->code << 8) | dec_byte(d);
}
static uint32_t dec_freq(dec_t *d, uint32_t tot) { d->range /= tot; uint32_t v = (d->code - d->low) / d->range; return v < tot ? v : tot - 1; }
static void dec_take(dec_t *d, uint32_t cum, uint32_t freq) {
  d->low += cum * d->range; d->range *= freq;
  while ((d->low ^ (d->low + d->range)) < TOP || (d->range < BOT && ((d->range = -d->low & (BOT - 1)), 1))) {
    d->code = (d->code << 8) | dec_byte(d); d->low <<= 8; d->range <<= 8;
  }
}

static int ctx_of(int64_t a, int64_t b, int nctx) {
  if (nctx <= 1) return 0;
  int64_t s = (a < 0 ? -a : a) + (b < 0 ? -b : b);
  int c = s < 4 ? 0 : s < 9 ? 1 : s < 18 ? 2 : 3;
  return c < nctx ? c : nctx - 1;
}

/* e: (C, T) channel-major. Writes the channel streams back to back into out; lens[c] receives each length.
   Returns the total length, or -1 if out is too small. */
int64_t rc_encode(const int64_t *e, int32_t C, int64_t T, int nctx, const uint32_t *init, uint32_t inc,
                  uint8_t *out, int64_t cap, int64_t *lens) {
  uint8_t *p = out, *end = out + cap;
  model_t m[MAXCTX];
  for (int32_t c = 0; c < C; ++c) {
    for (int i = 0; i < MAXCTX; ++i) model_init(&m[i], init + (int64_t) c * K);
    enc_t en = {0, 0xFFFFFFFFu, p, end};
    const int64_t *x = e + (int64_t) c * T;
    for (int64_t t = 0; t < T; ++t) {
      int k = ctx_of(t > 0 ? x[t - 1] : 0, t > 1 ? x[t - 2] : 0, nctx);
      uint64_t u = ((uint64_t) x[t] << 1) ^ (uint64_t) (x[t] >> 63);
      int s = u < K - 1 ? (int) u : K - 1;
      uint32_t cum = 0;
      for (int i = 0; i < s; ++i) cum += m[k].f[i];
      enc_put(&en, cum, m[k].f[s], m[k].tot);
      model_update(&m[k], s, inc);
      if (s == K - 1) {
        uint64_t v = u - (K - 1);
        enc_put(&en, (uint32_t) (v & 0xFFFF), 1, 1u << 16);
        enc_put(&en, (uint32_t) ((v >> 16) & 0xFFFF), 1, 1u << 16);
      }
    }
    enc_flush(&en);
    if (en.p > end) return -1;
    lens[c] = en.p - p;
    p = en.p;
  }
  return p - out;
}

void rc_decode(const uint8_t *in, const int64_t *lens, int32_t C, int64_t T, int nctx, const uint32_t *init,
               uint32_t inc, int64_t *e) {
  const uint8_t *p = in;
  model_t m[MAXCTX];
  for (int32_t c = 0; c < C; ++c) {
    for (int i = 0; i < MAXCTX; ++i) model_init(&m[i], init + (int64_t) c * K);
    dec_t d;
    dec_init(&d, p, p + lens[c]);
    int64_t *x = e + (int64_t) c * T;
    for (int64_t t = 0; t < T; ++t) {
      int k = ctx_of(t > 0 ? x[t - 1] : 0, t > 1 ? x[t - 2] : 0, nctx);
      uint32_t v = dec_freq(&d, m[k].tot);
      int s = 0; uint32_t cum = 0;
      while (cum + m[k].f[s] <= v) { cum += m[k].f[s]; ++s; }
      dec_take(&d, cum, m[k].f[s]);
      model_update(&m[k], s, inc);
      uint64_t u = (uint64_t) s;
      if (s == K - 1) {
        uint32_t lo = dec_freq(&d, 1u << 16); dec_take(&d, lo, 1);
        uint32_t hi = dec_freq(&d, 1u << 16); dec_take(&d, hi, 1);
        u = (K - 1) + ((uint64_t) hi << 16 | lo);
      }
      x[t] = (int64_t) (u >> 1) ^ -(int64_t) (u & 1);
    }
    p += lens[c];
  }
}


/* Context-adaptive variant. The context of e[c][t] is the activity
     a = |e[c][t-1]| + |e[c][t-2]| + |e[c-1][t]| + |e[c-2][t]|
   (channels are coded in index order, so channels c-1 and c-2 are fully known to the decoder), compared with the
   channel's width: context k is the number of thresholds thr[j] (ratio in Q4) with a * 128 >= thr[j] * sig_q[c]
   (sig_q is the width in Q3). Each (channel, context) table starts from init[(c * nctx + k) * K]. */
static int ctx2(const int64_t *e, int32_t c, int64_t T, int64_t t, int nctx, const int32_t *thr, int64_t sq) {
  const int64_t *x = e + (int64_t) c * T;
  int64_t a = 0;
  if (t > 0) a += x[t - 1] < 0 ? -x[t - 1] : x[t - 1];
  if (t > 1) a += x[t - 2] < 0 ? -x[t - 2] : x[t - 2];
  for (int d = 1; d <= 2; ++d) if (c - d >= 0) { int64_t v = e[(int64_t) (c - d) * T + t]; a += v < 0 ? -v : v; }
  int k = 0;
  for (int j = 0; j < nctx - 1; ++j) if (a * 128 >= (int64_t) thr[j] * sq) k = j + 1;
  return k;
}

#define MAXCTX2 8
int64_t rc2_encode(const int64_t *e, int32_t C, int64_t T, int nctx, const int32_t *thr, const int64_t *sig_q,
                   const uint32_t *init, uint32_t inc, uint8_t *out, int64_t cap, int64_t *lens) {
  uint8_t *p = out, *end = out + cap;
  model_t m[MAXCTX2];
  for (int32_t c = 0; c < C; ++c) {
    for (int i = 0; i < nctx; ++i) model_init(&m[i], init + ((int64_t) c * nctx + i) * K);
    enc_t en = {0, 0xFFFFFFFFu, p, end};
    const int64_t *x = e + (int64_t) c * T;
    for (int64_t t = 0; t < T; ++t) {
      int k = ctx2(e, c, T, t, nctx, thr, sig_q[c]);
      uint64_t u = ((uint64_t) x[t] << 1) ^ (uint64_t) (x[t] >> 63);
      int s = u < K - 1 ? (int) u : K - 1;
      uint32_t cum = 0;
      for (int i = 0; i < s; ++i) cum += m[k].f[i];
      enc_put(&en, cum, m[k].f[s], m[k].tot);
      model_update(&m[k], s, inc);
      if (s == K - 1) {
        uint64_t v = u - (K - 1);
        enc_put(&en, (uint32_t) (v & 0xFFFF), 1, 1u << 16);
        enc_put(&en, (uint32_t) ((v >> 16) & 0xFFFF), 1, 1u << 16);
      }
    }
    enc_flush(&en);
    if (en.p > end) return -1;
    lens[c] = en.p - p;
    p = en.p;
  }
  return p - out;
}

void rc2_decode(const uint8_t *in, const int64_t *lens, int32_t C, int64_t T, int nctx, const int32_t *thr,
                const int64_t *sig_q, const uint32_t *init, uint32_t inc, int64_t *e) {
  const uint8_t *p = in;
  model_t m[MAXCTX2];
  for (int32_t c = 0; c < C; ++c) {
    for (int i = 0; i < nctx; ++i) model_init(&m[i], init + ((int64_t) c * nctx + i) * K);
    dec_t d;
    dec_init(&d, p, p + lens[c]);
    int64_t *x = e + (int64_t) c * T;
    for (int64_t t = 0; t < T; ++t) {
      int k = ctx2(e, c, T, t, nctx, thr, sig_q[c]);
      uint32_t v = dec_freq(&d, m[k].tot);
      int s = 0; uint32_t cum = 0;
      while (cum + m[k].f[s] <= v) { cum += m[k].f[s]; ++s; }
      dec_take(&d, cum, m[k].f[s]);
      model_update(&m[k], s, inc);
      uint64_t u = (uint64_t) s;
      if (s == K - 1) {
        uint32_t lo = dec_freq(&d, 1u << 16); dec_take(&d, lo, 1);
        uint32_t hi = dec_freq(&d, 1u << 16); dec_take(&d, hi, 1);
        u = (K - 1) + ((uint64_t) hi << 16 | lo);
      }
      x[t] = (int64_t) (u >> 1) ^ -(int64_t) (u & 1);
    }
    p += lens[c];
  }
}


/* Decoding of the rc_encode format (nctx = 1) into int32 (C, T), four channel streams at a time so that their
   independent dependency chains overlap, with channels split across nthreads threads. */
#include <pthread.h>
#include <stdlib.h>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

/* Symbol search. On arm64, inclusive prefix sums of the first 16 counts are computed with NEON, the symbol being the
   number of prefix sums <= v, and a linear search continues from symbol 16 when all 16 are <= v. On other
   architectures, a linear search runs from symbol 0. Every count is at least 1, so the prefix sums increase strictly
   and both searches find the same symbol. */
static inline int32_t dec_sym(dec_t *d, model_t *m, uint32_t inc) {
  uint32_t v = dec_freq(d, m->tot);
#if defined(__ARM_NEON) && defined(__aarch64__)
  const uint32x4_t z = vdupq_n_u32(0), vv = vdupq_n_u32(v);
  uint32x4_t carry = z, cnt = z, pre[4];
  for (int i = 0; i < 4; ++i) {
    uint32x4_t a = vld1q_u32(m->f + 4 * i);
    a = vaddq_u32(a, vextq_u32(z, a, 3));
    a = vaddq_u32(a, vextq_u32(z, a, 2));
    a = vaddq_u32(a, carry);
    pre[i] = a;
    carry = vdupq_laneq_u32(a, 3);
    cnt = vsubq_u32(cnt, vcleq_u32(a, vv));
  }
  int s = (int) vaddvq_u32(cnt);
  uint32_t P[16];
  for (int i = 0; i < 4; ++i) vst1q_u32(P + 4 * i, pre[i]);
  uint32_t cum = s > 0 ? P[s - 1] : 0;
  if (s == 16) while (cum + m->f[s] <= v) { cum += m->f[s]; ++s; }
#else
  int s = 0; uint32_t cum = 0;
  while (cum + m->f[s] <= v) { cum += m->f[s]; ++s; }
#endif
  dec_take(d, cum, m->f[s]);
  model_update(m, s, inc);
  uint64_t u = (uint64_t) s;
  if (s == K - 1) {
    uint32_t lo = dec_freq(d, 1u << 16); dec_take(d, lo, 1);
    uint32_t hi = dec_freq(d, 1u << 16); dec_take(d, hi, 1);
    u = (K - 1) + ((uint64_t) hi << 16 | lo);
  }
  return (int32_t) ((int64_t) (u >> 1) ^ -(int64_t) (u & 1));
}

typedef struct {
  const uint8_t *in; const int64_t *start, *lens; int32_t c0, c1; int64_t T; const uint32_t *init; uint32_t inc;
  int32_t *e;
} rcjob_t;

static void *rc_job(void *arg) {
  rcjob_t *j = (rcjob_t *) arg;
  int32_t c = j->c0;
  for (; c + 4 <= j->c1; c += 4) {
    model_t m[4]; dec_t d[4]; int32_t *x[4];
    for (int g = 0; g < 4; ++g) {
      model_init(&m[g], j->init + (int64_t) (c + g) * K);
      dec_init(&d[g], j->in + j->start[c + g], j->in + j->start[c + g] + j->lens[c + g]);
      x[g] = j->e + (int64_t) (c + g) * j->T;
    }
    for (int64_t t = 0; t < j->T; ++t) {
      x[0][t] = dec_sym(&d[0], &m[0], j->inc);
      x[1][t] = dec_sym(&d[1], &m[1], j->inc);
      x[2][t] = dec_sym(&d[2], &m[2], j->inc);
      x[3][t] = dec_sym(&d[3], &m[3], j->inc);
    }
  }
  for (; c < j->c1; ++c) {
    model_t m; dec_t d;
    model_init(&m, j->init + (int64_t) c * K);
    dec_init(&d, j->in + j->start[c], j->in + j->start[c] + j->lens[c]);
    for (int64_t t = 0; t < j->T; ++t) j->e[(int64_t) c * j->T + t] = dec_sym(&d, &m, j->inc);
  }
  return NULL;
}

void rc_decode_fast(const uint8_t *in, const int64_t *lens, int32_t C, int64_t T, const uint32_t *init,
                    uint32_t inc, int32_t *e, int32_t nthreads) {
  int64_t *start = malloc(sizeof(int64_t) * (C + 1));
  start[0] = 0;
  for (int32_t c = 0; c < C; ++c) start[c + 1] = start[c] + lens[c];
  if (nthreads < 1) nthreads = 1;
  rcjob_t *jobs = malloc(sizeof(rcjob_t) * nthreads);
  pthread_t *th = malloc(sizeof(pthread_t) * nthreads);
  int32_t per = ((C + nthreads - 1) / nthreads + 3) / 4 * 4;
  for (int i = 0; i < nthreads; ++i) {
    int32_t c0 = i * per < C ? i * per : C, c1 = (i + 1) * per < C ? (i + 1) * per : C;
    jobs[i] = (rcjob_t) {in, start, lens, c0, c1, T, init, inc, e};
  }
  for (int i = 1; i < nthreads; ++i) pthread_create(&th[i], NULL, rc_job, &jobs[i]);
  rc_job(&jobs[0]);
  for (int i = 1; i < nthreads; ++i) pthread_join(th[i], NULL);
  free(th); free(jobs); free(start);
}
