/* mfcc_june.c: June's mfcc.c (EDLKeyWordFinal/Firmware/Features, 11-30) with the bugs fixed.
 *
 * Her design is kept: int16 samples, int16 DHT with packed SIMD butterflies (shadd16/smlad),
 * one halving per stage, radix-2 DIT DHT-512, folded DCT.
 * Every change is marked "FIX n" with the reason. Summary:
 *   FIX 1  a_pkhtb/a_pkhbt used A,B in the signature but a,b in the body (did not compile)
 *   FIX 2  apply_hamming: wp/fwd/rev never defined; lanes packed in swapped order;
 *          window is now the 480-sample periodic Hamming the model was trained on, zero padded to 512
 *   FIX 3  dht_stages01: the first butterfly (L = 2) was missing, output was a/2, b/2 ...
 *   FIX 4  twiddle index: angle 2*pi*j/L is table entry k = j*512/L, stored at [2k] and [2k+1]
 *          (code used k instead of 2k, and a step of 2^(7-s) instead of 2^(8-s))
 *   FIX 5  twiddle scale: Q14 twiddles and a >>16 gave t/4 next to a full-size e.
 *          Now Q15 twiddles, >>16 gives t/2, and e is halved first, so out = (e + t)/2 like the
 *          trivial butterflies (saturating add)
 *   FIX 6  names: dht_stages2/3 called, dht_stage2/3 defined; duplicate "int32_t e" in stage 7
 *   FIX 7  pruned stages 7 and 8 removed: bins 3..80 only reach 2,500 Hz at 16 kHz, the mel bank needs
 *          bins MEL_KMIN..MEL_KMAX (to 6,854 Hz) AND the mirror bins 512-k for the Hartley power
 *   FIX 8  power: x[k]^2 is not the power of a Hartley bin. P[k] = (H[k]^2 + H[512-k]^2) / 2
 *          (kept in 32 bits)
 *   FIX 9  mel filterbank: b++ inside the for loop, int16/uint32 type mix; tables were missing
 *   FIX 10 log2 replaced by PCEN (what the model is trained on), alpha 0.75; integer: E and M in Q24, isqrt64
 *   FIX 11 DCT: DC term was sum >> 14 with no cosine weight; tables were missing (generated now)
 */
#include <stdint.h>
#include <string.h>
#include <math.h>
#if defined(__ARM_FEATURE_DSP)
#include <arm_acle.h>
#define __smulbb(a, b) __smlabb((a), (b), 0)   /* GCC's arm_acle.h has only the accumulate forms */
#define __smultt(a, b) __smlatt((a), (b), 0)
#else
#include "arm_emul.h"
#endif
#include "mfcc_june.h"
#include "mfcc_tables.h"

/* window output is x*w >> 15 (one bit more than >> 16), so power is 4x: E_SCALE undoes it */
#define E_SCALE 0.25

/* FIX 1 */
static inline uint32_t __pkhtb(uint32_t a, uint32_t b, uint32_t shift) { return (a & 0xFFFF0000u) | ((b >> shift) & 0x0000FFFFu); }
static inline uint32_t __pkhbt(uint32_t a, uint32_t b, uint32_t shift) { return (a & 0x0000FFFFu) | ((b << shift) & 0xFFFF0000u); }

/* FIX 5: butterfly out = (e + t)/2 with t_eff = t/2 coming from Q15 twiddles >> 16 */
static inline uint32_t bf_add(uint32_t e, uint32_t t_half) { return __qadd16(__shadd16(e, 0), t_half); }
static inline uint32_t bf_sub(uint32_t e, uint32_t t_half) { return __qsub16(__shadd16(e, 0), t_half); }

/* ?????? 1. Hamming window ????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????? */
/* FIX 2: full 480-entry table, x[n] * w[n] (Q15 x Q15 >> 15), zero pad 480..511 */
static void apply_hamming(int16_t *restrict x)
{
    uint32_t *xw = (uint32_t *)x;
    const uint32_t *wp = (const uint32_t *)ham_window;
    for (uint32_t n = 0; n < MFCC_FRAME_LEN / 2; n++) {
        uint32_t f = xw[n];
        uint32_t w = wp[n];
        int32_t f0 = __smulbb(f, w);              /* x[2n]   * w[2n]   */
        int32_t f1 = __smultt(f, w);              /* x[2n+1] * w[2n+1] */
        /* >> 15 keeps one more bit through the DHT; |x*w| >> 15 <= 32767 because w <= 32767, so no overflow */
        f1 = f1 << 1;
        xw[n] = __pkhtb((uint32_t)f1, (uint32_t)f0, 15);  /* [x1w1 | x0w0] >> 15 */
    }
    memset(&x[MFCC_FRAME_LEN], 0, (MFCC_FFT_N - MFCC_FRAME_LEN) * sizeof(int16_t));
}

/* ?????? 2a. bit reversal (June's loop, unchanged) ????????????????????????????????????????????????????????????????????? */
static void dht_bit_reverse(int16_t *restrict x)
{
    uint32_t a = 1;
    for (uint32_t i = MFCC_FFT_N / 2; i != 1; i = __rbit(i) >> 23) {
        int16_t tmp = x[a];
        x[a] = x[i];
        x[i] = tmp;
        a = ++i;
    }
}

/* ?????? 2b. stages L = 2 and L = 4 ?????????????????????????????????????????????????????????????????????????????????????????????????????????????????? */
/* FIX 3: do the L = 2 butterfly inside each word first (shasx + ror), then L = 4 across words */
static void dht_stages01(int16_t *restrict x)
{
    uint32_t *xw = (uint32_t *)x;
    for (uint32_t g = 0; g < MFCC_FFT_N / 4; g++) {
        uint32_t ab = __ror(__shasx(xw[2 * g], xw[2 * g]), 16);         /* [(a-b)/2 | (a+b)/2] */
        uint32_t cd = __ror(__shasx(xw[2 * g + 1], xw[2 * g + 1]), 16); /* [(c-d)/2 | (c+d)/2] */
        xw[2 * g]     = __shadd16(ab, cd);   /* [out1 | out0] */
        xw[2 * g + 1] = __shsub16(ab, cd);   /* [out3 | out2] */
    }
}

/* ?????? 2c. stage L = 8 (June's hand-packed version) ???????????????????????????????????????????????????????????? */
static void dht_stage2(int16_t *restrict x)
{
    uint32_t *xw = (uint32_t *)x;
    const uint32_t tw_p = dht_twiddle[128];   /* FIX 4: k = 64 -> [128], [129] (was [64], [65]) */
    const uint32_t tw_n = dht_twiddle[129];

    for (uint32_t g = 0; g < 64; g++) {
        uint32_t *gp = &xw[4 * g];
        uint32_t w0 = gp[0], w1 = gp[1], w2 = gp[2], w3 = gp[3];

        uint32_t e02 = __pkhbt(w0, w1,16);          /* [h2|h0] */
        uint32_t o02 = __pkhbt(w2, w3,16);          /* [h6|h4] */
        uint32_t s02 = __shadd16(e02, o02);      /* [out2|out0] */
        uint32_t d02 = __shsub16(e02, o02);      /* [out6|out4] */

        uint32_t pair = __pkhtb(w3, w2,16);         /* [h7|h5] */
        int32_t tj = __smlad(pair, tw_p, 0);
        int32_t tm = __smlad(pair, tw_n, 0);
        uint32_t tmj = __pkhtb((uint32_t)tm, (uint32_t)tj,16);
        uint32_t e31 = __pkhtb(w1, w0,16);          /* [h3|h1] */

        uint32_t out31 = bf_add(e31, tmj);       /* FIX 5 */
        uint32_t out75 = bf_sub(e31, tmj);

        gp[0] = __pkhbt(s02, out31,16);             /* [out1|out0] */
        gp[1] = __pkhtb(out31, s02,16);             /* [out3|out2] */
        gp[2] = __pkhbt(d02, out75,16);             /* [out5|out4] */
        gp[3] = __pkhtb(out75, d02,16);             /* [out7|out6] */
    }
}

/* ?????? 2d. stage L = 16 (June's hand-packed version) ????????????????????????????????????????????????????????? */
static void dht_stage3(int16_t *restrict x)
{
    uint32_t *xw = (uint32_t *)x;
    for (uint32_t g = 0; g < 32; g++) {
        uint32_t *gp = &xw[8 * g];
        uint32_t w0 = gp[0], w1 = gp[1], w2 = gp[2], w3 = gp[3];
        uint32_t w4 = gp[4], w5 = gp[5], w6 = gp[6], w7 = gp[7];

        uint32_t e04 = __pkhbt(w0, w2,16);          /* [h4 |h0] */
        uint32_t o04 = __pkhbt(w4, w6,16);          /* [h12|h8] */
        uint32_t s04 = __shadd16(e04, o04);      /* [out4 |out0] */
        uint32_t d04 = __shsub16(e04, o04);      /* [out12|out8] */

        {   /* j = 1, k = 32 -> [64], [65]  (FIX 4, was [32], [33]) */
            uint32_t pair = __pkhtb(w7, w4,16);     /* [h15|h9] */
            int32_t tj = __smlad(pair, dht_twiddle[64], 0);
            int32_t tm = __smlad(pair, dht_twiddle[65], 0);
            uint32_t tmj = __pkhtb((uint32_t)tm, (uint32_t)tj,16);
            uint32_t e71 = __pkhtb(w3, w0,16);      /* [h7|h1] */
            uint32_t out71 = bf_add(e71, tmj);   /* [out7 |out1] */
            uint32_t out159 = bf_sub(e71, tmj);  /* [out15|out9] */
            gp[0] = __pkhbt(s04, out71,16);
            gp[4] = __pkhbt(d04, out159,16);
            w0 = out71;
            w4 = out159;
        }
        {   /* j = 2, k = 64 -> [128], [129]  (FIX 4, was [64], [65]) */
            uint32_t pair = __pkhbt(w5, w7,16);     /* [h14|h10] */
            int32_t tj = __smlad(pair, dht_twiddle[128], 0);
            int32_t tm = __smlad(pair, dht_twiddle[129], 0);
            uint32_t tmj = __pkhtb((uint32_t)tm, (uint32_t)tj,16);
            uint32_t e62 = __pkhbt(w1, w3,16);      /* [h6|h2] */
            uint32_t out62 = bf_add(e62, tmj);   /* [out6 |out2 ] */
            uint32_t out1410 = bf_sub(e62, tmj); /* [out14|out10] */
            gp[3] = __pkhtb(w0, out62,16);          /* [out7 |out6 ] */
            gp[7] = __pkhtb(w4, out1410,16);        /* [out15|out14] */
            w3 = out62;
            w7 = out1410;
        }
        {   /* j = 3, k = 96 -> [192], [193]  (FIX 4, was [96], [97]) */
            uint32_t pair = __pkhtb(w6, w5,16);     /* [h13|h11] */
            int32_t tj = __smlad(pair, dht_twiddle[192], 0);
            int32_t tm = __smlad(pair, dht_twiddle[193], 0);
            uint32_t tmj = __pkhtb((uint32_t)tm, (uint32_t)tj,16);
            uint32_t e53 = __pkhtb(w2, w1,16);      /* [h5|h3] */
            uint32_t out53 = bf_add(e53, tmj);   /* [out5 |out3 ] */
            uint32_t out1311 = bf_sub(e53, tmj); /* [out13|out11] */
            gp[1] = __pkhbt(w3, out53,16);          /* [out3 |out2 ] */
            gp[2] = __pkhtb(out53, s04,16);         /* [out5 |out4 ] */
            gp[5] = __pkhbt(w7, out1311,16);        /* [out11|out10] */
            gp[6] = __pkhtb(out1311, d04,16);       /* [out13|out12] */
        }
    }
}

/* ?????? 2e. stages L = 32 .. 512 (June's generic loop, now also used for the last two stages, FIX 7) ?????? */
static void dht_stages4to8(int16_t *restrict x)
{
    for (uint32_t s = 4; s <= 8; s++) {
        uint32_t L = 1u << (s + 1);
        uint32_t half = L >> 1;
        uint32_t qtr = L >> 2;
        uint32_t tw_step = 1u << (8 - s);        /* FIX 4: k = j * 512 / L (was 1 << (7 - s)) */
        uint32_t n_grp = MFCC_FFT_N >> (s + 1);

        for (uint32_t g = 0; g < n_grp; g++) {
            uint32_t i_e = g * L;
            uint32_t i_o = i_e + half;
            {
                int32_t e = x[i_e], o = x[i_o];
                x[i_e] = (int16_t)((e + o) >> 1);
                x[i_o] = (int16_t)((e - o) >> 1);
            }
            for (uint32_t j = 1; j < qtr; j++) {
                uint32_t k = j * tw_step;
                uint32_t ej = i_e + j, em = i_e + half - j;
                uint32_t oj = i_o + j, om = i_o + half - j;

                uint32_t pair = __pkhbt((uint32_t)(uint16_t)x[oj], (uint32_t)(uint16_t)x[om],16);   /* [o_m|o_j] */
                int32_t tj = __smlad(pair, dht_twiddle[2 * k], 0);
                int32_t tm = __smlad(pair, dht_twiddle[2 * k + 1], 0);
                uint32_t tmj = __pkhtb((uint32_t)tm, (uint32_t)tj,16);
                uint32_t e_pair = __pkhbt((uint32_t)(uint16_t)x[ej], (uint32_t)(uint16_t)x[em],16); /* [e_m|e_j] */

                uint32_t sum = bf_add(e_pair, tmj);   /* FIX 5 */
                uint32_t diff = bf_sub(e_pair, tmj);
                x[ej] = (int16_t)(sum & 0xFFFF);
                x[em] = (int16_t)(sum >> 16);
                x[oj] = (int16_t)(diff & 0xFFFF);
                x[om] = (int16_t)(diff >> 16);
            }
            {
                int32_t e = x[i_e + qtr], o = x[i_o + qtr];
                x[i_e + qtr] = (int16_t)((e + o) >> 1);
                x[i_o + qtr] = (int16_t)((e - o) >> 1);
            }
        }
    }
}

static void dht_512(int16_t *restrict x)    /* FIX 6: names match */
{
    dht_bit_reverse(x);
    dht_stages01(x);
    dht_stage2(x);
    dht_stage3(x);
    dht_stages4to8(x);
}

/* ?????? 3. Hartley power (FIX 8) ???????????????????????????????????????????????????????????????????????????????????????????????????????????????????????? */
static void hartley_power(const int16_t *restrict H, uint32_t *restrict P)
{
    /* power of Hartley bin k needs BOTH H[k] and its mirror H[512-k], kept in 32 bits */
    for (uint32_t k = MEL_KMIN; k <= MEL_KMAX; k++) {
        int32_t a = H[k], b = H[MFCC_FFT_N - k];
        P[k - MEL_KMIN] = ((uint32_t)(a * a) + (uint32_t)(b * b)) >> 1;
    }
}

/* floor(sqrt(x)) of a 32-bit number bit by bit, and the remainder x - root^2 */
static inline uint32_t isqrt32_rem(uint32_t x, uint32_t *rem)
{
    uint32_t r = 0, bit = 1u << 30;
    while (bit) {
        if (x >= r + bit) { x -= r + bit; r = (r >> 1) + bit; }
        else r >>= 1;
        bit >>= 2;
    }
    *rem = x;
    return r;
}

/* integer square root of a 64-bit number, floor(sqrt(x)), with 32-bit math (Zimmermann's two-step square root):
 * shift x up by an even k so its top 2 bits are not both 0, take the root of the top 32 bits, get the low 16 bits of
 * the root with one 32-bit divide, correct by at most 1, shift back by k/2. Same result as bit by bit on 64 bits
 * (tested on 53.8 M values, 0 differ), about 7 times fewer CPU cycles on the chip's PCEN. */
static uint32_t isqrt64(uint64_t x)
{
    if (x == 0) return 0;
    int k = __builtin_clzll(x) & ~1;
    x <<= k;
    uint32_t hi = (uint32_t)(x >> 32), a1 = (uint32_t)(x >> 16) & 0xFFFFu, a0 = (uint32_t)x & 0xFFFFu;
    uint32_t r1, s1 = isqrt32_rem(hi, &r1);          /* s1 in [2^15, 2^16), r1 <= 2 s1 */
    uint32_t n2 = (r1 << 15) | (a1 >> 1);            /* (r1 * 2^16 + a1) / 2 fits in 32 bits */
    uint32_t q = n2 / s1;                            /* = (r1 * 2^16 + a1) / (2 s1) */
    uint32_t u = 2 * (n2 - q * s1) + (a1 & 1);       /* remainder of that divide */
    uint64_t s = ((uint64_t)s1 << 16) + q;
    int64_t r = ((int64_t)u << 16) + a0 - (int64_t)q * q;
    if (r < 0) s--;
    return (uint32_t)(s >> (k / 2));
}

/* (a * b) >> 32 without a 128-bit product, a < 2^63 */
static inline uint64_t mul_hi(uint64_t a, uint32_t b)
{
    return (a >> 32) * b + (((a & 0xFFFFFFFFu) * b) >> 32);
}

/* ---- 4. mel filterbank (FIX 9) ---- */
/* raw mel energy: sum P[k] * w, 32-bit P times Q15 weights, unsigned 64-bit accumulator */
static void mel_filterbank(const uint32_t *restrict P, uint64_t *restrict E)
{
    for (uint32_t b = 0; b < MFCC_BANDS; b++) {
        const uint32_t *p = &P[mel_bin0[b] - MEL_KMIN];
        uint64_t acc = 0;
        for (uint32_t j = mel_off[b]; j < mel_off[b + 1]; j++)
            acc += (uint64_t)(*p++) * mel_w[j];
        E[b] = acc;
    }
}

/* raw energy -> E in Q24 (real E * 2^24), with the exact mel gain table and the frame's gain * 4^-s.
 * melg_q[b] = mel_gain[b] * E_SCALE * 2^56 (fits in 32 bits), filled once. */
static uint32_t melg_q[MFCC_BANDS];
static int melg_ready;

static void energy_q24(const uint64_t *acc, float gain, int s, uint64_t *E)
{
    if (!melg_ready) {
        for (uint32_t b = 0; b < MFCC_BANDS; b++)
            melg_q[b] = (uint32_t)((double)mel_gain[b] * E_SCALE * 72057594037927936.0 + 0.5);
        melg_ready = 1;
    }
    int e;
    float f = frexpf(gain, &e);                        /* gain = f * 2^e, f in [0.5, 1) */
    uint64_t gm64 = (uint64_t)(f * 4294967296.0f);
    uint32_t gm = gm64 > 0xFFFFFFFFu ? 0xFFFFFFFFu : (uint32_t)gm64;
    int sh = e - 2 * s - 11;                           /* acc is shifted up 11 bits first for precision */
    for (uint32_t b = 0; b < MFCC_BANDS; b++) {
        uint64_t v = mul_hi(mul_hi(acc[b] << 11, melg_q[b]), gm);
        if (sh >= 0) v = (v > (UINT64_MAX >> 1 >> sh)) ? (UINT64_MAX >> 1) : (v << sh);
        else v = (-sh >= 64) ? 0 : (v >> -sh);
        E[b] = v;
    }
}

/* ---- 5. PCEN, streaming (FIX 10, option B), integer ---- */
/* y = (E / (eps + M)^0.75 + 10)^0.25 - 10^0.25, M[t] = (1 - s) M[t-1] + s E[t], all integer.
 * E and M are Q24 (uint64). M^0.75 = sqrt(M) * sqrt(sqrt(M)), y^0.25 = sqrt(sqrt(y)), with isqrt64.
 * Output Q10 int16. */
static void pcen_frame(mfcc_state_t *st, const uint64_t *E, int16_t *out)
{
    const int32_t d4_q20 = 1864661;   /* round(10^0.25 * 2^20) */
    if (!st->started) {
        for (uint32_t b = 0; b < MFCC_BANDS; b++) st->M[b] = E[b];
        st->started = 1;
    }
    for (uint32_t b = 0; b < MFCC_BANDS; b++) {
        uint64_t M = mul_hi(st->M[b], 4018021486u) + mul_hi(E[b], 276945808u);  /* 0.9355 M + 0.0645 E */
        st->M[b] = M;
        uint64_t m2 = isqrt64(M);                 /* M^0.5  * 2^12 */
        uint64_t m4 = isqrt64(m2 << 16);          /* M^0.25 * 2^14 */
        uint64_t m75 = m2 * m4;                   /* M^0.75 * 2^26 */
        if (m75 == 0) m75 = 1;
        /* y in Q16 = E * 2^18 / m75; shift E up as far as it fits, then finish the shift on the quotient */
        uint64_t e = E[b];
        const int up = 18;
        int s1 = up;
        while (s1 > 0 && (e >> (63 - s1)) != 0) s1--;
        uint64_t y = (e << s1) / m75;
        y = (up - s1 >= 40) ? ((uint64_t)1 << 39) : (y << (up - s1));
        if (y > ((uint64_t)1 << 39)) y = (uint64_t)1 << 39;
        y += (uint64_t)10 << 16;                  /* + 10 */
        uint32_t r2 = isqrt64(y << 24);           /* y^0.5  * 2^20 */
        uint32_t r4 = isqrt64((uint64_t)r2 << 20);/* y^0.25 * 2^20 */
        int32_t q = ((int32_t)r4 - d4_q20 + 512) >> 10;    /* Q10, rounded */
        out[b] = (int16_t)(q > 32767 ? 32767 : q);
    }
}

/* ?????? 6. DCT-II 40 -> 13 (June's two-level fold, FIX 11) ?????????????????????????????????????????? */
static void dct_40to13(const int16_t *restrict pc, int16_t *restrict ceps)
{
    uint32_t u_packed[10], v_packed[10];
    int32_t dc_acc = 0;
    const uint32_t *pw = (const uint32_t *)pc;

    for (uint32_t n = 0; n < 10; n++) {
        uint32_t fwd = pw[n];
        uint32_t rev = __ror(pw[19 - n], 16);
        u_packed[n] = __shadd16(fwd, rev);
        v_packed[n] = __shsub16(fwd, rev);
        dc_acc = __smlad(u_packed[n], dct_dc, dc_acc);   /* FIX 11: weight 2*D0 */
    }
    ceps[0] = (int16_t)(dc_acc >> 14);

    uint32_t uu_packed[5], uv_packed[5];
    for (uint32_t n = 0; n < 5; n++) {
        uint32_t uf = u_packed[n];
        uint32_t ur = __ror(u_packed[9 - n], 16);
        uu_packed[n] = __shadd16(uf, ur);
        uv_packed[n] = __shsub16(uf, ur);
    }
    for (uint32_t r = 0; r < 3; r++) {
        int32_t acc = 0;
        for (uint32_t p = 0; p < 5; p++) acc = __smlad(uu_packed[p], dct_ee_cos[r][p], acc);
        ceps[4 * (r + 1)] = (int16_t)(acc >> 14);
    }
    for (uint32_t r = 0; r < 3; r++) {
        int32_t acc = 0;
        for (uint32_t p = 0; p < 5; p++) acc = __smlad(uv_packed[p], dct_eo_cos[r][p], acc);
        ceps[2 * (2 * r + 1)] = (int16_t)(acc >> 14);
    }
    for (uint32_t r = 0; r < 6; r += 3) {
        int32_t a0 = 0, a1 = 0, a2 = 0;
        for (uint32_t p = 0; p < 10; p++) {
            uint32_t v = v_packed[p];
            a0 = __smlad(v, dct_odd_cos[r + 0][p], a0);
            a1 = __smlad(v, dct_odd_cos[r + 1][p], a1);
            a2 = __smlad(v, dct_odd_cos[r + 2][p], a2);
        }
        ceps[2 * (r + 0) + 1] = (int16_t)(a0 >> 14);
        ceps[2 * (r + 1) + 1] = (int16_t)(a1 >> 14);
        ceps[2 * (r + 2) + 1] = (int16_t)(a2 >> 14);
    }
}

/* ?????? top level ????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????? */
static void mfcc_frame_energy(const int16_t *samples480, uint64_t *E40)
{
    int16_t frame[MFCC_FFT_N] __attribute__((aligned(4)));
    uint32_t P[MEL_KMAX - MEL_KMIN + 1];
    memcpy(frame, samples480, MFCC_FRAME_LEN * sizeof(int16_t));
    apply_hamming(frame);
    dht_512(frame);
    hartley_power(frame, P);
    mel_filterbank(P, E40);
}

/* ??????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????
 *  FIX 12: CAUSAL GAIN (no 1 s buffer on the chip)
 *
 *  Normalizing a whole second first would need it in RAM (32 KB in + 32 KB out); the
 *  nRF52805 has 24 KB of RAM. Instead, the gain for second t comes from the loudness of second t-1:
 *    - while second t runs, mfcc_observe() adds up sum(x^2) and max|x| of the raw samples (8 + 4 bytes)
 *    - at the end of second t, mfcc_next_gain() turns them into the gain for second t+1:
 *        g    = min(0.1 / rms, 0.99 / peak)       (the same -20 dBFS rule as training, in full-scale units)
 *        gE   = g^2, applied to E as an integer multiply (energy_q24, can never clip),
 *      and rescales PCEN's M by gE_new / gE_old so the gain change is not seen as a sound.
 *    - mfcc_stream_frame_raw() uses block floating point: each raw frame is shifted left by s until its
 *      OWN peak reaches HEADROOM_PEAK (int16 DHT always near full scale, no clipping), and E is multiplied
 *      by gE / 4^s.
 *  Tested (test_causal.py, 300 real pairs): C vs exact float reference 2.8 % of feature std, 0 clipped samples.
 *  A first try that chose the shift from the previous second clipped 0.7 to 2.6 % of samples (26 to 37 % error).
 *  State: 40 x uint64 (M) + a few numbers, about 350 bytes. Frames 98 and 99 of each second (which run into
 *  the next second) are not used, so every second gives exactly 98 frames.
 * ?????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????? */
#ifndef HEADROOM_PEAK
#define HEADROOM_PEAK 32767      /* each frame's own peak is shifted up to full scale (tested best: 2.8 % vs 5.1 % at 16384) */
#endif

void mfcc_observe(mfcc_state_t *st, const int16_t *x, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) {
        int32_t v = x[i];
        st->ss += (int64_t)v * v;
        if (v < 0) v = -v;
        if (v > st->peak) st->peak = v;
    }
    st->nobs += n;
}

int mfcc_next_gain(mfcc_state_t *st)
{
    int ok = (st->ss > 0 && st->nobs > 0);
    if (ok) {
        float rms = sqrtf((float)st->ss / (float)st->nobs);       /* int16 units */
        float g = 0.1f * 32768.0f / rms;
        if ((float)st->peak * g > 0.99f * 32768.0f) g = 0.99f * 32768.0f / (float)st->peak;
        g *= 32767.0f / 32768.0f;                                 /* training: round(y * 32767) */
        float ge = g * g;        /* the int16 scaling is done per frame (block floating point), see below */
        if (st->started && st->gE > 0.0f) {
            float r = ge / st->gE;
            for (uint32_t b = 0; b < MFCC_BANDS; b++) st->M[b] = (uint64_t)((float)st->M[b] * r);
        }
        st->gE = ge;
        st->have_gain = 1;
    }
    st->ss = 0;
    st->peak = 0;
    st->nobs = 0;
    return ok;    /* 0: digital silence, the previous gain is kept */
}

/* CHIP API: one RAW 480-sample frame -> 13 coefficients (Q10). Needs a gain (have_gain) first. */
void mfcc_stream_frame_raw(mfcc_state_t *st, const int16_t *raw480, int16_t *ceps13)
{
    /* block floating point: shift THIS frame up until its own peak reaches HEADROOM_PEAK, so the int16 DHT
     * always works near full scale and can never clip; undo it exactly in E (power: 4^-s) */
    int32_t pk = 0;
    for (uint32_t i = 0; i < MFCC_FRAME_LEN; i++) {
        int32_t v = raw480[i] < 0 ? -raw480[i] : raw480[i];
        if (v > pk) pk = v;
    }
    int s = 0;
    if (pk > 0)
        while (s < 15 && (pk << (s + 1)) <= HEADROOM_PEAK) s++;
    int16_t x[MFCC_FRAME_LEN] __attribute__((aligned(4)));
    for (uint32_t i = 0; i < MFCC_FRAME_LEN; i++) {
        int32_t v = (int32_t)raw480[i] * (1 << s);
        x[i] = (int16_t)(v > 32767 ? 32767 : v);   /* only -32768 << 0 could exceed, and it maps to 32767 */
    }
    uint64_t A[MFCC_BANDS], E[MFCC_BANDS];
    int16_t pc[MFCC_BANDS] __attribute__((aligned(4)));
    mfcc_frame_energy(x, A);
    energy_q24(A, st->gE, s, E);               /* E = A * mel gain * gE / 4^s, Q24 */
    pcen_frame(st, E, pc);
    dct_40to13(pc, ceps13);
}

#ifndef __ARM_ARCH   /* PC only: makes the training features */
/* TRAINING (PC), causal version. prev may be NULL (no previous second in the data): then the clip's own
 * loudness stands in for the previous second and PCEN is warmed up on the clip itself.
 * With prev: gain from prev (its own gain also from prev, as a stand-in for the second before it),
 * stream prev (output thrown away), then stream cur with the gain from prev, exactly as the chip does.
 * Returns 0 if no gain could be set (digital silence). */
int mfcc_clip_causal(const int16_t *prev16000, const int16_t *cur16000, float feat[MFCC_FRAMES][MFCC_CEPS])
{
    mfcc_state_t st;
    memset(&st, 0, sizeof st);
    int16_t c[MFCC_CEPS];
    const int16_t *warm = prev16000 ? prev16000 : cur16000;
    mfcc_observe(&st, warm, MFCC_FS);
    mfcc_next_gain(&st);
    if (!st.have_gain) {                      /* silent prev: fall back to the clip itself */
        warm = cur16000;
        mfcc_observe(&st, warm, MFCC_FS);
        mfcc_next_gain(&st);
        if (!st.have_gain) return 0;
    }
    for (uint32_t t = 0; t < MFCC_FRAMES; t++) mfcc_stream_frame_raw(&st, &warm[t * MFCC_HOP], c);
    mfcc_observe(&st, warm, MFCC_FS);         /* end of the warm-up second: gain for cur */
    mfcc_next_gain(&st);
    for (uint32_t t = 0; t < MFCC_FRAMES; t++) {
        mfcc_stream_frame_raw(&st, &cur16000[t * MFCC_HOP], c);
        for (uint32_t i = 0; i < MFCC_CEPS; i++) feat[t][i] = (float)c[i] / 1024.0f;
    }
    return 1;
}
#endif
