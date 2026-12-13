/* mfcc_jaimin.c: June's mfcc.c (EDLKeyWordFinal/Firmware/Features, 11-30) with the bugs fixed.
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
 *          (kept in 32 bits; POWER_SHIFT = 16 reproduces her int16 ">>16" so both can be tested)
 *   FIX 9  mel filterbank: b++ inside the for loop, int16/uint32 type mix; tables were missing
 *   FIX 10 log2 replaced by PCEN (what the model is trained on), alpha 0.75 so only sqrtf is needed
 *   FIX 11 DCT: DC term was sum >> 14 with no cosine weight; tables were missing (generated now)
 */
#include <stdint.h>
#include <string.h>
#include <math.h>
#if defined(__ARM_FEATURE_DSP)
#include <arm_acle.h>
#else
#include "arm_emul.h"
#endif
#include "mfcc_jaimin.h"
#include "mfcc_tables.h"

#ifndef POWER_SHIFT
#define POWER_SHIFT 0
#endif
#ifndef WIN_SHIFT
#define WIN_SHIFT 15      /* 16 = June's original; 15 keeps one extra bit (bins 2x, power 4x) */
#endif
#define E_SCALE ((float)(1u << POWER_SHIFT) / (float)(1u << (2 * (16 - WIN_SHIFT))))

/* FIX 1 */
static inline uint32_t __pkhtb(uint32_t a, uint32_t b, uint32_t shift) { return (a & 0xFFFF0000u) | ((b >> shift) & 0x0000FFFFu); }
static inline uint32_t __pkhbt(uint32_t a, uint32_t b, uint32_t shift) { return (a & 0x0000FFFFu) | ((b << shift) & 0xFFFF0000u); }

/* FIX 5: butterfly out = (e + t)/2 with t_eff = t/2 coming from Q15 twiddles >> 16 */
static inline uint32_t bf_add(uint32_t e, uint32_t t_half) { return __qadd16(__shadd16(e, 0), t_half); }
static inline uint32_t bf_sub(uint32_t e, uint32_t t_half) { return __qsub16(__shadd16(e, 0), t_half); }

/* ?????? 1. Hamming window ????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????? */
/* FIX 2: full 480-entry table, x[n] * w[n] (Q15 x Q15 >> 16), zero pad 480..511 */
static void apply_hamming(int16_t *restrict x)
{
    uint32_t *xw = (uint32_t *)x;
    const uint32_t *wp = (const uint32_t *)ham_window;
    for (uint32_t n = 0; n < MFCC_FRAME_LEN / 2; n++) {
        uint32_t f = xw[n];
        uint32_t w = wp[n];
        int32_t f0 = __smulbb(f, w);              /* x[2n]   * w[2n]   */
        int32_t f1 = __smultt(f, w);              /* x[2n+1] * w[2n+1] */
#if WIN_SHIFT == 16
        xw[n] = __pkhtb((uint32_t)f1, (uint32_t)f0, 16);  /* [x1w1 | x0w0] >> 16 */
#else
        /* >> 15 keeps one more bit through the DHT; |x*w| >> 15 <= 32767 because w <= 32767, so no overflow */
        f1 = f1 << 1;
        xw[n] = __pkhtb((uint32_t)f1, (uint32_t)f0, 15);  /* [x1w1 | x0w0] >> 15 */
#endif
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
        uint32_t ab = __shsax(xw[2 * g], xw[2 * g]);         /* [(a-b)/2 | (a+b)/2] */
        uint32_t cd = __shsax(xw[2 * g + 1], xw[2 * g + 1]); /* [(c-d)/2 | (c+d)/2] */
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
static void hartley_power(const int16_t *restrict H, uint16_t *restrict P)
{
    const int16_t *src = &H[MEL_KMIN];
    const uint32_t count = MEL_KMAX - MEL_KMIN + 1;
    const uint32_t pairs = count >> 1;
    const uint32_t odd   = count & 1u;

    uint32_t i;
    for (i = 0; i < pairs; i++) {
        /* Load two adjacent int16_t as a packed word */
        uint32_t a = *((const uint32_t *)&src[2 * i]);

        /* Signed 16×16 multiply: bottom halfwords and top halfwords */
        int32_t rb = __smulbb(a, a);   /* H[k]   * H[k]   */
        int32_t rt = __smultt(a, a);   /* H[k+1] * H[k+1] */

        /* Pack two uint16_t results into one 32-bit word and store */
        *((uint32_t *)&P[2 * i]) = __pkhbt(rb, rt, 16);
    }

    /* Handle the last element if count is odd */
    if (odd) {
        uint32_t idx = 2 * pairs;
        int16_t h = src[idx];
        P[idx] = (uint16_t)(((uint32_t)(h * h)));
    }
}

static uint16_t sqrt_q31(int32_t x)
{
    union
    {
        int32_t fracval;
        float floatval;
    } tempconv;
    if (x <= 0) return 0;
    int32_t sbits1 = __clz(x) - 1;
    sbits1 &= ~1u;   /* make it even */
    x = x << sbits1;   /* normalize to 31-bit */
    int32_t half = x >> 1;
    // Fast math black magic (pulled from CMSIS-DSP fast math)
    /*Convert to float */
    float temp_float1 = x * 4.6566128731e-010f;
    /*Store as integer */
    tempconv.floatval = temp_float1;
    int32_t bits_val1 = tempconv.fracval;
    /* Subtract the shifted value from the magic number to give intial guess */
    bits_val1 = 0x5f3759df - (bits_val1 >> 1);  /* gives initial guess */
    /* Store as float */
    tempconv.fracval = bits_val1;
    temp_float1 = tempconv.floatval;
    /* Convert to integer format */
    uint32_t var1 = (uint32_t) (temp_float1 * 1073741824);

    /* 1st iteration */
    var1 = ((int32_t) ((int64_t) var1 * (0x30000000 -
                                     ((int32_t)
                                      ((((int32_t)
                                         (((int64_t) var1 * var1) >> 31)) *
                                        (int64_t) half) >> 31))) >> 31)) << 2;
    /* 2nd iteration */
    var1 = ((int32_t) ((int64_t) var1 * (0x30000000 -
                                     ((int32_t)
                                      ((((int32_t)
                                         (((int64_t) var1 * var1) >> 31)) *
                                        (int64_t) half) >> 31))) >> 31)) << 2;
    /* 3rd iteration */
    var1 = ((int32_t) ((int64_t) var1 * (0x30000000 -
                                     ((int32_t)
                                      ((((int32_t)
                                         (((int64_t) var1 * var1) >> 31)) *
                                        (int64_t) half) >> 31))) >> 31)) << 2;

    /* Multiply the inverse square root with the original value */
    var1 = ((int32_t) (((int64_t) x * var1) >> 31)) << 1;

    /* Shift the output down accordingly */
    var1 = var1 >> (sbits1 >> 1);
    return var1;
}

/* ?????? 4. mel filterbank (FIX 9) ????????????????????????????????????????????????????????????????????????????????????????????????????????????????????? */
static void mel_filterbank(const uint16_t *restrict P, uint32_t *restrict E)
{
    for (uint32_t b = 0; b < MFCC_BANDS; b++) {

        const uint16_t *p = &P[mel_bin0[b] - MEL_KMIN];
        uint32_t j_start  = mel_off[b];
        uint32_t j_end    = mel_off[b + 1];
        uint32_t len      = j_end - j_start;
        const uint16_t *w = &mel_w[j_start];

        uint32_t acc = 0;
        uint32_t pairs = len >> 1;
        uint32_t odd   = len & 1u;

        for (uint32_t i = 0; i < pairs; i++) {
            uint32_t ap = *((const uint32_t *)&p[2 * i]);
            uint32_t aw = *((const uint32_t *)&w[2 * i]);
            acc = __smlad(ap, aw, acc);
        }

        /* Handle trailing odd element */
        if (odd) {
            uint32_t idx = 2 * pairs;
            acc += (uint32_t)p[idx] * (uint32_t)w[idx];
        }

        E[b] = acc;
    }
}

/* ?????? 5. PCEN, streaming (FIX 10, option B) ????????????????????????????????????????????????????????????????????????????????? */
/* y = (E / (eps + M)^0.75 + 10)^0.25 - 10^0.25, M[t] = (1 - s) M[t-1] + s E[t].
 * M is carried from frame to frame (and from one second to the next): only 40 floats of state.
 * After boot, M starts at the first frame's E. x^0.75 = sqrt(x) * sqrt(sqrt(x)), y^0.25 = sqrt(sqrt(y)).
 * Output Q10 int16. */
static void pcen_frame(mfcc_state_t *st, const uint32_t *E, int16_t *out)
{
    const uint16_t d4 = 1821;   /* round(10^0.25*1024) */
    if (!st->started) {
        for (uint32_t b = 0; b < MFCC_BANDS; b++) st->M[b] = E[b];
        st->started = 1;
    }
    for (uint32_t b = 0; b < MFCC_BANDS; b++) {
        uint64_t tmpM = 4018021486 * st->M[b] + 276945808 * E[b];
        uint32_t M = tmpM >> 32;
        st->M[b] = M;
        uint16_t sm = sqrt_q31(M);
        uint32_t denom = (sm * sqrt_q31(sm)) >> 12;
        // an approximation of the mel_gain table:
        if (b > 13) 
            denom *= 1160 + 37 * b;
        else
            denom *= 1663;
        denom >>= 8;
        // end of approx
        if (denom == 0) denom = 1;
        uint32_t y = E[b] / denom + 40960;
        uint32_t tmpq = sqrt_q31(y) << 16;
        uint16_t q = (sqrt_q31(tmpq) - d4);
        out[b] = q;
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
void mfcc_frame_energy(const int16_t *samples480, uint32_t *E40)
{
    int16_t frame[MFCC_FFT_N] __attribute__((aligned(4)));
    uint32_t P[MEL_KMAX - MEL_KMIN + 1];
    memcpy(frame, samples480, MFCC_FRAME_LEN * sizeof(int16_t));
    apply_hamming(frame);
    dht_512(frame);
    hartley_power(frame, P);
    mel_filterbank(P, E40);
}

/* CHIP API: normalize one second to -20 dBFS RMS (peak <= 0.99, as in training) and keep PCEN continuous.
 * Each second gets its own gain g, so E jumps by (g / g_prev)^2 at the boundary. M is rescaled by the same
 * factor, so PCEN sees no fake jump. Returns 0 for digital silence (skip that second). */
int mfcc_normalize_second(mfcc_state_t *st, const int16_t *in16000, int16_t *out16000)
{
    int64_t ss = 0;
    int32_t peak = 0;
    for (uint32_t i = 0; i < MFCC_FS; i++) {
        int16_t v = in16000[i];
        v = abs(v);
        ss += (int32_t)v * v;
        if (v > peak) peak = v;
    }
    if (ss == 0) return 0;
    float rms = sqrtf((float)ss) / 4000;          /* in int16 units */
    float g = 0.1f * 32768.0f / rms;                         /* -20 dBFS RMS */
    if ((float)peak * g > 0.99f * 32768.0f) g = 0.99f * 32768.0f / (float)peak;
    float k = g * 32767.0f / 32768.0f;                       /* training: round(y * 32767) */
    for (uint32_t i = 0; i < MFCC_FS; i++) {
        float y = (float)in16000[i] * k;
        out16000[i] = (int16_t)(y > 32767.0f ? 32767 : (y < -32768.0f ? -32768 : lrintf(y)));
    }
    if (st->started && st->gain > 0.0f) {
        float r = g / st->gain;
        for (uint32_t b = 0; b < MFCC_BANDS; b++) st->M[b] *= r * r;
    }
    st->gain = g;
    return 1;
}

/* CHIP API: one 480-sample frame (hop 160) -> 13 coefficients, Q10 int16. State = 160 bytes. */
void mfcc_stream_frame(mfcc_state_t *st, const int16_t *samples480, int16_t *ceps13)
{
    uint32_t E[MFCC_BANDS];
    int16_t pc[MFCC_BANDS] __attribute__((aligned(4)));
    mfcc_frame_energy(samples480, E);
    pcen_frame(st, E, pc);
    dct_40to13(pc, ceps13);
}

/* ??????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????
 *  FIX 12: CAUSAL GAIN (no 1 s buffer on the chip)
 *
 *  mfcc_normalize_second needs the whole second (32 KB in + 32 KB out) before the first frame; the
 *  nRF52805 has 24 KB of RAM. Instead, the gain for second t comes from the loudness of second t-1:
 *    - while second t runs, mfcc_observe() adds up sum(x^2) and max|x| of the raw samples (8 + 4 bytes)
 *    - at the end of second t, mfcc_next_gain() turns them into the gain for second t+1:
 *        g    = min(0.1 / rms, 0.99 / peak)       (the same -20 dBFS rule as training, in full-scale units)
 *        gE   = g^2, applied to E in float (exact, can never clip, 40 multiplies per frame),
 *      and rescales PCEN's M by gE_new / gE_old so the gain change is not seen as a sound.
 *    - mfcc_stream_frame_raw() uses block floating point: each raw frame is shifted left by s until its
 *      OWN peak reaches HEADROOM_PEAK (int16 DHT always near full scale, no clipping), and E is multiplied
 *      by gE / 4^s.
 *  Tested (test_causal.py, 300 real pairs): C vs exact float reference 2.8 % of feature std, 0 clipped samples.
 *  A first try that chose the shift from the previous second clipped 0.7 to 2.6 % of samples (26 to 37 % error).
 *  State: 40 floats (M) + a few numbers, about 190 bytes. Frames 98 and 99 of each second (which run into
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
            for (uint32_t b = 0; b < MFCC_BANDS; b++) st->M[b] *= r;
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
    uint32_t E[MFCC_BANDS];
    int16_t pc[MFCC_BANDS] __attribute__((aligned(4)));
    mfcc_frame_energy(x, E);
    float k = st->gE * ldexpf(1.0f, -2 * s);
    for (uint32_t b = 0; b < MFCC_BANDS; b++) E[b] *= k;
    pcen_frame(st, E, pc);
    dct_40to13(pc, ceps13);
}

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

/* TRAINING / TEST helper (PC): one 1 s clip -> 98 x 13.
 * The chip carries M over from the previous second. A training clip has no "previous second", so M is
 * warmed up by running PCEN once over the same clip (first pass, output thrown away), then the real
 * pass starts from that M. With T = 0.15 s, M forgets its start within about 0.3 s. */
void mfcc_clip(const int16_t *x16000, float feat[MFCC_FRAMES][MFCC_CEPS])
{
    mfcc_state_t st = {0};
    int16_t c[MFCC_CEPS];
    for (uint32_t t = 0; t < MFCC_FRAMES; t++)          /* warm-up pass */
        mfcc_stream_frame(&st, &x16000[t * MFCC_HOP], c);
    for (uint32_t t = 0; t < MFCC_FRAMES; t++) {        /* real pass */
        mfcc_stream_frame(&st, &x16000[t * MFCC_HOP], c);
        for (uint32_t i = 0; i < MFCC_CEPS; i++) feat[t][i] = (float)c[i] / 1024.0f;
    }
}

/* test hook: the raw DHT of one 480-sample frame (window + zero pad + DHT), 512 outputs */
void mfcc_debug_dht(const int16_t *samples480, int16_t *out512)
{
    int16_t frame[MFCC_FFT_N] __attribute__((aligned(4)));
    memcpy(frame, samples480, MFCC_FRAME_LEN * sizeof(int16_t));
    apply_hamming(frame);
    dht_512(frame);
    memcpy(out512, frame, sizeof(frame));
}
