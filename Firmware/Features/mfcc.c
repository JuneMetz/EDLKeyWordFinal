#include <stdint.h>
#include <arm_acle.h>

/* ══════════════════════════════════════════════════════════════════════
 *  CONSTANTS
 * ══════════════════════════════════════════════════════════════════════ */
#define FRAME_SIZE   512
#define NUM_BANDS    40
#define NUM_CEPS     13

/* Pruned DHT output range: only bins 3–80 are needed by mel filterbank */
#define DHT_BIN_LO   3
#define DHT_BIN_HI   80
#define DHT_BIN_CNT  (DHT_BIN_HI - DHT_BIN_LO + 1)   /* 78 */

/* ══════════════════════════════════════════════════════════════════════
 *  TABLE DECLARATIONS (Flash)
 *
 *  ham_window[256]            Q15 half-table (symmetric Hamming)
 *  dht_twiddle[256]           interleaved pairs: [sin|cos], [-cos|sin]
 *                             for angles 2π·k/512, k = 0..127
 *  mel_sparse_start[41]       CSR row pointers into mel_sparse_data
 *  mel_sparse_bin[40]         first squared-bin index per band
 *  mel_sparse_data[MEL_NNZ_PACKED]  pair-packed Q15 weights
 *  dct_ee_cos[3][5]           packed Q15 for even-even DCT
 *  dct_eo_cos[3][5]           packed Q15 for even-odd  DCT
 *  dct_odd_cos[6][10]         packed Q15 for odd DCT
 *  lin_log                    LinLog struct for piecewise log2
 * ══════════════════════════════════════════════════════════════════════ */

/*--------------------------------------------------------------------
 *  Table generation (Python, run offline, paste results as C arrays):
 *
 *  import numpy as np, math
 *
 *  # ── Hamming window (first half, symmetric about index 255.5) ──
 *  ham = 0.54 - 0.46 * np.cos(2*np.pi*np.arange(256)/511)
 *  ham_q15 = np.clip(np.round(ham * 32768), -32768, 32767).astype(np.int16)
 *  # C: const int16_t ham_window[256] = { ... };
 *
 *  # ── DHT twiddles: interleaved [sin|cos] and [-cos|sin] ──
 *  # For angle θ = π·k/256 (k = 0..127):
 *  #   dht_twiddle[2k]   = pack_q14(sin(θ), cos(θ))
 *  #   dht_twiddle[2k+1] = pack_q14(-cos(θ), sin(θ))
 *  dht_tw = []
 *  for k in range(128):
 *      theta = math.pi * k / 256
 *      c = int(round(math.cos(theta) * 16384))
 *      s = int(round(math.sin(theta) * 16384))
 *      dht_tw.append(((s & 0xFFFF) << 16) | (c & 0xFFFF))       # [sin|cos]
 *      dht_tw.append(((-c & 0xFFFF) << 16) | (s & 0xFFFF))      # [-cos|sin]
 *  # C: const uint32_t dht_twiddle[256] = { ... };
 *
 *  # ── Mel filterbank CSR tables ──
 *  # mel_sparse_start[41]: row pointers (uint32_t)
 *  # mel_sparse_bin[40]:   first bin index per band (uint16_t)
 *  # mel_sparse_data[]:    pair-packed Q15 weights
 *  # (see design notes for exact values)
 *
 *  # ── DCT cosine tables ──
 *  # (unchanged from previous version)
 *--------------------------------------------------------------------*/

extern const int16_t  ham_window[FRAME_SIZE/2];            /*  512 B */
extern const uint32_t dht_twiddle[256];                  /* 1024 B */
extern const uint32_t mel_sparse_start[NUM_BANDS + 1];   /*  164 B */
extern const uint16_t mel_sparse_bin[NUM_BANDS];          /*   80 B */

#define MEL_NNZ_PACKED  83  /* ceil(width/2) summed over 40 bands */
extern const uint32_t mel_sparse_data[MEL_NNZ_PACKED];   /*  332 B */

extern const uint32_t dct_ee_cos[3][5];                   /*   60 B */
extern const uint32_t dct_eo_cos[3][5];                   /*   60 B */
extern const uint32_t dct_odd_cos[6][10];                  /*  240 B */

/* ── LinLog struct ───────────────────────────────────────────────── */
struct LinLog {
    uint32_t t31;   /* [t3 | t1] inner thresholds  */
    uint32_t t22;   /* [t2 | t2] outer threshold    */
    uint32_t c42;   /* [s4 | s2] slopes             */
    uint32_t c31;   /* [s3 | s1] slopes             */
    uint32_t o42;   /* [o4 | o2] offsets             */
    uint32_t o31;   /* [o3 | o1] offsets             */
};
extern const struct LinLog lin_log;                       /*   24 B */

/* ══════════════════════════════════════════════════════════════════════
 *  Flash summary:
 *    ham_window       512 B
 *    dht_twiddle     1024 B
 *    mel tables       576 B  (164 + 80 + 332)
 *    dct tables       360 B
 *    lin_log           24 B
 *    ─────────────────────
 *    Tables total    2496 B
 *    Code           ~1400 B
 *    Flash total    ~3896 B
 * ══════════════════════════════════════════════════════════════════════ */

static uint32_t a_pkhtb(uint32_t A, uint32_t B) { // SIMD operation
    return (a & 0xFFFF0000) | ((b >> 16) & 0x0000FFFF);
}

static uint32_t a_pkhbt(uint32_t A, uint32_t B) { // SIMD operation
    return (a & 0x0000FFFF) | ((b << 16) & 0xFFFF0000);
}

/* ══════════════════════════════════════════════════════════════════════
 *  1.  HAMMING WINDOW — symmetric, in-place on x[512]
 * ══════════════════════════════════════════════════════════════════════
 *  Half-table: ham_window[n] for n = 0..255.
 *  x[n] = x[n] · ham[n];  x[511-n] = x[511-n] · ham[n].
 *  Q15 × Q15 → Q30, >> 15 → Q15.
 *  256 iterations × 7 instructions ≈ 1792 cycles.
 * ──────────────────────────────────────────────────────────────────── */
static void apply_hamming(int16_t *restrict x)
{
        for (uint32_t n = 0; n < FRAME_SIZE/4; n++) {
        uint32_t w = wp[n];             // LDR
        uint32_t f = fwd[n];            // LDR
        uint32_t r = rev[-(int)n];      // LDR

        int32_t f0 = __smulbb(f, w);
        int32_t f1 = __smultt(f, w);
        fwd[n] = (uint32_t)a_pkhtb(f0, f1);   // STR

        int32_t r0 = __smulbt(r, w);   // lo(r) × hi(w)
        int32_t r1 = __smultb(r, w);   // hi(r) × lo(w)
        rev[-(int)n] = (uint32_t)a_pkhtb(r0, r1);  // STR
    }
}


/* ══════════════════════════════════════════════════════════════════════
 *  2.  DHT-512 — Discrete Hartley Transform, radix-2 DIT
 *      with pruned stages 7–8 (only output bins 3–80)
 * ══════════════════════════════════════════════════════════════════════ */

/* ── 2a. Gold bit-reversal permutation ──────────────────────────────
 *  Termination at i=1 proven correct for k=9 (N=512).
 *  255 iterations × 7 instructions ≈ 1785 cycles.
 * ──────────────────────────────────────────────────────────────────── */
static void dht_bit_reverse(int16_t *restrict x)
{
    uint32_t a = 1;
    for (uint32_t i = FRAME_SIZE/2; i != 1; i = __rbit(i) >> 23) {
        int16_t tmp = x[a];
        x[a] = x[i];
        x[i] = tmp;
        a = ++i;
    }
}

/* ── 2b. Fused stages 0+1: radix-4, all twiddles trivial ──────────
 *  128 groups of 4 elements.  shadd16/shsub16 halve per stage.
 *  128 iterations × 10 instructions ≈ 1280 cycles.
 * ──────────────────────────────────────────────────────────────────── */
static void dht_stages01(int16_t *restrict x)
{
    uint32_t *xw = (uint32_t *)x;
    for (uint32_t g = 0; g < 128; g++) {
        uint32_t ab = xw[2 * g];       /* [x[4g+1] | x[4g]]   */
        uint32_t cd = xw[2 * g + 1];   /* [x[4g+3] | x[4g+2]] */

        uint32_t s = __shadd16(ab, cd); /* [(b+d)/2 | (a+c)/2] */
        uint32_t d = __shsub16(ab, cd); /* [(b-d)/2 | (a-c)/2] */

        xw[2 * g]     = __shadd16(s, d); /* [out1 | out0] */
        xw[2 * g + 1] = __shsub16(s, d); /* [out3 | out2] */
    }
}

/* ══════════════════════════════════════════════════════════════════════
 *  2d. Stages 2 & 3 — preloaded, all memory via uint32_t LDR/STR
 * ══════════════════════════════════════════════════════════════════════
 *
 *  Repacking trick for [scalar_result | hi(packed_pair)]:
 *
 *    Normal:   out = (e + t) >> 1;  → need out in [31:16] of a word
 *    Instead:  out = (e + t) << 15; → result already in [31:16]
 *    Then:     pkhtb(out, packed, 16) → [out[31:16] | packed[31:16]>>16]
 *
 *    The <<15 fuses the /2 halving with the <<16 lane placement.
 *    Avoids ror to swap packed halves.
 *
 *  pkhbt(Rn, Rm, #sh):  [15:0]=Rn[15:0],  [31:16]=(Rm<<sh)[31:16]
 *  pkhtb(Rn, Rm, #sh):  [31:16]=Rn[31:16],[15:0]=(Rm>>sh)[15:0]
 * ══════════════════════════════════════════════════════════════════════ */

/* ── Stage 2: L=8, half=4, qtr=2, tw_step=32, 64 groups ────────────
 *
 *  Group layout (halfword indices h0..h7):
 *    w0=[h1|h0]  w1=[h3|h2]  w2=[h5|h4]  w3=[h7|h6]
 *
 *  Even half: h0..h3,  Odd half: h4..h7
 *
 *  Butterflies:
 *    j=0 trivial:  e=h0, o=h4            → out0, out4
 *    j=1 general:  ej=h1, em=h3,
 *                  oj=h5, om=h7          → out1, out3, out5, out7
 *    j=2 qtr triv: e=h2, o=h6            → out2, out6
 *
 *  Output words:
 *    gp[0]=[out1|out0]  gp[1]=[out3|out2]
 *    gp[2]=[out5|out4]  gp[3]=[out7|out6]
 *
 *  4 LDR + ~14 ALU + 4 STR ≈ 22 instr/group × 64 ≈ 1408 cyc
 * ──────────────────────────────────────────────────────────────────── */
static void dht_stage2(int16_t *restrict x) // new version
{
    uint32_t *xw = (uint32_t *)x;
    const uint32_t tw_p = dht_twiddle[64];
    const uint32_t tw_n = dht_twiddle[65];

    for (uint32_t g = 0; g < 64; g++) {
        uint32_t *gp = &xw[4 * g];
        uint32_t w0 = gp[0];                /* [h1|h0] */
        uint32_t w1 = gp[1];                /* [h3|h2] */
        uint32_t w2 = gp[2];                /* [h5|h4] */
        uint32_t w3 = gp[3];                /* [h7|h6] */

        /* ── j=0 & j=2 trivial (packed) ──────────────── */
        uint32_t e02 = a_pkhbt(w0, w1); /* [h2|h0] */
        uint32_t o02 = a_pkhbt(w2, w3); /* [h6|h4] */
        uint32_t s02 = __shadd16(e02, o02); /* [out2|out0] */
        uint32_t d02 = __shsub16(e02, o02); /* [out6|out4] */

        /* ── j=1 general ─────────────────────────────── */
        uint32_t pair = a_pkhtb(w3, w2); /* [h7|h5] */

        int32_t tj = __smlad(pair, tw_p, 0);
        int32_t tm = __smlad(pair, tw_n, 0);

        int32_t tmj = a_pkhtb(tm, tj); /* [tm|tj] */
        int32_t e31 = a_pkhtb(w1, w0); /* [h3|h1] */

        int32_t out31 = __shadd16(e31, tmj); /* [out3|out1] */
        int32_t out75 = __shsub16(e31, tmj); /* [out7|out5] */

        /* ── Repack and store ────────────────────────── */
        /* gp[0]=[out1|out0]: out0=lo(s02), out1=scalar>>1 */
        gp[0] = a_pkhbt(s02, out31);

        /* gp[1]=[out3|out2]: out3=<<15 in [31:16], out2=hi(s02)
         *   pkhtb(out3, s02, 16) = [out3[31:16] | (s02>>16)[15:0]]
         *                        = [out3        | out2           ] */
        gp[1] = a_pkhtb(out31, s02);

        /* gp[2]=[out5|out4]: out4=lo(d02), out5=scalar>>1 */
        gp[2] = a_pkhbt(d02, out75);

        /* gp[3]=[out7|out6]: out7=<<15 in [31:16], out6=hi(d02)
         *   pkhtb(out7, d02, 16) = [out7[31:16] | (d02>>16)[15:0]]
         *                        = [out7        | out6           ] */
        gp[3] = a_pkhtb(out75, d02);
    }
}

/* ── Stage 3: L=16, half=8, qtr=4, tw_step=16, 32 groups ────────────
 *
 *  Group layout (halfword indices h0..h15):
 *    w0=[h1 |h0 ]  w1=[h3 |h2 ]  w2=[h5 |h4 ]  w3=[h7 |h6 ]
 *    w4=[h9 |h8 ]  w5=[h11|h10]  w6=[h13|h12]  w7=[h15|h14]
 *
 *  Even half: h0..h7 (w0-w3),  Odd half: h8..h15 (w4-w7)
 *
 *  Butterflies:
 *    j=0 trivial:  e=h0,  o=h8                        → out0, out8
 *    j=1 general:  ej=h1, em=h7,  oj=h9,  om=h15     → out1,out7,out9,out15
 *    j=2 general:  ej=h2, em=h6,  oj=h10, om=h14     → out2,out6,out10,out14
 *    j=3 general:  ej=h3, em=h5,  oj=h11, om=h13     → out3,out5,out11,out13
 *    j=4 qtr triv: e=h4,  o=h12                       → out4, out12
 *
 *  Output words and their sources:
 *    gp[0]=[out1 |out0 ]  out0 =j0(lo),  out1 =j1(hi)  → ready after j1
 *    gp[1]=[out3 |out2 ]  out2 =j2(lo),  out3 =j3(hi)  → ready after j3
 *    gp[2]=[out5 |out4 ]  out4 =j4(hi→), out5 =j3(hi)  → ready after j3
 *    gp[3]=[out7 |out6 ]  out6 =j2(lo),  out7 =j1(hi)  → ready after j2
 *    gp[4]=[out9 |out8 ]  out8 =j0(lo),  out9 =j1(hi)  → ready after j1
 *    gp[5]=[out11|out10]  out10=j2(lo),  out11=j3(hi)  → ready after j3
 *    gp[6]=[out13|out12]  out12=j4(hi→), out13=j3(hi)  → ready after j3
 *    gp[7]=[out15|out14]  out14=j2(lo),  out15=j1(hi)  → ready after j2
 *
 *  Execution order: j0+j4 → j1 (store gp[0],gp[4])
 *                         → j2 (store gp[3],gp[7])
 *                         → j3 (store gp[1],gp[2],gp[5],gp[6])
 *
 *  <<15 trick used for outputs landing in top lanes of words
 *  that share bottom lane with hi(s04) or hi(d04):
 *    gp[2]: pkhtb(out5<<15, s04, 16)
 *    gp[6]: pkhtb(out13<<15, d04, 16)
 *
 *  8 LDR + ~36 ALU + 8 STR ≈ 52 instr/group × 32 ≈ 1664 cyc
 *  (was ~2560)
 * ──────────────────────────────────────────────────────────────────── */
static void dht_stage3(int16_t *restrict x)
{
    uint32_t *xw = (uint32_t *)x;

    for (uint32_t g = 0; g < 32; g++) {
        uint32_t *gp = &xw[8 * g];

        /* ── Preload 8 words ─────────────────────────────── */
        uint32_t w0 = gp[0];            /* [h1 |h0 ] */
        uint32_t w1 = gp[1];            /* [h3 |h2 ] */
        uint32_t w2 = gp[2];            /* [h5 |h4 ] */
        uint32_t w3 = gp[3];            /* [h7 |h6 ] */
        uint32_t w4 = gp[4];            /* [h9 |h8 ] */
        uint32_t w5 = gp[5];            /* [h11|h10] */
        uint32_t w6 = gp[6];            /* [h13|h12] */
        uint32_t w7 = gp[7];            /* [h15|h14] */

        /* ── j=0 trivial + j=4 (qtr) trivial ──────────── */
        uint32_t e04 = a_pkhbt(w0, w2);     /* [h4 |h0 ] */
        uint32_t o04 = a_pkhbt(w4, w6);     /* [h12|h8 ] */
        uint32_t s04 = __shadd16(e04, o04);      /* [out4|out0] */
        uint32_t d04 = __shsub16(e04, o04);      /* [out12|out8] */

        /* ── j=1: ej=h1, em=h7, oj=h9, om=h15 ───────────
         *    pair = [h15|h9]
         *    e_pair = [h7|h1]
         *
         *  Twiddles (×4 prescaled):
         *    tw_p = dht_twiddle_x4[32], tw_n = dht_twiddle_x4[33]
         *
         *  tj = smlad(pair, tw_p, 0)  → bits [31:16] ≈ old >>14
         *  tm = smlad(pair, tw_n, 0)  → bits [31:16] ≈ old >>14
         *  tmj = pkhtb(tm, tj, 16)    → [tm>>16 | tj>>16] = [tm_eff|tj_eff]
         *
         *  But we need: out1  = (h1+tj)/2,  out7  = (h7+tm)/2
         *               out9  = (h1-tj)/2,  out15 = (h7-tm)/2
         *
         *  Note the CROSS pattern:
         *    tj pairs with h1 (index j)   → sum outputs at j positions
         *    tm pairs with h7 (index m)   → sum outputs at m positions
         *
         *  We need [tm|tj] paired with [h7|h1]:
         *    e71 = pkhtb(w3, w0, 16)       → [h7|h1]
         *    tmj = pkhtb(tm, tj, 16)       → [tm_eff|tj_eff]
         *    out71 = shadd16(e71, tmj)     → [(h7+tm)/2 | (h1+tj)/2]
         *                                  = [out7 | out1]
         *    out158 = shsub16(e71, tmj)    → [(h7-tm)/2 | (h1-tj)/2]
         *                                  = [out15 | out9]
         */
        {
            uint32_t tw_p = dht_twiddle[32];     /* prescaled ×4 */
            uint32_t tw_n = dht_twiddle[33];
            uint32_t pair = a_pkhtb(w7, w4); /* [h15|h9] */

            int32_t tj = __smlad(pair, tw_p, 0);
            int32_t tm = __smlad(pair, tw_n, 0);

            uint32_t tmj = a_pkhtb(tm, tj);       /* [tm|tj] effective */
            uint32_t e71 = a_pkhtb(w3, w0);       /* [h7|h1] */

            uint32_t out71  = __shadd16(e71, tmj);     /* [out7 |out1 ] */
            uint32_t out159 = __shsub16(e71, tmj);     /* [out15|out9 ] */

            /* Store gp[0]=[out1|out0], gp[4]=[out9|out8] */
            gp[0] = a_pkhbt(s04, out71);           /* [out1 |out0 ] */
            gp[4] = a_pkhbt(d04, out159);          /* [out9 |out8 ] */

            /* Stash out7, out15 (in [31:16] of their words) for later */
            w0 = out71;      /* w0[31:16] = out7  */
            w4 = out159;     /* w4[31:16] = out15 */
        }

        /* ── j=2: ej=h2, em=h6, oj=h10, om=h14 ─────────
         *    pair = [h14|h10]
         *    e62 = [h6|h2]
         *
         *  tj pairs with h2, tm pairs with h6
         *  out2  = (h2+tj)/2,  out6  = (h6+tm)/2
         *  out10 = (h2-tj)/2,  out14 = (h6-tm)/2
         */
        {
            uint32_t tw_p = dht_twiddle[64];     /* prescaled ×4 */
            uint32_t tw_n = dht_twiddle[65];
            uint32_t pair = a_pkhbt(w5, w7); /* [h14|h10] */

            int32_t tj = __smlad(pair, tw_p, 0);
            int32_t tm = __smlad(pair, tw_n, 0);

            uint32_t tmj = a_pkhtb(tm, tj);       /* [tm|tj] effective */
            uint32_t e62 = a_pkhbt(w1, w3);       /* [h6|h2] */

            uint32_t out62  = __shadd16(e62, tmj);     /* [out6 |out2 ] */
            uint32_t out1410= __shsub16(e62, tmj);     /* [out14|out10] */

            /* Store gp[3]=[out7|out6], gp[7]=[out15|out14]
             *   out7 is in w0[31:16], out6 is in out62[31:16]
             *   out15 is in w4[31:16], out14 is in out1410[31:16]
             *
             *   gp[3] = [out7|out6]
             *     pkhtb(w0, out62, 16) = [w0[31:16] | out62>>16[15:0]]
             *                          = [out7      | out6           ] ✓
             *
             *   gp[7] = [out15|out14]
             *     pkhtb(w4, out1410, 16) = [w4[31:16] | out1410>>16[15:0]]
             *                            = [out15     | out14            ] ✓
             */
            gp[3] = a_pkhtb(w0, out62);
            gp[7] = a_pkhtb(w4, out1410);

            /* Stash out2, out10 (in [15:0] of their words) for later */
            w3 = out62;      /* w3[15:0] = out2  */
            w7 = out1410;    /* w7[15:0] = out10 */
        }

        /* ── j=3: ej=h3, em=h5, oj=h11, om=h13 ─────────
         *    pair = [h13|h11]
         *    e53 = [h5|h3]
         *
         *  tj pairs with h3, tm pairs with h5
         *  out3  = (h3+tj)/2,  out5  = (h5+tm)/2
         *  out11 = (h3-tj)/2,  out13 = (h5-tm)/2
         */
        {
            uint32_t tw_p = dht_twiddle[96];     /* prescaled ×4 */
            uint32_t tw_n = dht_twiddle[97];
            uint32_t pair = a_pkhtb(w6, w5); /* [h13|h11] */

            int32_t tj = __smlad(pair, tw_p, 0);
            int32_t tm = __smlad(pair, tw_n, 0);

            uint32_t tmj = a_pkhtb(tm, tj);       /* [tm|tj] effective */
            uint32_t e53 = a_pkhtb(w2, w1);       /* [h5|h3] */

            uint32_t out53  = __shadd16(e53, tmj);     /* [out5 |out3 ] */
            uint32_t out1311= __shsub16(e53, tmj);     /* [out13|out11] */

            /* gp[1] = [out3|out2]
             *   out3 in out53[15:0], out2 in w3[15:0]
             *   pkhbt(w3, out53, 16) = [out53<<16[31:16] | w3[15:0]]
             *                        = [out3             | out2    ] ✓
             */
            gp[1] = a_pkhbt(w3, out53);

            /* gp[2] = [out5|out4]
             *   out5 in out53[31:16], out4 in s04[31:16]
             *   pkhtb(out53, s04, 16) = [out53[31:16] | s04>>16[15:0]]
             *                         = [out5         | out4         ] ✓
             */
            gp[2] = a_pkhtb(out53, s04);

            /* gp[5] = [out11|out10]
             *   out11 in out1311[15:0], out10 in w7[15:0]
             *   pkhbt(w7, out1311, 16) = [out1311<<16[31:16] | w7[15:0]]
             *                          = [out11              | out10   ] ✓
             */
            gp[5] = a_pkhbt(w7, out1311);

            /* gp[6] = [out13|out12]
             *   out13 in out1311[31:16], out12 in d04[31:16]
             *   pkhtb(out1311, d04, 16) = [out1311[31:16] | d04>>16[15:0]]
             *                           = [out13          | out12        ] ✓
             */
            gp[6] = a_pkhtb(out1311, d04);
        }
    }
}


/* ── Stages 4–6: generic (groups too large to preload) ───────────── */
static void dht_stages4to6(int16_t *restrict x)
{
    for (uint32_t s = 4; s <= 6; s++) {
        uint32_t L       = 1u << (s + 1);
        uint32_t half    = L >> 1;
        uint32_t qtr     = L >> 2;
        uint32_t tw_step = 1u << (7 - s);
        uint32_t n_grp   = FRAME_SIZE >> (s + 1);

        for (uint32_t g = 0; g < n_grp; g++) {
            uint32_t base = g * L;
            uint32_t i_e  = base;
            uint32_t i_o  = base + half;

            /* j = 0: trivial */
            {
                int32_t e = x[i_e];
                int32_t o = x[i_o];
                x[i_e] = (int16_t)((e + o) >> 1);
                x[i_o] = (int16_t)((e - o) >> 1);
            }

            /* j = 1 .. qtr-1: general */
            for (uint32_t j = 1; j < qtr; j++) {
                uint32_t tw_idx = j * tw_step;
                uint32_t tw_p = dht_twiddle[2 * tw_idx];     /* prescaled ×4 */
                uint32_t tw_n = dht_twiddle[2 * tw_idx + 1];

                uint32_t ej = i_e + j;
                uint32_t em = i_e + half - j;
                uint32_t oj = i_o + j;
                uint32_t om = i_o + half - j;

                /* ── Build odd pair (same as before) ─────── */
                int16_t o_j = x[oj];
                int16_t o_m = x[om];
                uint32_t pair = a_pkhbt(o_j, o_m);  /* [o_m|o_j] */

                /* ── Twiddle multiply (no post-shift) ────── */
                int32_t tj = __smlad(pair, tw_p, 0);
                int32_t tm = __smlad(pair, tw_n, 0);

                /* ── Pack twiddle results via >>16 ───────── */
                uint32_t tmj = a_pkhtb(tm, tj);     /* [tm_eff|tj_eff] */

                /* ── Build even pair ─────────────────────── */
                int16_t ev_j = x[ej];
                int16_t ev_m = x[em];
                uint32_t e_pair = a_pkhbt(ev_j, ev_m); /* [ev_m|ev_j] */

                /* ── Packed butterfly ────────────────────── */
                uint32_t sum  = __shadd16(e_pair, tmj);  /* [(ev_m+tm)/2|(ev_j+tj)/2] */
                uint32_t diff = __shsub16(e_pair, tmj);  /* [(ev_m-tm)/2|(ev_j-tj)/2] */

                /* ── Scatter store (extract + STRH) ──────── */
                x[ej] = (int16_t)(sum);
                x[em] = (int16_t)(sum >> 16);
                x[oj] = (int16_t)(diff);
                x[om] = (int16_t)(diff >> 16);
            }

            /* j = qtr: trivial */
            {
                uint32_t ej = i_e + qtr;
                uint32_t oj = i_o + qtr;
                int32_t e = x[ej];
                int32_t o = x[oj];
                x[ej] = (int16_t)((e + o) >> 1);
                x[oj] = (int16_t)((e - o) >> 1);
            }
        }
    }
}

/* ── 2e. Stage 7: pruned (group 0 only, j = 3..64) ───────────────
 *
 *  L=256, half=128, qtr=64.  Full transform has 2 groups.
 *  Only group 0 produces output bins 0–255; group 1 produces 256–511.
 *  We need bins 3–80 ⊂ [0,255], so only group 0.
 *  Within group 0, butterfly j touches positions j, 128-j, 128+j, 256-j.
 *  Bins 3–80 are generated by j=3..64:
 *    j=3..63 → non-trivial (61 butterflies)
 *    j=64=qtr → trivial (1 butterfly, produces bins 64 and 192)
 *  Bin 64 is in range [3,80] ✓.
 *  Bins 65..80 are at positions 128-j for j=48..63, already computed.
 * ──────────────────────────────────────────────────────────────────── */
static void dht_stage7_pruned(int16_t *restrict x)
{
    /* j=3..47: only x[j] output needed (em ∈ [81,125] is dead) */
    for (uint32_t j = 3; j < 48; j++) {
        /* Only need tj, skip tm entirely */
        uint32_t tw_p = dht_twiddle[2 * j];
        int16_t o_j = x[128 + j];
        int16_t o_m = x[256 - j];
        uint32_t pair = a_pkhbt(o_j, o_m);
        int32_t tj = __smlad(pair, tw_p, 0) >> 16;
        int32_t ev_j = x[j];
        x[j] = (int16_t)((ev_j + tj) >> 1);
    }

    /* j=48..63: both x[j] and x[128-j] needed */
    for (uint32_t j = 48; j < 64; j++) {
        /* Full butterfly but skip odd-half writes */
        uint32_t tw_p = dht_twiddle[2 * j];
        uint32_t tw_n = dht_twiddle[2 * j + 1];
        int16_t o_j = x[128 + j];
        int16_t o_m = x[256 - j];
        uint32_t pair = a_pkhbt(o_j, o_m);

        int32_t tj = __smlad(pair, tw_p, 0);
        int32_t tm = __smlad(pair, tw_n, 0);
        uint32_t tmj = a_pkhtb(tm, tj);

        int16_t ev_j = x[j];
        int16_t ev_m = x[128 - j];
        uint32_t e_pair = a_pkhbt(ev_j, ev_m);
        uint32_t sum = __shadd16(e_pair, tmj);

        x[j]       = (int16_t)(sum);
        x[128 - j] = (int16_t)(sum >> 16);
    }

    /* j=64 trivial — only x[64] needed */
    int32_t e = x[64];
    int32_t o = x[192];
    x[64] = (int16_t)((e + o) >> 1);

    int32_t e = x[64];
    int32_t o = x[192];
    x[64] = (int16_t)((e + o) >> 1);
    /* x[192] write skipped — dead */
}

/* ── 2f. Stage 8: pruned (j = 3..80 only) ────────────────────────
 *
 *  L=512, half=256, qtr=128.  Single group.
 *  Butterfly j outputs to j, 256-j, 256+j, 512-j.
 *  Only j ∈ [3,80] needed (position j directly in [3,80]).
 *  Positions 256-j, 256+j, 512-j are all ≥176, outside [3,80] — ignored.
 * ──────────────────────────────────────────────────────────────────── */
static void dht_stage8_pruned(int16_t *restrict x)
{
    for (uint32_t j = DHT_BIN_LO; j <= DHT_BIN_HI; j++) {
        uint32_t tw_p = dht_twiddle[2 * j];      /* prescaled ×4 */

        /* ── Only need o_j, o_m for tj computation ───── */
        int16_t o_j = x[256 + j];
        int16_t o_m = x[512 - j];
        uint32_t pair = a_pkhbt(o_j, o_m);   /* [o_m|o_j] */

        /* ── Single twiddle product ──────────────────── */
        int32_t tj = __smlad(pair, tw_p, 0) >> 16;  /* >>16 with ×4 twiddles */

        /* ── Single butterfly output ─────────────────── */
        int32_t ev_j = x[j];
        x[j] = (int16_t)((ev_j + tj) >> 1);
    }
}

/* ── 2g. Full DHT-512 (pruned) ────────────────────────────────────── */
static void dht_512(int16_t *restrict x)
{
    dht_bit_reverse(x);        /* 1785 cyc */
    dht_stages01(x);           /* 1280 cyc */
    dht_stages2(x);         /* 12800 cyc (5 stages × 2560) */
    dht_stages3(x);         /* 12800 cyc (5 stages × 2560) */
    dht_stages4to6(x);         /* 12800 cyc (5 stages × 2560) */
    dht_stage7_pruned(x);      /* 1230 cyc */
    dht_stage8_pruned(x);      /* 1560 cyc */
}


/* ══════════════════════════════════════════════════════════════════════
 *  3.  SQUARING — in-place on bins 3–80
 * ══════════════════════════════════════════════════════════════════════
 *  x[k] = (x[k] * x[k]) >> 16
 *
 *  After 9 halving stages the magnitudes are small, so the >>16 is
 *  a theoretical normalization; in practice, scaling is tuned with
 *  the filterbank to maintain dynamic range.
 *
 *  78 iterations × 3 instructions ≈ 234 cycles.
 * ──────────────────────────────────────────────────────────────────── */
static void square_bins(int16_t *restrict x)
{
    for (uint32_t k = DHT_BIN_LO; k <= DHT_BIN_HI; k++) {
        int32_t v = x[k];
        x[k] = (int16_t)((v * v) >> 16);
    }
}


/* ══════════════════════════════════════════════════════════════════════
 *  4.  MEL FILTERBANK — sparse smlad on squared bins
 * ══════════════════════════════════════════════════════════════════════
 *
 *  40 bands with triangular filters spanning bins 3–80.
 *  Storage: CSR-style with pair-packed Q15 weights.
 *
 *  mel_sparse_start[41]:  row pointers into mel_sparse_data
 *  mel_sparse_bin[40]:    first bin index per band
 *  mel_sparse_data[83]:   pair-packed weights [w_{2j+1}|w_{2j}]
 *
 *  Inner loop: smlad on packed weight × packed squared-bin pairs.
 *  Unaligned 32-bit loads for odd starting bins (Cortex-M4: no penalty).
 *
 *  83 smlad + 40 overhead ≈ 163 cycles.
 * ──────────────────────────────────────────────────────────────────── */
#define MEL_SHIFT  9

static void mel_filterbank(const uint32_t *restrict x_sq,
                           uint32_t *restrict mel_e)
{
    for (uint32_t b = 0; b < NUM_BANDS; b++) {
        uint32_t start = mel_sparse_start[b];
        uint32_t end   = mel_sparse_start[b + 1];
        uint32_t bin0  = mel_sparse_bin[b];

        const uint32_t *pp = &x_sq[bin0];

        int32_t acc1 = 0;
        for (uint32_t j = start; j < end; j++) {
            acc1 = __smlad(mel_sparse_data[j], pp[j - start], acc1);
        }

        b++;

        start = mel_sparse_start[b];
        end   = mel_sparse_start[b + 1];
        bin0  = mel_sparse_bin[b];

        pp = &x_sq[bin0];

        int32_t acc2 = 0;
        for (uint32_t j = start; j < end; j++) {
            acc2 = __smlad(mel_sparse_data[j], pp[j - start], acc2);
        }
        acc2 = acc2 >> MEL_SHIFT;
        uint32_t ans = (acc2 & 0x0000FFFF) | (acc1 << (16-MEL_SHIFT)); /* a_pkhbt(acc2,acc1,16-MEL_SHIFT) */
        mel_e[b >> 1] = ans; 
    }
}


/* ══════════════════════════════════════════════════════════════════════
 *  5.  BRANCHLESS PIECEWISE-LINEAR LOG₂
 * ══════════════════════════════════════════════════════════════════════
 *  12-cycle SIMD path per sample:
 *    pkhbt → ssub16 → sel,sel → ror,ror → ssub16 → sel,sel
 *    → sxth → smlabb → ASR
 *
 *  40 bands × 12 cycles ≈ 480 cycles.
 * ──────────────────────────────────────────────────────────────────── */
static void log_compress(const int32_t *restrict mel_e,
                         uint32_t *restrict log_mel) // packed int16_t
{
    const uint32_t t31 = lin_log.t31;
    const uint32_t t22 = lin_log.t22;
    const uint32_t c42 = lin_log.c42;
    const uint32_t c31 = lin_log.c31;
    const uint32_t o42 = lin_log.o42;
    const uint32_t o31 = lin_log.o31;

    for (uint32_t b = 0; b < NUM_BANDS/2; b++) {
        uint32_t xv = (uint32_t)mel_e[b];
        uint32_t xx = a_pkhbt(xv, xv);

        (void)__ssub16(xx, t31);
        uint32_t cs = __sel(c42, c31);
        uint32_t os = __sel(o42, o31);

        uint32_t cr = __ror(cs, 16);
        uint32_t or_ = __ror(os, 16);

        (void)__ssub16(xx, t22);
        uint32_t cf = __sel(cr, cs);
        uint32_t of = __sel(or_, os);

        int32_t offset = (int16_t)of;
        int32_t result1 = __smlabb(cf, xx, offset);

        xx = a_pkhtb(xv, xv);

        (void)__ssub16(xx, t31);
        cs = __sel(c42, c31);
        os = __sel(o42, o31);

        cr = __ror(cs, 16);
        or_ = __ror(os, 16);

        (void)__ssub16(xx, t22);
        cf = __sel(cr, cs);
        of = __sel(or_, os);

        offset = __sxth(of, 0);
        int32_t result2 = __smlabb(cf, xx, offset);

        log_mel[b] = (uint32_t)a_pkhtb(result1, result2);
    }
}


/* ══════════════════════════════════════════════════════════════════════
 *  6.  DCT-II (40 → 13) — Two-level folding + smlad dot products
 * ══════════════════════════════════════════════════════════════════════
 *
 *  Level 1: 40 → 20 sums (u) + 20 diffs (v) via shadd16/shsub16
 *  Level 2: 20 → 10 uu + 10 uv
 *
 *  k = 0:        DC accumulated during fold1
 *  k = 4,8,12:   even-even, 3 × 5 smlad on uu_packed
 *  k = 2,6,10:   even-odd,  3 × 5 smlad on uv_packed
 *  k = 1,3,5,7,9,11: odd, 6 × 10 smlad on v_packed (3 at a time)
 *
 *  ≈ 212 cycles.
 * ──────────────────────────────────────────────────────────────────── */
static void dct_40to13(const int16_t *restrict log_mel,
                       int16_t *restrict ceps)
{
    uint32_t u_packed[10], v_packed[10];
    int32_t dc_acc = 0;
    const uint32_t ones = 0x00010001u;

    /* ── Level 1 fold ──────────────────────────────────────────────── */
    for (uint32_t n = 0; n < 10; n++) {
        uint32_t fwd = ((const uint32_t *)log_mel)[n];
        uint32_t rev_raw = ((const uint32_t *)log_mel)[19 - n];
        uint32_t rev = __ror(rev_raw, 16);

        u_packed[n] = __shadd16(fwd, rev);
        v_packed[n] = __shsub16(fwd, rev);
        dc_acc = __smlad(u_packed[n], ones, dc_acc);
    }
    ceps[0] = (int16_t)(dc_acc >> 14);

    /* ── Level 2 fold ──────────────────────────────────────────────── */
    uint32_t uu_packed[5], uv_packed[5];
    for (uint32_t n = 0; n < 5; n++) {
        uint32_t uf = u_packed[n];
        uint32_t ur = __ror(u_packed[9 - n], 16);
        uu_packed[n] = __shadd16(uf, ur);
        uv_packed[n] = __shsub16(uf, ur);
    }

    /* ── Even-Even: k = 4, 8, 12 ──────────────────────────────────── */
    for (uint32_t r = 0; r < 3; r++) {
        int32_t acc = 0;
        for (uint32_t p = 0; p < 5; p++)
            acc = __smlad(uu_packed[p], dct_ee_cos[r][p], acc);
        ceps[4 * (r + 1)] = (int16_t)(acc >> 14);
    }

    /* ── Even-Odd: k = 2, 6, 10 ───────────────────────────────────── */
    for (uint32_t r = 0; r < 3; r++) {
        int32_t acc = 0;
        for (uint32_t p = 0; p < 5; p++)
            acc = __smlad(uv_packed[p], dct_eo_cos[r][p], acc);
        ceps[2 * (2 * r + 1)] = (int16_t)(acc >> 14);
    }

    /* ── Odd: k = 1, 3, 5, 7, 9, 11 (3 at a time) ────────────────── */
    for (uint32_t r = 0; r < 6; r += 3) {
        int32_t acc0 = 0, acc1 = 0, acc2 = 0;
        for (uint32_t p = 0; p < 10; p++) {
            uint32_t v = v_packed[p];
            acc0 = __smlad(v, dct_odd_cos[r + 0][p], acc0);
            acc1 = __smlad(v, dct_odd_cos[r + 1][p], acc1);
            acc2 = __smlad(v, dct_odd_cos[r + 2][p], acc2);
        }
        ceps[2 * (r + 0) + 1] = (int16_t)(acc0 >> 14);
        ceps[2 * (r + 1) + 1] = (int16_t)(acc1 >> 14);
        ceps[2 * (r + 2) + 1] = (int16_t)(acc2 >> 14);
    }
}


/* ══════════════════════════════════════════════════════════════════════
 *  TOP-LEVEL PIPELINE
 *
 *  coefficients = linLog2(((frame .* win) * DHTmat).^2 * filterBank) * DCTmat
 *
 *  1. Hamming window (in-place)
 *  2. DHT-512 (in-place, pruned to bins 3–80)
 *  3. Square bins 3–80 (in-place)
 *  4. Mel filterbank (sparse smlad)
 *  5. Log compress (piecewise linear log2)
 *  6. DCT-II 40→13 (two-level folding)
 * ══════════════════════════════════════════════════════════════════════ */
void mfcc_extract(int16_t *restrict frame,     /* 512 samples, modified */
                  int16_t *restrict ceps_out)  /* 13 coefficients       */
{
    /* Stack buffers */
    int16_t mel_e[NUM_BANDS];       /* 40 × 2 = 80 B */
    int16_t log_mel[NUM_BANDS];     /* 40 × 2 =  80 B */

    apply_hamming(frame);           /*  1792 cyc */
    dht_512(frame);                 /* 18855 cyc */
    square_bins(frame);             /*   234 cyc */
    mel_filterbank(frame, mel_e);   /*   163 cyc */
    log_compress(mel_e, log_mel);   /*   480 cyc */
    dct_40to13(log_mel, ceps_out);  /*   212 cyc */
}