#include <stdint.h>
#include <string.h>
#include <math.h>
#include "bird_weights.h"

// Called once per output channel while the model runs, so main can keep taking audio (0 = off)
void (*model_poll)(void) = 0;

// SIMD on the Cortex-M4: SXTB16 turns bytes 0 and 2 of a word into two 16-bit numbers, SMLAD multiplies two
// pairs of 16-bit numbers and adds both products in one instruction. On the PC the same math in plain C.
#if defined(__ARM_FEATURE_DSP)
#include <arm_acle.h>
#define DSP_SXTB16(x) __sxtb16(x)
#define DSP_SMLAD(a, b, c) __smlad(a, b, c)
#define DSP_ROR8(x) __ror(x, 8)
#else
static inline uint32_t DSP_SXTB16(uint32_t x)
{
    return (uint16_t)(int16_t)(int8_t)x | ((uint32_t)(uint16_t)(int16_t)(int8_t)(x >> 16) << 16);
}
static inline int32_t DSP_SMLAD(uint32_t a, uint32_t b, int32_t c)
{
    return c + (int16_t)a * (int16_t)b + (int16_t)(a >> 16) * (int16_t)(b >> 16);
}
static inline uint32_t DSP_ROR8(uint32_t x) { return (x >> 8) | (x << 24); }
#endif

#define INLINE static inline __attribute__((always_inline))

INLINE uint32_t load4(const int8_t *p) // 4 bytes as one word (any alignment)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

// a[0..3] * b[0..3] added to acc: bytes 0 and 2 in one SMLAD, bytes 1 and 3 in another
INLINE int32_t mac4(uint32_t a, uint32_t b, int32_t acc)
{
    acc = DSP_SMLAD(DSP_SXTB16(a), DSP_SXTB16(b), acc);
    return DSP_SMLAD(DSP_SXTB16(DSP_ROR8(a)), DSP_SXTB16(DSP_ROR8(b)), acc);
}

// Dot product function with 32 bits output (4 bytes per step, then the rest one by one)
int32_t dot_int8(const int8_t *a, const int8_t *b, int n)
{
    int32_t x = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4)
        x = mac4(load4(a + i), load4(b + i), x);
    for (; i < n; i++)
        x += a[i] * b[i];
    return x;
}

int8_t requantize(int32_t acc, int32_t m, int shift)
{
    int64_t x = 0;
    x = (int64_t)acc * m;
    x += (int64_t)1 << (shift - 1);
    x = (x >> shift);
    x = (x < 0) ? 0 : x; // ReLU
    x = (x > 127) ? 127 : x;
    return x;
}

void conv1(const int8_t x[13][106],   // padded input
           const int8_t w[64][13][9], // 64 filters, each 13 x 9
           const int32_t bias[64],    // one bias per filter
           const int32_t m[64],       // one shrink multiplier per filter
           const int8_t shift[64],    // one shift per filter
           int8_t y[64][49])          // output
{
    for (int o = 0; o < 64; o++) // each filter
    {
        if (model_poll)
            model_poll();
        for (int t = 0; t < 49; t++) // each output frame
        {
            int32_t acc = bias[o];
            for (int c = 0; c < 13; c++) // each input row: 9 taps = 4 + 4 + 1, no function call
            {
                const int8_t *a = &x[c][2 * t], *b = w[o][c];
                acc = mac4(load4(a), load4(b), acc);
                acc = mac4(load4(a + 4), load4(b + 4), acc);
                acc += a[8] * b[8];
            }
            y[o][t] = requantize(acc, m[o], shift[o]);
        }
    }
}

void depthwise(const int8_t x[64][49], // input
               const int8_t w[64][9],  // 9 weights per channel
               const int32_t bias[64],
               const int32_t m[64],
               const int8_t shift[64],
               int d,            // dilation: 1, 2, 4, 8
               int8_t y[64][49]) // output
{
    for (int c = 0; c < 64; c++) // each channel, no mixing
    {
        if (model_poll)
            model_poll();
        for (int t = 0; t < 49; t++)
        {
            // taps k with 0 <= t + (k - 4) d <= 48; the others fall on the zero padding
            int k0 = (t < 4 * d) ? 4 - t / d : 0;
            int k1 = 4 + (48 - t) / d + 1;
            if (k1 > 9)
                k1 = 9;
            int32_t acc = bias[c];
            const int8_t *xf = &x[c][t + (k0 - 4) * d];
            for (int k = k0; k < k1; k++, xf += d)
                acc += *xf * w[c][k];
            y[c][t] = requantize(acc, m[c], shift[c]);
        }
    }
}

void pointwise(const int8_t x[64][49], // input
               const int8_t w[64][64], // w[out][in]
               const int32_t bias[64],
               const int32_t m[64],
               const int8_t shift[64],
               int8_t y[64][49]) // output
{
    int8_t col[64] __attribute__((aligned(4))); // frame t of all 64 input channels, side by side
    for (int t = 0; t < 49; t++) // one frame at a time, no looking across time
    {
        if (model_poll)
            model_poll();
        for (int i = 0; i < 64; i++)
            col[i] = x[i][t];
        for (int o = 0; o < 64; o += 4) // 4 output channels at once: each column word is unpacked once for all 4
        {
            int32_t a0 = bias[o], a1 = bias[o + 1], a2 = bias[o + 2], a3 = bias[o + 3];
            const int8_t *w0 = w[o], *w1 = w[o + 1], *w2 = w[o + 2], *w3 = w[o + 3];
            for (int i = 0; i < 64; i += 4)
            {
                uint32_t v = load4(col + i);
                uint32_t xe = DSP_SXTB16(v), xo = DSP_SXTB16(DSP_ROR8(v)); // bytes 0, 2 and bytes 1, 3
                v = load4(w0 + i);
                a0 = DSP_SMLAD(xo, DSP_SXTB16(DSP_ROR8(v)), DSP_SMLAD(xe, DSP_SXTB16(v), a0));
                v = load4(w1 + i);
                a1 = DSP_SMLAD(xo, DSP_SXTB16(DSP_ROR8(v)), DSP_SMLAD(xe, DSP_SXTB16(v), a1));
                v = load4(w2 + i);
                a2 = DSP_SMLAD(xo, DSP_SXTB16(DSP_ROR8(v)), DSP_SMLAD(xe, DSP_SXTB16(v), a2));
                v = load4(w3 + i);
                a3 = DSP_SMLAD(xo, DSP_SXTB16(DSP_ROR8(v)), DSP_SMLAD(xe, DSP_SXTB16(v), a3));
            }
            y[o][t] = requantize(a0, m[o], shift[o]);
            y[o + 1][t] = requantize(a1, m[o + 1], shift[o + 1]);
            y[o + 2][t] = requantize(a2, m[o + 2], shift[o + 2]);
            y[o + 3][t] = requantize(a3, m[o + 3], shift[o + 3]);
        }
    }
}

// Turns n scores into weights that add up to 1
void softmax(float *v, int n)
{
    float mx = v[0];
    for (int i = 1; i < n; i++)
        mx = (v[i] > mx) ? v[i] : mx;

    float sum = 0;
    for (int i = 0; i < n; i++)
    {
        v[i] = expf(v[i] - mx); // minus max keeps expf from overflowing
        sum += v[i];
    }
    for (int i = 0; i < n; i++)
        v[i] /= sum;
}

void attn_pool(const int8_t x[64][49], // block 4 output
               float sx,               // real value = x * sx
               const float w[64],      // one score weight per channel
               float b,
               float v[64]) // output: one number per channel
{
    float a[49];
    for (int t = 0; t < 49; t++) // score each frame
    {
        if (model_poll)
            model_poll();
        a[t] = b;
        for (int c = 0; c < 64; c++)
            a[t] += w[c] * x[c][t] * sx;
    }
    softmax(a, 49);

    for (int c = 0; c < 64; c++) // weighted average over time
    {
        if (model_poll)
            model_poll();
        v[c] = 0;
        for (int t = 0; t < 49; t++)
            v[c] += a[t] * x[c][t] * sx;
    }
}

void fc(const float v[64], const float w[8][64], const float b[8], float s[8])
{
    for (int k = 0; k < 8; k++) // each class
    {
        s[k] = b[k];
        for (int c = 0; c < 64; c++)
            s[k] += w[k][c] * v[c];
    }
}

// MFCC of 1 s (98 frames x 13, Q10 from mfcc_stream_frame_raw) -> padded int8 input for conv1
void input_stage(const int16_t mfcc[98][13], int8_t x[13][106])
{
    for (int c = 0; c < 13; c++) // each coefficient
    {
        if (model_poll)
            model_poll(); // soft float: the whole stage takes longer than one 20 ms ADC block
        int32_t sum = 0;
        for (int t = 0; t < 98; t++)
            sum += mfcc[t][c];
        float mean = sum / 98.0f / 1024.0f; // this clip's own mean

        for (int t = 0; t < 98; t++)
        {
            float v = (mfcc[t][c] / 1024.0f - mean) / feat_std[c];
            long q = lrintf(v / in_scale);
            q = (q < -127) ? -127 : q;
            q = (q > 127) ? 127 : q;
            x[c][t + 4] = q; // real frames are columns 4..101
        }
        for (int p = 0; p < 4; p++) // zero padding on both sides
        {
            x[c][p] = 0;
            x[c][102 + p] = 0;
        }
    }
}

// Two buffers: each layer reads one, writes the other.
// Free between model runs, so main keeps the MFCC grid in a and the input x in b.
int8_t model_a[64][49] __attribute__((aligned(4)));
int8_t model_b[64][49] __attribute__((aligned(4)));

// Whole model for 1 s of audio: padded input -> 8 class scores (x may be model_b)
void bird_model_run(const int8_t x[13][106], float scores[8])
{
    int8_t (*a)[49] = model_a;
    int8_t (*b)[49] = model_b;
    float v[64];

    conv1(x, conv1_w, conv1_b, conv1_m, conv1_shift, a);
    for (int k = 0; k < 4; k++) // blocks with dilation 1, 2, 4, 8
    {
        depthwise(a, dw_w[k], dw_b[k], dw_m[k], dw_shift[k], 1 << k, b);
        pointwise(b, pw_w[k], pw_b[k], pw_m[k], pw_shift[k], a);
    }
    attn_pool(a, out_scale, attn_w, attn_b, v);
    fc(v, fc_w, fc_b, scores);
}