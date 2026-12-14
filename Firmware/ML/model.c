#include <stdint.h>
#include <math.h>
#include "bird_weights.h"

// Called once per output channel while the model runs, so main can keep taking audio (0 = off)
void (*model_poll)(void) = 0;

// Dot product function with 32 bits output
int32_t dot_int8(const int8_t *a, const int8_t *b, int n)
{
    int32_t x = 0;
    for (int i = 0; i < n; i++)
    {
        x += a[i] * b[i];
    }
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
            for (int c = 0; c < 13; c++) // each input row
                acc += dot_int8(&x[c][2 * t], w[o][c], 9);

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
            int32_t acc = bias[c];
            for (int k = 0; k < 9; k++)
            {
                int f = t + (k - 4) * d;
                if (f >= 0 && f < 49) // outside = zero padding
                    acc += x[c][f] * w[c][k];
            }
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
    for (int o = 0; o < 64; o++) // each output channel
    {
        if (model_poll)
            model_poll();
        for (int t = 0; t < 49; t++) // one frame at a time, no looking across time
        {
            int32_t acc = bias[o];
            for (int i = 0; i < 64; i++) // mix all 64 input channels
                acc += x[i][t] * w[o][i];

            y[o][t] = requantize(acc, m[o], shift[o]);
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