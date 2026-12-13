#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>

int32_t dot_int8(const int8_t *a, const int8_t *b, int n);

int8_t requantize(int32_t acc, int32_t m, int shift);

void conv1(const int8_t x[13][106], const int8_t w[64][13][9],
           const int32_t bias[64], const int32_t m[64], const int8_t shift[64],
           int8_t y[64][49]);

void depthwise(const int8_t x[64][49], const int8_t w[64][9],
               const int32_t bias[64], const int32_t m[64], const int8_t shift[64],
               int d, int8_t y[64][49]);

void pointwise(const int8_t x[64][49], const int8_t w[64][64],
               const int32_t bias[64], const int32_t m[64], const int8_t shift[64],
               int8_t y[64][49]);

void softmax(float *v, int n);
void attn_pool(const int8_t x[64][49], float sx, const float w[64], float b, float v[64]);
void fc(const float v[64], const float w[8][64], const float b[8], float s[8]);
void bird_model_run(const int8_t x[13][106], float scores[8]);
void input_stage(const int16_t mfcc[98][13], int8_t x[13][106]);

#include "golden.h"
#include "gates.h"

// Phoebe gate: cutoff 0.85, needs 2 such seconds within the last 5
void gates_test(void)
{
    float phoebe[8] = {0, 0, 0, 0, 0.90f, 0, 0, 0.10f};
    float quiet[8] = {0, 0, 0, 0, 0.05f, 0, 0, 0.95f};

    gates_reset();
    int a = gates_second(phoebe, 0); // 1 of 2: not yet
    int b = gates_second(quiet, 1);
    int c = gates_second(phoebe, 2); // 2 of 2 within 5 s: log Phoebe (4)
    int d = gates_second(phoebe, 3); // still open: another line
    for (uint32_t s = 4; s < 40; s++) // the device feeds every second
        gates_second(quiet, s);
    int e = gates_second(phoebe, 40); // only 1 in the last 5 s
    int f = gates_second(phoebe, 41); // 2 again: another line
    printf("gates: %d %d %d %d %d %d  lines=%d  first: t=%u\n", a, b, c, d, e, f, n_lines, lines[0].t);
}

// Real robin clip through the whole C model, compared with the Python export
void golden_test(void)
{
    static int8_t x[13][106];
    for (int c = 0; c < 13; c++)
        for (int f = 0; f < 98; f++)
            x[c][f + 4] = golden_x[c][f];

    float s[8];
    bird_model_run(x, s);

    float worst = 0;
    int best = 0;
    for (int k = 0; k < 8; k++)
    {
        float diff = fabsf(s[k] - golden_scores[k]);
        worst = (diff > worst) ? diff : worst;
        best = (s[k] > s[best]) ? k : best;
        printf("class %d: C %8.4f  Python %8.4f\n", k, s[k], golden_scores[k]);
    }
    printf("golden: largest score difference %.6f, C picks class %d, label %d -> %s\n",
           worst, best, golden_label, (worst < 1e-3f && best == golden_label) ? "PASS" : "FAIL");
}

// Real robin MFCC through the input stage, compared with Python's int8 input, then the whole model
void input_test(void)
{
    static int8_t x[13][106];
    input_stage(golden_mfcc, x);

    int off = 0, worst = 0, pad = 0;
    for (int c = 0; c < 13; c++)
    {
        for (int f = 0; f < 98; f++)
        {
            int d = abs(x[c][f + 4] - golden_x[c][f]);
            off += (d != 0);
            worst = (d > worst) ? d : worst;
        }
        for (int p = 0; p < 4; p++)
            pad += (x[c][p] != 0) + (x[c][102 + p] != 0);
    }

    float s[8];
    bird_model_run(x, s);
    float sd = 0;
    for (int k = 0; k < 8; k++)
    {
        float d = fabsf(s[k] - golden_scores[k]);
        sd = (d > sd) ? d : sd;
    }
    printf("input: %d of 1274 values differ (largest %d), padding nonzero %d, score difference %.6f -> %s\n",
           off, worst, pad, sd, (worst <= 1 && off <= 13 && pad == 0 && sd < 0.05f) ? "PASS" : "FAIL");
}

int main()
{
    int8_t a[5] = {25, 14, -61, -115, -127};
    int8_t b[5] = {2, -1, 0, 1, 1};
    printf("%d\n", dot_int8(a, b, 5));
    printf("%d\n", requantize(52000, 6453, 24));
    printf("%d\n", requantize(1900000, 6453, 24));
    printf("%d\n", requantize(-52000, 6453, 24)); // expect 0
    printf("%d\n", requantize(54340, 6453, 24));  // expect 21

    static int8_t x[13][106]; // static = starts as all zeros
    static int8_t w[64][13][9];
    static int32_t bias[64]; // all 0
    static int32_t m[64];
    static int8_t shift[64];
    static int8_t y[64][49];

    for (int c = 0; c < 13; c++)
        for (int f = 0; f < 98; f++)
            x[c][f + 4] = 1; // real frames are columns 4..101; padding stays 0

    for (int o = 0; o < 64; o++)
    {
        for (int c = 0; c < 13; c++)
            for (int k = 0; k < 9; k++)
                w[o][c][k] = 1;
        m[o] = 1 << 24; // m / 2^24 = 1, so the shrink step changes nothing
        shift[o] = 24;
    }

    conv1(x, w, bias, m, shift, y);
    printf("y[0][0]=%d  y[0][10]=%d  y[0][48]=%d\n", y[0][0], y[0][10], y[0][48]);

    static int8_t dx[64][49];
    static int8_t dw[64][9];
    static int8_t dy[64][49];

    for (int c = 0; c < 64; c++)
    {
        for (int t = 0; t < 49; t++)
            dx[c][t] = 1;
        for (int k = 0; k < 9; k++)
            dw[c][k] = 1;
    }

    depthwise(dx, dw, bias, m, shift, 2, dy); // expect 5 9 5
    printf("d=2: dy[0][0]=%d  dy[0][10]=%d  dy[0][48]=%d\n", dy[0][0], dy[0][10], dy[0][48]);
    depthwise(dx, dw, bias, m, shift, 8, dy); // expect 5 7 5
    printf("d=8: dy[0][0]=%d  dy[0][24]=%d  dy[0][48]=%d\n", dy[0][0], dy[0][24], dy[0][48]);

    static int8_t pw[64][64];
    for (int o = 0; o < 64; o++)
        for (int i = 0; i < 64; i++)
            pw[o][i] = (i <= o) ? 1 : 0; // output o sums inputs 0..o

    pointwise(dx, pw, bias, m, shift, dy); // expect 1 10 64
    printf("pw: dy[0][5]=%d  dy[9][5]=%d  dy[63][5]=%d\n", dy[0][5], dy[9][5], dy[63][5]);

    float sm[3] = {2, 0, 0};
    softmax(sm, 3); // expect 0.79 0.11 0.11
    printf("softmax: %.2f %.2f %.2f\n", sm[0], sm[1], sm[2]);

    static float aw[64]; // all 0: every frame scores the same
    float v[64];
    attn_pool(dx, 0.5f, aw, 0, v); // all frames equal, so v = plain average = 1 * 0.5
    printf("pool: v[0]=%.3f  v[63]=%.3f\n", v[0], v[63]);

    static float fw[8][64];
    float fb[8], s[8];
    for (int k = 0; k < 8; k++)
    {
        for (int c = 0; c < 64; c++)
            fw[k][c] = 1;
        fb[k] = k;
    }
    fc(v, fw, fb, s); // expect 64 * 0.5 + k = 32 + k
    printf("fc: s[0]=%.1f  s[7]=%.1f\n", s[0], s[7]);

    golden_test();
    input_test();
    gates_test(); // expect -1 -1 4 4 -1 4  lines=3  first: t=2
    return 0;
}
