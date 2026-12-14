#include <stdint.h>
#include <string.h>
#include "nrf.h"
#include "adc.h"
#include "sd.h"
#include "mfcc_june.h"
#include "gates.h"

void input_stage(const int16_t mfcc[98][13], int8_t x[13][106]);
void bird_model_run(const int8_t x[13][106], float scores[8]);
void softmax(float *v, int n);
extern void (*model_poll)(void);
extern int8_t model_a[64][49], model_b[64][49];

#define BLOCKS_PER_SEC (ADC_SAMPLE_RATE_HZ / ADC_BUF_LEN) // 50 blocks of 20 ms
#define RING 5                                          // holds 4 blocks (80 ms) while the model runs
#define WRITE_AT 48                                     // write when 48 lines wait (RAM holds 64)
#define WRITE_EVERY 30                                  // or every 30 seconds

static const char *bird_name[7] = {"robin", "oriole", "bluejay", "wren", "phoebe", "catbird", "hawk"};

static int16_t ring[RING][ADC_BUF_LEN];
static int ring_in = 0, ring_out = 0;
uint32_t dropped = 0; // blocks lost because the ring was full

static mfcc_state_t st;
static int16_t win[MFCC_FRAME_LEN]; // newest samples of this second
static int n_win = 0;
// The model's buffers are free until the second ends: the MFCC grid lives in a, the model input in b
#define mfcc ((int16_t (*)[MFCC_CEPS])model_a)
#define x ((int8_t (*)[106])model_b)
static int n_frames = 0;
static int32_t dc = 0; // ADC offset x 256
static int sd_ok = 0;

// Move a full ADC buffer into the ring and give it back to the driver
static void take_audio(void)
{
    int16_t *buf = adc_get_full_buffer();
    if (buf == NULL)
        return;

    if ((ring_in + 1) % RING == ring_out)
        dropped++;
    else
    {
        memcpy(ring[ring_in], buf, sizeof ring[0]);
        ring_in = (ring_in + 1) % RING;
    }
    adc_release_buffer();
}

// 12-bit ADC counts -> 16-bit audio around 0
static void clean(int16_t *b)
{
    for (int i = 0; i < ADC_BUF_LEN; i++)
    {
        dc += (b[i] * 256 - dc) / 1024; // slow average = offset
        int32_t v = (b[i] - dc / 256) * 16;
        b[i] = (v > 32767) ? 32767 : (v < -32768) ? -32768 : v;
    }
}

// Frame t of a second = samples 160t .. 160t+479, so 98 frames per second
static void add_block(const int16_t *b, int run)
{
    mfcc_observe(&st, b, ADC_BUF_LEN); // loudness -> gain for the next second
    if (!run)
        return;

    for (int i = 0; i < ADC_BUF_LEN; i++)
    {
        win[n_win++] = b[i];
        if (n_win == MFCC_FRAME_LEN)
        {
            mfcc_stream_frame_raw(&st, win, mfcc[n_frames++]);
            memmove(win, win + MFCC_HOP, (MFCC_FRAME_LEN - MFCC_HOP) * sizeof win[0]);
            n_win = MFCC_FRAME_LEN - MFCC_HOP;
        }
    }
}

static int utoa_dec(uint32_t v, char *s)
{
    char tmp[10];
    int n = 0;
    do
    {
        tmp[n++] = '0' + v % 10;
        v /= 10;
    } while (v);
    for (int i = 0; i < n; i++)
        s[i] = tmp[n - 1 - i];
    return n;
}

// One line per log entry: second,bird,percent
static void write_lines(void)
{
    if (!sd_ok)
        sd_ok = (sd_init() == 0 && sd_log_open("BIRDS.CSV") == 0);
    if (!sd_ok)
        return; // keep the lines, try again next time

    char line[24];
    for (int i = 0; i < n_lines; i++)
    {
        int n = utoa_dec(lines[i].t, line);
        line[n++] = ',';
        for (const char *c = bird_name[lines[i].bird]; *c; c++)
            line[n++] = *c;
        line[n++] = ',';
        n += utoa_dec(lines[i].pct, &line[n]);
        line[n++] = '\n';
        sd_log_write(line, n);
    }
    sd_ok = (sd_log_sync() == 0);
    gates_clear_lines();
}

int main(void)
{
    static const float quiet[8] = {0, 0, 0, 0, 0, 0, 0, 1};
    uint32_t t = 0, last_write = 0;
    int blocks = 0, run = 0;
    float p[8];

    gates_reset();
    sd_ok = (sd_init() == 0 && sd_log_open("BIRDS.CSV") == 0);
    adc_config();
    model_poll = take_audio; // audio keeps coming in while the model runs
    adc_start();

    for (;;)
    {
        take_audio();
        if (ring_out == ring_in)
        {
            __WFE(); // sleep until the next ADC interrupt
            continue;
        }

        int16_t *b = ring[ring_out];
        clean(b);
        add_block(b, run);
        ring_out = (ring_out + 1) % RING;
        if (++blocks < BLOCKS_PER_SEC)
            continue;

        // End of one second
        int sound = mfcc_next_gain(&st); // 0 = this second was silent
        if (run)
        {
            if (sound && n_frames == MFCC_FRAMES)
            {
                input_stage(mfcc, x);
                bird_model_run(x, p);
                softmax(p, 8);
                gates_second(p, t);
            }
            else
                gates_second(quiet, t);
        }
        run = st.have_gain; // the first second only measures loudness
        blocks = 0;
        n_win = 0;
        n_frames = 0;
        t++;

        if (n_lines >= WRITE_AT || (n_lines > 0 && t - last_write >= WRITE_EVERY))
        {
            write_lines();
            last_write = t;
        }
    }
}
