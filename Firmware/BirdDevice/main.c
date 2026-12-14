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
#define LED_PIN 20                                      // LED D3 (P0.20, high = on)
#define LED_SECONDS 2                                   // LED stays on this long after a detection

static const char *bird_name[7] = {"robin", "oriole", "bluejay", "wren", "phoebe", "catbird", "hawk"};

static int16_t ring[RING][ADC_BUF_LEN];
static int ring_in = 0, ring_out = 0;
uint32_t dropped = 0; // blocks lost because the ring was full

static mfcc_state_t st;
static int16_t win[MFCC_FRAME_LEN]; // newest samples of this second
static int n_win = 0;
// The MFCC grid has its own buffer, so the next second's MFCC can fill it while the model runs.
// The model input lives in the model's buffer b (input_stage copies the grid there first).
static int16_t mfcc[MFCC_FRAMES][MFCC_CEPS];
#define x ((int8_t (*)[106])model_b)
static int n_frames = 0;
static int blocks = 0, run = 0;
static int32_t dc = 0; // ADC offset x 256
static int sd_ok = 0;

// The scores of each second are kept here so J-Link can read them while the chip runs (live_view.py, live_mic.py).
// In every build, so the real device can be watched too. 44 bytes of RAM.
float test_p[8];                   // probabilities of the last scored second
volatile uint32_t test_t = 0;      // that second's number (0 = nothing scored yet)
volatile uint32_t test_logged = 0; // log lines made so far

#ifdef TEST_AUDIO
// Test build: the ADC timer still paces every 20 ms block, but the samples come from a phoebe clip in flash, looped.
#include "test_clip.h"
static uint32_t clip_pos = 0;
#endif

#ifdef LIVE_AUDIO
// Live build: the laptop writes 20 ms blocks of its own audio (12-bit counts) into this mailbox over J-Link.
// The ADC timer still paces the chip: every 20 ms it takes the next block. Nothing is processed until the first
// block arrives; after that an empty mailbox gives a silent block and counts an underrun.
#define LIVE_SLOTS 4
#define LIVE_MAGIC 0x4C495645u // "LIVE": tells the laptop that main() has started
struct live_box
{
    volatile uint32_t magic;
    volatile uint32_t wr;       // blocks written by the laptop
    volatile uint32_t rd;       // blocks taken by the chip
    volatile uint32_t underrun; // ADC blocks that found the mailbox empty
    int16_t blk[LIVE_SLOTS][ADC_BUF_LEN];
} live_box;
#endif

// Move a full ADC buffer into the ring and give it back to the driver
static void take_audio(void)
{
    int16_t *buf = adc_get_full_buffer();
    if (buf == NULL)
        return;
#ifdef TEST_AUDIO
    memcpy(buf, &test_clip[clip_pos], ADC_BUF_LEN * sizeof buf[0]);
    clip_pos = (clip_pos + ADC_BUF_LEN) % TEST_CLIP_LEN;
#endif
#ifdef LIVE_AUDIO
    if (live_box.wr == 0)
    {
        adc_release_buffer(); // the laptop has not started yet
        return;
    }
    if (live_box.wr != live_box.rd)
    {
        memcpy(buf, live_box.blk[live_box.rd % LIVE_SLOTS], ADC_BUF_LEN * sizeof buf[0]);
        live_box.rd++;
    }
    else
    {
        memset(buf, 0, ADC_BUF_LEN * sizeof buf[0]);
        live_box.underrun++;
    }
#endif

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

// Turn one waiting block into MFCC frames. Returns 0 when the ring is empty.
static int process_block(void)
{
    if (ring_out == ring_in)
        return 0;
    int16_t *b = ring[ring_out];
    clean(b);
    add_block(b, run);
    ring_out = (ring_out + 1) % RING;
    blocks++;
    return 1;
}

// Called by the model about every half millisecond: take new audio and keep the MFCC up to date,
// so the ring never fills while the model runs (the model takes about 0.3 s, the ring holds 80 ms)
static void poll_during_model(void)
{
    take_audio();
    if (blocks < BLOCKS_PER_SEC)
        process_block(); // one block per call (about 9 ms): several in a row let the ADC buffer wait over 20 ms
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
    {
        gates_clear_lines(); // no card: drop the lines so RAM never fills and the LED keeps showing detections
        return;
    }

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
    int led_left = LED_SECONDS; // on for the first seconds after power-on: shows the board started
    float p[8];

    NRF_POWER->DCDCEN = 1; // DC/DC regulator instead of the LDO: less current; the board has its inductors (L2, L3)
#ifdef LIVE_AUDIO
    live_box.magic = LIVE_MAGIC;
#endif
    NRF_P0->DIRSET = 1UL << LED_PIN;
    NRF_P0->OUTSET = 1UL << LED_PIN;
    gates_reset();
    sd_ok = (sd_init() == 0 && sd_log_open("BIRDS.CSV") == 0);
    adc_config();
    model_poll = poll_during_model; // audio and MFCC keep going while the model runs
    adc_start();

    for (;;)
    {
        take_audio();
        if (blocks < BLOCKS_PER_SEC)
        {
            if (!process_block())
                __WFE(); // sleep until the next ADC interrupt
            continue;
        }

        // End of one second: copy the grid into the model input, then start the next second
        // before the model runs, so its blocks can be processed during the model
        int sound = mfcc_next_gain(&st); // 0 = this second was silent
        int was_run = run;
        int ready = run && sound && n_frames == MFCC_FRAMES;
        if (ready)
        {
            model_poll = take_audio; // only collect audio here: the MFCC grid is still being read
            input_stage(mfcc, x);
            model_poll = poll_during_model;
        }
        run = st.have_gain; // the first second only measures loudness
        blocks = 0;
        n_win = 0;
        n_frames = 0;

        if (was_run)
        {
            int before = n_lines;
            if (ready)
            {
                bird_model_run(x, p);
                softmax(p, 8);
                gates_second(p, t);
            }
            else
                gates_second(quiet, t);
            if (n_lines > before)
                led_left = LED_SECONDS + 1; // a bird was logged this second
            memcpy(test_p, ready ? p : quiet, sizeof test_p); // for J-Link (live_view.py)
            test_logged += n_lines - before;
            test_t = t;
        }
        if (led_left > 0 && --led_left == 0)
            NRF_P0->OUTCLR = 1UL << LED_PIN;
        else if (led_left > 0)
            NRF_P0->OUTSET = 1UL << LED_PIN;
        t++;

        if (n_lines >= WRITE_AT || (n_lines > 0 && t - last_write >= WRITE_EVERY))
        {
            write_lines();
            last_write = t;
        }
    }
}
