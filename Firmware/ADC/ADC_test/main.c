/*
 * main.c - bring-up test for adc.c / adc.h on the nRF52805
 *
 * What it does:
 *   - starts 16 kHz differential sampling on P0.04 (+) / P0.05 (-)
 *   - for every full buffer (320 samples = 20 ms) it measures the time
 *     since the previous buffer with TIMER1 (should be 20000 us)
 *   - every second (50 buffers = 16000 samples) it updates the g_xxx
 *     results below: mean, min, max, peak-to-peak, RMS, in ADC counts
 *     and in millivolts
 *   - copies the latest buffer into g_snapshot[] so you can dump it
 *     and plot it on your Mac
 *
 * Read the results with GDB ("make gdbserver" + "make gdb"), e.g.
 *     print g_seconds
 *     print g_mean_mV
 *
 * Conversion (differential, gain 1/4, reference VDD/4, 12-bit):
 *     counts = (V(P0.04) - V(P0.05)) / VDD * 2048
 *     so +2047 = +VDD, 0 = equal, -2048 = -VDD
 */

#include <stdint.h>
#include <stdbool.h>
#include "nrf.h"
#include "adc.h"
#include <stddef.h>


#define VDD_MV            1800
#define BUFFERS_PER_SEC   (ADC_SAMPLE_RATE_HZ / ADC_BUF_LEN)     /* 50 */
#define EXPECTED_US       (1000000UL * ADC_BUF_LEN / ADC_SAMPLE_RATE_HZ) /* 20000 */

/* ---------------- Results: read these with the debugger ---------------- */
volatile uint32_t g_seconds;          /* seconds of audio processed          */
volatile uint32_t g_buffers;          /* total full buffers received         */
volatile uint32_t g_overruns;         /* from adc_get_overrun_count()        */

volatile int32_t  g_mean;             /* average over the last second, counts */
volatile int32_t  g_min;              /* lowest sample in the last second     */
volatile int32_t  g_max;              /* highest sample in the last second    */
volatile int32_t  g_p2p;              /* g_max - g_min                        */
volatile uint32_t g_rms;              /* AC RMS (around the mean), counts     */

volatile int32_t  g_mean_mV;          /* the same values in millivolts        */
volatile int32_t  g_p2p_mV;
volatile int32_t  g_rms_mV;

volatile uint32_t g_interval_us;      /* last time between buffers (~20000)   */
volatile uint32_t g_interval_min_us;  /* shortest seen since the last second  */
volatile uint32_t g_interval_max_us;  /* longest seen since the last second   */

volatile bool     g_pass;             /* true if timing looks right and no overruns */

/* Copy of the most recent buffer, for dumping and plotting. */
volatile int16_t  g_snapshot[ADC_BUF_LEN];


/* Integer square root (for RMS, no floating point needed). */
static uint32_t isqrt(uint32_t x)
{
    uint32_t r = 0, bit = 1UL << 30;
    while (bit > x) bit >>= 2;
    while (bit) {
        if (x >= r + bit) { x -= r + bit; r = (r >> 1) + bit; }
        else              { r >>= 1; }
        bit >>= 2;
    }
    return r;
}

static int32_t counts_to_mV(int32_t c)
{
    return (c * VDD_MV) / 2048;
}

/* TIMER1 as a free-running 1 MHz stopwatch. */
static void stopwatch_start(void)
{
    NRF_TIMER1->TASKS_STOP  = 1;
    NRF_TIMER1->TASKS_CLEAR = 1;
    NRF_TIMER1->MODE      = TIMER_MODE_MODE_Timer;
    NRF_TIMER1->BITMODE   = TIMER_BITMODE_BITMODE_32Bit;
    NRF_TIMER1->PRESCALER = 4;                 /* 16 MHz / 2^4 = 1 MHz */
    NRF_TIMER1->TASKS_START = 1;
}

static uint32_t stopwatch_us(void)
{
    NRF_TIMER1->TASKS_CAPTURE[1] = 1;
    return NRF_TIMER1->CC[1];
}


int main(void)
{
    /* Accumulators for one second of audio */
    int32_t  sum = 0;
    uint64_t sum_sq = 0;
    int32_t  mn = 32767, mx = -32768;
    uint32_t bufs_this_sec = 0;
    uint32_t iv_min = 0xFFFFFFFF, iv_max = 0;
    uint32_t last_time = 0;
    bool     have_last = false;

    adc_config();          /* also starts the 32 MHz crystal */
    stopwatch_start();
    adc_start();

    for (;;) {
        int16_t *buf = adc_get_full_buffer();
        if (buf == NULL) {
            continue;                          /* nothing new yet */
        }

        /* --- timing --- */
        uint32_t now = stopwatch_us();
        if (have_last) {
            uint32_t iv = now - last_time;
            g_interval_us = iv;
            if (iv < iv_min) iv_min = iv;
            if (iv > iv_max) iv_max = iv;
        }
        last_time = now;
        have_last = true;

        /* --- statistics --- */
        for (uint32_t i = 0; i < ADC_BUF_LEN; i++) {
            int32_t s = buf[i];
            sum    += s;
            sum_sq += (uint64_t)((int64_t)s * s);
            if (s < mn) mn = s;
            if (s > mx) mx = s;
            g_snapshot[i] = (int16_t)s;
        }

        adc_release_buffer();                  /* done with it */
        g_buffers++;
        g_overruns = adc_get_overrun_count();

        /* --- once per second: publish results --- */
        if (++bufs_this_sec >= BUFFERS_PER_SEC) {
            const uint32_t n = BUFFERS_PER_SEC * ADC_BUF_LEN;   /* 16000 */
            int32_t  mean = sum / (int32_t)n;
            int64_t  var  = (int64_t)(sum_sq / n) - (int64_t)mean * mean;
            if (var < 0) var = 0;

            g_mean = mean;
            g_min  = mn;
            g_max  = mx;
            g_p2p  = mx - mn;
            g_rms  = isqrt((uint32_t)var);

            g_mean_mV = counts_to_mV(mean);
            g_p2p_mV  = counts_to_mV(mx - mn);
            g_rms_mV  = counts_to_mV((int32_t)g_rms);

            g_interval_min_us = iv_min;
            g_interval_max_us = iv_max;

            /* Pass = no lost buffers and every buffer arrived 20 ms
             * apart (+/- 200 us of interrupt jitter). */
            g_pass = (g_overruns == 0)
                  && (iv_min + 200 >= EXPECTED_US)
                  && (iv_max <= EXPECTED_US + 200);

            g_seconds++;

            sum = 0; sum_sq = 0; mn = 32767; mx = -32768;
            bufs_this_sec = 0;
            iv_min = 0xFFFFFFFF; iv_max = 0;
        }
    }
}
