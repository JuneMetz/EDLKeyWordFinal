/*
 * main.c - SD card write + read-back test (nRF52805 PCB)
 *
 * Writes 100 lines to TEST.CSV, then reads them back and checks they match.
 * Uses only sd.c / sd.h as they are, plus FatFs.
 *
 * Read the result with GDB:
 *     print g_stage        99 = everything passed
 *     print g_error        0 on success, otherwise the failing call's code
 *     print g_verify_ok    true if the data read back matched
 *
 * Stages: 1 init card   2 open file   3 write   4 sync   5 close
 *         6 read back and compare     99 passed
 */

#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "nrf.h"
#include "sd.h"
#include "ff.h"

volatile int      g_stage;
volatile int      g_error;
volatile uint32_t g_lines_written;
volatile bool     g_verify_ok;

static char expect[1024];     /* copy of everything written this run */

static void delay_ms(uint32_t ms)
{
    while (ms--) {
        for (volatile uint32_t i = 0; i < 6400; i++) { }
    }
}

static uint32_t utoa_dec(uint32_t v, char *out)
{
    char tmp[10];
    uint32_t n = 0, len = 0;
    do { tmp[n++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (n) { out[len++] = tmp[--n]; }
    return len;
}

static void fail(int stage, int err)
{
    g_stage = stage;
    g_error = err;
    sd_log_close();
    for (;;) { }              /* stop here; read g_stage / g_error */
}

int main(void)
{
    int rc;
    uint32_t expect_len = 0;

    delay_ms(100);            /* let the card's supply settle */

    /* 1. Wake the card */
    g_stage = 1;
    rc = sd_init();
    if (rc != 0) fail(1, rc);

    /* 2. Mount and open TEST.CSV for appending */
    g_stage = 2;
    rc = sd_log_open("TEST.CSV");
    if (rc != 0) fail(2, rc);

    /* 3. Write 100 lines: "line,0" ... "line,99" */
    g_stage = 3;
    for (uint32_t i = 0; i < 100; i++) {
        char line[16];
        uint32_t n = 0;
        memcpy(line, "line,", 5);
        n = 5;
        n += utoa_dec(i, &line[n]);
        line[n++] = '\n';

        rc = sd_log_write(line, n);
        if (rc != 0) fail(3, rc);

        memcpy(&expect[expect_len], line, n);
        expect_len += n;
        g_lines_written = i + 1;
    }

    /* 4. Force the data onto the card */
    g_stage = 4;
    rc = sd_log_sync();
    if (rc != 0) fail(4, rc);

    /* 5. Close and unmount */
    g_stage = 5;
    sd_log_close();

    /* 6. Mount again, read the last expect_len bytes, compare */
    g_stage = 6;
    {
        static FATFS fs2;
        static FIL   f2;
        static char  back[1024];
        UINT got = 0;

        if (f_mount(&fs2, "", 1) != FR_OK)                     fail(6, -1);
        if (f_open(&f2, "TEST.CSV", FA_READ) != FR_OK)         fail(6, -2);
        if (f_size(&f2) < expect_len)                          fail(6, -3);
        if (f_lseek(&f2, f_size(&f2) - expect_len) != FR_OK)   fail(6, -4);
        if (f_read(&f2, back, expect_len, &got) != FR_OK
            || got != expect_len)                              fail(6, -5);
        f_close(&f2);
        f_mount(NULL, "", 0);

        if (memcmp(back, expect, expect_len) != 0)             fail(6, -6);
    }

    g_verify_ok = true;
    g_stage = 99;             /* all passed */
    for (;;) { }
}