#ifndef MFCC_FIXED_H
#define MFCC_FIXED_H
#include <stdint.h>

#define MFCC_FS         16000
#define MFCC_FRAME_LEN  480     /* 30 ms window (training recipe) */
#define MFCC_HOP        160     /* 10 ms */
#define MFCC_FFT_N      512     /* window zero padded to 512 for the radix-2 DHT */
#define MFCC_FRAMES     98      /* (16000 - 480) / 160 + 1 */
#define MFCC_BANDS      40
#define MFCC_CEPS       13

/* PCEN state carried across frames and seconds (40 floats = 160 bytes). Zero it at boot. */
typedef struct {
    uint32_t M[MFCC_BANDS]; int started; float gain;          /* PCEN state (+ gain of the old per-second path) */
    int64_t ss; int32_t peak; uint32_t nobs;              /* causal gain: loudness of the running second */
    int shift; float gE; int have_gain;                   /* causal gain in use for this second */
} mfcc_state_t;

/* CHIP (causal gain, FIX 12): call mfcc_observe on every new raw sample block, mfcc_next_gain at the end of
 * each second, and mfcc_stream_frame_raw for frames 0..97 of each second (raw samples, no normalizing). */
void mfcc_observe(mfcc_state_t *st, const int16_t *x, uint32_t n);
int mfcc_next_gain(mfcc_state_t *st);
void mfcc_stream_frame_raw(mfcc_state_t *st, const int16_t *raw480, int16_t *ceps13);

/* PC (training), causal: prev = previous raw second or NULL. Returns 0 for silence. */
int mfcc_clip_causal(const int16_t *prev16000, const int16_t *cur16000, float feat[MFCC_FRAMES][MFCC_CEPS]);

/* CHIP: normalize one second (-20 dBFS RMS, peak <= 0.99) and rescale PCEN's M for the gain change.
 * Call once per second before its frames. Returns 0 for digital silence. */
int mfcc_normalize_second(mfcc_state_t *st, const int16_t *in16000, int16_t *out16000);

/* CHIP: one 480-sample frame (take a new one every 160 samples) -> 13 coefficients, Q10 int16. */
void mfcc_stream_frame(mfcc_state_t *st, const int16_t *samples480, int16_t *ceps13);

/* PC (training): one 1 s clip (16,000 int16, already -20 dBFS RMS) -> 98 x 13 float, PCEN warmed up on
 * the same clip. Before the division by the 13 train stds and the clip mean removal. */
void mfcc_clip(const int16_t *x16000, float feat[MFCC_FRAMES][MFCC_CEPS]);

/* Mel energies (40) of one 480-sample frame. */
void mfcc_frame_energy(const int16_t *samples480, uint32_t *E40);

/* Test hook: windowed + zero padded DHT-512 of one frame. */
void mfcc_debug_dht(const int16_t *samples480, int16_t *out512);
#endif
