/* arm_emul.h: plain C versions of the Cortex-M4 DSP instructions June's code uses, so the SAME
 * mfcc_fixed.c can be compiled and tested on a PC. On the chip, arm_acle.h is used instead. */
#ifndef ARM_EMUL_H
#define ARM_EMUL_H
#include <stdint.h>

static inline int32_t lo16(uint32_t x) { return (int16_t)(x & 0xFFFF); }
static inline int32_t hi16(uint32_t x) { return (int16_t)(x >> 16); }
static inline uint32_t mk16(int32_t hi, int32_t lo) { return ((uint32_t)(hi & 0xFFFF) << 16) | (uint32_t)(lo & 0xFFFF); }
static inline int32_t sat16(int32_t v) { return v > 32767 ? 32767 : (v < -32768 ? -32768 : v); }

static inline int32_t __smlad(uint32_t x, uint32_t y, int32_t acc) { return acc + lo16(x) * lo16(y) + hi16(x) * hi16(y); }
static inline int32_t __smulbb(uint32_t x, uint32_t y) { return lo16(x) * lo16(y); }
static inline int32_t __smultt(uint32_t x, uint32_t y) { return hi16(x) * hi16(y); }
static inline int32_t __smulbt(uint32_t x, uint32_t y) { return lo16(x) * hi16(y); }
static inline int32_t __smultb(uint32_t x, uint32_t y) { return hi16(x) * lo16(y); }
static inline uint32_t __shadd16(uint32_t x, uint32_t y) { return mk16((hi16(x) + hi16(y)) >> 1, (lo16(x) + lo16(y)) >> 1); }
static inline uint32_t __shsub16(uint32_t x, uint32_t y) { return mk16((hi16(x) - hi16(y)) >> 1, (lo16(x) - lo16(y)) >> 1); }
/* SHASX: hi = (x.hi + y.lo) / 2, lo = (x.lo - y.hi) / 2 */
static inline uint32_t __shasx(uint32_t x, uint32_t y) { return mk16((hi16(x) + lo16(y)) >> 1, (lo16(x) - hi16(y)) >> 1); }
static inline uint32_t __qadd16(uint32_t x, uint32_t y) { return mk16(sat16(hi16(x) + hi16(y)), sat16(lo16(x) + lo16(y))); }
static inline uint32_t __qsub16(uint32_t x, uint32_t y) { return mk16(sat16(hi16(x) - hi16(y)), sat16(lo16(x) - lo16(y))); }
static inline uint32_t __ror(uint32_t x, uint32_t n) { n &= 31; return n ? (x >> n) | (x << (32 - n)) : x; }
static inline uint32_t __rbit(uint32_t x)
{
    uint32_t r = 0;
    for (int i = 0; i < 32; i++) { r = (r << 1) | (x & 1u); x >>= 1; }
    return r;
}
#endif
