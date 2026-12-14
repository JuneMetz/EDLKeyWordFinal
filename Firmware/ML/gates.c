#include <stdint.h>
#include "gates.h"

// Per bird gates (ML/Inference/per_bird_rule_gates.json, tuned on validation playlists).
// A bird is logged when, in its last `memory` seconds, at least `confirm` seconds had it on top with >= cutoff.
// Order: Robin, Oriole, Blue Jay, Wren, Phoebe, Catbird, Hawk (class 7 = no bird, never logged)
static const float cutoff[7] = {0.55f, 0.80f, 0.50f, 0.75f, 0.85f, 0.40f, 0.95f};
static const int confirm[7] = {3, 3, 4, 2, 2, 4, 2};
static const int memory[7] = {10, 20, 10, 20, 5, 10, 20};

#define NO_BIRD 7
#define HISTORY 20 // longest memory above

static uint8_t hist_k[HISTORY]; // top class of each recent second (ring buffer)
static float hist_p[HISTORY];   // its probability
static int head = 0;            // where the next second goes
static int filled = 0;          // how many seconds are stored (max HISTORY)

bird_line lines[MAX_LINES];
int n_lines = 0;

void gates_reset(void)
{
    head = 0;
    filled = 0;
    gates_clear_lines();
}

// After main has written lines[] to the SD card: empty the list (the history is kept)
void gates_clear_lines(void)
{
    n_lines = 0;
}

static void log_bird(int b, float p, uint32_t t)
{
    if (n_lines == MAX_LINES) // full: main must write lines to SD, then call gates_clear_lines()
        return;
    lines[n_lines++] = (bird_line){t, (uint8_t)b, (uint8_t)(p * 100 + 0.5f)};
}

// p: the 8 probabilities of one second (softmax of the model scores), t: seconds since start.
// Returns the bird logged this second, or -1.
int gates_second(const float p[8], uint32_t t)
{
    int k = 0;
    for (int c = 1; c < 8; c++)
        k = (p[c] > p[k]) ? c : k;

    hist_k[head] = (uint8_t)k;
    hist_p[head] = p[k];
    head = (head + 1) % HISTORY;
    filled = (filled < HISTORY) ? filled + 1 : HISTORY;

    if (k == NO_BIRD || p[k] < cutoff[k])
        return -1;

    int count = 0;
    int look = (memory[k] < filled) ? memory[k] : filled;
    for (int j = 1; j <= look; j++) // newest second first
    {
        int i = (head - j + HISTORY) % HISTORY;
        if (hist_k[i] == k && hist_p[i] >= cutoff[k])
            count++;
    }
    if (count < confirm[k])
        return -1;

    log_bird(k, p[k], t);
    return k;
}
