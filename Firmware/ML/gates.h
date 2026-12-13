#ifndef GATES_H
#define GATES_H

#include <stdint.h>

#define MAX_LINES 64

typedef struct
{
    uint32_t t0; // second the line started
    uint8_t bird; // 0..6
    uint16_t n;   // confirmed seconds in this line
    float best;   // highest probability seen
} bird_line;

extern bird_line lines[MAX_LINES]; // log lines kept in RAM until main writes them to SD
extern int n_lines;

void gates_reset(void);
void gates_clear_lines(void);
int gates_second(const float p[8], uint32_t t);

#endif
