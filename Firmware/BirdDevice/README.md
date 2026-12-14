# BirdDevice: the bird logger on the nRF52805

`main.c` runs the whole chain on the chip, once per second:
mic audio (ADC) -> 98 MFCC frames (`../Features/mfcc_june.c`) -> model (`../ML/model.c`) -> gates (`../ML/gates.c`)
-> confirmed birds written to `BIRDS.CSV` on the SD card.

SD line format: `second,bird,percent`, for example `12,wren,91`. Lines are kept in RAM and written
when 48 are waiting or every 30 seconds (`WRITE_AT`, `WRITE_EVERY` in `main.c`), so a test shorter than 30 seconds can
show an empty file, and a power loss can lose up to the last 30 seconds of lines.

## Build and flash

```
make            # build/app.hex, prints flash and RAM use (full list in build/app.map)
make flash      # program the board with nrfutil (J-Link)
make gdbserver  # then "make gdb" in a second terminal; "print dropped" should stay 0
```

The Makefile is Aarushi's SD_test Makefile with our sources added. It uses the MDK, CMSIS and FatFs in
`../SPI/SD_test` and the tested ADC driver in `../ADC/ADC_test`.

## Measured from the ARM build (2026-12-13)

arm-none-eabi-gcc 14.2.1, `-Os`, Cortex-M4, soft float, 4 KB stack, no heap.

| | Used | Of | Free |
|---|---|---|---|
| Flash (text + data) | 56,584 B | 192 KB | about 140 KB |
| RAM: variables (end of bss in the map: 0x2000370C) | 14,092 B | | |
| RAM: stack (set in Makefile, 0x20005000 to 0x20006000) | 4,096 B | | |
| RAM total | 18,188 B | 24 KB | 6,388 B |

Largest RAM users:

| What | Bytes |
|---|---|
| ADC ring in `main.c` (keeps audio while the model runs) | 3,200 |
| `model_a` (model layers, and the MFCC grid between model runs) | 3,136 |
| `model_b` (model layers, and the model input between model runs) | 3,136 |
| ADC ping-pong buffers (`adc.c`) | 1,280 |
| MFCC window (last 480 samples) | 960 |
| FatFs | 560 |
| Log lines (64 x 8 B) | 512 |
| MFCC state (PCEN M) | 352 |
| C library internals | 452 |

Largest flash users: model weights `pw_w` 16,384 B, `conv1_w` 7,488 B, `dw_w` 2,304 B, `fc_w` 2,048 B.

Stack: the deepest function is `mfcc_stream_frame_raw` at 3,360 B (gcc `-fstack-usage`), so the peak is about
3.5 KB of the 4 KB stack. If the board behaves strangely, raise `__STACK_SIZE` to 5120 first: it fits.

## Tested on the PC (fake ADC and SD)

The same `main.c` with a fake ADC that feeds a recording and a fake SD that prints the lines:
a 530 s bird playlist gave exactly the same probabilities every second as a plain reference loop, 0 blocks dropped,
96 lines written. `../ML/test_model.c` (golden clip, input stage, gates) passes.

## Not measured yet (needs the board)

- Time per second for MFCC and the model (cycle counter)
- Real stack use and `dropped` / ADC overruns on the chip
- Power
