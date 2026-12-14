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

On Windows with the nRF52-DK's J-Link (no nrfutil), `flash.bat` programs one of the three builds:

```
flash normal   # build\app.hex       the real device: board mic, ADC, SD
flash test     # build_test\app.hex  stored phoebe clip
flash live     # build_live\app.hex  laptop audio (live_mic.py)
```

## Watching the chip

Every build keeps the last second's probabilities in `test_p`, `test_t` and `test_logged` (44 bytes of RAM), so the
laptop can read them over J-Link while the chip runs. Reading RAM does not stop the chip.

```
python live_view.py             # normal build: what the real device hears, one row per second
python live_view.py build_test  # test build
```

Each row: second, top bird, score, and `LOGGED` when a log line was made, plus a warning if audio was dropped or ADC
blocks were lost. Wiring: board pin 1 to DK VTG, pin 4 to SWDCLK, pin 5 to SWDIO, both boards on the same laptop USB.
With the SD card working, the same lines are also in `BIRDS.CSV`.

## Test build with stored audio

```
make TEST=1                     # build_test/app.hex
python live_view.py build_test  # shows the chip's scores every second over J-Link
```

`make TEST=1` builds the same firmware with `TEST_AUDIO` defined. The ADC timer still sets the pace of every 20 ms
block, but `main.c` fills each block from `test_clip.h`: 4 s of an Eastern Phoebe (`../Features/XC820405.wav`) as
12-bit ADC counts, played in a loop. Everything after that (MFCC, model, gates, log lines) is the normal code.
Flash use is 185.0 of 192 KB because of the clip.

Result on the board (2026-12-14): over 34 seconds the chip's probabilities matched the PC run of the same `main.c`
within 5.3e-7, the top class matched in 34 of 34 seconds, the phoebe was logged every 4 s at 93 %, and `dropped`
stayed 0.

## Live build: laptop audio into the chip

```
make LIVE=1                 # build_live/app.hex, then flash it
python live_mic.py          # laptop microphone
python live_mic.py loopback # whatever the laptop plays (a bird video)
python live_mic.py file.wav # a recording, for testing
```

The chip has a mailbox of 4 blocks of 20 ms (`live_box` in `main.c`). The laptop records at 48 kHz, filters, keeps
every 3rd sample (16 kHz), turns it into 12-bit counts like the ADC, and writes each block into the mailbox over
J-Link (SWD at 2 MHz moves about 129 KB/s; audio needs 31 KB/s). The ADC timer still sets the pace: every 20 ms the
chip takes the next block. Everything after that is the normal code. The laptop prints the chip's answer every second,
plus underruns (mailbox empty), and lost ADC blocks if any. The project `.venv` has the Python packages it needs.

Result on the board (2026-12-14): the 43 s phoebe recording through the mailbox gave the same top class as the PC in
41 of 41 seconds; the same recording played on the laptop speakers and taken by loopback was recognized live.

## Lost ADC blocks (fixed 2026-12-14)

The ADC driver keeps one finished 20 ms buffer; if `main.c` does not take it before the next one is full, a block of
audio is lost (`overrun_count` in `adc.c`). Two soft float stages ran over 20 ms without taking audio: `input_stage`
(about 1,300 float divides) and `attn_pool` (about 6,000 float multiply adds). The chip lost about 1 block per second.
Both now call `model_poll` in their loops (during `input_stage` it only collects audio, since the MFCC grid is still being
read), and `poll_during_model` handles one block per call. Measured with the live build: 0 blocks lost in 43 s.

## Time per second on the chip (2026-12-14)

Measured with TIMER1 (1 us) over 39 s of audio, median per 1 s, 64 MHz, live build:

```
Clean: 7.8 ms
Loudness: 7.8 ms
MFCC (98 frames): 289.3 ms (was 426.0 ms before the new isqrt64)
Next gain: 0.35 ms
Input stage: 22.4 ms
Model: 212.6 ms (was 437.6 ms before SMLAD and the loop changes)
Softmax: 0.38 ms
Gates: 0.02 ms
Total: 540 ms
Idle: 456.7 ms (was 96.7 ms)
```

The model's multiply adds use the Cortex-M4 `SXTB16` and `SMLAD` instructions (4 per step). `conv1` does its 9 taps
per row inline (4 + 4 + 1) with no function call, `pointwise` copies one time column into a small buffer and computes
4 output channels per pass so each column word is unpacked once for all 4, and `depthwise` works out which taps are
inside the frame once per output instead of checking every tap.
The integer sums are the same, so the scores are bit-identical (43 of 43 seconds identical on the chip, 8
probabilities to 6 decimals). `isqrt64` in PCEN (4 per band per frame, about 15,700 a second) now uses 32-bit math: the root of the top 32
bits, one 32-bit divide for the low 16 bits, and at most one correction. It gives the same floor(sqrt(x)) as the old
bit by bit 64-bit loop (53.8 M test values, 0 differ), so the features and scores are unchanged (43 of 43 seconds
identical on the chip).
`main()` also turns on the DC/DC regulator (`NRF_POWER->DCDCEN`); the board has its inductors (L2, L3). Current draw
has not been measured.

## Measured from the ARM build (2026-12-13)

arm-none-eabi-gcc 14.2.1, `-Os`, Cortex-M4, soft float, 4 KB stack (4.5 KB since 2026-12-14, see Stack below), no heap.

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

Stack: the deepest function is `mfcc_stream_frame_raw` at 3,360 B (gcc `-fstack-usage`). Measured on the chip
(2026-12-14, live build, 43 s of audio): the RAM below the top was filled with a known pattern before the run, and
the stack wrote 4,112 B deep, 16 B past the old 4 KB. The reason is that MFCC now runs inside the model's poll call
(the lost block fix), so both stacks add up. Nothing was overwritten (the RAM below was free), but `__STACK_SIZE` is
now 4608 (stack from 0x20004E00), which leaves about 500 B spare. In the live build the variables end at 0x20004B44,
in the normal build at 0x20004134, so both fit. After changing `__STACK_SIZE`, delete `build*/gcc_startup_nrf52805.o`
(make does not see the flag change).

## Tested on the PC (fake ADC and SD)

The same `main.c` with a fake ADC that feeds a recording and a fake SD that prints the lines:
a 530 s bird playlist gave exactly the same probabilities every second as a plain reference loop, 0 blocks dropped,
96 lines written. `../ML/test_model.c` (golden clip, input stage, gates) passes.

## Not measured yet (needs the board)

- Power (current from the battery)
