###### Authors
- Jaimin Kadiwal
- Phuris Soontrapornchai

# Inference: the model in C

The final model (BirdTCN, `ML/Model/weights/seed0.pt`) runs in plain C: `Firmware/ML/model.c`. Its weights are in
`Firmware/ML/bird_weights.h`, written by `export_c.py`. Tested on a PC so far; not yet on the board.

**Export** (from the repo root; the final weights need the C-made features):
```
python ML/Inference/export_c.py --features <features folder>/main_1s.npz
```
It folds batch norm into the conv weights, rounds the weights to int8 (one scale per output channel), sets one scale
per feature map (the 99.99th percentile over 6,000 train clips becomes 127), and works out each channel's bias,
multiplier and shift. It also runs an integer copy of `model.c` in Python and compares it with the float model:

| Validation, clean 3 s | Score |
|---|---|
| Float model | 0.939 |
| int8, exactly as the C code does it | **0.941** (same top answer on 97.6 % of 1 s clips) |
| int8 with largest value = 127 instead of the 99.99th percentile | 0.930 |

The final model was trained on validation too, so read the gap (none), not the level. The official test score stays
0.926 (Training README).

**What the C code does for 1 s of audio** (`bird_model_run()` in `model.c`):
1. Input: the 98 x 13 MFCC grid from `Firmware/Features/mfcc_jaimin.c`. Subtract each coefficient's own mean over
   the 98 frames, divide by `feat_std`, divide by `in_scale`, round, clamp to -127..127, store as `x[13][106]`
   (4 zero columns on each side). Not written yet.
2. conv1 (13 to 64 channels, kernel 9, stride 2: 98 frames to 49), then 4 blocks of depthwise (kernel 9, dilation
   1, 2, 4, 8) + pointwise (64 x 64). int8 times int8 summed in int32, plus bias, then `(sum * m + 2^(shift-1)) >> shift`,
   ReLU, clamp to 127. Two 64 x 49 buffers take turns (6.3 KB RAM).
3. Attention pooling and the last layer in float (small), giving 8 scores. Softmax, then the logging gates below
   on these 1 s scores (`Firmware/ML/gates.c`; same output as the demo's logger on 44 validation playlists).

**Golden test:** `golden.h` holds one real validation Robin clip and the 8 scores Python gives for it.
`test_model.c` runs it through `model.c`: the C scores match Python to 0.000001. Run the same test on the chip to
check the chip build.
```
gcc -std=c99 -Wall model.c test_model.c -o test_model && ./test_model      (in Firmware/ML)
```

## Logging gates (`per_bird_rule_gates.json`)
The device does not log every second. For each bird, the gate counts recent seconds where that bird's score is above
its cutoff: `cutoff` (score needed), `confirm` (how many such seconds), `memory` (within how many seconds). Example:
Blue Jay needs 4 seconds at 0.5 or more within 10 s. Each second a gate opens, one line (time, bird, probability) goes to the SD card.
The gates were tuned on demo-like playlists made from validation audio (clean, room, noisy), then checked once on
playlists made from test audio: **328 of 336 bird blocks caught** (the earlier fixed rule: 298), with **17 wrong
minutes** over about 4.3 hours of playlists (the earlier rule: 9; Robin made 6 of the 17). So the gates catch more
and react faster, at the cost of a few more wrong lines.

## Budget (estimates: not measured on the board yet)
| Item | Estimate |
|---|---|
| Model, 8-bit weights | about 28 KB; about 33 KB with biases and scales |
| Flash in total (model + front end tables + firmware) | about 71 KB of 192 KB |
| RAM, front end + model | about 14.6 KB of 24 KB (model peak 6.1 KB, two 98 x 13 feature buffers, one frame, 200 B front end state) |
| RAM, including logging and the SD card buffer | about 19 KB of 24 KB |
| Compute | 1.29 M multiply-adds per second for the model; the MFCC is about 6 M cycles per second, mostly the software floating point in PCEN; CPU about 13 % busy |
| Power at the battery | about 6 mW: the ADC at 16 ksps is about 65 %, CPU about 17 %, SD card idle about 15 %, microphone 3 % |
| Battery life | 500 mAh LiPo: about 11 to 14 days |
| SD card | about 3 KB of log per hour (25 KB worst case) |

The power and compute numbers come from datasheets and cycle estimates, not from measurements on the board; measure
them once the firmware runs.

Open points for the team: the C MFCC with the fixes must be the one in `Firmware/Features/` (the model only works on
features from that exact code), the "subtract each clip's mean" step after it, a loudness gate once real microphone
levels are known, and checking the logging gates on recordings made in the lab.
