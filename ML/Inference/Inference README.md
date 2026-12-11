###### Authors
- Jaimin Kadiwal
- Phuris Soontrapornchai

# Inference (not started on the chip)

Model inference does not run on the chip yet. Plan for getting the final model (BirdTCN, `ML/Model/weights/seed0.pt`,
see `ML/Model/Model README.md`) onto the nRF52805:

1. **Quantize to int8.** `int8_check.py` simulates it in Python: batch norm folded into the conv weights, 8-bit weights
   (one scale per output channel), 8-bit feature maps with ranges measured on 6,000 train clips. Result on the clean
   3 s test: **0.928 in 8-bit vs 0.926 in float** (seeds 0.928 / 0.924 / 0.932), so 8-bit costs nothing. This is a
   simulation, not the real C code, so check again after export. The final weights need the C-made features:
   ```
   python ML/Inference/int8_check.py --features <features folder>/main_1s.npz
   ```
2. **Fold batch norm** into the conv weights (as in `int8_check.py`).
3. **Export** the weights, the 13 normalization stds saved with the model, and the 8-bit ranges as C arrays. (The 13
   train means are saved too, but they cancel out once each clip's own mean is removed, so the chip does not need them.)
4. **On the chip, for each 1 s of audio:** the corrected C MFCC with the causal gain (see the Training
   README; gain for this second from the previous second, PCEN alpha 0.75, delta 10, r 0.25, T 0.15 s,
   PCEN state kept from second to second, never reset) -> 98 x 13 values -> divide by the train std -> subtract each
   coefficient's own mean over the 98 frames -> model -> softmax -> the logging gates below.
5. **Check end to end:** feed the same clips to Python and to the chip, and compare the C features and the model
   outputs with PyTorch (golden vectors). Golden vectors for the front end already exist with the C code.

## Logging gates (`per_bird_rule_gates.json`)
The device does not log every second. For each bird, the gate counts recent seconds where that bird's score is above
its cutoff: `cutoff` (score needed), `confirm` (how many such seconds), `memory` (within how many seconds). Example:
Blue Jay needs 4 seconds at 0.5 or more within 10 s. Then one line per bird per 30 s goes to the SD card.
The gates were tuned on demo-like playlists made from validation audio (clean, room, noisy), then checked once on
playlists made from test audio: **328 of 336 bird blocks caught** (the earlier fixed rule: 298), with **17 wrong
minutes** over about 4.3 hours of playlists (the earlier rule: 9; Robin made 6 of the 17). So the gates catch more
and react faster, at the cost of a few more wrong lines.

## Budget (estimates: the export, logging and SD code are not built yet)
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
