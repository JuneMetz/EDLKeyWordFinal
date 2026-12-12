###### Authors
- Jaimin Kadiwal
- Phuris Soontrapornchai

# Model: BirdTCN, a time-only separable CNN (`model.py`)

- **Input:** one feature grid per 1 s clip, shape `(batch, 1, 98, 13)`: the C MFCC, corrected (98 frames x 13
  coefficients, see `Firmware/Features/`), with **PCEN in place of the log step** and a causal gain (see the Training
  README), normalized with the train mean and std and with **each clip's own mean removed** (see below).
- **Output:** 8 raw scores (logits): 7 birds + no bird. The device averages the softmax over 3 s before deciding.

## Layers (final model)
The 13 coefficients are the input channels. Every filter slides along time only.

| Layer | Output (channels x frames) | Weights |
|---|---|---|
| Input | 13 x 98 | 0 |
| Conv over time, kernel 9, stride 2, + batch norm + ReLU | 64 x 49 | 7,616 |
| 4 x [depthwise conv over time, kernel 9, dilation 1, 2, 4, 8 + pointwise 1x1], each + batch norm + ReLU | 64 x 49 | 19,712 |
| Attention pooling over time (one learned weight per frame) | 64 | 65 |
| Dropout 0.2 + fully connected | 8 | 520 |
| **Total** | | **27,913** |

Chip cost: about 28 KB of the 192 KB flash as int8, 1.29 M multiply-adds per 1 s clip, **peak RAM 6.1 KB** int8
(the largest input map + output map of one layer). Weights include batch-norm scale and shift, which are folded into
the conv weights before export.

## Why these choices
- **Time-only filters.** MFCC coefficients come out of a DCT, so coefficient 4 is not a "neighbour" of coefficient 5
  the way two frequency bins are. The old 2D model slid a 3x3 filter across them anyway and its maps (24 x 49 x 7)
  took 16.1 KB. Treating the 13 coefficients as channels gives maps of 64 x 49 = 3.1 KB, so the model can be
  wider and still use less than half the RAM. This alone moved validation from 0.807 to 0.845.
- **Each clip's own mean removed** (per-clip cepstral mean normalization). A microphone or a site colours the
  spectrum in a steady way, which shows up as a constant offset on each coefficient for the whole clip. Subtracting
  the clip's mean removes it, so the model cannot learn "this recording's microphone" instead of the bird. +0.012 on
  validation. **The chip must do the same:** after the MFCC for a 1 s clip, subtract each coefficient's mean
  over the 98 frames, then divide by the train std saved with the weights.
- **Kernel 9 + dilation 1, 2, 4, 8.** Each block looks further back in time, so the last block covers about 1 s of
  song. Kernel 9 was +0.005 over kernel 5.
- **64 channels.** 96, 128 and even 256 channels (290,825 weights) were no better on validation, so size is no longer
  the limit; the number of recordings is.

## Final weights (`weights/`)
| File | What it is |
|---|---|
| `weights/seed0.pt`, `seed1.pt`, `seed2.pt` | the final BirdTCN trained 3 times (3 random starts). Any one goes on the chip; seed 0 is the default. Each file holds `state_dict`, the 13 train `mean` and `std` used to normalize the features, `label_names` and `config` |
| `weights/metrics.json` | the test scores of the 3 seeds: clean 3 s 0.928 / 0.924 / 0.927 (mean 0.926), 3 s all clips, 1 s, simulated 8-bit, per class and confusion matrices, plus room, unknown-sound false birds and the paired comparison with the 11-15 model |

The files are 128 KB each because PyTorch saves the 27,913 weights as 32-bit floats; on the chip they are 8-bit,
about 28 KB; with biases, multipliers, shifts and the float last layers, `Firmware/ML/bird_weights.h` is about 33 KB.

The `mean` and `std` belong to the C-made features. These weights only work on features from the corrected C MFCC with
the causal gain (see the Training README); on the older Python features they give wrong answers.

## Teacher (training only, never on the chip)
`TeacherTCN` is a large version of the same idea: 256 channels, 6 residual blocks (full conv over time, kernel 9,
dilation 1 to 32), about 3.9 M weights. Its only job is to help train BirdTCN (knowledge distillation): during training
BirdTCN copies the teacher's softened answers as well as the true labels (validation 0.885 alone, 0.892 taught).
The teacher weights (15.5 MB each) stay on the laptop, not in git.

## Settings
Constants at the top of `model.py`: `N_FRAMES`, `N_COEFFS` (follow the MFCC), `N_CLASSES`, `DROPOUT`,
`TCN_CHANNELS`, `TCN_FIRST_KERNEL`, `TCN_KERNEL`, `TCN_DILATIONS`, and the teacher's `TEACHER_CHANNELS`,
`TEACHER_DILATIONS`.

## Check shapes, weights, MACs and RAM
```
python ML/Model/model.py
```
