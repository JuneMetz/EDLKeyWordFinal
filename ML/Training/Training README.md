###### Authors
- Jaimin Kadiwal
- Phuris Soontrapornchai

# Training (`train.py`)

**Read this first (reproducibility):** `train.py` is the training recipe, and the final model uses the same recipe
(BirdTCN, batch 32, distillation KD 0.9, T 2). But `train.py` alone does **not** remake the final model. The final
model was trained on feature files made by the corrected C MFCC, plus unknown-sound and room-copy data, with a local
copy of this recipe that adds those sets. Those feature files, the unknown and room data and the C code are not in this
commit (size; the C code belongs with the firmware). Ask Jaimin for them.

## Input
- `ML/Dataset/manifest_1s.csv` (labels, splits, source clips) and the BirdNET results folders (for the trusted
  no-bird rule).
- **Features file**, kept **outside the repo** because of its size: one row per row of the manifest, same order,
  arrays `mfcc (N, 98, 13)`, `label`, `label_names`, `split`, `recording`, `path`. For the final model it is
  `<features folder>/main_1s.npz` (made by the corrected C MFCC); pass it with
  `--features`. The default path in `train.py` is still the 11-15 Python features.
- **Extra training clips** from iNaturalist (Oriole and Hawk, plus m4a Oriole recordings), also outside the repo,
  remade with the C MFCC. They are used for training only, never for validation or test. Which recordings and 1 s
  slices they are: `ML/Dataset/inaturalist_recordings.csv`, `ML/Dataset/manifest_inat_1s.csv`.
- **Unknown sounds** (training label no_bird, split by file into train / val / test): MUSAN speech, music and noise
  plus babble, RIRS_NOISES, ESC-50 indoor / human and outdoor sounds, DEMAND indoor noise. All unknown slices together
  weigh 1.0 x the real no-bird class.
- **Room copies of the training birds:** each bird clip again with room echo, a speaker filter and noise under it,
  for birds played through a speaker in the lab. Each bird class keeps its total weight.
- Final training set: 31,019 real slices + 20,503 room copies + 18,305 indoor and 4,517 outdoor unknown slices =
  74,344 slices.
- PyTorch, with CUDA if available (the whole dataset is put on the GPU, so training is fast).

## Features: C MFCC, corrected, with PCEN and a causal gain
The features are made by the C MFCC with fixes, the same code the chip will run (`mfcc_fixed.c`, kept with the
firmware, not in this commit). Fixed: compile errors; the window (480-sample periodic Hamming, zero padded to 512); the
DHT butterfly, twiddle index and scale; the Hartley power, H[k]^2 + H[N-k]^2 kept in 32 bits; the mel bins (5 to 219,
156 to 6,844 Hz); the DCT DC weight. The **log step is replaced by PCEN** (per-channel energy normalization). For each
mel band, PCEN divides the energy by a slowly moving average of that band's own recent energy, then compresses it:
```
M[t] = (1 - s) M[t-1] + s E[t]                       (smoothed background, time constant T)
P[t] = (E[t] / (eps + M[t])^alpha + delta)^r - delta^r
```
Settings: **alpha 0.75, delta 10, r 0.25, T 0.15 s**. With alpha 0.75 and r 0.25 the chip needs only square roots, no
general power function. alpha 0.75 scored the same as 0.8 on validation (0.867 vs 0.865).

**Causal gain:** every second is brought to -20 dBFS, but the gain for second t is measured on second t-1, so the chip
never holds a whole second of audio (32 KB, more than the 24 KB RAM). Each frame is also shifted to use the full int16
range before the DHT (block floating point) and the shift is undone in the mel energies. The front end state is
200 bytes. **The PCEN average is carried from one second to the next**, as on the chip: in training the previous
second of the same recording was streamed first for 98 % of the main clips ("pair"); the rest warmed up on the clip
itself ("clip").

## Make a model with this recipe (3 steps)
Run from the repo root. Each run trains 3 seeds and saves to `<KWS Capstone>/local_ml/runs/<time>_<name>/`.
These commands run the recipe on whatever features you give them; as said above, they do not add the unknown sounds
and room copies of the final model.

1. **Teacher** (large model, laptop only):
   ```
   python ML/Training/train.py --model teacher --batch 64 --features <features file> --extra <extras file> --name teacher
   ```
2. **Check the recipe on validation** (best epoch picked by clean validation, 60 epochs):
   ```
   python ML/Training/train.py --features <features file> --teacher <teacher run folder> --name student_val
   ```
3. **Final weights** (train + val + extras, fixed epochs = the mean best epoch of step 2, last epoch kept, one
   test read):
   ```
   python ML/Training/train.py --features <features file> --teacher <teacher run folder> --final --epochs <N> --name final
   ```
   Copy the 3 `seed*.pt` and `metrics.json` to `ML/Model/weights/`.

For the final model the fixed epochs were **teacher 16, student 43** (mean best epochs of the validation runs:
teacher 16, 19, 13; student 29, 39, 60). Validation of that recipe: clean 3 s 0.899 +/- 0.003.

Flags: `--features`, `--extra` (train-only features files; `path:label_name` keeps one label), `--model student|teacher`,
`--teacher <run folder>`, `--final`, `--epochs`, `--batch` (default 32), `--seeds` (default 3), `--name`.

## What it does
1. Normalizes each of the 13 coefficients with the **train** mean and std (saved with the weights), then subtracts
   each clip's own mean per coefficient over its 98 frames (removes the steady colouring of the microphone and site;
   the chip must do the same).
2. Cross-entropy with class weights 1/count; Adam, learning rate 0.001, cosine decay, weight decay 0.0001, batch 32.
3. Augmentation on train only: time shift up to 10 frames, 2 time masks of 2 to 8 frames, mixup (alpha 0.4).
4. **Distillation** (with `--teacher`): the loss is 0.1 x the normal loss + 0.9 x how far BirdTCN's answers are from
   the teacher's (KL divergence), both softened with temperature 2. The teacher is the average of its 3 seeds and sees
   the same augmented batch. This teaches BirdTCN how sure to be and which birds sound alike, not only the right label.
5. Without `--final`: keeps the epoch with the best clean validation score. With `--final`: keeps the last epoch.

## How it is scored
- **Macro accuracy**: mean of the 8 per-class accuracies.
- **3 s decision**: softmax averaged over the 1 s slices of one 3 s source clip (the device's decision).
- **Clean (official)**: no-bird val/test clips are scored only when their label can be trusted
  (`trusted_no_bird()`: the recording gave at least one bird clip, and the clip is not within 3 s of a chunk where
  BirdNET heard one of our 7 at 0.05). A label audit of test errors showed many untrusted no-bird clips contain our
  birds. The rule only changes which clips are scored; training uses every clip. The score on all clips is printed too.
- **Room:** test birds with test room echo, speaker filter and test noise at 10 dB, 3 s decision, macro over the 7 birds.
- **Unknown false birds:** 3 s windows of test unknown sounds (never seen in training) where a bird comes out on top.

## Results (3 seeds, +/- = std over seeds)
| Score | Final model (12-10, C MFCC) | 11-15 model (Python PCEN) | BirdTCN, log MFCC (11-09) | First DS-CNN (11-01) |
|---|---|---|---|---|
| Test, 3 s, clean (official) | **0.926 +/- 0.002** | 0.901 +/- 0.006 | 0.854 +/- 0.010 | 0.805 +/- 0.015 |
| Test, 3 s, all clips | 0.911 | 0.883 | 0.840 | 0.789 |
| Test, 1 s, all clips | 0.754 | 0.743 | 0.699 | 0.655 |
| Simulated 8-bit, 3 s clean | 0.928 | 0.901 to 0.903 | 0.859 (earlier run of the same recipe, 0.860 float) | |
| Room (birds through a speaker, simulated) | 0.928 | | | |
| Unknown indoor sounds called a bird | 0.6 % of 3 s windows (about 7 per hour) | | | |
| Unknown outdoor sounds called a bird | 2.4 % (about 29 per hour) | | | |
| Weights / peak 8-bit RAM | 27,913 / 6.1 KB | 27,913 / 6.1 KB | 27,913 / 6.1 KB | 4,041 / 16.1 KB |

Per class, final model (test, 3 s, clean): Robin 0.95, Oriole 0.88, Blue Jay 0.94, Wren 0.94, Phoebe 0.98,
Catbird 0.93, Hawk 0.93, No bird 0.85. Team target: 0.90.

Paired on the same clean test clips (bootstrap over test recordings), the final model is +0.026 over the 11-15 model;
the 95 % intervals per seed are +0.010 to +0.045, +0.003 to +0.033 and +0.016 to +0.056. The causal gain cost nothing
against the per-second gain version (0.926 vs 0.921, intervals include 0).

What each step added (paired on the same test clips where possible): BirdTCN with clip mean removed 0.805 -> 0.854;
PCEN 0.873; iNaturalist Oriole and Hawk 0.880; training on train + val 0.895; m4a Oriole recordings + batch 32 +
distillation 0.901; corrected C MFCC + unknown sounds + room copies 0.921; causal gain 0.926. Most other ideas (noise
mixing, frame sizes, wider models, other training settings, other decision rules, no-bird fixes) stayed within noise:
see `ML/Figures/10_validation_experiments.png` and `ML/Figures/13_all_models.png`.

Be honest about these numbers:
- The test set was read many times during the project and the clean rule came from a study of test errors, so 0.926
  is somewhat optimistic for new recordings. The final model itself was read on test once, but earlier models and the
  logging rules read the same test set. One seed's score moves about +/- 0.04 if the test recordings are resampled, so
  differences under about 0.01 are noise.
- The 8-bit number is a Python simulation, not the chip code.
- All bird audio is focal xeno-canto / iNaturalist recordings, not our board's microphone in the field. Room and
  speaker effects are simulated.
- The weakest classes are no bird (about two thirds of its errors name the recording's own bird, which points to calls
  BirdNET missed, see `ML/Figures/12_nobird_errors.png`) and Oriole (only 20 test recordings).
