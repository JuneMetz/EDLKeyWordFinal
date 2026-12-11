###### Authors
- Jaimin Kadiwal
- Phuris Soontrapornchai

# ML: bird classifier

Every second of audio goes through the C MFCC (corrected, see below) and becomes a 98 x 13 grid with PCEN in place
of the log step; each clip's own mean is removed; a small time-only CNN (BirdTCN, 27,913 weights, about 28 KB flash and
6.1 KB peak RAM in 8-bit) gives 8 scores (7 birds + no bird) every second. Accuracy below is the 3 s decision (mean of
3 seconds); on the device, per-bird logging gates on the 1 s scores decide what goes to the SD card.

| Folder | What is there |
|---|---|
| `Dataset/` | how the labelled 1 s clips were built (xeno-canto + BirdNET), `make_clips_1s.py`, manifests, BirdNET results, the list of extra iNaturalist recordings |
| `Model/` | `model.py` (BirdTCN, and the teacher used only in training), `weights/` (the final model) |
| `Training/` | `train.py`: the training recipe and the scoring |
| `Inference/` | plan for running the model on the nRF52805, `int8_check.py` (8-bit simulation), `per_bird_rule_gates.json` (logging gates) |
| `Figures/` | diagrams and result plots, including every model tried (`13_all_models.png`) |

**Result: 0.926 +/- 0.002** macro accuracy on the 3 s decision (official clean test, 3 seeds; simulated 8-bit 0.928),
up from 0.901 (11-15 model, Python features), 0.854 (BirdTCN with log MFCC) and 0.805 (first DS-CNN); target 0.90.
Per class: Robin 0.95, Oriole 0.88, Blue Jay 0.94, Wren 0.94, Phoebe 0.98, Catbird 0.93, Hawk 0.93, No bird 0.85.

**What changed since the 11-15 model** (the model and the training recipe did not change; the data did):
1. **Features come from the C MFCC, corrected** (compile errors, window, DHT, Hartley power, mel bins, PCEN 0.75,
   DCT), with a **causal gain**: the -20 dBFS gain for second t is measured on second t-1, so the chip does not need a
   32 KB buffer for one second of audio. The model is trained on exactly what the chip will compute.
2. **"Unknown" sounds in the no-bird class:** speech, music, noise, babble and room sounds (MUSAN, RIRS_NOISES, ESC-50,
   DEMAND), so talking and room noise in the lab are not called birds.
3. **Room copies of the training birds** (room echo + speaker filter + noise), for birds played through a speaker.

Paired on the same test clips, the new model is +0.026 over the 11-15 model (95 % interval above 0 for every seed).
Details: `Training/Training README.md`.

Data on disk (`Dataset/`, not in git): `raw/` = the 1,280 downloaded recordings, `Segments/` = 3 s clips cut by
BirdNET, `clips_1s/` = the 1 s training clips (listed in `manifest_1s.csv`).

**Not in git:** the audio (`Dataset/raw`, `Dataset/Segments`, `Dataset/clips_1s`, the iNaturalist audio and the unknown
sound sets), the feature files, and the teacher weights, because of size. The corrected C MFCC is not in this commit:
it belongs with the firmware (`Firmware/Features/`). **So `train.py` alone cannot remake the final model:** it
needs the C-made feature files and the unknown and room data. Ask Jaimin for any of them.

Order to read: `Dataset/Dataset README.md` -> `Model/Model README.md` -> `Training/Training README.md` ->
`Inference/Inference README.md`.
