###### Authors
- Jaimin Kadiwal
- Phuris Soontrapornchai

# ML: bird classifier

Every second of audio goes through the corrected C MFCC and becomes a 98 x 13 grid with PCEN in place
of the log step; each clip's own mean is removed; a small time-only CNN (BirdTCN, 27,913 weights, about 28 KB flash and
6.1 KB peak RAM in 8-bit) gives 8 scores (7 birds + no bird) every second. Accuracy below is the 3 s decision (mean of
3 seconds); on the device, per-bird logging gates on the 1 s scores decide what goes to the SD card.

| Folder | What is there |
|---|---|
| `Dataset/` | how the labelled 1 s clips were built (xeno-canto + BirdNET), `make_clips_1s.py`, manifests, BirdNET results, the list of extra iNaturalist recordings |
| `Model/` | `model.py` (BirdTCN, and the teacher used only in training), `weights/` (the final model) |
| `Training/` | `train.py`: the training recipe and the scoring |
| `Inference/` | `export_c.py` (writes the C weights for the chip, checks int8 accuracy), `per_bird_rule_gates.json` (logging gates) |
| `Figures/` | diagrams and result plots, including every model tried (`13_all_models.png`) |

**Result: 0.926 +/- 0.002** macro accuracy on the 3 s decision (official clean test, 3 seeds; the int8 C code matches float),
up from 0.901 (11-15 model, Python features), 0.854 (BirdTCN with log MFCC) and 0.805 (first DS-CNN); target 0.90.
Per class: Robin 0.95, Oriole 0.88, Blue Jay 0.94, Wren 0.94, Phoebe 0.98, Catbird 0.93, Hawk 0.93, No bird 0.85.

These numbers describe the **model** (one decision per 3 s clip; 1 s alone: 0.754). The **device** logs with per-bird
gates on the 1 s scores instead (`Inference/README.md`): on test playlists with simulated room, speaker and noise it
logged **328 of 336 bird blocks (98 %)** with **17 wrong log minutes in about 4.3 h**. All audio is xeno-canto and
iNaturalist recordings, not our board's microphone yet.

**Not in git (size):** the audio (`Dataset/raw`, `Dataset/Segments`, `Dataset/clips_1s`, the iNaturalist audio and
the unknown sound sets), the feature files and the teacher weights. The features come from the corrected C MFCC
(`Firmware/Features/mfcc_june.c`, integer PCEN, features within 0.1 % of feature std of the training ones). **So `train.py` alone cannot remake the final model:** it needs the C-made
feature files and the unknown and room data. Ask Jaimin for any of them.

Order to read: `Dataset/README.md` -> `Model/README.md` -> `Training/README.md` ->
`Inference/README.md`.
