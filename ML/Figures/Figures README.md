###### Authors
- Jaimin Kadiwal
- Phuris Soontrapornchai

# Figures

Diagrams and result plots for the bird classifier. Unless a row says otherwise, results are for the **final model**:
BirdTCN on features from the corrected C MFCC (PCEN alpha 0.75, causal gain), trained on train + val + extra
iNaturalist recordings + unknown sounds (in no bird) + room copies of the birds, batch 32, distilled from a larger
teacher model, 43 epochs. Test = the official clean test, 3 s decision (1,431 clips), 3 seeds.
**Final model: test 0.926 +/- 0.002 macro accuracy** (simulated 8-bit: 0.928). Weights in `ML/Model/weights/`,
recipe in `ML/Training/train.py` (see the Training README for what is needed to remake it).

| File | Shows |
|---|---|
| `1_pipeline.png` | whole chain: recordings -> BirdNET labels -> 3 s clips plus unknown sounds and room copies -> 1 s slices -> corrected C MFCC (causal gain, PCEN 0.75) -> clip mean removed -> BirdTCN -> 3 s decision |
| `2_architecture.png` | BirdTCN layers, output shapes and weights: 7,616 + 19,712 + 65 + 520 = 27,913 (BN included); peak RAM 6.1 KB in 8-bit. The architecture did not change |
| `3_progress.png` | test macro accuracy after each step, from the first DS-CNN (0.603) to the 11-15 model (0.901), the corrected C MFCC with unknown sounds and room copies (0.921) and the final model with the causal gain (0.926). The first five bars used older, smaller test sets, so they do not compare exactly with the rest |
| `4_per_class.png` | final model, accuracy per class, error bars = std over 3 seeds |
| `5_confusion.png` | final model confusion matrix, 3 seeds summed, rows sum to 1. Biggest errors: Oriole -> Robin 0.04, Oriole -> no bird 0.04, no bird -> Wren 0.04 |
| `6_window_learning.png` | left: final model, accuracy vs decision window (random 1 s slices of the same test recording, all test clips, not only clean): 1 s 0.75, 3 s 0.90, 5 s 0.92, 10 s 0.94. Right: learning curve of the 11-14 PCEN BirdTCN on Python features, trained on train only (history, not remade): accuracy keeps rising with more recordings, but no bird stays flat near 0.78 |
| `7_pr_per_class.png` | final model, precision-recall per class (that class vs the rest). AP: Robin 0.98, Oriole 0.91, Blue Jay 0.98, Wren 0.98, Phoebe 1.00, Catbird 0.98, Hawk 0.96, no bird 0.86; mean 0.96. Dotted lines = chance (the class's share of clips). Curves from seed 1, AP = mean +/- std over 3 seeds |
| `8_pr_bird_vs_nobird.png` | final model, any of our 7 birds vs no bird: AP 0.994. The test is 88 % bird clips (dotted chance line), so this view is easy; no bird on its own has AP 0.86 (Figure 7) |
| `9_old_vs_new_architecture.png` | why BirdTCN: the old 3 x 3 filter slides along time and across the 13 coefficients; BirdTCN treats the 13 coefficients as channels and slides along time only (peak RAM 6.1 KB vs 16.1 KB) |
| `10_validation_experiments.png` | **11-15 figure, not remade.** Every idea tried with BirdTCN up to the 11-15 model, as the change in clean validation accuracy vs its own control run (test not used). Green = kept. Most ideas land inside the noise band (about +/- 0.01). The later steps (PCEN 0.75, unknown sounds, room copies, C features) are in Figure 13 |
| `11_per_class_old_vs_new.png` | per class on the clean test: old DS-CNN (0.805) vs BirdTCN with log MFCC (0.854) vs the 11-15 model on Python PCEN features (0.901) vs the final model on C MFCC features (0.926); dashed line = 0.90 target |
| `12_nobird_errors.png` | final model, what happens to the 175 clean no-bird test clips: 148 to 150 correct; about two thirds of the mistakes (68 %) name the bird the recording was made for, which points to calls BirdNET missed (label noise) rather than model errors |
| `13_all_models.png` | every model and setting tried (84), grouped by stage, with its macro accuracy on the 3 s decision. Dark bars = test score, light bars = validation only; outlined = kept in the final model; blue = DS-CNN, orange = BirdTCN, green = final stage. Test sets changed with the data (130, 390, then 1,280 recordings), so stages 1 to 3 do not compare exactly with the rest. Stage 9 validation numbers come from different validation setups (base set, then the full set with unknown sounds), so compare them only within their own row's note. The right panel uses a zoomed axis (0.82 to 0.94) |

Made by local scripts, not in git: `make_figs_causal.py` (all figures except 10) and, for Figure 10, the earlier
`make_figs_final.py`. The precision-recall, window and no-bird figures use per-clip test scores recomputed from the
final weights; they match the recorded test result exactly (0.928 / 0.924 / 0.927).
