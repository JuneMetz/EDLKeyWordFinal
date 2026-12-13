###### Authors
- June Metz
- Jaimin Kadiwal

# Model inference in C

| File | What is there |
|---|---|
| `model.c` | the bird model: conv1, depthwise, pointwise, attention pooling, last layer, `bird_model_run()` |
| `bird_weights.h` | all weights and scales, written by `ML/Inference/export_c.py` (do not edit by hand) |
| `gates.c`, `gates.h` | logging gates: decide from the 1 s scores which birds get a line on the SD card (one line each second a gate opens) |
| `test_model.c`, `golden.h` | PC test: small checks for each layer, then one real clip compared with Python |
| `seqfuns.c` | placeholder |

Details and results: `ML/Inference/README.md`.
