###### Authors
- June Metz
- Jaimin Kadiwal

# Model inference in C

| File | What is there |
|---|---|
| `model.c` | the bird model: conv1, depthwise, pointwise, attention pooling, last layer, `bird_model_run()` |
| `bird_weights.h` | all weights and scales, written by `ML/Inference/export_c.py` (do not edit by hand) |
| `test_model.c`, `golden.h` | PC test: small checks for each layer, then one real clip compared with Python |
| `seqfuns.c` | placeholder |

Details and results: `ML/Inference/Inference README.md`.
