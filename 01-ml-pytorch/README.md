# Phase 1 — Classical ML and PyTorch

## Milestones

- Build reproducible preprocessing and modeling pipelines with
  `ColumnTransformer`, scaling, categorical encoding, and gradient-boosted
  trees.
- Practice train/test splits and evaluate binary classifiers with ROC-AUC.
- Implement a multilayer perceptron in PyTorch, including batching,
  optimization, and separate training and validation loops.
- Serve a trained model behind a typed FastAPI prediction endpoint and measure
  request latency.

## Starter scripts

- `src/classical_pipeline.py` runs on a generated mixed-type dataset.
- `src/pytorch_from_scratch.py` trains a small MLP on generated data.
- `src/serve_model.py` provides an API contract to connect to a trained model.
