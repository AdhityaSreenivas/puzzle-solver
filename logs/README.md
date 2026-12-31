Logs of the run that trained the submitted weights (Kaggle, T4 x2, `deadline` profile, 31 Dec 2026).

- `stage1/`, `stage2/`: `train_config.json`, `log_history.jsonl` (loss and learning rate), `run_summary.json` (GPUs, GPU hours, data and adapter hashes).
- `self_improve.json`, `self_round1.jsonl.gz`: the self-improvement round and the training data it produced.
- `final_weights.json`: scales, parameter count and SHA-256 of the **submitted** weights.
- `trained_weights.json`: the same for the trained weights before blending.
- `blend/`: the comparison of blending scales, with scores, predictions and generations (`notebooks/kaggle_blend.ipynb`).
- `ablations/`: training logs and results of the four 8,000-example runs.
- `summary.csv`, `results/`: scores, predictions and full generations on the local test set. `python error_analysis.py logs/results/*/` summarises them.

The hashes of `hard.jsonl.gz` and `extra.jsonl.gz` in `stage1/run_summary.json` differ from the committed files because Kaggle unpacked them and the notebook packed them again. The contents are identical: `zcat data/generated/hard.jsonl.gz | gzip -n | sha256sum` gives the logged hash.
