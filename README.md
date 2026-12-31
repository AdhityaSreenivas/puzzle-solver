# Small Brain, Big Reasoning

A puzzle-solving language model with 1.72B parameters, built for the Innov-AI-tion 2027 challenge (Epoch, IIT Hyderabad). It fine-tunes Qwen3-1.7B on programmatically verified puzzles so that it reasons through harder and unfamiliar puzzle types, not only the released ones.

> **Status:** the training run that produced our weights used the `deadline` profile (`notebooks/kaggle_train_deadline.ipynb`). Its logs and results are in [`logs/`](logs/). A last step, blending the trained weights with the original model, is still being tested; the final scores follow.

## Approach

The organisers' baseline shows the difficulty: fine-tuning on the released data alone lowers the objective from 0.245 to 0.213, because accuracy on unseen puzzle types drops. Four ideas address that.

1. **Bounded-frontier solutions.** For ordering and matching puzzles, the generator's solver reads the clues in the order that leaves the fewest possibilities, and carries every arrangement that still fits. Its record of that search is the worked solution. Puzzles that need too many open cases are rejected, so every solution is short enough for a small model to write out. ([`puzzlegen/slots.py`](puzzlegen/slots.py))
2. **Breadth.** 15 puzzle types that are not in the released data (truth-tellers, syllogisms, state tracking, sets, counting and others) teach general moves: case analysis, elimination, keeping state. The 8 released families are extended to difficulty 4–5.
3. **Verified self-improvement.** The fine-tuned model attempts fresh puzzles several times. Its correct solutions, shortest first, become the second stage's training data. The generator's own solution is used where the model never succeeds. ([`self_improve.py`](self_improve.py))
4. **Controlled forgetting.** The second-stage adapter is merged at a scale of 0.6, 0.8 or 1.0, chosen on a local test set that includes six puzzle types never used in training. ([`merge.py`](merge.py))

At inference, `solve.py` samples 4 solutions per puzzle and adds more (up to 16) only where the answers disagree. The most common generated `ANSWER:` line wins. The question text is only ever placed in the prompt.

## Set up

Python 3.11 or newer. Inference needs an NVIDIA GPU with about 8 GB of memory or more.

```bash
git clone https://github.com/AdhityaSreenivas/puzzle-solver.git && cd puzzle-solver
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # GPU machine: training and inference
# or: pip install -r requirements-dev.txt   # no GPU: tests only, slow transformers engine
```

Training also needs `accelerate` (`pip install accelerate`; included in `requirements-dev.txt` and `setup_gpu.sh`). Copy the starter kit's `data/` folder to `kit/data/`. It belongs to the organisers, so it is not included here.

## Run the solver

```bash
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
python validate.py out/predictions.csv test_inputs.jsonl out/generations.jsonl
```

`weights/base/` holds the merged model. Outputs are `predictions.csv`, `generations.jsonl` and `run_info.json`. No new work starts if it would run past 100 minutes, and valid files are written after every round. For a fast greedy run, add `--rounds 1 --temperature 0`.

## Reproduce the weights

This is the setup used for the submission. On Kaggle, with **GPU T4 x2** and internet on: upload this folder (with `kit/data/`) as a private dataset, attach the model *Qwen 3 → transformers → 1.7b*, import [`notebooks/kaggle_train_deadline.ipynb`](notebooks/kaggle_train_deadline.ipynb), and choose Save & Run All. It starts with a smoke test. ([`kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) is the longer `full` profile, which we did not run.) Set `RUN = "ablations"` in the first cell of a second copy to fill the ablation table. Interrupted runs can be continued in a new session.

Alternative, on Google Colab with one GPU: import [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) and run all cells. Progress is saved to Google Drive, so after a disconnect the same cells continue from the last checkpoint.

On any GPU machine:

```bash
python pipeline.py --steps baseline,stage1,self,stage2,final
python pipeline.py --steps ablations
```

There are three profiles. **`deadline` is the one we used**: all of stage 1, then 3,000 practice puzzles and 1,500 kit puzzles for stage 2. It took 4 h 11 min on Kaggle's T4 x2, including scoring. `full` is the default. `--profile short` uses 12,000 stage 1 examples and 2,500 practice puzzles, for a single free T4 or a run that must finish sooner. All use the same code, learning rates and an effective batch of 32 on one or two GPUs. `logs/final_weights.json` records which profile produced the weights. The table below shows `full`.

| Step | What it does | Data |
|---|---|---|
| `stage1` | LoRA fine-tuning, rank 32 | 10,000 kit puzzles, 20,000 harder ones, 22,388 of new types |
| `self` | Model attempts 10,457 fresh puzzles, 4 times each | `practice.jsonl.gz` |
| `stage2` | Second LoRA stage at a lower learning rate | Verified attempts and 4,000 kit puzzles |
| `final` | Chooses the merge scale, scores with voting, writes weights and logs | Local test set |

From the kit's timing (2,000 examples in 15–20 minutes on one GPU), stage 1 of `full` should take roughly 3.5–4.5 hours on two T4s, or 6.5–9 hours on one. This is an estimate, not a measurement.

The results are `runs/weights/base/` (weights), `runs/logs/` (configuration, loss and learning-rate log, hardware, GPU hours, SHA-256 hashes, and the self-generated training data) and `runs/results/summary.csv`. Copy `runs/logs/` to `logs/` before submitting.

## Data

`data/generated/` is committed and can be rebuilt byte for byte with `python build_data.py`. `manifest.json` lists counts and hashes. Every answer comes from a program, and the tests recompute a sample of them from the question text with separate code.

The local test set has the hidden test's structure: *seen* (kit dev puzzles), *harder* (difficulty 4–5) and *unseen*. The unseen types (`culprit`, `selection`, `grid_robot`, `matrix`, `coins`, `jugs`) are never trained on in any run. It is a stand-in: the "harder" and "unseen" puzzles come from our own generators, so scores on it may not match the hidden test.

## Layout

| Path | Contents |
|---|---|
| `solve.py` | Inference for the final run |
| `train_sft.py`, `merge.py`, `self_improve.py`, `pipeline.py` | Training |
| `build_data.py`, `puzzlegen/` | Data generation: 29 puzzle families |
| `blend.py`, `choose_blend.py` | Blending the trained weights with the original model |
| `evaluate.py`, `validate.py` | The organisers' scorer and validator, unchanged |
| `error_analysis.py`, `logs/` | Logs and results of the training run, and the script behind the report's error analysis |
| `configs/`, `notebooks/` | Hyperparameters, Kaggle and Colab notebooks |
| `tests/` | `python -m pytest` (about 1 minute, no GPU) |
| `report/` | Technical report |

## Sources

- Base model: [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache 2.0).
- Data: the competition's starter kit, and puzzles generated by this repository. No other dataset or external model output is used for training.
- `evaluate.py` and `validate.py` are the starter kit's files. `solve.py` and `train_sft.py` were developed from the kit's versions.
- The code was written with the help of Claude (Anthropic).
