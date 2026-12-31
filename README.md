<div align="center">

# Small Brain, Big Reasoning

**A 1.72B-parameter language model that solves logic puzzles step by step, with no solvers, no code and no search at inference time.**

Team Perfectionists, Jain University · Innov-AI-thon 2027 (Epoch, IIT Hyderabad), Round 1

![Parameters](https://img.shields.io/badge/parameters-1.72B-7c3aed)
![Base model](https://img.shields.io/badge/base-Qwen3--1.7B-f97316)
![Python](https://img.shields.io/badge/python-3.11%2B-2563eb)
![Trained on](https://img.shields.io/badge/trained%20on-Kaggle%20T4%20x2-14b8a6)

[Demo video](media/demo.mp4) · [Results](#results) · [Run the solver](#run-the-solver) · [Reproduce the weights](#reproduce-the-weights) · [Technical report](report/REPORT.md)

</div>

## Demo

[![Preview of the demo video](media/preview.gif)](media/demo.mp4)

[**Watch the 3-minute demo**](media/demo.mp4) (1080p, with sound). It shows the model's own output on three puzzles, the results, and where the model fails. If the player does not load, use the download button on that page. The scores in it are for the submitted model. The solved puzzles are real output from the trained model before the final blending step, as the video says.

## Overview

This project fine-tunes Qwen3-1.7B on puzzles whose answers are checked by a program. The aim is a model that reasons through harder and unfamiliar puzzle types, not only the released ones.

```mermaid
flowchart LR
    A["Verified puzzles<br/>23 trained types"] --> B["Stage 1<br/>LoRA fine-tuning"]
    B --> C["Self-improvement<br/>keep its correct solutions"]
    C --> D["Stage 2<br/>lower learning rate"]
    D --> E["Blend with the<br/>base model, 0.75"]
    E --> F["Voting<br/>4 to 16 samples"]
    F --> G["ANSWER"]
```

## Results

Scores on our local test set. The objective is the organisers' formula, seen<sup>0.3</sup> × harder<sup>0.3</sup> × unseen<sup>0.4</sup>.

| Model | Puzzles | Objective | Seen | Harder | Unseen |
|---|---|---:|---:|---:|---:|
| Untrained Qwen3-1.7B, one answer | half A | 0.346 | 0.354 | 0.279 | **0.400** |
| Stage 1, one answer | half A | 0.395 | 0.554 | 0.650 | 0.211 |
| Stage 2 (scale 0.8), one answer | half A | 0.409 | **0.608** | 0.621 | 0.222 |
| Stage 2 (scale 0.8), voting | half B | 0.468 | 0.604 | **0.654** | 0.300 |
| **Final: blended with the base model (0.75), voting** | half B | **0.506** | 0.600 | 0.629 | 0.378 |

Each half has 660 puzzles: 240 seen, 240 harder and 180 of types never used in training. The unblended model scores 0.468 with voting on both halves.

How to read these numbers:

- **Unseen types are the weak spot.** Training lifts seen and harder puzzles but lowers accuracy on unseen types. Blending wins back part of it. On unfamiliar types the model can still repeat itself until it runs out of tokens.
- **The first and last rows are not like for like.** The untrained model was scored without voting, and on the other half.
- **This is our own test set.** The harder and unseen puzzles come from our generators, so hidden-test scores may differ. The blend was chosen among three options on half B, so 0.506 is slightly optimistic. One standard error is about 3 points per split.

Sources: [`logs/summary.csv`](logs/summary.csv), [`logs/results/`](logs/results/) and [`logs/blend/`](logs/blend/). The [report](report/REPORT.md) has the ablations and the full error analysis.

## Approach

The organisers' baseline shows the difficulty: fine-tuning on the released data alone lowers the objective from 0.245 to 0.213, because accuracy on unseen puzzle types drops. Five ideas address that.

1. **Bounded-frontier solutions.** For ordering and matching puzzles, the generator's solver reads the clues in the order that leaves the fewest possibilities, and carries every arrangement that still fits. Its record of that search is the worked solution. Puzzles that need too many open cases are rejected, so every solution is short enough for a small model to write out. ([`puzzlegen/slots.py`](puzzlegen/slots.py))
2. **Breadth.** 15 puzzle types that are not in the released data (truth-tellers, syllogisms, state tracking, sets, counting and others) teach general moves: case analysis, elimination, keeping state. The 8 released families are extended to difficulty 4–5. In our small ablations the harder puzzles helped and the new types did not; see the [report](report/REPORT.md).
3. **Verified self-improvement.** The fine-tuned model attempts fresh puzzles several times. Its correct solutions, shortest first, become the second stage's training data. The generator's own solution is used where the model never succeeds. ([`self_improve.py`](self_improve.py))
4. **Controlled forgetting.** The second-stage adapter is merged at a reduced scale, chosen on a local test set that includes six puzzle types never used in training. We use 0.8. ([`merge.py`](merge.py))
5. **Blending with the base model.** The submitted weights are 25% untrained Qwen3-1.7B and 75% our trained model, averaged tensor by tensor. This recovers accuracy on unseen types at almost no cost elsewhere. ([`blend.py`](blend.py), [`choose_blend.py`](choose_blend.py))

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

`weights/base/` holds the final model. The weights are not stored in this repository. They are the output of a private Kaggle notebook, fixed at [version 1](https://www.kaggle.com/code/adhityasreenivas/puzzle-solver-weights?scriptVersionId=390999473) (1,720,574,976 parameters); download its output into `weights/`. `python -c "from solve import sha256; print(sha256('weights/base/model.safetensors'))"` should print the SHA-256 in [`logs/final_weights.json`](logs/final_weights.json):

```text
1148ef5b4a839ffcbdbe7002a12a4578c94159ce35870f2d02338f63a8e9b6a7
```

Outputs are `predictions.csv`, `generations.jsonl` and `run_info.json`. No new work starts if it would run past 100 minutes, and valid files are written after every round. For a fast greedy run, add `--rounds 1 --temperature 0`.

## Reproduce the weights

This is the setup used for the submission. On Kaggle, with **GPU T4 x2** and internet on: upload this folder (with `kit/data/`) as a private dataset, attach the model *Qwen 3 → transformers → 1.7b*, import [`notebooks/kaggle_train_deadline.ipynb`](notebooks/kaggle_train_deadline.ipynb), and choose Save & Run All. It starts with a smoke test. ([`kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) is the longer `full` profile, which we did not run.) Then run [`notebooks/kaggle_blend.ipynb`](notebooks/kaggle_blend.ipynb) with the training notebook's output attached; it blends the weights with the base model and writes the submitted ones. Set `RUN = "ablations"` in the first cell of a second copy to fill the ablation table. Interrupted runs can be continued in a new session.

Alternative, on Google Colab with one GPU: import [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) and run all cells. Progress is saved to Google Drive, so after a disconnect the same cells continue from the last checkpoint.

On any GPU machine:

```bash
python pipeline.py --steps baseline,stage1,self,stage2,final
python choose_blend.py --base Qwen3-1.7B/ --tuned runs/weights/base --out runs/blend --scratch scratch/blend   # final weights: runs/blend/weights/base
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

The results are `runs/weights/base/` (weights before blending), `runs/logs/` (configuration, loss and learning-rate log, hardware, GPU hours, SHA-256 hashes, and the self-generated training data) and `runs/results/summary.csv`. Copy `runs/logs/` to `logs/` before submitting.

## Data

`data/generated/` is committed and can be rebuilt byte for byte with `python build_data.py`. `manifest.json` lists counts and hashes. Every answer comes from a program, and the tests recompute a sample of them from the question text with separate code.

The local test set has the hidden test's structure: *seen* (kit dev puzzles), *harder* (difficulty 4–5) and *unseen*. The unseen types (`culprit`, `selection`, `grid_robot`, `matrix`, `coins`, `jugs`) are never trained on in any run. It is a stand-in: the "harder" and "unseen" puzzles come from our own generators, so scores on it may not match the hidden test.

## Layout

| Path | Contents |
|---|---|
| `solve.py` | Inference for the final run |
| `train_sft.py`, `merge.py`, `self_improve.py`, `pipeline.py` | Training |
| `build_data.py`, `puzzlegen/` | Data generation: 29 puzzle families |
| `blend.py`, `choose_blend.py` | Final step: blending the trained weights with the original model |
| `evaluate.py`, `validate.py` | The organisers' scorer and validator, unchanged |
| `error_analysis.py`, `logs/` | Logs and results of the training run, and the script behind the report's error analysis |
| `configs/`, `notebooks/` | Hyperparameters, Kaggle and Colab notebooks |
| `tests/` | `python -m pytest` (about 1 minute, no GPU) |
| `report/` | Technical report, as Markdown and [PDF](report/REPORT.pdf) |
| `media/` | Demo video and its preview |

## Team

**Team Perfectionists**, Jain University

| Member | Role | GitHub |
|---|---|---|
| Adhitya Sreenivas S | Team leader; model, data and training | [@AdhityaSreenivas](https://github.com/AdhityaSreenivas) |
| Alshadh S | Demo video and project documentation | [@alshadnjr](https://github.com/alshadnjr) |

## Sources and disclosure

- Base model: [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache 2.0).
- Data: the competition's starter kit, and puzzles generated by this repository. No other dataset or external model output is used for training.
- `evaluate.py` and `validate.py` are the starter kit's files. `solve.py` and `train_sft.py` were developed from the kit's versions.
- The code, this README and the demo video were made with the help of Claude (Anthropic). The video's narration is a synthetic voice (Kokoro).
