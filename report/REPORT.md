# Technical report (draft)

*Limit: 4 pages. `TODO` marks numbers that must come from the real training run.*

## 1. Approach

TODO: state the profile used (`full` or `short`, see `logs/final_weights.json`) and correct the example counts and merge scales below to match it.

**Problem.** The score is a weighted geometric mean over seen, harder and unseen puzzles, so a model that specialises on the released families loses. The organisers report 0.245 for untrained Qwen3-1.7B and 0.213 after fine-tuning on the released data.

**Bounded-frontier solutions.** Ordering and matching puzzles are solved by processing clues in a greedy order and carrying the set of all partial arrangements that still fit (the frontier). The solver's log is the training solution. Puzzles whose frontier exceeds a width limit are rejected. Each step is therefore checkable from the previous line, there is no guessing or backtracking, and the working state always fits in the output.

**Breadth of puzzle types.** 23 families are trained on: the 8 released ones, extended to difficulty 5, and 15 others. Six more families are never trained on and serve as the local "unseen" split.

**Verified self-improvement.** The stage 1 model attempts 10,457 new puzzles, 4 samples each. Correct solutions are kept, at most two per puzzle, shortest first. Puzzles it never solves fall back to the generator's solution. Stage 2 trains on these at a quarter of the stage 1 learning rate.

**Merge scale.** Final weights are stage 1 + s × (stage 2 − stage 1), with s chosen on the local test set.

**Inference.** Adaptive voting: 4 samples per puzzle, then 4 and 8 more only where fewer than 75% agree.

## 2. Ablations

Local test set, greedy decoding except the last row. Source: `summary.csv`.

| Model | Objective | Seen | Harder | Unseen | Tokens per puzzle |
|---|---|---|---|---|---|
| Zero-shot | TODO | | | | |
| 8,000 examples: kit only | TODO | | | | |
| 8,000: kit + harder | TODO | | | | |
| 8,000: kit + new types | TODO | | | | |
| 8,000: kit + harder + new types | TODO | | | | |
| Stage 1 | TODO | | | | |
| Stage 2, scale 0.6 / 0.8 / 1.0 | TODO | | | | |
| Final, with voting | TODO | | | | |

Questions the table should answer: does breadth raise unseen accuracy at equal budget? What does harder data cost on unseen types? Does stage 2 help beyond stage 1?

**Caveats to keep.** The merge scale is chosen on the same set it is reported on. The unseen split has 360 puzzles, so differences of a few points may be noise.

## 3. Error analysis

TODO from `generations.jsonl`: accuracy by family and difficulty; share of outputs without an `ANSWER:` line; for frontier puzzles, the first line where the model's set of cases differs from the solver's; how often voting fixes or breaks a greedy answer.

## 4. Compute, data and models

- Trained on Kaggle, GPU T4 x2 (`notebooks/kaggle_train.ipynb`). GPU hours: TODO from `logs/*/run_summary.json`.
- Models: Qwen3-1.7B (Apache 2.0), 1.72B parameters. No other model produced training data.
- Data: starter kit (14,000 rows used at most), generated puzzles (`data/generated/manifest.json`), and the model's own verified solutions.
- Code was written with the help of Claude (Anthropic).

## 5. Limitations

The local "harder" and "unseen" splits come from our own generators. A correct final answer does not prove that the reasoning in a self-generated solution is sound; we only require one closing `ANSWER:` line and prefer shorter solutions.
