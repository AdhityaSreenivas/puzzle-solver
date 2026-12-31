# Small Brain, Big Reasoning: technical report

Team Perfectionists, Jain University (Adhitya Sreenivas S, Alshadh S)

## 1. Approach

The submitted weights come from the `deadline` profile (`logs/final_weights.json`). Stage 1 used 52,388 examples: 10,000 from the kit, 20,000 harder puzzles of the released types and 22,388 of 15 new types. Stage 2 used 3,661.

**Problem.** The score is a weighted geometric mean over seen, harder and unseen puzzles, so a model that specialises on the released families loses. The organisers report 0.245 for untrained Qwen3-1.7B and 0.213 after fine-tuning on the released data.

**Bounded-frontier solutions.** Ordering and matching puzzles are solved by processing clues in a greedy order and carrying the set of all partial arrangements that still fit (the frontier). The solver's log is the training solution. Puzzles whose frontier exceeds a width limit are rejected. Each step is therefore checkable from the previous line, there is no guessing or backtracking, and the working state always fits in the output.

**Breadth of puzzle types.** 23 families are trained on: the 8 released ones, extended to difficulty 5, and 15 others. Six more families are never trained on and serve as the local "unseen" split.

**Verified self-improvement.** The stage 1 model attempts 3,000 new puzzles, 4 samples each. Correct solutions are kept, at most two per puzzle, shortest first. Puzzles it never solves fall back to the generator's solution. This gave 2,162 examples, 1,564 of them written by the model. Stage 2 trains on these and 1,500 kit puzzles at a quarter of the stage 1 learning rate.

**Merge scale.** Final weights are stage 1 + s × (stage 2 − stage 1), with s chosen from 0.8 and 1.0 on the local test set (0.8 won).

**Blending with the base model.** Training lowers accuracy on unseen types, so we average the trained weights with the untrained ones: base + s × (trained − base). Six values of s were compared with greedy decoding on half A of the test set. The best two below 1 were then compared with s = 1 under voting on half B. The submitted weights use s = 0.75.

**Inference.** Adaptive voting: 4 samples per puzzle, then 4 and 8 more only where fewer than 75% agree.

## 2. Ablations

Half A of the local test set (660 puzzles: 240 seen, 240 harder, 180 unseen), one greedy answer per puzzle except the last row. The 8,000-example rows are single runs with one seed. Source: `logs/results/` and `logs/ablations/`.

| Model | Objective | Seen | Harder | Unseen | Tokens per puzzle |
|---|---|---|---|---|---|
| Untrained Qwen3-1.7B | 0.346 | 0.354 | 0.279 | 0.400 | 408 |
| 8,000 examples: kit only | 0.306 | 0.533 | 0.279 | 0.217 | 257 |
| 8,000: kit + harder | 0.359 | 0.450 | 0.463 | 0.250 | 215 |
| 8,000: kit + new types | 0.249 | 0.417 | 0.225 | 0.183 | 317 |
| 8,000: kit + harder + new types | 0.258 | 0.413 | 0.388 | 0.133 | 235 |
| Stage 1 | 0.395 | 0.554 | 0.650 | 0.211 | 218 |
| Stage 2, scale 1.0 | 0.402 | 0.596 | 0.621 | 0.217 | 216 |
| Stage 2, scale 0.8 | 0.409 | 0.608 | 0.621 | 0.222 | 217 |
| Stage 2, scale 0.8, with voting | 0.468 | 0.596 | 0.650 | 0.306 | 2,512 |

**What the table shows.** Training raises seen accuracy by 25 points and harder accuracy by 34, but costs 18 points on unseen types. Stage 2 and the merge scale change the objective by 0.014 or less, which is within noise. Voting is the largest single gain after stage 1, and most of it is on unseen types (+8 points).

**Harder puzzles help; new types did not.** At 8,000 examples, kit data alone scores below the untrained model, as the organisers warned. Replacing half of it with harder puzzles gives the best mix, and also the best unseen score of the four. Adding our 15 new types did not raise unseen accuracy, which was the reason for building them: it fell from 0.217 to 0.183 without harder puzzles, and from 0.250 to 0.133 with them. The second drop is larger than noise. The new types also take room from the other data at a fixed budget, so this does not show that they hurt in the full run, but it gives no support for our hypothesis. These results arrived after the main run had been trained with all three sources.

**Blending recovers unseen accuracy.** Source: `logs/blend/`.

| Weight of the trained model | 0.3 | 0.45 | 0.6 | 0.75 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|
| Greedy, half A: objective | 0.331 | 0.367 | 0.392 | 0.411 | 0.428 | 0.409 |
| Seen / harder | .39 / .25 | .40 / .34 | .43 / .47 | .50 / .60 | .61 / .62 | .61 / .62 |
| Unseen | 0.367 | 0.367 | 0.317 | 0.267 | 0.250 | 0.222 |
| **Voting, half B: objective** | | | | **0.506** | 0.494 | 0.468 |
| Seen / harder | | | | .60 / .63 | .60 / .65 | .60 / .65 |
| Unseen | | | | 0.378 | 0.350 | 0.300 |

Unseen accuracy falls steadily as the trained share grows. Voting hides the cost of blending on seen puzzles: at 0.75 a single sample is right less often than at 1.0 (52% against 56%), but the vote is not. On the same 660 puzzles, 0.75 beats 1.0 by 0.038 (95% bootstrap interval 0.004 to 0.076).

**Caveats.** The merge scale was chosen on the same set it is reported on, and the blend was picked from three candidates on half B, so 0.506 is slightly optimistic. One standard error is about 3 points on each split. The untrained model was scored without voting, so the first and last rows are not a like-for-like comparison.

## 3. Error analysis

From `python error_analysis.py` on the folders in `logs/`. Unless stated, this covers the trained model before blending, on half A.

**Unseen types fail by looping, not by lack of an answer format.** Before training, 12% of unseen generations hit the 1,024-token limit and 0.6% were loops. After training (stage 2, scale 0.8), 26% hit it and 17% were loops (at least 40% repeated lines). On seen and harder types at most 1% loop. The training solutions enumerate cases and stop when the list is complete. On an unfamiliar type the model starts the same kind of list but does not recognise its end: in a `selection` puzzle it wrote all six pairs correctly, then kept listing them again.

**It applies a trained method to the wrong rule.** In `matrix` grids, where each row is a × b = c, it tests alternating operations, a rule from the released `series` type, and repeats the test until the limit. 25% of its `matrix` generations loop. With voting it solves 10% of `matrix` and 3% of `jugs`, against 80% of `coins`, where direct calculation is enough.

**Seating is the weakest released type.** Voting solves 20% of the kit's seating puzzles but 43% of our own difficulty 4-5 ones. The model answers the two in different styles, copied from their training solutions. For ours, it writes the row of seats after every clue. For the kit's, it writes sentences such as "Riya must be in seat 4", which hide the search behind them, and it often states a deduction that does not follow. The two sets also differ in wording and rules, so this comparison suggests, but does not prove, that visible state helps. Rewriting the kit's seating solutions in our format is the first thing we would try next.

**Right answers can have wrong working.** We checked five correct seating answers by hand, and four contained a step that broke a clue. The question asks about one seat, so a wrong arrangement can still give the right name. This also affects self-improvement, which keeps solutions by their final answer.

**What blending does and does not fix.** With voting on half B, blending gains most on `selection` (12 to 17 of 30) and `matrix` (1 to 6 of 30). It does not stop the looping: 14% of unseen generations loop at 0.75, against 15% at 1.0.

**Where voting helps.** On unseen types voting fixed 25 greedy errors and broke 10 correct answers. On seen types it fixed 14 and broke 17. A looping sample has no `ANSWER:` line and casts no vote, which is part of why unseen types gain most. At least one of the samples was right for 87% of seen, 84% of harder and 56% of unseen puzzles, so on seen and harder types choosing the right sample is a larger remaining gap than producing one; on unseen types it is the other way round. (Lucky guesses on yes/no questions inflate these shares.) Agreement is a useful confidence signal on familiar types only: when at least 75% of votes agreed, the answer was right 81% of the time on seen, 87% on harder and 47% on unseen types.

## 4. Compute, data and models

- Trained on Kaggle, GPU T4 x2 (`notebooks/kaggle_train_deadline.ipynb`). Stage 1: 4.23 GPU hours, 1,638 steps. Stage 2: 0.36 GPU hours, 115 steps. The whole run, with self-improvement and scoring, took 4 h 11 min on two GPUs (8.4 GPU hours). Blending (`notebooks/kaggle_blend.ipynb`) involves no training; with its scoring runs it took 2 h (3.9 GPU hours). The four ablations took 2 h 5 min (4.2 GPU hours). The failed first attempt used about 1 h (1.9 GPU hours).
- Final weights: 1,720,574,976 parameters, SHA-256 `1148ef5b4a839ffcbdbe7002a12a4578c94159ce35870f2d02338f63a8e9b6a7`.
- Models: Qwen3-1.7B (Apache 2.0), 1.72B parameters. No other model produced training data.
- Data: starter kit (10,000 rows in stage 1, 1,500 in stage 2), generated puzzles (`data/generated/manifest.json`), and the model's own verified solutions.
- Code was written with the help of Claude (Anthropic).

## 5. Limitations

The local "harder" and "unseen" splits come from our own generators. A correct final answer does not prove that the reasoning in a self-generated solution is sound; we only require one closing `ANSWER:` line and prefer shorter solutions.
