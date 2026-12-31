"""Error analysis of scored runs on the local test set. No GPU needed.

    python build_data.py --proxy-only
    python error_analysis.py logs/results/0_zero_shot logs/results/4_final_voting

For each run and split: accuracy, share of generations with an `ANSWER:` line, share that hit the
token limit, share that loop (at the limit with at least 40% repeated lines), the average accuracy of one
sample, and the share of puzzles where at least one sample is right.
"""
import glob
import gzip
import json
import os
import sys
from collections import defaultdict

import evaluate
from solve import MAX_NEW_TOKENS, extract_answer


def read(path):
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def right(row, answer):
    kind = row["answer_type"]
    return bool(answer) and evaluate.normalize_answer(answer, kind) == evaluate.normalize_answer(str(row["answer"]), kind)


def loops(gen):
    lines = [x for x in gen["text"].split("\n") if x.strip()]
    return gen["n_tokens"] >= MAX_NEW_TOKENS and len(set(lines)) <= 0.6 * len(lines)


def analyse(folder, labels):
    pred = evaluate.load_predictions(os.path.join(folder, "predictions.csv"))
    gens = defaultdict(list)
    for g in read(glob.glob(os.path.join(folder, "generations.jsonl*"))[0]):
        gens[g["id"]].append(g)
    rows = [r for r in labels if r["id"] in gens]
    print(f"\n{folder}: {len(rows)} puzzles, objective {evaluate.score(pred, rows)[0]:.4f}")
    print(f"{'split':8}{'accuracy':>10}{'answered':>10}{'at limit':>10}{'looping':>10}{'1 sample':>10}{'any right':>10}")
    for split in ("seen", "harder", "unseen"):
        part = [r for r in rows if r["split"] == split]
        all_gens = [g for r in part for g in gens[r["id"]]]
        ok = [[right(r, extract_answer(g["text"])) for g in gens[r["id"]]] for r in part]
        share = lambda xs: sum(xs) / len(xs)
        cols = [share([right(r, pred.get(r["id"])) for r in part]), share(["ANSWER:" in g["text"] for g in all_gens]),
                share([g["n_tokens"] >= MAX_NEW_TOKENS for g in all_gens]), share([loops(g) for g in all_gens]),
                share([share(o) for o in ok]), share([any(o) for o in ok])]
        print(f"{split:8}" + "".join(f"{c:10.3f}" for c in cols))


if __name__ == "__main__":
    test = read(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/generated/proxy.jsonl"))
    for path in sys.argv[1:]:
        analyse(path, test)
