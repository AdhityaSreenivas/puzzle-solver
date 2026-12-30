"""Verified self-improvement: the model writes solutions to fresh puzzles, the generator's known
answer checks them, and the correct, shortest ones become training data for the next stage.

    python self_improve.py --weights runs/stage1/merged --data data/generated/practice.jsonl.gz --out data/self/round1.jsonl.gz

For each puzzle the model solves only sometimes, up to --keep distinct correct solutions are kept,
shortest first. If it never succeeds, the generator's own worked solution is used instead. Puzzles it
always solves teach little, so only a fraction --easy of them is kept.
"""
import argparse
import gzip
import json
import os
import random
from collections import Counter

from evaluate import normalize_answer
from solve import build_prompt, extract_answer, load_engine
from train_sft import read_rows


def select(row, texts, keep, easy, rng):
    """Returns (kind, list of solutions) for one puzzle."""
    gold = normalize_answer(row["answer"], row["answer_type"])
    good = [t.strip() for t in texts if normalize_answer(extract_answer(t), row["answer_type"]) == gold]
    if not good:
        return "never", [row["solution"]]
    # The answer must close the solution, exactly once.
    tidy = sorted({t for t in good if t.upper().count("ANSWER:") == 1 and t.splitlines()[-1].upper().startswith("ANSWER:")}, key=len)
    if len(good) == len(texts):
        return "always", tidy[:1] if rng.random() < easy else []
    return "sometimes", tidy[:keep]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--keep", type=int, default=2)
    ap.add_argument("--easy", type=float, default=0.25)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--engine", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows, rng = read_rows(a.data)[: a.limit], random.Random(a.seed)
    engine = load_engine(a.engine, a.weights, a.seed, a.max_len)
    outs = engine.generate([build_prompt(engine.tok, r["question"]) for r in rows], a.samples, a.temperature, 0.95, a.seed)
    kept, kinds = [], {}
    for r, o in zip(rows, outs):
        kind, sols = select(r, [t for t, _ in o], a.keep, a.easy, rng)
        kinds.setdefault(r["family"], Counter())[kind] += 1
        kept += [{**r, "solution": s, "source": "gold" if kind == "never" else "model"} for s in sols]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(k, ensure_ascii=False) + "\n" for k in kept)
    stats = {"args": vars(a), "puzzles": len(rows), "kept": len(kept), "from_model": sum(k["source"] == "model" for k in kept),
             "by_family": {f: dict(c) for f, c in sorted(kinds.items())}}
    with open(a.out + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))
