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
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows, rng = read_rows(a.data)[: a.limit], random.Random(a.seed)
    engine = load_engine(a.engine, a.weights, a.seed, a.max_len)
    # Answers are appended after every chunk, so an interrupted run continues where it stopped.
    part, done = a.out + ".part.jsonl", {}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if os.path.exists(part):
        for line in open(part, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                done[d["id"]] = d["texts"]
            except json.JSONDecodeError:  # last line cut off by the interruption
                pass
    for b in range(0, len(rows), a.chunk):
        chunk = [r for r in rows[b:b + a.chunk] if r["id"] not in done]
        if not chunk:
            continue
        outs = engine.generate([build_prompt(engine.tok, r["question"]) for r in chunk], a.samples, a.temperature, 0.95, a.seed + b)
        with open(part, "a", encoding="utf-8") as f:
            for r, o in zip(chunk, outs):
                done[r["id"]] = [t for t, _ in o]
                f.write(("\n" if r is chunk[0] else "") + json.dumps({"id": r["id"], "texts": done[r["id"]]}, ensure_ascii=False) + "\n")
        print(f"self-improvement: {min(b + a.chunk, len(rows))}/{len(rows)} puzzles", flush=True)
    kept, kinds = [], {}
    for r in rows:
        kind, sols = select(r, done[r["id"]], a.keep, a.easy, rng)
        kinds.setdefault(r["family"], Counter())[kind] += 1
        kept += [{**r, "solution": s, "source": "gold" if kind == "never" else "model"} for s in sols]
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(k, ensure_ascii=False) + "\n" for k in kept)
    stats = {"args": vars(a), "puzzles": len(rows), "kept": len(kept), "from_model": sum(k["source"] == "model" for k in kept),
             "by_family": {f: dict(c) for f, c in sorted(kinds.items())}}
    with open(a.out + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    os.remove(part)
    print(json.dumps(stats, indent=1))
