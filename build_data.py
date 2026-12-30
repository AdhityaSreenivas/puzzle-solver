"""Generate all synthetic data. Deterministic: the same seed gives byte-identical files.

    python build_data.py --kit kit/data --out data/generated
    python build_data.py --proxy-only        # only rebuild proxy.jsonl from the committed files

Writes (gzip JSONL, starter-kit schema):
  hard.jsonl.gz     the 8 released families at difficulty 3-5
  extra.jsonl.gz    15 puzzle types that the released data does not contain
  practice.jsonl.gz fresh puzzles for the self-improvement stage (no overlap with the above)
  proxy_gen.jsonl   local test puzzles for the harder and unseen splits, never trained on
  proxy.jsonl       proxy_gen.jsonl plus a "seen" split sampled from the kit's dev.jsonl (not committed)
  manifest.json     counts, seeds and SHA-256 of every file
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
from collections import Counter
from multiprocessing import Pool

from puzzlegen import generate
from puzzlegen.splits import HELD_OUT, SEEN, TRAIN_EXTRA


def job(a):
    return generate(*a)


def make(pool, plan, seed0, taken):
    """plan: list of (family, difficulty, count). Skips questions already in `taken`."""
    out = []
    for family, difficulty, count in plan:
        got, start = [], seed0
        for _ in range(6):  # small families repeat themselves, so ask for a few more
            if len(got) >= count:
                break
            args = [(family, difficulty, start + i) for i in range(int((count - len(got)) * 1.1) + 20)]
            start += len(args)
            for r in pool.imap(job, args, chunksize=32):
                if r["question"] not in taken and len(got) < count:
                    taken.add(r["question"])
                    got.append(r)
        out += got
    return out


def write(path, rows):
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    if path.endswith(".gz"):
        with open(path, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0, compresslevel=9) as g:
            g.write(data)
    else:
        with open(path, "wb") as f:
            f.write(data)
    return {"rows": len(rows), "sha256": hashlib.sha256(data).hexdigest(),
            "families": dict(sorted(Counter(f"{r['family']}:{r['difficulty']}" for r in rows).items()))}


def seen_split(kit, per_family, seed):
    rng, dev = random.Random(seed), [json.loads(x) for x in open(os.path.join(kit, "dev.jsonl"), encoding="utf-8")]
    out = []
    for fam in SEEN:
        rows = [r for r in dev if r["family"] == fam]
        out += [{**r, "split": "seen"} for r in rng.sample(rows, min(len(rows), per_family))]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kit", default="kit/data", help="folder with the starter kit's train.jsonl and dev.jsonl")
    ap.add_argument("--out", default="data/generated")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--hard-per-family", type=int, default=2500)
    ap.add_argument("--extra-per-family", type=int, default=1600)
    ap.add_argument("--practice-per-family", type=int, default=500)
    ap.add_argument("--proxy-per-family", type=int, default=60)
    ap.add_argument("--proxy-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seen = seen_split(a.kit, a.proxy_per_family, a.seed)
    gen_path, proxy_path = os.path.join(a.out, "proxy_gen.jsonl"), os.path.join(a.out, "proxy.jsonl")
    if a.proxy_only:
        print(write(proxy_path, seen + [json.loads(x) for x in open(gen_path, encoding="utf-8")]))
        return
    taken = set()
    for name in ("train.jsonl", "dev.jsonl"):
        for line in open(os.path.join(a.kit, name), encoding="utf-8"):
            taken.add(json.loads(line)["question"])
    S = a.seed * 1_000_000
    share = lambda n, w: [(d, round(n * x)) for d, x in w.items()]
    manifest = {"seed": a.seed, "held_out_families": HELD_OUT, "files": {}}
    with Pool() as pool:
        # The proxy set is drawn first so that no training file can contain one of its questions.
        half = a.proxy_per_family // 2
        proxy = [{**r, "split": "harder"} for r in make(pool, [(f, d, half) for f in SEEN for d in (4, 5)], S, taken)]
        third = a.proxy_per_family // 3
        proxy += [{**r, "split": "unseen"} for r in make(pool, [(f, d, third) for f in HELD_OUT for d in (2, 3, 4)], S, taken)]
        sets = {
            "hard.jsonl.gz": [(f, d, n) for f in SEEN for d, n in share(a.hard_per_family, {3: .2, 4: .4, 5: .4})],
            "extra.jsonl.gz": [(f, d, n) for f in TRAIN_EXTRA for d, n in share(a.extra_per_family, {1: .1, 2: .2, 3: .25, 4: .25, 5: .2})],
            "practice.jsonl.gz": [(f, d, n) for f in SEEN + TRAIN_EXTRA for d, n in share(a.practice_per_family, {3: .3, 4: .35, 5: .35})],
        }
        manifest["files"]["proxy_gen.jsonl"] = write(gen_path, proxy)
        write(proxy_path, seen + proxy)
        for i, (name, plan) in enumerate(sets.items()):
            rows = make(pool, plan, S + (i + 1) * 100_000, taken)
            random.Random(a.seed + i).shuffle(rows)
            manifest["files"][name] = write(os.path.join(a.out, name), rows)
            print(name, len(rows), flush=True)
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps({k: (v["rows"], v["sha256"][:12]) for k, v in manifest["files"].items()}, indent=1))


if __name__ == "__main__":
    main()
