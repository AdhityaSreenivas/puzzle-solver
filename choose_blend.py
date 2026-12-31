"""Choose how far to pull the trained model back towards the base model (blend.py), and package the result.

    python choose_blend.py --base <Qwen3-1.7B folder> --tuned runs/weights/base --out runs_blend --scratch scratch

1. Every scale is scored greedily on one half of the local test set.
2. The best two scales below 1, and the unblended model, are scored with voting on the other half.
3. The best of those three becomes <out>/weights/base.
Uses all GPUs, one model per GPU.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from queue import Queue

import evaluate
from solve import sha256, weight_files
from train_sft import read_rows

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--scales", default="0.3,0.45,0.6,0.75,0.9,1.0")
    ap.add_argument("--engine", default="auto")
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import torch
    gpus = Queue()
    for g in range(max(1, torch.cuda.device_count())):
        gpus.put(g)
    os.makedirs(os.path.join(a.out, "results"), exist_ok=True)
    os.makedirs(a.scratch, exist_ok=True)
    subprocess.run([sys.executable, "build_data.py", "--proxy-only"], cwd=ROOT, check=True)
    rows = read_rows(os.path.join(ROOT, "data/generated/proxy.jsonl"))
    halves = {"A": rows[::2], "B": rows[1::2]}
    for h, part in halves.items():
        part = halves[h] = part[:: max(1, len(part) // a.limit)] if a.limit else part
        with open(os.path.join(a.scratch, f"{h}.jsonl"), "w") as f:
            f.writelines(json.dumps({"id": r["id"], "question": r["question"]}, ensure_ascii=False) + "\n" for r in part)

    def model(s):
        d = os.path.join(a.scratch, f"blend_{s}")
        if not os.path.exists(os.path.join(d, "base", "merge_info.json")):
            subprocess.run([sys.executable, "blend.py", "--base", a.base, "--tuned", a.tuned, "--scale", str(s), "--out", os.path.join(d, "base")],
                           cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        return d

    def score(s, half, greedy):
        name = f"{'greedy' if greedy else 'voting'}_{half}_{s}"
        out, weights = os.path.join(a.out, "results", name), model(s)
        cmd = [sys.executable, "solve.py", "--input", os.path.join(a.scratch, f"{half}.jsonl"), "--output-dir", out, "--weights-dir", weights,
               "--engine", a.engine, "--max-len", str(a.max_len), *(["--rounds", "1", "--temperature", "0"] if greedy else [])]
        g = gpus.get()
        try:
            with open(os.path.join(a.scratch, name + ".log"), "w") as log:
                code = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}, stdout=log, stderr=subprocess.STDOUT).returncode
        finally:
            gpus.put(g)
        if code:
            print(open(os.path.join(a.scratch, name + ".log")).read()[-3000:], flush=True)
            raise SystemExit(f"{name} failed")
        obj, split, _ = evaluate.score(evaluate.load_predictions(os.path.join(out, "predictions.csv")), read_rows_half(half))
        info = json.load(open(os.path.join(out, "run_info.json")))
        row = {"name": name, "scale": s, "objective": round(obj, 4), **{k: round(v, 4) for k, v in split.items()},
               "tokens_per_puzzle": round(info["mean_generated_tokens"]), "seconds": info["wall_seconds"]}
        print("RESULT", json.dumps(row), flush=True)
        return row

    read_rows_half = halves.__getitem__
    scales = [float(x) for x in a.scales.split(",")]
    with ThreadPoolExecutor(gpus.qsize()) as pool:
        first = list(pool.map(lambda s: score(s, "A", True), scales))
        best = sorted((r for r in first if r["scale"] < 1), key=lambda r: -r["objective"])[:2]
        second = list(pool.map(lambda s: score(s, "B", False), [r["scale"] for r in best] + [1.0]))
    chosen = max(second, key=lambda r: r["objective"])
    dst = os.path.join(a.out, "weights", "base")
    shutil.copytree(os.path.join(model(chosen["scale"]), "base"), dst, dirs_exist_ok=True)
    info = json.load(open(os.path.join(dst, "merge_info.json")))
    if any(sha256(os.path.join(dst, n)) != h for n, h in info["sha256"].items()):
        raise SystemExit("the weights were not copied correctly")
    summary = {"chosen_scale": chosen["scale"], "greedy_half_A": first, "voting_half_B": second, "n_params": info["n_params"],
               "tuned_sha256": info["tuned_sha256"], "sha256": {os.path.relpath(p, os.path.dirname(dst)): sha256(p) for p in weight_files(dst)}}
    with open(os.path.join(a.out, "blend_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    print("BLENDING FINISHED")


if __name__ == "__main__":
    main()
