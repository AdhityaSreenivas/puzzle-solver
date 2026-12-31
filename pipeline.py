"""Runs the whole experiment in steps that can be spread over several Kaggle sessions.

    python pipeline.py --steps baseline,stage1,self,stage2,final     # submitted weights
    python pipeline.py --steps ablations                             # small-budget ablation table

Finished steps are skipped (their results are in <out>/results), and an interrupted training step
continues from its last checkpoint. Everything worth keeping goes to --out; the large merged models
go to --scratch and are rebuilt from the adapters when missing.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

import evaluate
from solve import sha256, weight_files
from train_sft import read_rows

ROOT = os.path.dirname(os.path.abspath(__file__))
# full: the intended run. short: about a quarter of the training data, for one free T4.
# deadline: all of stage 1, with a smaller self-improvement round, to finish in one Kaggle session.
PROFILES = {
    "full": {"practice": 0, "scales": (0.6, 0.8, 1.0), "proxy_every": 1},
    "deadline": {"practice": 3000, "scales": (0.8, 1.0), "proxy_every": 2},
    "short": {"practice": 2500, "scales": (0.8, 1.0), "proxy_every": 2},
}
HARD, EXTRA, KIT = "data/generated/hard.jsonl.gz", "data/generated/extra.jsonl.gz", "kit/data/train.jsonl"
# Equal budget of 8,000 examples each, so the rows differ only in where the examples come from.
ABLATIONS = {
    "kit_only": [f"{KIT}:8000"],
    "kit_hard": [f"{KIT}:4000", f"{HARD}:4000"],
    "kit_extra": [f"{KIT}:4000", f"{EXTRA}:4000"],
    "kit_hard_extra": [f"{KIT}:2600", f"{HARD}:2700", f"{EXTRA}:2700"],
}


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.prof = PROFILES[a.profile]
        self.results = os.path.join(a.out, "results")
        os.makedirs(self.results, exist_ok=True)
        os.makedirs(a.scratch, exist_ok=True)
        mark = os.path.join(a.out, "profile.txt")
        if os.path.exists(mark) and open(mark).read() != a.profile:
            raise SystemExit(f"{a.out} holds a '{open(mark).read()}' run; use another --out for '{a.profile}'")
        with open(mark, "w") as f:
            f.write(a.profile)
        self.proxy = os.path.join(a.scratch, "proxy.jsonl")
        self.inputs = os.path.join(a.scratch, "proxy_inputs.jsonl")
        self.sh("build_data.py", "--proxy-only")
        rows = read_rows("data/generated/proxy.jsonl")
        rows = rows[:: self.prof["proxy_every"]]
        if a.limit:
            rows = rows[:: max(1, len(rows) // a.limit)]
        with open(self.proxy, "w") as f, open(self.inputs, "w") as g:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                g.write(json.dumps({"id": r["id"], "question": r["question"]}, ensure_ascii=False) + "\n")

    def sh(self, *cmd):
        print("$", *cmd, flush=True)
        subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, check=True)

    def train(self, name, *args):
        run = os.path.join(self.a.out, name)
        if os.path.exists(os.path.join(run, "logs", "run_summary.json")):
            return run
        import torch
        n = torch.cuda.device_count()
        launch = ["-m", "torch.distributed.run", "--nproc_per_node", n] if n > 1 else []
        self.sh(*launch, "train_sft.py", *args, "--out", run, "--resume")
        shutil.rmtree(os.path.join(run, "ckpt"), ignore_errors=True)
        return run

    def merged(self, name, base, run, scale=1.0):
        """<scratch>/<name>/base, laid out as a weights folder for solve.py."""
        d = os.path.join(self.a.scratch, name)
        if not os.path.exists(os.path.join(d, "base", "merge_info.json")):
            self.sh("merge.py", "--base", base, "--adapter", os.path.join(run, "adapter"), "--out", os.path.join(d, "base"), "--scale", scale)
        return d

    def zero_shot(self):
        d = os.path.join(self.a.scratch, "zero_shot")
        if not os.path.isdir(d):
            src = self.a.base
            if not os.path.isdir(src):
                from huggingface_hub import snapshot_download
                src = snapshot_download(src)
            os.makedirs(d)
            os.symlink(os.path.abspath(src), os.path.join(d, "base"))
        return d

    def score(self, name, weights, greedy=True):
        path = os.path.join(self.results, f"{name}.json")
        if os.path.exists(path):
            return json.load(open(path))["objective"]
        out = os.path.join(self.results, name)
        extra = ["--rounds", "1", "--temperature", "0"] if greedy else []
        self.sh("solve.py", "--input", self.inputs, "--output-dir", out, "--weights-dir", weights, "--engine", self.a.engine, "--max-len", self.a.max_len, *extra)
        self.sh("validate.py", os.path.join(out, "predictions.csv"), self.inputs, os.path.join(out, "generations.jsonl"))
        obj, split, fams = evaluate.score(evaluate.load_predictions(os.path.join(out, "predictions.csv")), read_rows(self.proxy))
        info = json.load(open(os.path.join(out, "run_info.json")))
        res = {"name": name, "objective": round(obj, 4), **{k: round(v, 4) for k, v in split.items()},
               "tokens_per_puzzle": round(info["mean_generated_tokens"]), "seconds": info["wall_seconds"],
               "families": {s: {f: c / t for f, (c, t) in sorted(x.items())} for s, x in fams.items()}}
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        self.table()
        return res["objective"]

    def table(self):
        rows = [json.load(open(os.path.join(self.results, p))) for p in sorted(os.listdir(self.results)) if p.endswith(".json")]
        cols = ["name", "objective", "seen", "harder", "unseen", "tokens_per_puzzle", "seconds"]
        with open(os.path.join(self.results, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(open(os.path.join(self.results, "summary.csv")).read(), flush=True)

    # ------------------------------------------------------------ steps
    def baseline(self):
        self.score("0_zero_shot", self.zero_shot())

    def stage1(self):
        run = self.train("stage1", "--config", f"configs/{self.a.profile}/stage1.json", "--model", self.a.base, *self.a.train_args)
        self.score("1_stage1", self.merged("stage1", self.a.base, run))
        return run

    def self(self):
        out = os.path.join(self.a.out, "self", "round1.jsonl.gz")
        if not os.path.exists(out + ".stats.json"):
            model = self.merged("stage1", self.a.base, os.path.join(self.a.out, "stage1"))
            n = self.a.limit or self.prof["practice"]
            limit = ["--limit", n] if n else []
            self.sh("self_improve.py", "--weights", os.path.join(model, "base"), "--data", "data/generated/practice.jsonl.gz", "--out", out,
                    "--engine", self.a.engine, "--max-len", self.a.max_len, *limit)
        return out

    def stage2(self):
        base = os.path.join(self.merged("stage1", self.a.base, os.path.join(self.a.out, "stage1")), "base")
        cfg = json.load(open(os.path.join(ROOT, "configs", self.a.profile, "stage2.json")))
        run = self.train("stage2", "--config", f"configs/{self.a.profile}/stage2.json", "--model", base, *self.a.train_args,
                         "--data", self.self(), *(d for d in cfg["data"] if d.startswith("kit/")))
        return run

    def final(self):
        """Pick the adapter scale on the proxy set, then package weights and logs."""
        base = os.path.join(self.merged("stage1", self.a.base, os.path.join(self.a.out, "stage1")), "base")
        run = os.path.join(self.a.out, "stage2")
        best = max(self.prof["scales"], key=lambda s: self.score(f"3_scale_{s}", self.merged(f"scale_{s}", base, run, s)))
        chosen = self.merged(f"scale_{best}", base, run, best)
        self.score("4_final_voting", chosen, greedy=False)
        dst = os.path.join(self.a.out, "weights", "base")
        shutil.copytree(os.path.join(chosen, "base"), dst, dirs_exist_ok=True)
        logs = os.path.join(self.a.out, "logs")
        for stage in ("stage1", "stage2"):
            shutil.copytree(os.path.join(self.a.out, stage, "logs"), os.path.join(logs, stage), dirs_exist_ok=True)
        shutil.copy(os.path.join(self.a.out, "self", "round1.jsonl.gz.stats.json"), os.path.join(logs, "self_improve.json"))
        shutil.copy(os.path.join(self.a.out, "self", "round1.jsonl.gz"), os.path.join(logs, "self_round1.jsonl.gz"))  # generated training data
        shutil.copy(os.path.join(self.results, "summary.csv"), logs)
        hours = [json.load(open(os.path.join(logs, s, "run_summary.json")))["gpu_hours"] for s in ("stage1", "stage2")]
        info = json.load(open(os.path.join(dst, "merge_info.json")))
        if any(sha256(os.path.join(dst, name)) != h for name, h in info["sha256"].items()):
            raise SystemExit(f"{dst} was not copied correctly; run the 'final' step again")
        with open(os.path.join(logs, "final_weights.json"), "w") as f:
            json.dump({"base_model": self.a.base, "profile": self.a.profile, "stage2_scale": best, "n_params": info["n_params"], "training_gpu_hours": hours,
                       "sha256": {os.path.relpath(p, os.path.dirname(dst)): sha256(p) for p in weight_files(dst)}}, f, indent=1)
        print(open(os.path.join(logs, "final_weights.json")).read())

    def ablations(self):
        for name, data in ABLATIONS.items():
            if self.a.limit:
                data = [f"{d.split(':')[0]}:{self.a.limit}" for d in data]
            run = self.train(f"ablation_{name}", "--model", self.a.base, "--rank", 32, *self.a.train_args, "--data", *data)
            self.score(f"a_{name}", self.merged(f"ablation_{name}", self.a.base, run))
            shutil.rmtree(os.path.join(self.a.scratch, f"ablation_{name}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", required=True, help="comma-separated: baseline, stage1, self, stage2, final, ablations")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="full")
    ap.add_argument("--base", default="Qwen/Qwen3-1.7B", help="model name or local folder")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--scratch", default="scratch")
    ap.add_argument("--engine", default="auto", choices=["auto", "vllm", "hf"])
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use about this many puzzles everywhere")
    a = ap.parse_args()
    a.base = os.path.abspath(a.base) if os.path.isdir(a.base) else a.base
    a.out, a.scratch = os.path.abspath(a.out), os.path.abspath(a.scratch)
    a.train_args = ["--max-steps", 2] if a.limit else []
    p = Pipeline(a)
    for step in a.steps.split(","):
        getattr(p, step)()
