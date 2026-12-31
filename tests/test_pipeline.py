"""Train, merge, solve, self-improve, score and validate with a tiny random model on the CPU."""
import csv
import json
import os
import subprocess
import sys

import pytest

from puzzlegen import generate
from solve import extract_answer, tally, vote_key
from tests.tiny import build

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = {**os.environ, "PYTHONPATH": ROOT, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"}


def run(*cmd, ok=True):
    p = subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, env=ENV, capture_output=True, text=True)
    assert (p.returncode == 0) == ok, p.stdout[-2000:] + p.stderr[-3000:]
    return p.stdout + p.stderr


def test_voting():
    assert tally(["x ANSWER: 1,200", "ANSWER: 1200", "ANSWER: 7"]) == ("1,200", 2, 3)
    assert tally(["no answer"]) == ("", 0, 0)
    assert vote_key("**North East**") == vote_key("north-east") and vote_key("12.50") == vote_key("12.5")
    assert vote_key("A") != vote_key("B") and extract_answer("Final Answer:\nANSWER: Ravi") == "Ravi"


def test_vote_extraction_matches_official():
    import evaluate
    for t in ["ANSWER: a\nANSWER: b", "**Answer**: 12 km", "answer： X", "none", "ANSWER:\nRavi"]:
        assert extract_answer(t) == evaluate.extract_answer(t)[:64].strip()


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    build(str(d / "tiny"))
    rows = [generate(f, 2, s) for f in ("series", "arith", "tracking") for s in range(16)]
    (d / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "in.jsonl").write_text("".join(json.dumps({"id": r["id"], "question": r["question"]}) + "\n" for r in rows[:6]))
    (d / "gold.jsonl").write_text("".join(json.dumps({**r, "split": "seen"}) + "\n" for r in rows[:6]))
    run("-m", "torch.distributed.run", "--nproc_per_node", 2, "--master_port", 29533, "train_sft.py", "--model", d / "tiny", "--data", f"{d}/train.jsonl:40",
        "--out", d / "run", "--micro-bs", 4, "--global-batch", 8, "--epochs", 2, "--rank", 4)
    run("merge.py", "--base", d / "tiny", "--adapter", d / "run/adapter", "--out", d / "weights/base")
    return d


def test_training_logs(work):
    logs = work / "run/logs"
    s = json.loads((logs / "run_summary.json").read_text())
    assert s["global_steps"] == 10 and len(s["adapter_sha256"]) == 1 and s["data"]["files"][0]["rows_used"] == 40
    hist = [json.loads(x) for x in (logs / "log_history.jsonl").read_text().splitlines()]
    assert any("loss" in h and "learning_rate" in h for h in hist)
    assert json.loads((logs / "train_config.json").read_text())["config"]["rank"] == 4


def test_scale_zero_is_the_base_model(work):
    from safetensors.torch import load_file
    run("merge.py", "--base", work / "tiny", "--adapter", work / "run/adapter", "--out", work / "zero", "--scale", 0)
    a, b, c = (load_file(str(work / p / "model.safetensors")) for p in ("tiny", "zero", "weights/base"))
    key = "model.layers.0.self_attn.q_proj.weight"
    assert (a[key].half() == b[key]).all() and not (a[key].half() == c[key]).all()


def test_solve_score_validate(work):
    from transformers import AutoModelForCausalLM
    out = work / "out"
    run("solve.py", "--input", work / "in.jsonl", "--output-dir", out, "--weights-dir", work / "weights", "--engine", "hf", "--rounds", "2,1", "--max-len", 96)
    info = json.loads((out / "run_info.json").read_text())
    real = sum(p.numel() for p in AutoModelForCausalLM.from_pretrained(work / "weights/base").parameters())
    assert info["n_params"] == real and list(info["weight_sha256"]) == ["base/model.safetensors"]
    gens = [json.loads(x) for x in (out / "generations.jsonl").read_text().splitlines()]
    assert len(gens) == 18 and max(g["sample"] for g in gens) == 2
    assert len(list(csv.reader(open(out / "predictions.csv")))) == 7
    assert "VALID" in run("validate.py", out / "predictions.csv", work / "in.jsonl", out / "generations.jsonl")
    assert "OBJECTIVE" in run("evaluate.py", out / "predictions.csv", work / "gold.jsonl")


def test_time_limit_still_writes_valid_files(work):
    out = work / "late"
    run("solve.py", "--input", work / "in.jsonl", "--output-dir", out, "--weights-dir", work / "weights", "--engine", "hf", "--time-limit-min", 0)
    assert "VALID" in run("validate.py", out / "predictions.csv", work / "in.jsonl", out / "generations.jsonl")


def test_self_improve(work):
    import random
    from self_improve import select
    r = generate("series", 2, 1)
    good, bad = f"x\nANSWER: {r['answer']}", "ANSWER: nope"
    assert select(r, [good, bad, "longer " + good], 1, 0, random.Random(0)) == ("sometimes", [good])
    assert select(r, [bad], 1, 0, random.Random(0)) == ("never", [r["solution"]])
    assert select(r, [good], 1, 0, random.Random(0)) == ("always", [])
    run("self_improve.py", "--weights", work / "weights/base", "--data", work / "train.jsonl", "--limit", 4, "--samples", 2, "--engine", "hf",
        "--max-len", 64, "--out", work / "self.jsonl.gz")
    s = json.loads((work / "self.jsonl.gz.stats.json").read_text())
    assert s["puzzles"] == 4 and s["kept"] >= 1


def test_interrupted_run_resumes_to_the_same_weights(work):
    """Stop after a checkpoint, damage a newer one, resume, and compare with an uninterrupted run."""
    from safetensors.torch import load_file
    base = ["train_sft.py", "--model", work / "tiny", "--data", f"{work}/train.jsonl:48", "--micro-bs", 4, "--global-batch", 8, "--rank", 4, "--save-steps", 2]
    run(*base, "--out", work / "whole")
    run(*base, "--out", work / "cut")
    ck = work / "cut/ckpt"
    names = sorted(p.name for p in ck.iterdir())
    assert names == ["checkpoint-4", "checkpoint-6"]
    (ck / "checkpoint-6/optimizer.pt").write_bytes(b"torn")
    log = run(*base, "--out", work / "cut", "--resume")
    assert "skipping damaged checkpoint" in log and "continuing from" in log and "checkpoint-4" in log
    a, b = (load_file(str(work / d / "adapter/adapter_model.safetensors")) for d in ("whole", "cut"))
    assert all((a[k] - b[k]).abs().max() < 1e-6 for k in a)
    assert len(json.loads((work / "cut/logs/run_summary.json").read_text())["sessions"]) == 2


def test_self_improve_continues(work):
    rows = [json.loads(x) for x in (work / "train.jsonl").read_text().splitlines()][:4]
    part = work / "again.jsonl.gz.part.jsonl"
    part.write_text(json.dumps({"id": rows[0]["id"], "texts": [rows[0]["solution"], "ANSWER: wrong"]}) + '\n{"id": "cut o')
    run("self_improve.py", "--weights", work / "weights/base", "--data", work / "train.jsonl", "--limit", 4, "--samples", 2, "--engine", "hf",
        "--max-len", 32, "--chunk", 2, "--out", work / "again.jsonl.gz")
    s = json.loads((work / "again.jsonl.gz.stats.json").read_text())
    assert s["from_model"] == 1 and s["puzzles"] == 4 and not part.exists()


def test_compact_loss_matches_the_stock_loss(work):
    """train_sft.py scores only labelled tokens, in pieces; loss and gradients must not change."""
    import types
    import torch
    import train_sft
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(work / "tiny", dtype=torch.float32)
    torch.manual_seed(1)
    rows = [{"input_ids": torch.randint(5, 1000, (n,)).tolist()} for n in (30, 55, 41)]
    for r in rows:
        r["labels"] = [-100] * 12 + r["input_ids"][12:]
    batch, got = train_sft.make_collate(0)(rows), []
    train_sft.LOSS_CHUNK = 17
    for compact in (False, True):
        if compact:
            model.forward = types.MethodType(train_sft.compact_loss_forward, model)
        model.zero_grad()
        loss = model(**batch, num_items_in_batch=torch.tensor(300)).loss
        loss.backward()
        got.append((loss.item(), torch.cat([p.grad.flatten() for p in model.parameters()])))
    assert abs(got[0][0] - got[1][0]) < 1e-4 and (got[0][1] - got[1][1]).abs().max() < 1e-5


def test_blend(work):
    from safetensors.torch import load_file
    a = load_file(str(work / "tiny/model.safetensors"))
    b = load_file(str(work / "weights/base/model.safetensors"))
    for scale, out in ((1, "blend1"), (0.5, "blend05")):
        run("blend.py", "--base", work / "tiny", "--tuned", work / "weights/base", "--scale", scale, "--out", work / out)
    one, half = (load_file(str(work / d / "model.safetensors")) for d in ("blend1", "blend05"))
    assert all((one[k] == b[k]).all() for k in b)
    assert all((half[k].float() - (a[k].float() + b[k].float()) / 2).abs().max() < 1e-3 for k in b)
