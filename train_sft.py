"""LoRA fine-tuning, developed from the starter kit's train_sft.py (plain transformers + peft).

    torchrun --nproc_per_node 2 train_sft.py --config configs/full/stage1.json      # Kaggle T4 x2
    python train_sft.py --config configs/full/stage1.json                           # one GPU

Changes from the kit: several weighted data files, multi-GPU, length-grouped batches, checkpoints
and resume, over-long examples are dropped instead of cut, word scores are computed only where there is a
label (the stock loss computes them for every token and runs out of memory on a 15 GB T4). It writes <out>/adapter and <out>/logs.
Command-line options override the config file.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import platform
import random
import sys
import time
import types

import torch
import transformers
from safetensors import safe_open
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint as recompute
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
from transformers.modeling_outputs import CausalLMOutputWithPast

from solve import MAX_NEW_TOKENS, build_prompt, sha256  # one prompt definition for training and inference

DEFAULTS = dict(model="Qwen/Qwen3-1.7B", data=["kit/data/train.jsonl:8000"], out="runs/stage1", epochs=1.0, lr=2e-4, rank=32,
                max_len=1536, micro_bs=4, global_batch=32, seed=0, bf16=False, save_steps=500, resume=False, warmup=0.03, max_steps=-1)


def read_rows(path):
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_mix(specs, seed):
    """'path:n' takes n random rows of a file; 'path' takes all of them."""
    rows, used = [], []
    for spec in specs:
        path, _, n = spec.partition(":")
        part = read_rows(path)
        random.Random(seed).shuffle(part)
        part = part[: int(n)] if n else part
        rows += part
        used.append({"path": path, "rows_used": len(part), "sha256": sha256(path)})
    random.Random(seed + 1).shuffle(rows)
    return rows, used


def encode(tok, rows, max_len):
    out, dropped = [], 0
    for r in rows:
        p = tok(build_prompt(tok, r["question"]), add_special_tokens=False)["input_ids"]
        a = tok(r["solution"].rstrip() + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(p) + len(a) > max_len or len(a) > MAX_NEW_TOKENS:  # never teach an answer that cannot be generated
            dropped += 1
            continue
        out.append({"input_ids": p + a, "labels": [-100] * len(p) + a, "length": len(p) + len(a)})
    return out, dropped


class Rows(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


LOSS_CHUNK = 512  # labelled tokens scored at a time: about 0.3 GB per copy of the scores with Qwen's vocabulary


def compact_loss_forward(self, input_ids=None, attention_mask=None, labels=None, num_items_in_batch=None, **kwargs):
    """Same loss as the model's own forward, without holding the scores of the whole batch in memory."""
    hidden = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[:, :-1]
    target = labels[:, 1:]
    keep = target != -100
    hidden, target = hidden[keep], target[keep]

    def part(h, t):
        return torch.nn.functional.cross_entropy(self.lm_head(h).float(), t, reduction="sum")

    total = sum(recompute(part, h, t, use_reentrant=False) for h, t in zip(hidden.split(LOSS_CHUNK), target.split(LOSS_CHUNK)))
    return CausalLMOutputWithPast(loss=total / (target.numel() if num_items_in_batch is None else num_items_in_batch))


def make_collate(pad):
    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        fill = lambda key, v: torch.tensor([b[key] + [v] * (m - len(b[key])) for b in batch])
        return {"input_ids": fill("input_ids", pad), "labels": fill("labels", -100),
                "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (m - len(b["input_ids"])) for b in batch])}
    return collate


class Clock(TrainerCallback):
    """Prints the expected time left, and records GPU time across interrupted sessions."""

    def __init__(self, path, resumed):
        self.path, self.t0, self.first = path, time.time(), None
        self.sessions = json.load(open(path)) if resumed and os.path.exists(path) else []
        self.sessions.append({"gpus": [], "seconds": 0})

    def record(self, args):
        n = args.world_size if torch.cuda.is_available() else 0
        self.sessions[-1] = {"gpus": [torch.cuda.get_device_name(i) for i in range(n)], "seconds": round(time.time() - self.t0)}
        with open(self.path, "w") as f:
            json.dump(self.sessions, f)

    def on_log(self, args, state, control, **kw):
        if not state.is_world_process_zero:
            return
        self.record(args)
        if self.first is None:
            self.first = (state.global_step, time.time())
        elif state.global_step > self.first[0]:
            left = (time.time() - self.first[1]) / (state.global_step - self.first[0]) * (state.max_steps - state.global_step)
            peak = f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if torch.cuda.is_available() else ""
            print(f"step {state.global_step}/{state.max_steps}, about {left / 60:.0f} min left in this stage{peak}", flush=True)


def last_checkpoint(out):
    """Newest checkpoint that loads. A disconnect can leave the very last one half-written."""
    found = sorted(glob.glob(os.path.join(out, "ckpt", "checkpoint-*")), key=lambda p: -int(p.rsplit("-", 1)[1]))
    for path in found:
        try:
            json.load(open(os.path.join(path, "trainer_state.json")))
            for name in ("optimizer.pt", "scheduler.pt"):
                torch.load(os.path.join(path, name), map_location="cpu", weights_only=False)
            with safe_open(os.path.join(path, "adapter_model.safetensors"), "pt") as f:
                f.keys()
            return path
        except Exception as e:
            print(f"skipping damaged checkpoint {path}: {e}", flush=True)
    return None


def write_logs(out, cfg, trainer, sessions, extra):
    """The logs/ folder the rules ask for: configuration, loss and learning rate, hardware, GPU hours, hashes."""
    logs = os.path.join(out, "logs")
    os.makedirs(logs, exist_ok=True)
    versions = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__}
    for mod in ("peft", "accelerate"):
        versions[mod] = __import__(mod).__version__
    args = {k: v if isinstance(v, (int, float, str, bool, type(None))) else str(v) for k, v in trainer.args.to_dict().items()}
    with open(os.path.join(logs, "train_config.json"), "w") as f:
        json.dump({"command": " ".join(sys.argv), "config": cfg, "versions": versions, "trainer_args": args}, f, indent=1)
    with open(os.path.join(logs, "log_history.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in trainer.state.log_history)
    weights = sorted(glob.glob(os.path.join(out, "adapter", "*.safetensors")))
    with open(os.path.join(logs, "run_summary.json"), "w") as f:
        json.dump({"gpus": sessions[-1]["gpus"], "sessions": sessions, "wall_seconds": sum(s["seconds"] for s in sessions),
                   "gpu_hours": round(sum(s["seconds"] * len(s["gpus"]) for s in sessions) / 3600, 3), "global_steps": trainer.state.global_step,
                   "adapter_sha256": {os.path.basename(p): sha256(p) for p in weights}, **extra}, f, indent=1)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    for k, v in DEFAULTS.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            ap.add_argument(flag, action="store_true", default=None)
        else:
            ap.add_argument(flag, type=str if k == "data" else type(v), nargs="+" if k == "data" else None)
    a = vars(ap.parse_args())
    path = a.pop("config")
    cfg = {**DEFAULTS, **(json.load(open(path)) if path else {}), **{k: v for k, v in a.items() if v is not None}}
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"unknown options in {path}: {sorted(unknown)}")
    return cfg


def main():
    cfg = parse()
    rank, world = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    accum = max(1, cfg["global_batch"] // (cfg["micro_bs"] * world))  # same effective batch on 1 or 2 GPUs
    checkpoint = last_checkpoint(cfg["out"]) if cfg["resume"] else None
    os.makedirs(cfg["out"], exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    raw, files = load_mix(cfg["data"], cfg["seed"])
    rows, dropped = encode(tok, raw, cfg["max_len"])
    stats = {"examples": len(rows), "dropped_too_long": dropped, "tokens": sum(r["length"] for r in rows), "files": files}
    if rank == 0:
        print(json.dumps(stats, indent=1), flush=True)

    cuda = torch.cuda.is_available()
    dtype = torch.float32 if not cuda else torch.bfloat16 if cfg["bf16"] else torch.float16
    torch.manual_seed(cfg["seed"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=dtype, device_map={"": rank} if cuda else None)
    model.config.use_cache = False
    model.forward = types.MethodType(compact_loss_forward, model)
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=cfg["rank"], lora_alpha=2 * cfg["rank"], lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # full-precision LoRA weights under fp16 autocast
    if rank == 0:
        model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=os.path.join(cfg["out"], "ckpt"), per_device_train_batch_size=cfg["micro_bs"],
        gradient_accumulation_steps=accum, learning_rate=cfg["lr"], num_train_epochs=cfg["epochs"], max_steps=cfg["max_steps"],
        lr_scheduler_type="cosine", warmup_steps=cfg["warmup"], logging_steps=10, save_steps=cfg["save_steps"], save_total_limit=2, disable_tqdm=True,
        fp16=cuda and not cfg["bf16"], bf16=cuda and cfg["bf16"], use_cpu=not cuda, seed=cfg["seed"], data_seed=cfg["seed"],
        train_sampling_strategy="group_by_length", length_column_name="length", gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, ddp_find_unused_parameters=False,
        report_to=[], remove_unused_columns=False)
    trainer = Trainer(model=model, args=targs, train_dataset=Rows(rows), data_collator=make_collate(tok.pad_token_id))
    clock = Clock(os.path.join(cfg["out"], "sessions.json"), resumed=checkpoint is not None)
    trainer.add_callback(clock)
    if rank == 0:
        print("continuing from " + checkpoint if checkpoint else "starting from step 0", flush=True)
    result = trainer.train(resume_from_checkpoint=checkpoint)
    if trainer.is_world_process_zero():
        out = os.path.join(cfg["out"], "adapter")
        trainer.accelerator.unwrap_model(model).save_pretrained(out)
        tok.save_pretrained(out)
        clock.record(targs)
        write_logs(cfg["out"], cfg, trainer, clock.sessions, {"train_loss": result.training_loss, "data": stats, "resumed": checkpoint is not None})
        print("adapter and logs written to", cfg["out"], flush=True)


if __name__ == "__main__":
    main()
