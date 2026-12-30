"""Inference for the final run. One self-contained file, developed from the starter kit's solve.py.

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

weights/base/ holds the model (our fine-tuned weights, already merged). weights/adapter/ is optional.

Method: adaptive self-consistency. Every puzzle gets a few sampled solutions; only puzzles whose
samples disagree get more. The final answer is the most common `ANSWER:` line among the model's own
outputs. The script never inspects the question text: it is only placed in the prompt.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import re
import struct
import tempfile
import time
from collections import Counter, defaultdict

MAX_NEW_TOKENS = 1024  # rule: per generation call
PARAM_LIMIT = 2_000_000_000
# Same prompt as in train_sft.py (and as in the starter kit).
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
# Same extraction rule as the official scorer (evaluate.py): the text after the LAST "ANSWER:".
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(text):
    m = ANSWER_RE.findall(text or "")
    ans = m[-1].strip().splitlines()[0].strip() if m else ""
    n = NESTED_RE.match(ans)
    while n:
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return ans[:64].strip()


def vote_key(ans):
    """Spelling-insensitive form of a generated answer, so that '1,200' and '1200.0' vote together."""
    s = ans.strip().strip("*`\"' ").rstrip(".。,;:! ").casefold()
    s = re.sub(r"^(a|an|the)\s+(?=\S{2,})", "", s)
    t = s.replace(",", "")
    if re.fullmatch(r"[+-]?\d+(\.\d+)?", t):
        return f"{float(t):.2f}"
    return re.sub(r"[\s\-_]+", "-", s)


def tally(texts):
    """(winning answer, votes for it, valid votes). Ties go to the answer that appeared first."""
    answers = [a for a in map(extract_answer, texts) if a]
    if not answers:
        return "", 0, 0
    keys = [vote_key(a) for a in answers]
    key, votes = Counter(keys).most_common(1)[0]
    return Counter(a for a, k in zip(answers, keys) if k == key).most_common(1)[0][0], votes, len(answers)


# ---------------------------------------------------------------- weights

def weight_files(root):
    return sorted(p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
                  if p.endswith((".safetensors", ".bin", ".pt", ".gguf")))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def count_params(root):
    """Parameters stored in the safetensors files, read from their headers. Tied embeddings count once."""
    cfg_path = os.path.join(root, "config.json")
    tied = os.path.exists(cfg_path) and json.load(open(cfg_path)).get("tie_word_embeddings", False)
    total = 0
    for p in weight_files(root):
        if not p.endswith(".safetensors"):
            raise ValueError(f"cannot count parameters of {p}; use safetensors")
        with open(p, "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for name, t in header.items():
            if name == "__metadata__" or (tied and name == "lm_head.weight"):
                continue
            n = 1
            for d in t["shape"]:
                n *= d
            total += n
    return total


def merge_adapter(base, adapter, out):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16)
    PeftModel.from_pretrained(model, adapter).merge_and_unload().save_pretrained(out)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)


# ---------------------------------------------------------------- generation engines

class VLLMEngine:
    name = "vllm"

    def __init__(self, path, seed, max_len, gpu_mem):
        import torch
        from vllm import LLM
        bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        self.llm = LLM(model=path, dtype="bfloat16" if bf16 else "float16", seed=seed, max_model_len=max_len,
                       gpu_memory_utilization=gpu_mem, enable_prefix_caching=True)
        self.tok = self.llm.get_tokenizer()

    def generate(self, prompts, n, temperature, top_p, seed):
        from vllm import SamplingParams
        sp = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=MAX_NEW_TOKENS, seed=seed)
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        return [[(o.text, len(o.token_ids)) for o in r.outputs] for r in outs]


class HFEngine:
    """Plain transformers. Slow; used for tests and where vLLM is not installed."""
    name = "hf"

    def __init__(self, path, seed, max_len, gpu_mem, batch=16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.batch = torch, batch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float16 if self.device == "cuda" else torch.float32).to(self.device).eval()
        self.max_new = min(MAX_NEW_TOKENS, max_len // 2)

    def generate(self, prompts, n, temperature, top_p, seed):
        torch = self.torch
        torch.manual_seed(seed)
        kw = dict(do_sample=True, temperature=temperature, top_p=top_p) if temperature > 0 else dict(do_sample=False)
        out = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for b in range(0, len(order), self.batch):
            idx = order[b:b + self.batch]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new, num_return_sequences=n,
                                          pad_token_id=self.tok.pad_token_id, **kw)
            gen = gen[:, enc["input_ids"].shape[1]:]
            eos = self.tok.eos_token_id
            for j, i in enumerate(idx):
                out[i] = []
                for g in gen[j * n:(j + 1) * n].tolist():
                    g = g[:g.index(eos) + 1] if eos in g else g
                    out[i].append((self.tok.decode(g, skip_special_tokens=True), len(g)))
        return out


def build_prompt(tok, question):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load_engine(kind, path, seed=0, max_len=3072, gpu_mem=0.88):
    if kind == "auto":
        try:
            import vllm  # noqa: F401
            kind = "vllm"
        except ImportError:
            kind = "hf"
    return (VLLMEngine if kind == "vllm" else HFEngine)(path, seed, max_len, gpu_mem)


# ---------------------------------------------------------------- output files

def atomic(path, write):
    with open(path + ".tmp", "w", newline="", encoding="utf-8") as f:
        write(f)
    os.replace(path + ".tmp", path)


def write_outputs(out_dir, rows, gens, info):
    """Called after every round, so valid files exist even if the run is cut short."""
    def preds(f):
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r in rows:
            w.writerow([r["id"], tally([t for t, _ in gens[r["id"]]])[0]])

    def generations(f):
        for r in rows:
            for k, (text, n) in enumerate(gens[r["id"]]):
                f.write(json.dumps({"id": r["id"], "sample": k, "n_tokens": int(n), "text": text}, ensure_ascii=False) + "\n")

    atomic(os.path.join(out_dir, "predictions.csv"), preds)
    atomic(os.path.join(out_dir, "generations.jsonl"), generations)
    atomic(os.path.join(out_dir, "run_info.json"), lambda f: json.dump(info, f, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--rounds", default="4,4,8", help="samples added per puzzle in each round; '1' with --temperature 0 is greedy")
    ap.add_argument("--agree", type=float, default=0.75, help="stop sampling a puzzle once this share of its votes agree")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--time-limit-min", type=float, default=100, help="no new work starts if it would end after this")
    ap.add_argument("--engine", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--chunk", type=int, default=256, help="puzzles per generation call; time is checked between calls")
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    # Set here, not at import: the training scripts import this file and must be able to download the base model.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.makedirs(a.output_dir, exist_ok=True)

    base, adapter = os.path.join(a.weights_dir, "base"), os.path.join(a.weights_dir, "adapter")
    adapter = adapter if os.path.isdir(adapter) else None
    roots = [base] + ([adapter] if adapter else [])
    n_params = sum(count_params(r) for r in roots)
    if n_params > PARAM_LIMIT:
        raise SystemExit(f"{n_params:,} parameters is over the {PARAM_LIMIT:,} limit")
    hashes = {os.path.relpath(p, a.weights_dir): sha256(p) for r in roots for p in weight_files(r)}
    path = base
    if adapter:
        path = tempfile.mkdtemp(prefix="merged_")
        merge_adapter(base, adapter, path)

    rows = [json.loads(line) for line in open(a.input, encoding="utf-8-sig") if line.strip()]
    engine = load_engine(a.engine, path, a.seed, a.max_len, a.gpu_mem)
    prompts = {r["id"]: build_prompt(engine.tok, r["question"]) for r in rows}
    gens = defaultdict(list)
    load_s = time.time() - t0
    print(f"{engine.name} ready in {load_s:.0f}s; {len(rows)} puzzles, {n_params:,} parameters", flush=True)

    import torch
    import transformers
    info = {"n_params": n_params, "base_model": base, "adapter": adapter, "weight_sha256": hashes, "n_puzzles": len(rows),
            "engine": engine.name, "args": vars(a), "gpus": [torch.cuda.get_device_name(k) for k in range(torch.cuda.device_count())],
            "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(), "rounds": []}

    def save():
        info["n_answered"] = sum(bool(tally([t for t, _ in gens[r["id"]]])[0]) for r in rows)
        info["mean_generated_tokens"] = sum(n for g in gens.values() for _, n in g) / max(1, len(rows))
        info["wall_seconds"] = round(time.time() - t0, 1)
        write_outputs(a.output_dir, rows, gens, info)

    limit, todo, per_sample, stopped = a.time_limit_min * 60, [r["id"] for r in rows], 0.0, False
    for rnd, n in enumerate(int(x) for x in a.rounds.split(",")):
        t_round, done = time.time(), 0
        for b in range(0, len(todo), a.chunk):
            ids = todo[b:b + a.chunk]
            if time.time() - t0 + 1.3 * per_sample * len(ids) * n > limit:
                stopped = True
                break
            t = time.time()
            for i, outs in zip(ids, engine.generate([prompts[i] for i in ids], n, a.temperature, a.top_p, a.seed + 1000 * rnd + b)):
                gens[i] += outs
            per_sample = max(per_sample * 0.5, (time.time() - t) / (len(ids) * n))
            done += len(ids)
            print(f"round {rnd + 1}: {done}/{len(todo)} puzzles, {time.time() - t0:.0f}s", flush=True)
        info["rounds"].append({"samples": n, "puzzles": done, "seconds": round(time.time() - t_round, 1)})
        save()
        if stopped:
            print("time limit: stopping early with the answers so far", flush=True)
            break
        # Least agreement first, so that a time limit cuts the puzzles that need more votes the least.
        state = {i: tally([t for t, _ in gens[i]]) for i in todo}
        share = {i: v / len(gens[i]) for i, (_, v, _) in state.items()}
        todo = sorted((i for i in todo if share[i] < a.agree), key=lambda i: share[i])
        if not todo:
            break
    print(f"answered {info['n_answered']}/{len(rows)}, mean {info['mean_generated_tokens']:.0f} tokens per puzzle, "
          f"{info['wall_seconds']:.0f}s in total", flush=True)


if __name__ == "__main__":  # required: vLLM starts worker processes that import this file
    main()
