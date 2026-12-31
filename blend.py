"""Pull trained weights back towards the untrained base model: base + s * (tuned - base).

    python blend.py --base <Qwen3-1.7B folder> --tuned runs/weights/base --scale 0.6 --out blended/base

Training raises accuracy on the puzzle types it covers and lowers it on new ones. A scale below 1
trades one against the other. The scale is chosen on the local test set.
"""
import argparse
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from solve import count_params, sha256, weight_files


def tensors(folder):
    out = {}
    for p in weight_files(folder):
        with safe_open(p, "pt") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, tuned = tensors(a.base), tensors(a.tuned)
    if set(tuned) - set(base) or set(base) - set(tuned) - {"lm_head.weight"}:  # tied copy of the embeddings
        raise SystemExit("the two models have different tensors")
    os.makedirs(a.out, exist_ok=True)
    mixed = {k: torch.lerp(base[k].float(), t.float(), a.scale).to(torch.float16).contiguous() for k, t in tuned.items()}
    for name in os.listdir(a.tuned):
        if not name.endswith(".safetensors") and name not in ("model.safetensors.index.json", "merge_info.json"):
            shutil.copy(os.path.join(a.tuned, name), a.out)
    save_file(mixed, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    info = {"base": a.base, "tuned": a.tuned, "tuned_sha256": {os.path.basename(p): sha256(p) for p in weight_files(a.tuned)},
            "scale": a.scale, "n_params": count_params(a.out), "sha256": {os.path.relpath(p, a.out): sha256(p) for p in weight_files(a.out)}}
    with open(os.path.join(a.out, "merge_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))
