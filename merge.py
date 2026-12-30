"""Merge a LoRA adapter into its base model and record the hashes and parameter count.

    python merge.py --base Qwen/Qwen3-1.7B --adapter runs/stage1/adapter --out weights/base [--scale 0.8]

--scale s keeps base + s * (tuned - base). Values below 1 pull the model back towards the base model,
which we use to trade accuracy on trained puzzle types against accuracy on new ones.
"""
import argparse
import json
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from solve import count_params, sha256, weight_files

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    # Merge in fp32 on the CPU, then store fp16: rounding happens once and does not depend on the GPU.
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32), a.adapter)
    for m in model.modules():
        if hasattr(m, "scaling") and isinstance(m.scaling, dict):
            for k in m.scaling:
                m.scaling[k] *= a.scale
    model = model.merge_and_unload().to(torch.float16)
    model.config.use_cache = True
    model.save_pretrained(a.out)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
    info = {"base": a.base, "adapter": a.adapter, "scale": a.scale, "n_params": count_params(a.out),
            "sha256": {os.path.relpath(p, a.out): sha256(p) for p in weight_files(a.out)}}
    with open(os.path.join(a.out, "merge_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))
