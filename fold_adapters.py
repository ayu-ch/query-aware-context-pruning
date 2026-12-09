"""Fold the SFT adapter and the RL adapter trained on top of it into one LoRA adapter on the base model.

    python fold_adapters.py adapters/v5 rl_adapter_dir adapters/v5rl
    python fold_adapters.py adapters/v5 rl_adapter_dir adapters/v5rl-s75 0.75    # RL part at 75% strength

RL trains its LoRA on the SFT picker merged into Qwen3-1.7B, so the RL picker's weights are
    W + s1 * B1 @ A1 + s2 * B2 @ A2          (s = lora_alpha / r of each adapter)
which is exactly one LoRA of rank r1 + r2: A = [A1; A2] stacked, B = [s1 * B1, s2 * B2] side by side, scale 1
(lora_alpha = r). No approximation, and vLLM serves it like any adapter (max_lora_rank 64 for two rank-32 ones).
"""
import json, os, shutil, sys
from safetensors.torch import load_file, save_file
import torch


def load(d):
    cfg = json.load(open(f"{d}/adapter_config.json"))
    return cfg, load_file(f"{d}/adapter_model.safetensors"), cfg["lora_alpha"] / cfg["r"]


def main(sft_dir, rl_dir, out_dir, rl_scale=1.0):
    c1, w1, s1 = load(sft_dir)
    c2, w2, s2 = load(rl_dir)
    s2 *= float(rl_scale)        # below 1 keeps less of what RL changed (fewer side effects, smaller gains)
    if set(c1["target_modules"]) != set(c2["target_modules"]) or set(w1) != set(w2):
        raise SystemExit("the two adapters cover different modules")
    if c1.get("use_rslora") or c2.get("use_rslora"):
        raise SystemExit("rsLoRA scaling is not handled here")
    out = {}
    for k in w1:
        if ".lora_A." in k:
            out[k] = torch.cat([w1[k], w2[k].to(w1[k].dtype)], dim=0)                     # [r1 + r2, in]
        elif ".lora_B." in k:
            out[k] = torch.cat([w1[k] * s1, (w2[k] * s2).to(w1[k].dtype)], dim=1)         # [out, r1 + r2]
        else:
            raise SystemExit(f"unexpected tensor {k}")
    r = c1["r"] + c2["r"]
    os.makedirs(out_dir, exist_ok=True)
    save_file(out, f"{out_dir}/adapter_model.safetensors")
    json.dump({**c1, "r": r, "lora_alpha": r, "base_model_name_or_path": c1["base_model_name_or_path"]},
              open(f"{out_dir}/adapter_config.json", "w"), indent=2)
    for f in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
        if os.path.exists(f"{sft_dir}/{f}"):
            shutil.copy(f"{sft_dir}/{f}", out_dir)
    print(f"folded rank {c1['r']} (scale {s1}) + rank {c2['r']} (scale {s2}) -> rank {r} (scale 1) in {out_dir}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
