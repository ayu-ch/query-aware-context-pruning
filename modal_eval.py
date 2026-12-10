"""Picker tests on Modal instead of kratos: picks on the eval sets and the general check, one H100 per job.

    modal volume put halo-runs data/frames.jsonl eval_data/frames.jsonl        # once per eval set
    modal deploy modal_eval.py
    python spawn_run.py eval                                                     # folds, then starts every job
    modal volume get halo-runs eval_results/<file> eval_results/                 # then score with eval.py

Same code and settings as on kratos (gpu_picks.py / picks_multi.py / general_check.py): greedy decoding, thinking
off, max_model_len 16384 for picks. Results land on the volume, so a sleeping laptop doesn't stop anything.
"""
import json, os, shutil, subprocess
from pathlib import Path

import modal

HERE = Path(__file__).parent
VLLM_VERSION = "0.34.0"
SETS = ["fresh_musique_s1", "frames", "eval_qwen_qwen3-14b", "fresh_hotpot_s1", "fresh_2wiki_s1",
        "long_p30", "long_p50", "trivia"]
TAGS = {"eval_qwen_qwen3-14b": "fixed"}        # kratos named the fixed set's picks files "picks_fixed_*"

app = modal.App("compressor-eval")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface-hub", "datasets", "lm_eval[ifeval]")
    # VLLM_USE_FLASHINFER_SAMPLER=0: lm_eval pulls nvcc 13.5 next to CUDA 13.0 headers, so FlashInfer can't JIT-build
    # its top-k/top-p sampler and vLLM dies at startup. Greedy decoding never needs that sampler.
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_file(HERE / "common.py", "/root/c/common.py")
    .add_local_file(HERE / "gpu_picks.py", "/root/c/gpu_picks.py")
    .add_local_file(HERE / "general_check.py", "/root/c/general_check.py")
    .add_local_file(HERE / "fold_adapters.py", "/root/c/fold_adapters.py")
)
vol = modal.Volume.from_name("halo-runs", version=2)
V = Path("/mnt/halo")


@app.function(image=image, volumes={"/mnt/halo": vol}, timeout=15 * 60)
def prepare(folds: list[tuple[str, str, str, float]], copies: list[tuple[str, str]]):
    """Folded SFT + RL adapters and plain copies into /mnt/halo/adapters/<name>, so every job names them the same."""
    import sys
    sys.path.insert(0, "/root/c")
    from fold_adapters import main as fold
    for sft, rl, name, scale in folds:
        if not (V / "adapters" / name / "adapter_config.json").exists():
            fold(str(V / sft), str(V / rl), str(V / "adapters" / name), scale)
    for src, name in copies:
        out = V / "adapters" / name
        if not (out / "adapter_config.json").exists():
            out.mkdir(parents=True, exist_ok=True)
            for f in ("adapter_config.json", "adapter_model.safetensors", "chat_template.jinja",
                      "tokenizer.json", "tokenizer_config.json"):
                if (V / src / f).exists():
                    shutil.copy(V / src / f, out / f)
            print(f"copied {src} -> {out}")
    vol.commit()


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": vol}, timeout=90 * 60,
              retries=modal.Retries(max_retries=1, initial_delay=10.0))
def picks(adapters: list[str], base_model: str = "Qwen/Qwen3-1.7B", sets: list[str] = SETS):
    """picks_multi.py on Modal: one vLLM start, every set x every adapter. Skips files already on the volume."""
    import sys
    sys.path.insert(0, "/root/c")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from common import pick_prompt
    from gpu_picks import lora_rank

    out_dir = V / "eval_results"
    out_dir.mkdir(exist_ok=True)
    paths = [str(V / "adapters" / a) for a in adapters]
    llm = LLM(model=base_model, max_model_len=16384, enable_lora=True, max_lora_rank=lora_rank(paths),
              gpu_memory_utilization=0.90, seed=0)
    for s in sets:
        items = [json.loads(line) for line in open(V / "eval_data" / f"{s}.jsonl")][:1000]
        prompts = [pick_prompt([tuple(x) for x in it["sents"]], it["q"]) for it in items]
        for k, (name, path) in enumerate(zip(adapters, paths), start=1):
            out = out_dir / f"picks_{TAGS.get(s, s)}_{name}.json"
            if out.exists():
                continue
            res = llm.chat([[{"role": "user", "content": p}] for p in prompts],
                           SamplingParams(temperature=0, max_tokens=40),
                           chat_template_kwargs={"enable_thinking": False}, lora_request=LoRARequest(name, k, path))
            json.dump({"adapter": name, "base_model": base_model, "items": f"data/{s}.jsonl", "no_question": False,
                       "replies": {it["id"]: o.outputs[0].text.strip() for it, o in zip(items, res)}},
                      open(out, "w"))
            vol.commit()
            print(f"{s} {name} done", flush=True)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": vol}, timeout=60 * 60,
              retries=modal.Retries(max_retries=1, initial_delay=10.0))
def general(adapters: list[str], tag: str, base_model: str = "Qwen/Qwen3-1.7B"):
    """general_check.py on Modal (base model vs each adapter), result copied to /mnt/halo/eval_results."""
    names = ",".join(["none"] + [str(V / "adapters" / a) for a in adapters])
    os.makedirs("/root/c/eval_results", exist_ok=True)
    subprocess.run(["python", "/root/c/general_check.py", "--adapters", names, "--tag", tag,
                    "--base-model", base_model, "--gpu-memory-utilization", "0.90"], check=True, cwd="/root/c")
    (V / "eval_results").mkdir(exist_ok=True)
    shutil.copy(f"/root/c/eval_results/general_{tag}.json", V / "eval_results" / f"general_{tag}.json")
    vol.commit()
