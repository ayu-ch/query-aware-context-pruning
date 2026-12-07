"""Generate the compressor's picks for the eval questions on one Modal L4 with vLLM.

    modal run modal_picks.py --adapter none --out eval_results/picks_base.json     # untrained Qwen3-1.7B
    modal run modal_picks.py --adapter v1   --out eval_results/picks_v1.json       # + the LoRA from modal_train.py
    python eval.py --picks-file eval_results/picks_v1.json --tag v1                # score them with the reader

Greedy decoding, thinking off, the same prompt as training (common.pick_prompt).
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).parent
BASE_MODEL = "Qwen/Qwen3-1.7B"
VLLM_VERSION = "0.34.0"          # the version habi already runs on Modal

app = modal.App("compressor-picks")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface-hub")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)
runs = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_cache = modal.Volume.from_name("compressor-hf-cache", create_if_missing=True)


@app.function(image=image, gpu="L4", volumes={"/mnt/halo": runs, "/root/.cache/huggingface": hf_cache},
              timeout=30 * 60)
def picks(prompts: list[str], adapters: list[str]) -> dict[str, list[str]]:
    """One vLLM start, then every adapter in turn ("none" = the untrained model)."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    use_lora = any(a != "none" for a in adapters)
    llm = LLM(model=BASE_MODEL, max_model_len=4096, enable_lora=use_lora, max_lora_rank=32,
              gpu_memory_utilization=0.90, seed=0)
    results = {}
    for k, adapter in enumerate(adapters, start=1):
        lora = None if adapter == "none" else LoRARequest(adapter, k, f"/mnt/halo/checkpoints/{adapter}")
        out = llm.chat([[{"role": "user", "content": p}] for p in prompts],
                       SamplingParams(temperature=0, max_tokens=40),
                       chat_template_kwargs={"enable_thinking": False}, lora_request=lora)
        results[adapter] = [o.outputs[0].text.strip() for o in out]
    hf_cache.commit()
    return results


@app.local_entrypoint()
def main(adapter: str = "none", out: str = "", n: int = 400, reader: str = "qwen/qwen3-14b"):
    """--adapter takes one name or a comma-separated list, e.g. v1/checkpoint-100,v1/checkpoint-200."""
    import sys
    sys.path.insert(0, str(HERE))
    from common import pick_prompt

    items = [json.loads(line) for line in open(HERE / "data" / f"eval_{reader.replace('/', '_')}.jsonl")][:n]
    adapters = adapter.split(",")
    if out and len(adapters) > 1:
        raise SystemExit("--out works with one adapter only")
    prompts = [pick_prompt([tuple(s) for s in it["sents"]], it["q"]) for it in items]
    for name, replies in picks.remote(prompts, adapters).items():
        path = HERE / (out or f"eval_results/picks_{name.replace('/', '_')}.json")
        path.parent.mkdir(exist_ok=True)
        json.dump({"adapter": name, "base_model": BASE_MODEL, "replies": dict(zip([it["id"] for it in items], replies))},
                  open(path, "w"), indent=1)
        print(f"{name}: {len(replies)} picks -> {path}. First three: {replies[:3]}")
