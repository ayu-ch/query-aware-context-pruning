"""Run the compressor (Qwen3-1.7B, with or without a LoRA adapter) on eval items with vLLM, on any GPU box.

    python gpu_picks.py --items data/fresh_hotpot_s1.jsonl --adapters none,adapters/v1 --tag fresh_hotpot_s1
    python gpu_picks.py --items data/eval_qwen_qwen3-14b.jsonl --adapters adapters/v1 --no-question --tag noq

Writes eval_results/picks_<tag>_<adapter>.json, which eval.py scores with --picks-file.
Greedy decoding, thinking off, the same prompt as training (common.pick_prompt).
--no-question blanks the question: an ablation that shows how much the picks depend on it.
"""
import argparse, json, os
from common import pick_prompt

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_MODEL = "Qwen/Qwen3-1.7B"



def lora_rank(adapters):
    """vLLM's max_lora_rank for these adapters: 32 for one SFT adapter, 64 for a folded SFT + RL one."""
    ranks = [json.load(open(f"{a}/adapter_config.json"))["r"] for a in adapters if a != "none"]
    return next(r for r in (8, 16, 32, 64, 128, 256) if r >= max(ranks + [32]))

def run(prompts, adapters, max_model_len=8192, gpu_memory_utilization=0.85):
    """One vLLM start, then every adapter in turn ("none" = the untrained model). Returns {adapter: [reply]}."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    use_lora = any(a != "none" for a in adapters)
    llm = LLM(model=BASE_MODEL, max_model_len=max_model_len, enable_lora=use_lora, max_lora_rank=lora_rank(adapters),
              gpu_memory_utilization=gpu_memory_utilization, seed=0)
    out = {}
    for k, adapter in enumerate(adapters, start=1):
        lora = None if adapter == "none" else LoRARequest(os.path.basename(adapter.rstrip("/")), k, adapter)
        res = llm.chat([[{"role": "user", "content": p}] for p in prompts],
                       SamplingParams(temperature=0, max_tokens=40),
                       chat_template_kwargs={"enable_thinking": False}, lora_request=lora)
        out[adapter] = [o.outputs[0].text.strip() for o in res]
    return out


def main():
    global BASE_MODEL                 # --base-model replaces it for run() and the output file
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=f"{HERE}/data/eval_qwen_qwen3-14b.jsonl")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--adapters", default="none", help="comma-separated: none and/or adapter folders")
    ap.add_argument("--no-question", action="store_true")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=8192, help="raise for long inputs (make_long.py), Qwen3 takes 32K")
    ap.add_argument("--base-model", default=BASE_MODEL, help="Qwen/Qwen3-0.6B for the small picker")
    args = ap.parse_args()
    items = [json.loads(line) for line in open(args.items)][:args.n]
    prompts = [pick_prompt([tuple(s) for s in it["sents"]], "" if args.no_question else it["q"]) for it in items]
    adapters = args.adapters.split(",")
    BASE_MODEL = args.base_model
    for adapter, replies in run(prompts, adapters, args.max_model_len, args.gpu_memory_utilization).items():
        name = os.path.basename(adapter.rstrip("/"))
        path = f"{HERE}/eval_results/picks_{args.tag}_{name}.json"
        json.dump({"adapter": name, "base_model": BASE_MODEL, "items": args.items, "no_question": args.no_question,
                   "replies": dict(zip([it["id"] for it in items], replies))}, open(path, "w"), indent=1)
        print(f"{name}: {len(replies)} picks -> {path}. First three: {replies[:3]}")


if __name__ == "__main__":
    main()
