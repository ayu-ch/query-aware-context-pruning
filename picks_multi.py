"""Picks for several adapters on several eval sets with one vLLM start (no gaps for other GPU queues).

    python picks_multi.py adapters/v5rl-s50,adapters/v5rl-s75 frames:data/frames.jsonl long_p50:data/long_p50.jsonl ...
Writes eval_results/picks_<tag>_<adapter>.json like gpu_picks.py.
"""
import json, os, sys
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from common import pick_prompt
from gpu_picks import BASE_MODEL, lora_rank

adapters = sys.argv[1].split(",")
sets = [a.split(":", 1) for a in sys.argv[2:]]
llm = LLM(model=BASE_MODEL, max_model_len=16384, enable_lora=True, max_lora_rank=lora_rank(adapters),
          gpu_memory_utilization=0.75, seed=0)
for tag, path in sets:
    items = [json.loads(l) for l in open(path)][:1000]
    prompts = [pick_prompt([tuple(s) for s in it["sents"]], it["q"]) for it in items]
    for k, a in enumerate(adapters, start=1):
        name = os.path.basename(a.rstrip("/"))
        res = llm.chat([[{"role": "user", "content": p}] for p in prompts], SamplingParams(temperature=0, max_tokens=40),
                       chat_template_kwargs={"enable_thinking": False}, lora_request=LoRARequest(name, k, a))
        json.dump({"adapter": name, "base_model": BASE_MODEL, "items": path, "no_question": False,
                   "replies": {it["id"]: o.outputs[0].text.strip() for it, o in zip(items, res)}},
                  open(f"eval_results/picks_{tag}_{name}.json", "w"))
        print(f"{tag} {name} done", flush=True)
