"""General-skills check: does the compressor LoRA hurt Qwen3-1.7B outside its task?

The judges run a short fixed set on the base model and ours (instruction following, general knowledge,
math, tool use) and take points off for a clear drop. This is our own version of that check:

  instruction following  IFEval (google/IFEval), strict prompt-level accuracy, scored with lm-eval's checker
  general knowledge      MMLU (cais/mmlu, test), 0-shot, answer with the letter
  math                   GSM8K (openai/gsm8k, test), 0-shot, last number in the reply
  tool use               BFCL v3 "simple" (gorilla-llm/Berkeley-Function-Calling-Leaderboard): one function,
                         one call. Simplified checker: right name, every required argument has an accepted
                         value, no unknown arguments (BFCL's own AST checker is stricter about types).

    pip install "lm_eval[ifeval]"            # only for the IFEval checker
    python general_check.py --adapters none,adapters/v1 --tag v1

Same items, greedy decoding and thinking off for every model, so the difference is paired.
Writes eval_results/general_<tag>.json.
"""
import argparse, json, os, random, re

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_MODEL = "Qwen/Qwen3-1.7B"



def lora_rank(adapters):
    """vLLM's max_lora_rank for these adapters: 32 for one SFT adapter, 64 for a folded SFT + RL one."""
    ranks = [json.load(open(f"{a}/adapter_config.json"))["r"] for a in adapters if a != "none"]
    return next(r for r in (8, 16, 32, 64, 128, 256) if r >= max(ranks + [32]))

def sample(ds, cfg, split, n, seed):
    """n random rows of a Hugging Face dataset (downloaded once and cached by the datasets library)."""
    from datasets import load_dataset
    d = load_dataset(ds, cfg, split=split)
    return [d[i] for i in random.Random(seed).sample(range(len(d)), min(n, len(d)))]


# ---------- tasks: each gives (messages, tools, max_tokens) per item and a scorer ----------

def ifeval_items(n, seed):
    return sample("google/IFEval", None, "train", n, seed)


def ifeval_score(item, reply):
    from lm_eval.tasks.ifeval.utils import process_results
    return bool(process_results(item, [reply])["prompt_level_strict_acc"])


def mmlu_prompt(it):
    letters = "ABCD"
    opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(it["choices"]))
    return (f"The following is a multiple choice question about {it['subject'].replace('_', ' ')}.\n\n"
            f"{it['question']}\n{opts}\n\nAnswer with only the letter (A, B, C or D).")


def mmlu_score(it, reply):
    m = re.search(r"\b([ABCD])\b", reply.strip())
    return bool(m) and "ABCD".index(m.group(1)) == it["answer"]


def gsm8k_prompt(it):
    return f"{it['question']}\n\nSolve the problem step by step. End with a line 'Answer: <number>'."


def gsm8k_score(it, reply):
    gold = float(it["answer"].split("####")[-1].strip().replace(",", ""))
    nums = re.findall(r"-?\d[\d,]*\.?\d*", reply.split("Answer:")[-1]) or re.findall(r"-?\d[\d,]*\.?\d*", reply)
    try:
        return bool(nums) and abs(float(nums[-1].replace(",", "").rstrip(".")) - gold) < 1e-6
    except ValueError:
        return False


def bfcl_items(n, seed):
    from huggingface_hub import hf_hub_download
    get = lambda f: [json.loads(line) for line in open(hf_hub_download(
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard", f, repo_type="dataset"))]
    qs = get("BFCL_v3_simple.json")
    answers = {a["id"]: a["ground_truth"] for a in get("possible_answer/BFCL_v3_simple.json")}
    for q in qs:
        q["ground_truth"] = answers[q["id"]]
    return random.Random(seed).sample(qs, min(n, len(qs)))


def to_schema(p):
    """BFCL's parameter types (dict, float, tuple, any) -> JSON schema types for the chat template."""
    p = dict(p)
    t = p.get("type")
    p["type"] = {"dict": "object", "float": "number", "tuple": "array", "any": None}.get(t, t)
    if p["type"] is None:
        p.pop("type")
    if "properties" in p:
        p["properties"] = {k: to_schema(v) for k, v in p["properties"].items()}
    if "items" in p:
        p["items"] = to_schema(p["items"])
    return p


def bfcl_tools(it):
    return [{"type": "function", "function": {"name": f["name"], "description": f["description"],
                                              "parameters": to_schema(f["parameters"])}} for f in it["function"]]


def same(a, b):
    """Loose equality: numbers by value, strings without case/punctuation/spaces, lists element by element."""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) < 1e-9
    if isinstance(a, str) and isinstance(b, str):
        f = lambda s: re.sub(r"[\W_]+", "", s.lower())
        return f(a) == f(b)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def bfcl_score(it, reply):
    m = re.search(r"<tool_call>\s*(\{.*\})\s*</tool_call>", reply, re.S)
    if not m:
        return False
    try:
        call = json.loads(m.group(1))
    except json.JSONDecodeError:
        return False
    (name, accepted), = it["ground_truth"][0].items()
    args = call.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return False
    if call.get("name") != name or not isinstance(args, dict) or set(args) - set(accepted):
        return False
    for param, ok_values in accepted.items():
        if param not in args:
            if "" not in ok_values:
                return False
        elif not any(same(args[param], v) for v in ok_values if v != ""):
            return False
    return True


def build(n, seed):
    """{task: [(item, messages, tools, max_tokens)]} and {task: scorer}."""
    tasks = {
        "instruction following (IFEval strict)": [
            (it, [{"role": "user", "content": it["prompt"]}], None, 1024) for it in ifeval_items(n["ifeval"], seed)],
        "general knowledge (MMLU)": [
            (it, [{"role": "user", "content": mmlu_prompt(it)}], None, 8)
            for it in sample("cais/mmlu", "all", "test", n["mmlu"], seed)],
        "math (GSM8K)": [
            (it, [{"role": "user", "content": gsm8k_prompt(it)}], None, 768)
            for it in sample("openai/gsm8k", "main", "test", n["gsm8k"], seed)],
        "tool use (BFCL simple)": [
            (it, [{"role": "user", "content": it["question"][0][0]["content"]}], bfcl_tools(it), 256)
            for it in bfcl_items(n["bfcl"], seed)],
    }
    scorers = {"instruction following (IFEval strict)": ifeval_score, "general knowledge (MMLU)": mmlu_score,
               "math (GSM8K)": gsm8k_score, "tool use (BFCL simple)": bfcl_score}
    return tasks, scorers


def paired_ci(a, b, seed=0, reps=2000):
    """95% bootstrap interval for mean(b) - mean(a) over the same items."""
    rng, n = random.Random(seed), len(a)
    diffs = sorted(sum(b[i] - a[i] for i in (rng.randrange(n) for _ in range(n))) / n for _ in range(reps))
    return diffs[int(0.025 * reps)], diffs[int(0.975 * reps)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", default="none", help="comma-separated: none and/or adapter folders")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base-model", default=BASE_MODEL, help="Qwen/Qwen3-0.6B for the small picker")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ifeval", type=int, default=300)
    ap.add_argument("--mmlu", type=int, default=400)
    ap.add_argument("--gsm8k", type=int, default=300)
    ap.add_argument("--bfcl", type=int, default=200)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = ap.parse_args()
    from lm_eval.tasks.ifeval.utils import process_results  # noqa: F401  (fail early if the checker is missing)
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tasks, scorers = build({"ifeval": args.ifeval, "mmlu": args.mmlu, "gsm8k": args.gsm8k, "bfcl": args.bfcl},
                           args.seed)
    adapters = args.adapters.split(",")
    llm = LLM(model=args.base_model, max_model_len=4096, enable_lora=any(a != "none" for a in adapters),
              max_lora_rank=lora_rank(adapters), gpu_memory_utilization=args.gpu_memory_utilization, seed=0)
    results = {"base_model": args.base_model, "seed": args.seed, "tasks": {}}
    for task, entries in tasks.items():
        res = results["tasks"][task] = {"n": len(entries)}
        for k, adapter in enumerate(adapters, start=1):
            lora = None if adapter == "none" else LoRARequest(os.path.basename(adapter.rstrip("/")), k, adapter)
            tools = [e[2] for e in entries]
            kw = {"chat_template_kwargs": {"enable_thinking": False}, "lora_request": lora}
            replies = []
            if all(t is None for t in tools):
                outs = llm.chat([e[1] for e in entries], [SamplingParams(temperature=0, max_tokens=e[3]) for e in entries], **kw)
                replies = [o.outputs[0].text for o in outs]
            else:                                   # tools differ per item: one call each (vLLM batches internally anyway)
                for e in entries:
                    o = llm.chat([e[1]], SamplingParams(temperature=0, max_tokens=e[3]), tools=e[2], use_tqdm=False, **kw)
                    replies.append(o[0].outputs[0].text)
            ok = [scorers[task](e[0], r) for e, r in zip(entries, replies)]
            name = os.path.basename(adapter.rstrip("/"))
            res[name] = {"acc": sum(ok) / len(ok), "ok": ok,
                         "examples": [{"prompt": e[1][-1]["content"][:300], "reply": r[:600], "ok": o}
                                      for e, r, o in list(zip(entries, replies, ok))[:5]]}
            print(f"{task:40s} {name:12s} {100 * res[name]['acc']:5.1f}%  (n={len(ok)})", flush=True)
        names = [os.path.basename(a.rstrip("/")) for a in adapters]
        if "none" in names:
            for name in names:
                if name != "none":
                    lo, hi = paired_ci(res["none"]["ok"], res[name]["ok"])
                    res[name]["diff_vs_base"] = res[name]["acc"] - res["none"]["acc"]
                    res[name]["diff_ci95"] = [lo, hi]
                    print(f"{'':40s} {name} - base: {100 * res[name]['diff_vs_base']:+.1f} pts "
                          f"(95% CI {100 * lo:+.1f} .. {100 * hi:+.1f})", flush=True)
    path = f"{HERE}/eval_results/general_{args.tag}.json"
    json.dump(results, open(path, "w"), indent=1)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
