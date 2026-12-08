"""General rehearsal rows for v2: the base model's own answers to everyday prompts, mixed into training so the
adapter keeps the base model's behavior outside sentence picking.

Why: v1 was trained only on short number replies and drifted toward terse answers everywhere. With the adapter,
tool calls lost their <tool_call> tags (BFCL simple 90.0% -> 37.5%), math reasoning got cut short
(GSM8K 84.0% -> 69.7%) and instruction following dropped (IFEval 68.0% -> 58.7%). Training on the base
model's own replies (self-distillation, as in SDFT, Yang et al., ACL 2024) teaches "behave as before" for
everything that is not a picking prompt, without teaching anything new.

Sources (none of them is a test set used by general_check.py):
  chat   HuggingFaceH4/ultrachat_200k (train_sft), first user turn                       MIT
  if     allenai/tulu-3-sft-personas-instruction-following (train), prompts with format rules   ODC-BY
  math   openai/gsm8k (main, train), the plain question, kept only when the final number is right   MIT
  tools  Team-ACE/ToolACE (train), its function list as tools, kept only when every <tool_call> is valid JSON
         naming a listed function                                                          Apache-2.0

    python build_general.py --n-each 1000     # GPU box with vLLM: writes data/general_rehearsal.jsonl
    python build_general.py --mix             # anywhere: picker rows + rehearsal rows -> data/sft_train_v2.jsonl
    python build_general.py --mix --rehearsal-per-source 250 --mix-out data/sft_train_v3.jsonl   # v3: 1,000 rehearsal rows
    python build_general.py --model Qwen/Qwen3-0.6B --n-each 400 --out data/general_rehearsal_06b.jsonl   # the 0.6B's own

Greedy decoding, thinking off, the base Qwen3-1.7B, prompts rendered with its own chat template (tools included),
the same way vLLM serves it. Replies cut off at the token limit are dropped.
"""
import argparse, json, os, random, re

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_MODEL = "Qwen/Qwen3-1.7B"
TYPES = {"dict": "object", "float": "number", "int": "integer", "integer": "integer", "bool": "boolean",
         "boolean": "boolean", "str": "string", "string": "string", "list": "array", "array": "array",
         "tuple": "array", "object": "object", "number": "number"}


def load(ds, cfg, split, n, seed, pool=20000):
    """2n random rows from the first `pool` rows (twice what we keep, since some replies get dropped)."""
    from datasets import load_dataset
    d = load_dataset(ds, cfg, split=f"{split}[:{pool}]")
    return [d[i] for i in random.Random(seed).sample(range(len(d)), min(2 * n, len(d)))]


def to_schema(p):
    """ToolACE/BFCL parameter types (dict, int, float, ...) -> JSON schema types; unknown types are left out."""
    p = {k: v for k, v in p.items() if v is not None}
    t = TYPES.get(str(p.get("type", "")).lower())
    if t:
        p["type"] = t
    else:
        p.pop("type", None)
    if isinstance(p.get("properties"), dict):
        p["properties"] = {k: to_schema(v) for k, v in p["properties"].items() if isinstance(v, dict)}
    if isinstance(p.get("items"), dict):
        p["items"] = to_schema(p["items"])
    return p


def toolace_tools(system):
    """ToolACE puts its function list as a JSON array after 'invoke:' in the system prompt (followed by more text
    with brackets, so decode just the first JSON value). Spaces in names become underscores."""
    start = system.find("[", system.find("invoke:"))
    if system.find("invoke:") < 0 or start < 0:
        return None
    try:
        fns, _ = json.JSONDecoder().raw_decode(system[start:])
    except json.JSONDecodeError:
        return None
    if not isinstance(fns, list) or not fns or not all(isinstance(f, dict) and f.get("name") for f in fns):
        return None
    return [{"type": "function", "function": {
        "name": f["name"].strip().replace(" ", "_"), "description": f.get("description") or "",
        "parameters": to_schema(f.get("parameters") or {"type": "dict", "properties": {}})}} for f in fns]


def valid_tool_reply(tools, text):
    """Every <tool_call> holds a JSON object naming one of the listed functions (a plain text reply also counts)."""
    names = {t["function"]["name"] for t in tools}
    calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
    if not calls:   # a plain answer is fine, a bare JSON call without the tags (v1's failure) is not
        return "<tool_call>" not in text and bool(text.strip()) and text.strip()[0] not in "{["
    try:
        objs = [json.loads(c) for c in calls]
    except json.JSONDecodeError:
        return False
    return all(isinstance(o, dict) and o.get("name") in names and isinstance(o.get("arguments", {}), dict) for o in objs)


def gsm8k_ok(row, reply):
    gold = float(row["answer"].split("####")[-1].strip().replace(",", ""))
    nums = re.findall(r"-?\d[\d,]*\.?\d*", reply)
    try:
        return bool(nums) and abs(float(nums[-1].replace(",", "").rstrip(".")) - gold) < 1e-6
    except ValueError:
        return False


def jobs(n, seed):
    """(source, user message, tools or None, max_tokens, check(reply) -> bool)"""
    out = []
    for r in load("HuggingFaceH4/ultrachat_200k", None, "train_sft", n, seed):
        if len(r["prompt"]) < 4000:
            out.append(("chat", r["prompt"], None, 1536, lambda x: bool(x.strip())))
    for r in load("allenai/tulu-3-sft-personas-instruction-following", None, "train", n, seed):
        out.append(("if", r["prompt"], None, 1536, lambda x: bool(x.strip())))
    for r in load("openai/gsm8k", "main", "train", n, seed):
        out.append(("math", r["question"], None, 1024, lambda x, r=r: gsm8k_ok(r, x)))
    for r in load("Team-ACE/ToolACE", None, "train", n, seed):
        tools = toolace_tools(r["system"])
        user = next((c["value"] for c in r["conversations"] if c["from"] == "user"), None)
        if tools and user:
            out.append(("tools", user, tools, 512, lambda x, t=tools: valid_tool_reply(t, x)))
    return out


def generate(args):
    from vllm import LLM, SamplingParams
    todo = jobs(args.n_each, args.seed)
    llm = LLM(model=args.model, max_model_len=8192, gpu_memory_utilization=args.gpu_memory_utilization, seed=0)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": user}], tools=tools, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
               for _, user, tools, _, _ in todo]
    outs = llm.generate(prompts, [SamplingParams(temperature=0, max_tokens=j[3]) for j in todo])

    kept, stats = {}, {}
    for (src, user, tools, _, check), o in zip(todo, outs):
        out = o.outputs[0]
        s = stats.setdefault(src, {"asked": 0, "cut off": 0, "failed check": 0, "kept": 0})
        s["asked"] += 1
        if out.finish_reason == "length":
            s["cut off"] += 1
        elif not check(out.text):
            s["failed check"] += 1
        elif len(kept.setdefault(src, [])) < args.n_each:
            kept[src].append({"prompt": [{"role": "user", "content": user},
                                         {"role": "assistant", "content": out.text.strip()}],
                              "tools": json.dumps(tools) if tools else None, "source": f"rehearsal_{src}"})
            s["kept"] += 1
    rows = [r for src in kept for r in kept[src]]
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(stats, indent=1))
    print(f"{len(rows)} rows -> {args.out}")
    for src in kept:
        ex = kept[src][0]
        print(f"--- {src}: {ex['prompt'][0]['content'][:150]!r}\n    -> {ex['prompt'][1]['content'][:300]!r}")


def grams(text, n=13):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def test_prompts():
    """The prompts of the general check's test sets (IFEval, BFCL v3 simple, GSM8K test)."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    get = lambda repo, f: [json.loads(l) for l in open(hf_hub_download(repo, f, repo_type="dataset"))]
    qs = [r["prompt"] for r in get("google/IFEval", "ifeval_input_data.jsonl")]
    qs += [r["question"][0][0]["content"] for r in get("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "BFCL_v3_simple.json")]
    qs += load_dataset("openai/gsm8k", "main", split="test")["question"]
    return qs


def mix(args):
    """Picker rows + rehearsal rows, shuffled, as {"prompt", "tools"} (tools null for picker rows).
    Rehearsal rows whose prompt shares any 13-word sequence with a general-check test prompt are dropped.
    --picker-rows N keeps a random subset of N picker rows (default: all of them)."""
    rows = [{"prompt": json.loads(line)["prompt"], "tools": None} for line in open(f"{HERE}/data/sft_train_verified.jsonl")]
    if 0 < args.picker_rows < len(rows):
        rows = random.Random(args.seed).sample(rows, args.picker_rows)
    n_pick = len(rows)
    test = set().union(*map(grams, test_prompts()))
    reh = [json.loads(line) for line in open(args.out)]
    clean = [r for r in reh if not grams(r["prompt"][0]["content"]) & test]
    print(f"decontamination: {len(reh) - len(clean)} of {len(reh)} rehearsal rows share a 13-gram with a test prompt, dropped")
    if args.rehearsal_per_source:   # a random subset per source (random, not the shortest: short-only answers teach terseness)
        rng = random.Random(args.seed)
        by_src = {}
        for r in clean:
            by_src.setdefault(r["source"], []).append(r)
        clean = [r for src in sorted(by_src) for r in rng.sample(by_src[src], min(args.rehearsal_per_source, len(by_src[src])))]
    rows += [{"prompt": r["prompt"], "tools": r["tools"]} for r in clean]
    random.Random(args.seed).shuffle(rows)
    dst = args.mix_out
    with open(dst, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{n_pick} picker rows + {len(rows) - n_pick} rehearsal rows -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-each", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=f"{HERE}/data/general_rehearsal.jsonl")
    ap.add_argument("--mix", action="store_true", help="write data/sft_train_v2.jsonl from existing files")
    ap.add_argument("--picker-rows", type=int, default=0, help="keep this many picker rows (0 = all 18,460)")
    ap.add_argument("--rehearsal-per-source", type=int, default=0, help="keep this many rehearsal rows per source (0 = all)")
    ap.add_argument("--mix-out", default=f"{HERE}/data/sft_train_v2.jsonl")
    ap.add_argument("--model", default=BASE_MODEL, help="whose own answers: Qwen/Qwen3-0.6B for the small picker")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = ap.parse_args()
    mix(args) if args.mix else generate(args)


if __name__ == "__main__":
    main()
