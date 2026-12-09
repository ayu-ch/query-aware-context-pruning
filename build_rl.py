"""RL data for the picker (Halo offline GRPO): several sampled picks per new question, each scored by the reader.

SFT copies the human labels. RL optimizes what we care about: the reader answers right, from few tokens.

    python build_rl.py sample --adapter adapters/v3            # GPU with vLLM: data/rl_samples.jsonl
    python build_rl.py score                                    # reader API: data/rl_offline_grpo.jsonl

    # v4b round: the pilot's 3,000 HotpotQA questions (v4 and v5 kept them out of training) plus 1,500 MuSiQue
    # questions v5 does not train on, rewards from the local Qwen3-14B-AWQ reader (the reader check's model, $0)
    python build_rl.py sample --adapter adapters/v4b --questions-from data/rl_samples.jsonl --musique 1500 \
        --samples data/rl_samples_v4b.jsonl
    python build_rl.py score --local --samples data/rl_samples_v4b.jsonl --out data/rl_offline_grpo_v4b.jsonl

    # round 2: 2Wiki questions from v5 (round 1 had none and lost 3 points on 2Wiki)
    python build_rl.py sample --adapter adapters/v5 --n-questions 0 --twowiki 1500 --samples data/rl_samples_v5_2wiki.jsonl

MuSiQue questions (--musique): train questions that are not in v5's candidates (so v5 never trained on them) and
not in any eval set, the 3- and 4-step ones first, because those are where v4b loses to full documents.

Questions: HotpotQA train (distractor), pages of 100 rows that build_sft.py did not use (so every question is new
to the picker), yes/no answers dropped, and questions the reader answers right with no documents dropped (they
would reward any pick).

Reward of one sampled pick:
    1 if the reader answers right from the picked sentences, else 0
    - 0.05 per 100 context tokens            (keeping all ~1,400 tokens costs 0.7, a typical pick ~0.05)
    -0.5 instead, when the reply has no usable sentence number
Only groups that mix right and wrong picks are kept. Groups where every pick is right (or every pick wrong) differ
only by length, and a rank-based advantage would turn those tiny differences into a strong push toward fewer
sentences, which hurts recall. Inside a mixed group the length term still breaks ties.
Output rows: {"prompt": [user], "completions": [[assistant], ...], "rewards": [...]}, Halo's offline GRPO format.
"""
import argparse, collections, json, os, random
from concurrent.futures import ThreadPoolExecutor
from build_sft import fetch
from common import READ_PROMPT, context, flatten, musique_row, norm, ntok, parse_pick, pick_prompt, right

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_MODEL = "Qwen/Qwen3-1.7B"
SAMPLES = f"{HERE}/data/rl_samples.jsonl"
OUT = f"{HERE}/data/rl_offline_grpo.jsonl"
READER = "qwen/qwen3-14b"
BLIND_PROMPT = """Answer the question. Reply with only the answer, a few words, no explanation. If you are not sure, give your best guess.

Question: {q}
Answer:"""
TOKEN_COST, NO_PICK = 0.05 / 100, -0.5


def new_questions(n, seed):
    """n HotpotQA train questions from pages build_sft.py did not sample (same seed logic as build_sft.download)."""
    from build_sft import N_ROWS, SEED
    _, total = fetch(0)
    starts = range(0, total - 100, 100)
    used = set(random.Random(SEED).sample(starts, N_ROWS // 100))
    free = [s for s in starts if s not in used]
    pages = sorted(random.Random(seed).sample(free, (n + 99) // 100 + 5))
    rows = [r["row"] for p in pages for r in fetch(p)[0]]
    items = []
    for r in rows:
        if r["answer"].lower() in ("yes", "no"):
            continue
        labels = set(zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]))
        sents, gold = flatten(r["context"]["title"], r["context"]["sentences"], labels)
        if len(gold) == len(labels):
            items.append({"id": r["id"], "q": r["question"], "a": r["answer"], "sents": sents, "gold": gold})
    return items[:n]


def musique_questions(n, seed):
    """n MuSiQue train questions v5 does not train on and no eval set holds, 3- and 4-step ones first."""
    from datasets import load_dataset
    from build_v4 import eval_questions
    used = {json.loads(line)["id"] for line in open(f"{HERE}/data/v5_candidates.jsonl")}
    skip_q = eval_questions() | {norm(json.loads(line)["q"]) for line in open(f"{HERE}/data/fresh_musique_s1.jsonl")}
    by_hops = collections.defaultdict(list)
    for r in load_dataset("dgslibisey/MuSiQue", split="train"):
        if (not r["answerable"] or r["id"] in used or norm(r["question"]) in skip_q
                or r["answer"].strip().lower() in ("yes", "no")):
            continue
        titles, paras, labels, hops = musique_row(r)
        sents, gold = flatten(titles, paras, labels)
        by_hops[hops[:4]].append({"id": r["id"], "q": r["question"], "a": r["answer"], "sents": sents, "gold": gold,
                                  "type": hops[:4]})
    rng = random.Random(seed)
    items = [it for h in ("4hop", "3hop") for it in by_hops[h]]
    items += rng.sample(by_hops["2hop"], max(0, min(n - len(items), len(by_hops["2hop"]))))
    print("musique questions:", dict(collections.Counter(it["type"] for it in items[:n])))
    return items[:n]



def twowiki_questions(n, seed):
    """n 2WikiMultihopQA train questions v4 never considered (so neither v4 nor v5 trained on them), no eval
    question, no yes/no answer. Round 1 had no 2Wiki and v5rl lost 3 points there, so round 2 adds these."""
    from datasets import load_dataset
    from build_v4 import eval_questions
    used = {json.loads(line)["id"] for line in open(f"{HERE}/data/v4_candidates.jsonl")}
    skip_q = eval_questions()
    d = load_dataset("framolfese/2WikiMultihopQA", "default", split="train")
    items, types = [], collections.Counter()
    for i in random.Random(seed).sample(range(len(d)), len(d)):
        if len(items) >= n:
            break
        r = d[i]
        if r["id"] in used or norm(r["question"]) in skip_q or r["answer"].strip().lower() in ("yes", "no"):
            continue
        labels = set(zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]))
        sents, gold = flatten(r["context"]["title"], r["context"]["sentences"], labels)
        if len(gold) < len(labels) or not gold:
            continue
        items.append({"id": r["id"], "q": r["question"], "a": r["answer"], "sents": sents, "gold": gold,
                      "type": "2wiki"})
        types[r["type"]] += 1
    print("2wiki questions:", dict(types))
    return items


def sample(args):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    if args.questions_from:                        # reuse an earlier round's questions, drop its samples
        items = [{k: v for k, v in json.loads(line).items() if k != "samples"} for line in open(args.questions_from)]
        items = items[:args.n_questions]
    else:
        items = new_questions(args.n_questions, args.seed) if args.n_questions else []
    items += musique_questions(args.musique, args.seed) if args.musique else []
    items += twowiki_questions(args.twowiki, args.seed) if args.twowiki else []
    llm = LLM(model=BASE_MODEL, max_model_len=8192, enable_lora=True, max_lora_rank=32,
              gpu_memory_utilization=0.85, seed=args.seed)
    lora = LoRARequest(os.path.basename(args.adapter.rstrip("/")), 1, args.adapter)
    res = llm.chat([[{"role": "user", "content": pick_prompt(it["sents"], it["q"])}] for it in items],
                   SamplingParams(n=args.k, temperature=args.temperature, max_tokens=40, seed=args.seed),
                   chat_template_kwargs={"enable_thinking": False}, lora_request=lora)
    with open(args.samples, "w") as f:
        for it, r in zip(items, res):
            f.write(json.dumps({**it, "samples": [o.text.strip() for o in r.outputs]}) + "\n")
    distinct = sum(len(set(o.text.strip() for o in r.outputs)) for r in res) / len(res)
    print(f"{len(items)} questions x {args.k} samples (T={args.temperature}), "
          f"{distinct:.1f} distinct picks per question on average -> {args.samples}")


def local_reader(model):
    """The reader check's model on this GPU ($0): prompts -> answers, greedy, thinking off, like build_v5 verify."""
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, max_model_len=8192, gpu_memory_utilization=0.85, seed=0)   # a wild sample can keep 5,000 tokens
    def read(prompts):
        outs = llm.chat([[{"role": "user", "content": p}] for p in prompts], SamplingParams(temperature=0, max_tokens=32),
                        chat_template_kwargs={"enable_thinking": False})
        return [o.outputs[0].text for o in outs]
    return read


def score(args):
    if args.local:
        read, spent = local_reader(args.local_reader), lambda: 0.0
    else:
        from api import Chat, openrouter_key
        reader = Chat(f"{HERE}/data/cache_rl_reader.json", budget=args.budget, key=openrouter_key(), extra=None)
        def read(prompts):
            out = list(ThreadPoolExecutor(16).map(lambda p: reader(READER, p, 32), prompts))
            reader.save()
            return out
        spent = reader.total
    items = [json.loads(line) for line in open(args.samples)]
    blind = read([BLIND_PROMPT.format(q=it["q"]) for it in items])
    items = [it for it, b in zip(items, blind) if not right(b, it["a"])]
    jobs = []      # one reader call per distinct pick of each question
    for it in items:
        for keep in {tuple(parse_pick(s, len(it["sents"]))) for s in it["samples"]}:
            if keep:
                jobs.append((it, keep))
    sents = lambda it: [tuple(s) for s in it["sents"]]
    answers = read([READ_PROMPT.format(ctx=context(sents(it), keep), q=it["q"]) for it, keep in jobs])
    got = {(it["id"], keep): right(a, it["a"]) for (it, keep), a in zip(jobs, answers)}

    rows, same, stats = [], 0, {"questions": len(items), "best right": 0, "greedy-like right": 0}
    by_kind = collections.defaultdict(lambda: [0, 0, 0])       # kind -> [questions, first sample right, best right]
    for it in items:
        rewards = []
        for s in it["samples"]:
            keep = tuple(parse_pick(s, len(it["sents"])))
            if not keep:
                rewards.append(NO_PICK)
                continue
            toks = ntok(context(sents(it), keep))
            rewards.append(float(got[(it["id"], keep)]) - TOKEN_COST * toks)
        stats["best right"] += max(rewards) > 0.5
        stats["greedy-like right"] += rewards[0] > 0.5
        k = by_kind[it.get("type", "hotpot")]
        k[0] += 1; k[1] += rewards[0] > 0.5; k[2] += max(rewards) > 0.5
        if len({r > 0.5 for r in rewards}) < 2:     # all right or all wrong: only length differs
            same += 1
            continue
        rows.append({"prompt": [{"role": "user", "content": pick_prompt(sents(it), it["q"])}],
                     "completions": [[{"role": "assistant", "content": s}] for s in it["samples"]],
                     "rewards": [round(r, 4) for r in rewards]})
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = stats["questions"]
    print(f"{n} questions after the blind filter, {len(jobs)} reader calls, spent ${spent():.3f}")
    print(f"right with the first sample: {stats['greedy-like right'] / n:.1%}, with the best of {len(items[0]['samples'])}: "
          f"{stats['best right'] / n:.1%} (the room RL can use)")
    for kind, (q, first, best) in sorted(by_kind.items()):
        print(f"  {kind}: {q} questions, first sample right {first / q:.1%}, best right {best / q:.1%}")
    print(f"{same} groups where every pick was right (or every pick wrong) dropped, {len(rows)} mixed groups -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "score"])
    ap.add_argument("--adapter", default="adapters/v3")
    ap.add_argument("--n-questions", type=int, default=3000)
    ap.add_argument("--k", type=int, default=8, help="samples per question")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--budget", type=float, default=1.0, help="reader spending stop in dollars")
    ap.add_argument("--questions-from", help="take the questions of an earlier samples file instead of new ones")
    ap.add_argument("--musique", type=int, default=0, help="add this many MuSiQue questions v5 does not train on")
    ap.add_argument("--twowiki", type=int, default=0, help="add this many 2Wiki train questions v4/v5 never saw")
    ap.add_argument("--samples", default=SAMPLES)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--local", action="store_true", help="score with the reader on this GPU instead of the API")
    ap.add_argument("--local-reader", default="Qwen/Qwen3-14B-AWQ")
    args = ap.parse_args()
    sample(args) if args.stage == "sample" else score(args)


if __name__ == "__main__":
    main()
