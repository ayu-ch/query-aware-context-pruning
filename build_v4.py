"""v4 training data: v3's mix plus new HotpotQA rows, 2WikiMultihopQA rows and long-input rows.

    python build_v4.py rows       # draw new questions -> data/v4_candidates.jsonl                (CPU, needs datasets)
    python build_v4.py verify     # the reader answers each from its labeled sentences, keep the right ones (GPU)
    python build_v4.py mix        # -> data/sft_train_v4.jsonl and data/sft_train_v4_meta.jsonl

What v4 adds to v3 (v3 = 18,460 verified HotpotQA rows + 1,000 rehearsal rows):
  hotpot  10,000 new HotpotQA train questions: not in the SFT 20k, not in the RL pilot, not an eval question
  2wiki   10,000 2WikiMultihopQA train questions (other question templates; 2Wiki validation stays an eval set,
          and MuSiQue becomes the never-trained-on set)
  long    4,000 rows with 30 or 50 paragraphs (about 4,800 or 8,100 tokens): a new question's own paragraphs plus
          paragraphs from other training questions of the same dataset, shuffled, labels renumbered. v3 was trained
          on 10 paragraphs only and fell behind full documents at 50.
Short rows use build_sft.variant: half keep the 10 paragraphs as given, half drop some distractors and shuffle.
Verification is the same rule as verify_sft.py: keep a question only if the reader answers it right from its labeled
sentences. v4 uses Qwen3-14B-AWQ (4-bit) on a local GPU for this, which costs nothing (v1's rows used the
full-precision model on OpenRouter). Long rows are built only from verified questions.
"""
import argparse, collections, gzip, json, os, random
from build_sft import variant
from common import READ_PROMPT, context, flatten, norm, ntok, pick_prompt, right

HERE = os.path.dirname(os.path.abspath(__file__))
CANDS = f"{HERE}/data/v4_candidates.jsonl"
VERIFIED = f"{HERE}/data/v4_verified.jsonl"
SOURCES = {"hotpot": ("hotpotqa/hotpot_qa", "distractor"), "2wiki": ("framolfese/2WikiMultihopQA", "default")}
SHORT_MAX, LONG_MAX = 3500, 12000


def eval_questions():
    qs = set()
    for f in ["eval_qwen_qwen3-14b.jsonl", "fresh_hotpot_s1.jsonl", "fresh_2wiki_s1.jsonl"]:
        qs |= {norm(json.loads(line)["q"]) for line in open(f"{HERE}/data/{f}")}
    return qs


def rows_stage(args):
    from datasets import load_dataset
    skip_ids = {json.loads(line)["id"] for line in gzip.open(f"{HERE}/data/hotpot_train_20k.jsonl.gz", "rt")}
    if os.path.exists(f"{HERE}/data/rl_samples.jsonl"):
        skip_ids |= {json.loads(line)["id"] for line in open(f"{HERE}/data/rl_samples.jsonl")}
    skip_q = eval_questions()
    want = {"hotpot": int(args.n_hotpot * 1.15), "2wiki": int(args.n_2wiki * 1.3)}   # room for verification losses
    stats = collections.Counter()
    with open(CANDS, "w") as f:
        for src, (ds, cfg) in SOURCES.items():
            d = load_dataset(ds, cfg, split="train")
            picked = 0
            for i in random.Random(args.seed).sample(range(len(d)), len(d)):
                if picked >= want[src]:
                    break
                r = d[i]
                if r["id"] in skip_ids or norm(r["question"]) in skip_q:
                    stats[f"{src}: seen before or an eval question"] += 1
                    continue
                labels = set(zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]))
                _, gold = flatten(r["context"]["title"], r["context"]["sentences"], labels)
                if len(gold) < len(labels) or not gold:
                    stats[f"{src}: label points at a missing sentence"] += 1
                    continue
                f.write(json.dumps({"id": r["id"], "source": src, "q": r["question"], "a": r["answer"],
                                    "type": r["type"], "titles": r["context"]["title"],
                                    "paras": r["context"]["sentences"],
                                    "supporting": [list(x) for x in sorted(labels)]}) + "\n")
                picked += 1
            stats[f"{src}: candidates"] = picked
    print(dict(stats))


def verify_stage(args):
    cands = [json.loads(line) for line in open(CANDS)]
    prompts = []
    for c in cands:
        sents, gold = flatten(c["titles"], c["paras"], {tuple(x) for x in c["supporting"]})
        prompts.append(READ_PROMPT.format(ctx=context(sents, gold), q=c["q"]))
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.reader, max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    outs = llm.chat([[{"role": "user", "content": p}] for p in prompts], SamplingParams(temperature=0, max_tokens=32),
                    chat_template_kwargs={"enable_thinking": False})
    kept = collections.Counter()
    with open(VERIFIED, "w") as f:
        for c, o in zip(cands, outs):
            ok = right(o.outputs[0].text, c["a"])
            kept[(c["source"], ok)] += 1
            if ok:
                f.write(json.dumps(c) + "\n")
    for src in SOURCES:
        n_ok, n = kept[(src, True)], kept[(src, True)] + kept[(src, False)]
        print(f"{src}: {n_ok} of {n} kept ({n_ok / max(n, 1):.1%}) -> {VERIFIED}")


def long_row(c, pool, n_paras, rng):
    """c's own paragraphs plus paragraphs from other questions, shuffled, to n_paras paragraphs in total."""
    paras = list(zip(c["titles"], c["paras"]))
    titles = set(c["titles"])
    for t, ss in rng.sample(pool, 4 * n_paras):
        if len(paras) >= n_paras:
            break
        if t not in titles:
            titles.add(t)
            paras.append((t, ss))
    rng.shuffle(paras)
    return [t for t, _ in paras], [ss for _, ss in paras]


def mix_stage(args):
    rng = random.Random(args.seed)
    ver = [json.loads(line) for line in open(VERIFIED)]
    by_src = {s: [c for c in ver if c["source"] == s] for s in SOURCES}
    out, meta, stats = [], [], collections.Counter()

    def add(c, titles, paras, kind, limit):
        sents, gold = flatten(titles, paras, {tuple(x) for x in c["supporting"]})
        user = pick_prompt(sents, c["q"])
        n = ntok(user)
        if n > limit:
            stats[f"{kind}: too long"] += 1
            return False
        out.append({"prompt": [{"role": "user", "content": user}, {"role": "assistant", "content": ", ".join(map(str, gold))}],
                    "tools": None})
        meta.append({"source": c["source"], "id": c["id"], "kind": kind, "paragraphs": len(titles), "tokens": n})
        stats[kind] += 1
        return True

    short = by_src["hotpot"][:args.n_hotpot] + by_src["2wiki"][:args.n_2wiki]
    for c in short:
        t, p, layout = variant({"context": {"title": c["titles"], "sentences": c["paras"]},
                                "supporting_facts": {"title": [x[0] for x in c["supporting"]]}}, rng)
        add(c, t, p, f"{c['source']} short ({layout})", SHORT_MAX)
    # long rows: new verified questions (both datasets, so long inputs also cover 2Wiki templates)
    pools = {s: [(t, ss) for c in by_src[s] for t, ss in zip(c["titles"], c["paras"])] for s in SOURCES}
    base = rng.sample(short, min(args.n_long, len(short)))
    for k, c in enumerate(base):
        n_paras = 30 if k % 2 == 0 else 50
        t, p = long_row(c, pools[c["source"]], n_paras, rng)
        add(c, t, p, f"long {n_paras}", LONG_MAX)

    # v3's rows: the 18,460 verified v1 rows and the same 1,000 rehearsal rows (tools column kept)
    v3 = [json.loads(line) for line in open(f"{HERE}/data/sft_train_v3.jsonl")]
    out += v3
    is_pick = lambda r: r["prompt"][0]["content"].startswith("Below are numbered sentences")
    meta += [{"source": "v3", "kind": "v1 hotpot" if is_pick(r) else "rehearsal"} for r in v3]
    order = list(range(len(out)))
    rng.shuffle(order)
    with open(f"{HERE}/data/sft_train_v4.jsonl", "w") as f, open(f"{HERE}/data/sft_train_v4_meta.jsonl", "w") as g:
        for i in order:
            f.write(json.dumps(out[i]) + "\n")
            g.write(json.dumps(meta[i]) + "\n")
    tok = sum(m.get("tokens", 0) for m in meta)
    print(dict(stats))
    print(f"{len(out)} rows ({len(v3)} from v3) -> data/sft_train_v4.jsonl. New rows hold {tok / 1e6:.1f}M prompt tokens.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["rows", "verify", "mix"])
    ap.add_argument("--n-hotpot", type=int, default=10000)
    ap.add_argument("--n-2wiki", type=int, default=10000)
    ap.add_argument("--n-long", type=int, default=4000)
    ap.add_argument("--reader", default="Qwen/Qwen3-14B-AWQ")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"rows": rows_stage, "verify": verify_stage, "mix": mix_stage}[args.stage](args)


if __name__ == "__main__":
    main()
