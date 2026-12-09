"""v5 training data: v4's mix plus MuSiQue rows, so the picker learns 3- and 4-step questions.

    python build_v5.py rows       # MuSiQue train questions with sentence labels -> data/v5_candidates.jsonl  (CPU, needs datasets)
    python build_v5.py verify     # the reader answers each from its labeled sentences, keep the right ones   (GPU)
    python build_v5.py mix        # v4's rows + the verified MuSiQue rows -> data/sft_train_v5.jsonl (+ _meta)
    python build_v5.py swap-rehearsal --rehearsal data/general_rehearsal_06b.jsonl --out data/sft_train_v5_06b.jsonl
                                  # v5's rows with its 1,000 rehearsal rows replaced (for the 0.6B picker, whose
                                  # rehearsal rows must be its own answers: with the 1.7B's, its IFEval fell 13.3)

Why: v4b beats full documents on HotpotQA and 2Wiki but loses on MuSiQue 3- and 4-step questions (23.8% vs 37.8%
and 18.8% vs 31.2%). It picks about 2.6 sentences whatever the question needs, because HotpotQA and 2Wiki are
almost all 2-step questions. MuSiQue's train split has 2-, 3- and 4-step questions over 20 paragraphs.

Labels: MuSiQue marks supporting paragraphs, not sentences, but it breaks every question into steps, each with
its answer and the paragraph that holds it. The label for a step is the first sentence of that paragraph that
contains the step's answer, so a 3-step question gets the 3 sentences of its chain. A question where some step's
answer is in none of its paragraph's sentences is dropped (the splitter or the paraphrase lost it).

Which questions: every 3- and 4-step question, and --n-2hop 2-step questions, so the lesson is "as many sentences
as the question needs" and not "more sentences". Questions in any eval set are skipped. MuSiQue's validation split
(the fresh_musique_s1 eval set) is never read here.
"""
import argparse, collections, json, os, random
from build_sft import variant
from build_v4 import eval_questions
from common import READ_PROMPT, context, flatten, musique_row, norm, ntok, pick_prompt, right, split_sentences

HERE = os.path.dirname(os.path.abspath(__file__))
CANDS = f"{HERE}/data/v5_candidates.jsonl"
VERIFIED = f"{HERE}/data/v5_verified.jsonl"
SHORT_MAX = 6000          # 20 MuSiQue paragraphs are about 2,500 tokens, the longest about 5,000


def step_labels(r, titles, paras):
    """(title, sentence index) of each step's answer sentence, or None if a step's answer can't be found."""
    labels = []
    for step in r["question_decomposition"]:
        p = step["paragraph_support_idx"]
        if p is None or p >= len(paras):
            return None
        ans = norm(step["answer"])
        hit = next((j for j, s in enumerate(paras[p]) if ans and f" {ans} " in f" {norm(s)} "), None)
        if hit is None:
            return None
        labels.append((titles[p], hit))
    return labels


def rows_stage(args):
    from datasets import load_dataset
    d = load_dataset("dgslibisey/MuSiQue", split="train")
    skip_q = eval_questions() | {norm(json.loads(line)["q"]) for line in open(f"{HERE}/data/fresh_musique_s1.jsonl")}
    stats, by_hops = collections.Counter(), collections.defaultdict(list)
    for r in d:
        if not r["answerable"]:
            continue
        if r["answer"].strip().lower() in ("yes", "no"):
            stats["yes/no answer"] += 1
            continue
        if norm(r["question"]) in skip_q:
            stats["an eval question"] += 1
            continue
        titles, paras, _, hops = musique_row(r)
        labels = step_labels(r, titles, paras)
        if labels is None:
            stats["a step's answer is in no sentence"] += 1
            continue
        hops = hops[:4]                                  # '3hop1' -> '3hop'
        by_hops[hops].append({"id": r["id"], "source": "musique", "q": r["question"], "a": r["answer"], "type": hops,
                              "titles": titles, "paras": paras, "supporting": [list(x) for x in sorted(set(labels))]})
    rng = random.Random(args.seed)
    picked = [c for h in sorted(by_hops) if h != "2hop" for c in by_hops[h]]
    picked += rng.sample(by_hops["2hop"], min(args.n_2hop, len(by_hops["2hop"])))
    rng.shuffle(picked)
    with open(CANDS, "w") as f:
        for c in picked:
            f.write(json.dumps(c) + "\n")
    for h in sorted(by_hops):
        stats[f"{h}: usable"] = len(by_hops[h])
    stats["candidates written"] = len(picked)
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
            kept[(c["type"], ok)] += 1
            if ok:
                f.write(json.dumps(c) + "\n")
    for h in sorted({k[0] for k in kept}):
        n_ok, n = kept[(h, True)], kept[(h, True)] + kept[(h, False)]
        print(f"{h}: {n_ok} of {n} kept ({n_ok / max(n, 1):.1%}) -> {VERIFIED}")


def mix_stage(args):
    rng = random.Random(args.seed)
    ver = [json.loads(line) for line in open(VERIFIED)]
    out, meta, stats = [], [], collections.Counter()
    for c in ver:
        t, p, layout = variant({"context": {"title": c["titles"], "sentences": c["paras"]},
                                "supporting_facts": {"title": [x[0] for x in c["supporting"]]}}, rng)
        sents, gold = flatten(t, p, {tuple(x) for x in c["supporting"]})
        user = pick_prompt(sents, c["q"])
        n = ntok(user)
        if n > SHORT_MAX:
            stats["too long"] += 1
            continue
        out.append({"prompt": [{"role": "user", "content": user}, {"role": "assistant", "content": ", ".join(map(str, gold))}],
                    "tools": None})
        meta.append({"source": "musique", "id": c["id"], "kind": f"musique {c['type']} ({layout})",
                     "paragraphs": len(t), "tokens": n, "sentences": len(gold)})
        stats[f"musique {c['type']}"] += 1
    # v4's rows unchanged: 23,990 new HotpotQA/2Wiki/long rows, v3's 18,460 HotpotQA rows, 1,000 rehearsal rows
    v4 = [json.loads(line) for line in open(f"{HERE}/data/sft_train_v4.jsonl")]
    v4_meta = [json.loads(line) for line in open(f"{HERE}/data/sft_train_v4_meta.jsonl")]
    out += v4
    meta += v4_meta
    order = list(range(len(out)))
    rng.shuffle(order)
    with open(f"{HERE}/data/sft_train_v5.jsonl", "w") as f, open(f"{HERE}/data/sft_train_v5_meta.jsonl", "w") as g:
        for i in order:
            f.write(json.dumps(out[i]) + "\n")
            g.write(json.dumps(meta[i]) + "\n")
    tok = sum(m.get("tokens", 0) for m in meta[:len(out) - len(v4)])
    print(dict(stats))
    print(f"{len(out)} rows ({len(v4)} from v4) -> data/sft_train_v5.jsonl. MuSiQue rows hold {tok / 1e6:.1f}M prompt tokens.")



def swap_rehearsal_stage(args):
    """v5's rows with the 'rehearsal' rows replaced by --per-source rows of each source of another rehearsal file."""
    rng = random.Random(args.seed)
    rows = [line for line in open(f"{HERE}/data/sft_train_v5.jsonl")]
    meta = [json.loads(line) for line in open(f"{HERE}/data/sft_train_v5_meta.jsonl")]
    keep = [(r, m) for r, m in zip(rows, meta) if m.get("kind") != "rehearsal"]
    by_src = collections.defaultdict(list)
    for line in open(args.rehearsal):
        r = json.loads(line)
        by_src[r.pop("source")].append(r)
    new = []
    for src in sorted(by_src):
        pick = rng.sample(by_src[src], min(args.per_source, len(by_src[src])))
        new += [(json.dumps(r) + "\n", {"source": "v3", "kind": "rehearsal", "from": src}) for r in pick]
        print(f"{src}: {len(pick)} of {len(by_src[src])}")
    out = keep + new
    rng.shuffle(out)
    with open(args.out, "w") as f, open(args.out.replace(".jsonl", "_meta.jsonl"), "w") as g:
        for r, m in out:
            f.write(r)
            g.write(json.dumps(m) + "\n")
    print(f"{len(keep)} v5 rows without rehearsal + {len(new)} new rehearsal rows -> {args.out}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["rows", "verify", "mix", "swap-rehearsal"])
    ap.add_argument("--rehearsal", help="swap-rehearsal: the rehearsal file to take rows from")
    ap.add_argument("--per-source", type=int, default=250)
    ap.add_argument("--out", default=f"{HERE}/data/sft_train_v5_06b.jsonl")
    ap.add_argument("--n-2hop", type=int, default=4000)
    ap.add_argument("--reader", default="Qwen/Qwen3-14B-AWQ")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"rows": rows_stage, "verify": verify_stage, "mix": mix_stage, "swap-rehearsal": swap_rehearsal_stage}[args.stage](args)


if __name__ == "__main__":
    main()
