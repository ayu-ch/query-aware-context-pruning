"""Longer-context eval: the same questions with more distractor paragraphs.

Each item keeps its own 10 paragraphs (2 needed + 8 distractors) and gets extra paragraphs taken from other
questions in the same eval file, so every added paragraph is real Wikipedia text about another topic. The
paragraph order is shuffled (seeded) and the needed sentences are renumbered.

    python make_long.py --paras 30      # writes data/long_p30.jsonl (about 4,000 tokens per question)

Why: with 10 paragraphs the documents are only about 1,400 tokens. Real retrieval often returns far more, and
the picker's compute saving grows with length (it reads everything with 1.4B parameters, the 14B reader reads
only the picks), while distractors make the full-document reader worse.
"""
import argparse, json, os, random
from common import ntok, pick_prompt

HERE = os.path.dirname(os.path.abspath(__file__))


def paragraphs(sents):
    """[(p, title, s)] -> [(title, [s, ...])] in order."""
    out, last = [], None
    for p, t, s in sents:
        if p != last:
            out.append((t, []))
            last = p
        out[-1][1].append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{HERE}/data/eval_qwen_qwen3-14b.jsonl")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--paras", type=int, default=30, help="paragraphs per question in total")
    ap.add_argument("--max-tokens", type=int, default=7800, help="drop items whose picker prompt is longer")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    items = [json.loads(line) for line in open(args.src)][:args.n]
    pool = [(it["id"], t, ss) for it in items for t, ss in paragraphs(it["sents"])]
    rng = random.Random(args.seed)
    out, dropped = [], 0
    for it in items:
        own = paragraphs(it["sents"])
        gold_keys = {(it["sents"][g][1], it["sents"][g][2]) for g in it["gold"]}
        titles = {t for t, _ in own}
        extra = []
        for _, t, ss in rng.sample([x for x in pool if x[0] != it["id"]], 4 * args.paras):
            if len(extra) == args.paras - len(own):
                break
            if t not in titles:
                titles.add(t)
                extra.append((t, ss))
        paras = own + extra
        rng.shuffle(paras)
        sents = [(p, t, s) for p, (t, ss) in enumerate(paras) for s in ss]
        gold = sorted(i for i, (_, t, s) in enumerate(sents) if (t, s) in gold_keys)
        assert len(gold) == len(it["gold"]), it["id"]
        if ntok(pick_prompt(sents, it["q"])) > args.max_tokens:
            dropped += 1
            continue
        out.append({**it, "sents": sents, "gold": gold})
    dst = f"{HERE}/data/long_p{args.paras}.jsonl"
    with open(dst, "w") as f:
        for it in out:
            f.write(json.dumps(it) + "\n")
    toks = [ntok(pick_prompt(it["sents"], it["q"])) for it in out]
    print(f"{len(out)} items ({dropped} dropped as too long), {args.paras} paragraphs each, "
          f"picker prompt {sum(toks) / len(toks):.0f} tokens on average (max {max(toks)}) -> {dst}")


if __name__ == "__main__":
    main()
