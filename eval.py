"""One-command eval for a sentence-picking compressor.

    python eval.py --compressor mistralai/ministral-3b-2512                      # any OpenRouter model
    python eval.py --compressor qwen3-1.7b --compressor-url http://localhost:8000/v1/chat/completions --no-think

For each eval question: the compressor reads the numbered sentences and writes sentence numbers, the app copies
those sentences, and the reader answers from them. Two reference rows use the same reader: the full documents,
and the human-labeled sentences (the best possible pick).

The eval set is built once and then fixed (data/eval_<reader>.jsonl): HotpotQA dev questions, minus yes/no
questions, minus questions the reader answers right with no documents (otherwise deleting everything would score).
"""
import argparse, json, os, random
from concurrent.futures import ThreadPoolExecutor
from api import OPENROUTER, Chat, openrouter_key
from common import READ_PROMPT, context, flatten, ntok, parse_pick, pick_prompt, right

HERE = os.path.dirname(os.path.abspath(__file__))
BLIND_PROMPT = """Answer the question. Reply with only the answer, a few words, no explanation. If you are not sure, give your best guess.

Question: {q}
Answer:"""

ap = argparse.ArgumentParser()
ap.add_argument("--compressor", help="model name as the server knows it")
ap.add_argument("--picks-file", help="use replies made elsewhere (gpu_picks.py, modal_picks.py) instead of calling a server")
ap.add_argument("--contexts-file", help="score another compressor's output text instead (baselines.py)")
ap.add_argument("--compressor-url", default=OPENROUTER)
ap.add_argument("--no-think", action="store_true", help="vLLM: turn off Qwen3 thinking in the chat template")
ap.add_argument("--reader", default="qwen/qwen3-14b")
ap.add_argument("--reader-url", default=OPENROUTER)
ap.add_argument("--n", type=int, default=400, help="number of eval questions")
ap.add_argument("--items", help="eval items file from make_eval.py (default: the fixed eval set)")
ap.add_argument("--tag", default=None, help="name for the results file")
ap.add_argument("--workers", type=int, default=16)
args = ap.parse_args()
if not args.compressor and not args.picks_file and not args.contexts_file:
    ap.error("give --compressor, --picks-file or --contexts-file")
PICKS = json.load(open(args.picks_file)) if args.picks_file else None
if PICKS:
    args.compressor = f"{PICKS['base_model']} + {PICKS['adapter']}"
CTX = json.load(open(args.contexts_file)) if args.contexts_file else None
if CTX:
    args.compressor = f"baseline {CTX['method']}"

on_or = lambda url: url == OPENROUTER
reader = Chat(f"{HERE}/data/cache_eval_reader.json", budget=0.50, url=args.reader_url,
              key=openrouter_key() if on_or(args.reader_url) else None)
compressor = Chat(f"{HERE}/data/cache_eval_compressor.json" if on_or(args.compressor_url) else None, budget=0.50,
                  url=args.compressor_url, key=openrouter_key() if on_or(args.compressor_url) else None,
                  extra={"chat_template_kwargs": {"enable_thinking": False}} if args.no_think else None)
pmap = lambda f, xs: list(ThreadPoolExecutor(args.workers).map(f, xs))


def eval_set():
    path = f"{HERE}/data/eval_{args.reader.replace('/', '_')}.jsonl"
    if os.path.exists(path):
        return [json.loads(line) for line in open(path)]
    rows = json.load(open(f"{HERE}/../compress-pilot/data/hotpot_dev_1000.json"))
    rows = [r for r in rows if r["answer"].lower() not in ("yes", "no")]
    blind = pmap(lambda r: reader(args.reader, BLIND_PROMPT.format(q=r["question"]), 32), rows)
    unknown = [r for r, p in zip(rows, blind) if not right(p, r["answer"])]
    random.Random(0).shuffle(unknown)
    items = []
    for r in unknown:
        labels = set(zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]))
        sents, gold = flatten(r["context"]["title"], r["context"]["sentences"], labels)
        if len(gold) == len(labels):
            items.append({"id": r["id"], "q": r["question"], "a": r["answer"], "type": r["type"],
                          "sents": sents, "gold": gold})
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    reader.save()
    print(f"built eval set: {len(rows)} dev questions, reader knew {len(rows) - len(unknown)} without documents, "
          f"{len(items)} kept -> {path}")
    return items


items = ([json.loads(line) for line in open(args.items)] if args.items else eval_set())[:args.n]
for it in items:
    it["sents"] = [tuple(s) for s in it["sents"]]


def ctx_of(it, keep):
    """keep is a list of sentence numbers (picker), or the finished text (another compressor)."""
    return keep if isinstance(keep, str) else context(it["sents"], keep)


def answer(it, keep):
    return reader(args.reader, READ_PROMPT.format(ctx=ctx_of(it, keep), q=it["q"]), 32)


def pick(it):
    reply = PICKS["replies"][it["id"]] if PICKS else compressor(args.compressor, pick_prompt(it["sents"], it["q"]), 40)
    keep = parse_pick(reply, len(it["sents"]))
    return reply, keep


def score(name, keeps, fallback=None):
    preds = pmap(lambda ik: answer(*ik), list(zip(items, keeps)))
    ok = [right(p, it["a"]) for p, it in zip(preds, items)]
    toks = [ntok(ctx_of(it, k)) for it, k in zip(items, keeps)]
    rin = [ntok(READ_PROMPT.format(ctx=ctx_of(it, k), q=it["q"])) for it, k in zip(items, keeps)]
    if all(isinstance(k, str) for k in keeps) or not any(it["gold"] for it in items):
        # text from another compressor, or a set without sentence labels (FRAMES): no recall to check
        allg, rec = [float("nan")], [float("nan")]
    else:
        allg = [set(it["gold"]) <= set(k) for it, k in zip(items, keeps)]
        rec = [len(set(it["gold"]) & set(k)) / len(it["gold"]) for it, k in zip(items, keeps)]
    row = {"name": name, "right": sum(ok) / len(ok), "tokens": sum(toks) / len(toks),
           "reader_input_tokens": sum(rin) / len(rin),
           "needed_kept": sum(rec) / len(rec), "all_needed_kept": sum(allg) / len(allg)}
    if fallback is not None:
        row["fallbacks"] = fallback
    return row, preds, ok


full = [list(range(len(it["sents"]))) for it in items]
full_row, _, full_ok = score("full documents", full)
gold_row, _, gold_ok = score("labeled sentences", [it["gold"] for it in items])
rows_out = [full_row, gold_row]
if CTX:
    picks = [("", None) for _ in items]
    keeps = [CTX["contexts"][it["id"]] for it in items]
else:
    picks = pmap(pick, items)
    keeps = [k if k else list(range(len(it["sents"]))) for (_, k), it in zip(picks, items)]   # nothing usable -> full text
fallbacks = 0 if CTX else sum(not k for _, k in picks)
row, preds, ok = score(f"compressor: {args.compressor}", keeps, fallbacks)
rows_out.append(row)
reader.save()
compressor.save()

comp_in = sum(ntok(pick_prompt(it["sents"], it["q"])) for it in items) / len(items)
print(f"\nreader {args.reader}, {len(items)} questions, compressor reads {comp_in:.0f} tokens per question")
print(f"{'':32s} {'right':>6s} {'tokens':>7s} {'needed kept':>12s} {'all needed kept':>16s}")
for r in rows_out:
    print(f"{r['name'][:32]:32s} {100 * r['right']:5.1f}% {r['tokens']:7.0f} {100 * r['needed_kept']:11.0f}% "
          f"{100 * r['all_needed_kept']:15.0f}%")
print(f"compressor replies with no usable numbers (fell back to full text): {fallbacks}")


def paired_ci(a, b, reps=2000):
    """95% bootstrap interval for mean(b) - mean(a) over the same questions."""
    rng, n = random.Random(0), len(a)
    d = sorted(sum(b[i] - a[i] for i in (rng.randrange(n) for _ in range(n))) / n for _ in range(reps))
    return d[int(0.025 * reps)], d[int(0.975 * reps)]


lo, hi = paired_ci(full_ok, ok)
print(f"compressor - full documents: {100 * (row['right'] - full_row['right']):+.1f} pts "
      f"(95% CI {100 * lo:+.1f} .. {100 * hi:+.1f})")
# Prefill compute, 2 * non-embedding parameters * input tokens (attention's own cost ignored):
# Qwen3-1.7B has 1.4B non-embedding parameters, Qwen3-0.6B 0.44B, Qwen3-14B 13.2B (model cards).
PICKER_PARAMS = {"Qwen/Qwen3-1.7B": 1.4, "Qwen/Qwen3-0.6B": 0.44}
picker_b = PICKER_PARAMS[PICKS.get("base_model", "Qwen/Qwen3-1.7B")] if PICKS else 1.4
full_cost = 13.2 * full_row["reader_input_tokens"]
ours_cost = (0 if CTX else picker_b * comp_in) + 13.2 * row["reader_input_tokens"]   # baselines: reader side only
print(f"prefill compute vs full documents: {full_cost / ours_cost:.1f}x less "
      f"(reader input {full_row['reader_input_tokens']:.0f} -> {row['reader_input_tokens']:.0f} tokens, "
      + ("reader side only, the baseline's own model is not counted)" if CTX else f"plus the compressor reading {comp_in:.0f})"))
print(f"spent: reader ${reader.total():.3f}, compressor ${compressor.total():.3f}")

tag = args.tag or args.compressor.replace("/", "_").replace(" ", "")
os.makedirs(f"{HERE}/eval_results", exist_ok=True)
json.dump({"args": vars(args), "rows": rows_out,
           "compressor_minus_full": {"diff": row["right"] - full_row["right"], "ci95": [lo, hi]},
           "compressor_input_tokens": comp_in, "prefill_compute_ratio": full_cost / ours_cost,
           "items": [{"id": it["id"], "q": it["q"], "a": it["a"], "gold": it["gold"], "reply": rp, "keep": k,
                      "pred": p, "right": o, "full_right": fo, "labeled_right": go}
                     for it, (rp, _), k, p, o, fo, go in zip(items, picks, keeps, preds, ok, full_ok, gold_ok)]},
          open(f"{HERE}/eval_results/{tag}.json", "w"), indent=1)
