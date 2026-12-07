"""Make fresh eval items that nobody has seen: same kind as the fixed eval, new questions.

    python make_eval.py --source hotpot --seed 1      # HotpotQA dev questions the project never touched
    python make_eval.py --source 2wiki  --seed 1      # 2WikiMultihopQA dev: other question templates, same format
    python make_eval.py --source musique --seed 1     # MuSiQue dev: 20 paragraphs, 2 to 4 hops, never trained on
    python eval.py --items data/fresh_hotpot_s1.jsonl --picks-file ...

Sources:
  hotpot  HotpotQA (distractor) validation rows 1000..7404. Rows 0..999 were the pool for the fixed eval set,
          and training uses the train split, so these rows were never read by the project.
  2wiki   2WikiMultihopQA validation (framolfese/2WikiMultihopQA on the Hub). Different templates
          (compositional, inference, comparison, bridge-comparison), the same 10-paragraph layout and
          sentence-level labels. Out of distribution for v1 to v3, which only trained on HotpotQA.
          v4 trains on 2Wiki train rows, so for v4 this set is in distribution (the questions are still unseen).
  musique MuSiQue answerable validation (dgslibisey/MuSiQue). 20 paragraphs per question, 2 to 4 hops, built
          so that one paragraph alone does not give the answer. No adapter trains on it, so it is the clean
          held-out test. Labels are per paragraph, so gold = every sentence of a supporting paragraph,
          and sentences come from a simple splitter (MuSiQue gives paragraphs as plain text).

Each item goes through the same filters as the fixed eval set:
  1. drop yes/no answers (a reader can guess them half the time with no documents)
  2. drop questions that appear in the training data (exact match after normalizing)
  3. drop items whose labels point at a sentence that does not exist
  4. drop questions the reader answers right with no documents (otherwise deleting everything would score)
Step 4 costs one short reader call per candidate (about $0.002 for 400 items with Qwen3-14B).
"""
import argparse, gzip, json, os, random, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from api import OPENROUTER, Chat, openrouter_key
from common import flatten, musique_row, norm, right

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = {"hotpot": ("hotpotqa/hotpot_qa", "distractor", 1000),     # (dataset, config, first row allowed)
           "2wiki": ("framolfese/2WikiMultihopQA", "default", 0),
           "musique": ("dgslibisey/MuSiQue", "default", 0)}
ROWS_API = "https://datasets-server.huggingface.co/rows?dataset={ds}&config={cfg}&split=validation&offset={off}&length=100"
BLIND_PROMPT = """Answer the question. Reply with only the answer, a few words, no explanation. If you are not sure, give your best guess.

Question: {q}
Answer:"""


def fetch(ds, cfg, off):
    for attempt in range(6):
        try:
            d = json.load(urllib.request.urlopen(ROWS_API.format(ds=ds, cfg=cfg, off=off), timeout=60))
            return [r["row"] for r in d["rows"]], d["num_rows_total"]
        except Exception:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"rows at offset {off} failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=SOURCES, default="hotpot")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--reader", default="qwen/qwen3-14b")
    ap.add_argument("--reader-url", default=OPENROUTER)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ds, cfg, first = SOURCES[args.source]
    out = args.out or f"{HERE}/data/fresh_{args.source}_s{args.seed}.jsonl"

    # Random 100-row pages from the allowed range, enough for n after the filters (about 1 in 2 survives).
    _, total = fetch(ds, cfg, first)
    starts = list(range(first, total - 100 + 1, 100))
    pages = random.Random(args.seed).sample(starts, min(len(starts), (args.n * 3) // 100 + 1))
    with ThreadPoolExecutor(4) as ex:
        rows = [r for page, _ in ex.map(lambda o: fetch(ds, cfg, o), pages) for r in page]
    random.Random(args.seed).shuffle(rows)

    train_qs = {norm(json.loads(line)["question"]) for line in gzip.open(f"{HERE}/data/hotpot_train_20k.jsonl.gz", "rt")}
    fixed_ids = {json.loads(line)["id"] for line in open(f"{HERE}/data/eval_qwen_qwen3-14b.jsonl")}
    counts = {"candidates": len(rows)}
    cands = []
    for r in rows:
        if r["answer"].strip().lower() in ("yes", "no"):
            counts["yes/no answer"] = counts.get("yes/no answer", 0) + 1
            continue
        if norm(r["question"]) in train_qs or r["id"] in fixed_ids:
            counts["seen in training or fixed eval"] = counts.get("seen in training or fixed eval", 0) + 1
            continue
        if args.source == "musique":
            if not r["answerable"]:
                continue
            titles, paras, labels, r["type"] = musique_row(r)
        else:
            titles, paras = r["context"]["title"], r["context"]["sentences"]
            labels = set(zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]))
        sents, gold = flatten(titles, paras, labels)
        if len(gold) < len(labels) or not gold:
            counts["label points at a missing sentence"] = counts.get("label points at a missing sentence", 0) + 1
            continue
        cands.append({"id": r["id"], "q": r["question"], "a": r["answer"], "type": r["type"],
                      "source": args.source, "sents": sents, "gold": gold})

    on_or = args.reader_url == OPENROUTER
    reader = Chat(f"{HERE}/data/cache_eval_reader.json", budget=0.10, url=args.reader_url,
                  key=openrouter_key() if on_or else None)
    items = []
    for start in range(0, len(cands), 200):          # stop asking once there are enough
        batch = cands[start:start + 200]
        with ThreadPoolExecutor(16) as ex:
            blind = list(ex.map(lambda it: reader(args.reader, BLIND_PROMPT.format(q=it["q"]), 32), batch))
        for it, p in zip(batch, blind):
            if right(p, it["a"]):
                counts["reader knew it without documents"] = counts.get("reader knew it without documents", 0) + 1
            else:
                items.append(it)
        if len(items) >= args.n:
            break
    reader.save()
    items = items[:args.n]
    with open(out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    types = {}
    for it in items:
        types[it["type"]] = types.get(it["type"], 0) + 1
    print(f"{args.source} seed {args.seed}: {len(items)} items -> {out}")
    print(f"filters: {counts}")
    print(f"types: {types}   reader spend ${reader.total():.4f}")


if __name__ == "__main__":
    main()
