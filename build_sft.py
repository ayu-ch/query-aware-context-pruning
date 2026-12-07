"""Build the compressor's SFT data from HotpotQA's training split.

One row per question:
    user      = the numbered sentences + the question  (common.pick_prompt, same prompt the eval uses)
    assistant = the human-labeled sentence numbers, e.g. "18, 22"

    python build_sft.py      # downloads 20,000 training questions once, writes data/sft_train.jsonl
"""
import collections, gzip, json, os, random, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from common import flatten, ntok, pick_prompt

HERE = os.path.dirname(os.path.abspath(__file__))
N_ROWS, SEED, MAX_TOKENS = 20_000, 0, 3500
API = ("https://datasets-server.huggingface.co/rows?dataset=hotpotqa/hotpot_qa"
       "&config=distractor&split={split}&offset={off}&length=100")
RAW = f"{HERE}/data/hotpot_train_20k.jsonl.gz"


def fetch(off, split="train"):
    for attempt in range(6):
        try:
            d = json.load(urllib.request.urlopen(API.format(split=split, off=off), timeout=60))
            return d["rows"], d["num_rows_total"]
        except Exception:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"page at offset {off} failed")


def download():
    if os.path.exists(RAW):
        return [json.loads(line) for line in gzip.open(RAW, "rt")]
    _, total = fetch(0)
    pages = sorted(random.Random(SEED).sample(range(0, total - 100, 100), N_ROWS // 100))
    with ThreadPoolExecutor(4) as ex:
        rows = [r["row"] for page, _ in ex.map(fetch, pages) for r in page]
    with gzip.open(RAW, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"downloaded {len(rows)} of {total} training questions")
    return rows


def variant(r, rng):
    """Half the rows keep all 10 paragraphs as given. The other half drop some unrelated
    paragraphs and shuffle the order, so the model doesn't learn one fixed layout."""
    titles, paras = r["context"]["title"], r["context"]["sentences"]
    gold_titles = set(r["supporting_facts"]["title"])
    order = list(range(len(titles)))
    if rng.random() < 0.5:
        needed = [i for i in order if titles[i] in gold_titles]
        others = [i for i in order if titles[i] not in gold_titles]
        order = needed + rng.sample(others, rng.randint(min(2, len(others)), len(others)))
        rng.shuffle(order)
        return [titles[i] for i in order], [paras[i] for i in order], "shuffled"
    return titles, paras, "original"


def main():
    rows = download()
    dev_questions = {r["question"].strip().lower() for r in json.load(open(f"{HERE}/../compress-pilot/data/hotpot_dev_1000.json"))}
    rng = random.Random(SEED)
    out, meta, skipped = [], [], collections.Counter()
    ntoks, ngold, nsents = [], collections.Counter(), []
    for r in rows:
        if r["question"].strip().lower() in dev_questions:
            skipped["same question as an eval question"] += 1
            continue
        titles, paras, kind = variant(r, rng)
        labels = set(zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]))
        sents, gold = flatten(titles, paras, labels)
        if len(gold) < len(labels):
            skipped["a label points at a sentence that doesn't exist"] += 1
            continue
        user = pick_prompt(sents, r["question"])
        n = ntok(user)
        if n > MAX_TOKENS:
            skipped[f"longer than {MAX_TOKENS} tokens"] += 1
            continue
        out.append({"prompt": [{"role": "user", "content": user},
                               {"role": "assistant", "content": ", ".join(map(str, gold))}]})
        meta.append({"row": len(out) - 1, "hotpot_id": r["id"], "type": r["type"], "level": r["level"],
                     "layout": kind, "answer": r["answer"]})
        ntoks.append(n)
        ngold[len(gold)] += 1
        nsents.append(len(sents))

    with open(f"{HERE}/data/sft_train.jsonl", "w") as f:
        for row in out:
            f.write(json.dumps(row) + "\n")
    with open(f"{HERE}/data/sft_train_meta.jsonl", "w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")

    ntoks.sort()
    print(f"rows written: {len(out)}   skipped: {dict(skipped)}")
    print(f"prompt tokens: mean {sum(ntoks) / len(ntoks):.0f}, median {ntoks[len(ntoks) // 2]}, "
          f"95th pct {ntoks[int(len(ntoks) * 0.95)]}, max {ntoks[-1]}")
    print(f"sentences per row: mean {sum(nsents) / len(nsents):.1f}, min {min(nsents)}, max {max(nsents)}")
    print(f"labeled sentences per row: {dict(sorted(ngold.items()))}")
    print(f"types: {dict(collections.Counter(m['type'] for m in meta))}   levels: {dict(collections.Counter(m['level'] for m in meta))}")
    print(f"layouts: {dict(collections.Counter(m['layout'] for m in meta))}")
    ex = out[0]["prompt"]
    print("\n--- example row (user message cut to 900 characters) ---")
    print(ex[0]["content"][:600] + "\n   ...\n" + ex[0]["content"][-300:])
    print("ASSISTANT:", ex[1]["content"])


if __name__ == "__main__":
    main()
