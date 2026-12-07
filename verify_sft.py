"""Keep only training rows whose labeled sentences are enough for the reader to answer.

For each row of data/sft_train.jsonl: give the reader (Qwen3-14B) only the labeled sentences,
ask the question, and keep the row if the answer is right.

    python verify_sft.py     # writes data/sft_train_verified.jsonl (+ _meta), cached, stops at $1
"""
import collections, json, os, re
from concurrent.futures import ThreadPoolExecutor
from api import Chat, openrouter_key
from common import READ_PROMPT, context, right

HERE = os.path.dirname(os.path.abspath(__file__))
READER = "qwen/qwen3-14b"
WORKERS, CHUNK = 24, 2000
def parse_row(row):
    """Rebuild the numbered sentence list of a training row from its prompt ('# Title' headers, '[i] text' lines)."""
    user, answer = row["prompt"][0]["content"], row["prompt"][1]["content"]
    q = re.search(r"\nQuestion: (.*)\nNumbers:$", user, re.S).group(1)
    body = user.split("\nSentences:\n", 1)[1].rsplit("\n\nQuestion: ", 1)[0]
    sents, para, title = [], -1, None
    for line in body.split("\n"):
        if not line.strip():
            continue
        if line.startswith("# "):
            para, title = para + 1, line[2:]
            continue
        i, s = re.match(r"\[(\d+)\] (.*)$", line).groups()
        assert int(i) == len(sents)
        sents.append((para, title, s))
    return sents, [int(x) for x in answer.split(", ")], q


rows = [json.loads(line) for line in open(f"{HERE}/data/sft_train.jsonl")]
meta = [json.loads(line) for line in open(f"{HERE}/data/sft_train_meta.jsonl")]
chat = Chat(f"{HERE}/data/cache_verify.json", budget=1.00, key=openrouter_key())


def check(k):
    sents, gold, q = parse_row(rows[k])
    pred = chat(READER, READ_PROMPT.format(ctx=context(sents, gold), q=q), 32)
    return pred, right(pred, meta[k]["answer"])


results = []
for start in range(0, len(rows), CHUNK):
    with ThreadPoolExecutor(WORKERS) as ex:
        results += list(ex.map(check, range(start, min(start + CHUNK, len(rows)))))
    chat.save()
    print(f"{len(results)}/{len(rows)} checked, {sum(ok for _, ok in results)} right, spent ${chat.total():.3f}", flush=True)

kept = [k for k, (_, ok) in enumerate(results) if ok]
with open(f"{HERE}/data/sft_train_verified.jsonl", "w") as f:
    for k in kept:
        f.write(json.dumps(rows[k]) + "\n")
with open(f"{HERE}/data/sft_train_verified_meta.jsonl", "w") as f:
    for row, k in enumerate(kept):
        f.write(json.dumps({**meta[k], "row": row, "source_row": k, "reader_answer": results[k][0]}) + "\n")


def mix(keys, field):
    c = collections.Counter(meta[k][field] for k in keys)
    return {v: f"{100 * n / len(keys):.0f}%" for v, n in sorted(c.items())}


everything = range(len(rows))
print(f"\nkept {len(kept)} of {len(rows)} rows ({100 * len(kept) / len(rows):.1f}%)")
for field in ("type", "level", "layout"):
    print(f"{field:7s} before {mix(everything, field)}   after {mix(kept, field)}")
by_gold = collections.defaultdict(list)
for k, (_, ok) in enumerate(results):
    by_gold[len(rows[k]["prompt"][1]["content"].split(", "))].append(ok)
print("kept rate by number of labeled sentences:",
      {n: f"{100 * sum(v) / len(v):.0f}% of {len(v)}" for n, v in sorted(by_gold.items())})
print(f"empty reader replies: {sum(not p for p, _ in results)}")
print(f"spent: ${chat.total():.3f}")

print("\n--- 8 dropped rows (reader answer vs labeled answer) ---")
dropped = [k for k, (_, ok) in enumerate(results) if not ok]
for k in dropped[:8]:
    q = re.search(r"\nQuestion: (.*)\nNumbers:$", rows[k]["prompt"][0]["content"], re.S).group(1)
    print(f"Q: {q}\n   reader: {results[k][0]!r}   label: {meta[k]['answer']!r}")
