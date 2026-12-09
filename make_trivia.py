"""TriviaQA as a never-trained-on eval set: trivia questions over Wikipedia articles AND web pages.

    python make_trivia.py                 # -> data/trivia.jsonl
    python eval.py --items data/trivia.jsonl --n 1000 --picks-file ...

Why: FRAMES was the only test set of a type no picker trained on. TriviaQA (mandarjoshi/trivia_qa, rc, validation,
Joshi et al. ACL 2017) differs from all training data in two ways: one-fact trivia questions written by trivia
enthusiasts (not multi-hop templates), and evidence that is half web pages (search results), not Wikipedia only.

Built like FRAMES (make_frames.py):
  1. each question's evidence documents (its Wikipedia pages and web search results) split into paragraphs
  2. the 20 best paragraphs by BM25 against the question, split into sentences
  3. questions whose 20 paragraphs contain none of the answer's aliases are dropped: TriviaQA's evidence was
     collected automatically and does not always hold the answer, and those questions would test retrieval,
     not compression
  4. questions the reader answers right with no documents are dropped (same blind filter as make_eval.py)
The answer is the list of TriviaQA's aliases ("JFK", "John F. Kennedy", ...): common.right accepts any of them.
"""
import argparse, collections, json, os, random
from concurrent.futures import ThreadPoolExecutor
from api import OPENROUTER, Chat, openrouter_key
from common import flatten, norm, ntok, right, split_sentences
from make_frames import BLIND_PROMPT, bm25_top, get, paragraphs

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = ("https://datasets-server.huggingface.co/rows?dataset=mandarjoshi/trivia_qa&config=rc&split=validation"
        "&offset={off}&length=20")
N_VALID = 17944


def docs_of(r):
    """[(title, paragraph)] from a row's Wikipedia pages and web search results."""
    out = []
    ep, sr = r["entity_pages"], r["search_results"]
    for t, text in zip(ep["title"], ep["wiki_context"]):
        out += [(t, p) for p in paragraphs(text)]
    for t, text in zip(sr["title"], sr["search_context"]):
        out += [(t or "web page", p) for p in paragraphs(text)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=100, help="pages of 20 validation rows to read")
    ap.add_argument("--paras", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--reader", default="qwen/qwen3-14b")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=f"{HERE}/data/trivia.jsonl")
    args = ap.parse_args()

    offs = sorted(random.Random(args.seed).sample(range(0, N_VALID - 20, 20), args.pages))
    with ThreadPoolExecutor(4) as ex:
        pages = list(ex.map(lambda o: get(ROWS.format(off=o)), offs))
    rows = [r["row"] for p in pages if p for r in p["rows"]]
    counts, cands = collections.Counter(), []
    for r in rows:
        aliases = sorted({r["answer"]["value"], *r["answer"]["aliases"]} - {""})
        docs = docs_of(r)
        if not docs:
            counts["no evidence text"] += 1
            continue
        top = bm25_top(r["question"], docs, args.paras)
        if not any(f" {norm(a)} " in f" {norm(p)} " for a in aliases for _, p in top if norm(a)):
            counts["answer in none of the 20 paragraphs"] += 1
            continue
        titles = [f"{t} ({i})" for i, (t, _) in enumerate(top)]
        sents, _ = flatten(titles, [split_sentences(p) for _, p in top])
        if ntok("\n".join(s for _, _, s in sents)) > args.max_tokens:
            counts["too long"] += 1
            continue
        cands.append({"id": f"trivia_{r['question_id']}", "q": r["question"], "a": aliases, "source": "trivia",
                      "sents": sents, "gold": []})
    counts["candidates"] = len(cands)
    reader = Chat(f"{HERE}/data/cache_eval_reader.json", budget=0.30, url=OPENROUTER, key=openrouter_key())
    with ThreadPoolExecutor(16) as ex:
        blind = list(ex.map(lambda it: reader(args.reader, BLIND_PROMPT.format(q=it["q"]), 32), cands))
    reader.save()
    items = [it for it, p in zip(cands, blind) if not right(p, it["a"])]
    counts["reader knew it without documents"] = len(cands) - len(items)
    with open(args.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"{len(rows)} rows read -> trivia: {len(items)} items -> {args.out}")
    print(f"filters: {dict(counts)}   reader spend ${reader.total():.4f}")


if __name__ == "__main__":
    main()
