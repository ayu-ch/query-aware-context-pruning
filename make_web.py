"""A web-pages eval set: real Google search questions answered from web search results (Firecrawl), not Wikipedia.

    python make_web.py --n 600            # needs FIRECRAWL_API_KEY in ../halo/.env -> data/web.jsonl
    python eval.py --items data/web.jsonl --n 1000 --picks-file ...

Why: every training set and every other test set uses Wikipedia text. A RAG system in practice reads web pages:
menus, cookie notices, tables, forum posts. This set checks that the picker carries over to that domain.

  questions  Natural Questions, open-domain version (google-research-datasets/nq_open, validation; Kwiatkowski et
             al. TACL 2019): real queries people typed into Google, each with a list of accepted short answers.
             No picker trained on it.
  documents  Firecrawl search (top 5 web results, Wikipedia excluded with -site:wikipedia.org), each page's main
             content as markdown. Results are cached in data/web_cache.json.gz, so a rerun spends nothing.
  then as FRAMES and TriviaQA: paragraphs (markdown links and images stripped), the 20 best by BM25, sentences;
             questions whose 20 paragraphs hold none of the accepted answers are dropped (a retrieval miss, not a
             compression question), and so are questions the reader answers right with no documents.
Credits: Firecrawl bills the search plus one scrape per result, about 5 to 7 credits per question.
"""
import argparse, collections, gzip, json, os, random, re, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from api import OPENROUTER, Chat, openrouter_key
from common import flatten, norm, ntok, right, split_sentences
from make_frames import BLIND_PROMPT, bm25_top, get

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = ("https://datasets-server.huggingface.co/rows?dataset=google-research-datasets/nq_open&config=nq_open"
        "&split=validation&offset={off}&length=100")
N_VALID = 3610
SEARCH = "https://api.firecrawl.dev/v2/search"
LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")           # [text](url) -> text, images dropped with their alt text


def firecrawl_key():
    for line in open(f"{HERE}/../halo/.env"):
        if line.startswith("FIRECRAWL_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("FIRECRAWL_API_KEY is not in ../halo/.env")


def search(query, key, limit=5, tries=4):
    """Firecrawl web search with each result's main content as markdown -> [(title, markdown)]."""
    body = json.dumps({"query": f"{query} -site:wikipedia.org", "limit": limit, "sources": ["web"],
                       "scrapeOptions": {"formats": ["markdown"], "onlyMainContent": True}}).encode()
    for attempt in range(tries):
        try:
            req = urllib.request.Request(SEARCH, data=body, headers={"Authorization": f"Bearer {key}",
                                                                     "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=120))
            data = d.get("data", [])
            results = data.get("web", []) if isinstance(data, dict) else data
            return [(r.get("title") or r.get("url", "web page"), r.get("markdown") or "") for r in results]
        except urllib.error.HTTPError as e:
            if e.code in (401, 402, 403):
                raise SystemExit(f"Firecrawl refused the request (HTTP {e.code}): check the key and credits")
            time.sleep(10 * (attempt + 1))
        except Exception:
            time.sleep(5 * (attempt + 1))
    return None


def web_paragraphs(markdown):
    """Markdown page -> prose paragraphs: links and images stripped, headings, tables and short lines dropped."""
    out = []
    for block in re.split(r"\n\s*\n", markdown):
        text = " ".join(LINK.sub(r"\1", line).strip(" *#>-|") for line in block.splitlines()).strip()
        if len(text) >= 60 and text.count("|") < 3 and not text.lower().startswith(("cookie", "accept", "sign in")):
            out.append(re.sub(r"\s+", " ", text))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600, help="questions to search (the filters keep about half)")
    ap.add_argument("--paras", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--reader", default="qwen/qwen3-14b")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=f"{HERE}/data/web.jsonl")
    args = ap.parse_args()

    rows = [r["row"] for off in range(0, N_VALID, 100) for r in (get(ROWS.format(off=off)) or {"rows": []})["rows"]]
    rows = random.Random(args.seed).sample(rows, min(args.n, len(rows)))
    cache_path = f"{HERE}/data/web_cache.json.gz"
    cache = json.load(gzip.open(cache_path, "rt")) if os.path.exists(cache_path) else {}
    todo = [r["question"] for r in rows if r["question"] not in cache]
    print(f"{len(rows)} questions, {len(todo)} to search", flush=True)
    key = firecrawl_key() if todo else None
    with ThreadPoolExecutor(4) as ex:
        for k, (q, res) in enumerate(zip(todo, ex.map(lambda q: search(q, key), todo)), 1):
            if res is not None:
                cache[q] = res
            if k % 50 == 0 or k == len(todo):
                json.dump(cache, gzip.open(cache_path, "wt"))
                print(f"searched {k} of {len(todo)}", flush=True)

    counts, cands = collections.Counter(), []
    for i, r in enumerate(rows):
        docs = [(t, p) for t, md in cache.get(r["question"], []) for p in web_paragraphs(md)]
        if not docs:
            counts["no page text"] += 1
            continue
        top = bm25_top(r["question"], docs, args.paras)
        answers = [a for a in r["answer"] if norm(a)]
        if not any(f" {norm(a)} " in f" {norm(p)} " for a in answers for _, p in top):
            counts["answer in none of the 20 paragraphs"] += 1
            continue
        titles = [f"{t} ({j})" for j, (t, _) in enumerate(top)]
        sents, _ = flatten(titles, [split_sentences(p) for _, p in top])
        if ntok("\n".join(s for _, _, s in sents)) > args.max_tokens:
            counts["too long"] += 1
            continue
        cands.append({"id": f"web_{i}", "q": r["question"], "a": answers, "source": "nq-web", "sents": sents,
                      "gold": []})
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
    print(f"web: {len(items)} items -> {args.out}")
    print(f"filters: {dict(counts)}   reader spend ${reader.total():.4f}")


if __name__ == "__main__":
    main()
