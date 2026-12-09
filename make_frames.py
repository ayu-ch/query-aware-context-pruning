"""FRAMES as a never-trained-on eval set: hard questions over 2 to 15 Wikipedia articles, in the picker's format.

    python make_frames.py                 # -> data/frames.jsonl (about 400 to 600 items)
    python eval.py --items data/frames.jsonl --picks-file ...

FRAMES (google/frames-benchmark, Google 2024) has 824 test questions, each with the Wikipedia articles a person
needs to answer it, and no train split, so no adapter can have trained on it. Questions combine facts from several
articles: multiple constraints, numbers, dates, comparisons.

Whole articles are far too long (often 50,000+ tokens per question), so this builds what a RAG system would see:
  1. take each linked article's plain text from parasail-ai/frames-benchmark-wikipedia (all FRAMES articles, fetched
     in 2024 close to when FRAMES was written), and from the Wikipedia API only for links missing there. Wikipedia
     rate-limits a 2,500-article crawl hard (every request 429 after a few hundred). Cached in data/frames_wiki.json.gz
  2. split it into paragraphs, dropping headings and everything from References / See also / External links on
  3. rank all paragraphs of the question's articles with BM25 against the question and keep the top 20
  4. split those paragraphs into sentences (common.split_sentences), as for MuSiQue
  5. drop questions the reader answers right with no documents (same blind filter as make_eval.py)
There are no sentence labels, so the items' "gold" is empty: in eval.py the "labeled sentences" row is then the
reader with no documents, and only "full documents" (the 20 retrieved paragraphs) vs the picks is meaningful.
Retrieval can miss a needed paragraph, which caps both rows: FRAMES scores are low for every method.
"""
import argparse, ast, collections, gzip, json, math, os, re, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from api import OPENROUTER, Chat, openrouter_key
from common import flatten, norm, ntok, right, split_sentences

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = "https://datasets-server.huggingface.co/rows?dataset=google/frames-benchmark&config=default&split=test&offset={off}&length=100"
ARTICLES = ("https://datasets-server.huggingface.co/rows?dataset=parasail-ai/frames-benchmark-wikipedia"
            "&config=default&split=train&offset={off}&length=20")      # 20 rows a page keeps every text untruncated
WIKI = "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&format=json&titles={t}"
UA = {"User-Agent": "halo-compressor-eval/0.1 (research script)"}
STOP_SECTIONS = ("references", "see also", "external links", "further reading", "notes", "bibliography",
                 "sources", "citations", "footnotes")
BLIND_PROMPT = """Answer the question. Reply with only the answer, a few words, no explanation. If you are not sure, give your best guess.

Question: {q}
Answer:"""
WORD = re.compile(r"\w+")


def links_of(r):
    """wiki_links is a Python-style list in a string; titles can hold apostrophes, so no json.loads."""
    v = r["wiki_links"]
    return [l for l in (v if isinstance(v, list) else ast.literal_eval(v)) if "/wiki/" in l]


def get(url, tries=8):
    """JSON from url. Wikipedia answers bursts with 429, so back off longer on that. None after the last try."""
    for attempt in range(tries):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60))
        except urllib.error.HTTPError as e:
            time.sleep(10 * (attempt + 1) if e.code == 429 else 2 ** attempt)
        except Exception:
            time.sleep(2 ** attempt)
    return None


def paragraphs(text):
    """Article plain text -> paragraphs, without headings and without everything from References / See also on.
    The Wikipedia API marks headings with '==', the Hugging Face copy has them as bare short lines: handle both."""
    paras = []
    for line in text.split("\n"):
        line = line.strip()
        if line.strip("= ").lower() in STOP_SECTIONS:
            break
        if not line.startswith("==") and len(line) >= 40:
            paras.append(line)
    return paras


def hf_articles():
    """{FRAMES link: (title, [paragraph, ...])} for every article in parasail-ai/frames-benchmark-wikipedia."""
    out, off = {}, 0
    while True:
        page = get(ARTICLES.format(off=off))
        rows = page["rows"] if page else []
        for r in rows:
            r = r["row"]
            if r["text"]:
                res = (urllib.parse.unquote(r["title"]).replace("_", " "), paragraphs(r["text"]))
                for l in {r["link"], *r["original_link"]}:
                    out[l] = res
        if len(rows) < 20:
            return out
        off += 20


def article(link):
    """Wikipedia link -> (title, [paragraph, ...]) from the Wikipedia API, or None if it keeps failing."""
    t = urllib.parse.unquote(link.split("/wiki/", 1)[1].split("#")[0])
    d = get(WIKI.format(t=urllib.parse.quote(t)), tries=4)     # only a few links: do not wait long on 429s
    if not d:
        return None                                    # still failing after all retries: leave it out
    page = next(iter(d["query"]["pages"].values()))
    return page.get("title", t.replace("_", " ")), paragraphs(page.get("extract", ""))


def bm25_top(question, docs, k=20, k1=1.2, b=0.75):
    """docs: [(title, paragraph)] -> the k best by BM25 against the question (title words count too)."""
    toks = [WORD.findall(f"{t} {p}".lower()) for t, p in docs]
    avg = sum(map(len, toks)) / max(len(toks), 1)
    df = collections.Counter(w for tk in toks for w in set(tk))
    q = set(WORD.findall(question.lower()))
    scores = []
    for tk in toks:
        tf = collections.Counter(tk)
        s = sum(math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5)) * tf[w] * (k1 + 1)
                / (tf[w] + k1 * (1 - b + b * len(tk) / avg)) for w in q if w in tf)
        scores.append(s)
    order = sorted(range(len(docs)), key=lambda i: -scores[i])[:k]
    return [docs[i] for i in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paras", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--reader", default="qwen/qwen3-14b")
    ap.add_argument("--out", default=f"{HERE}/data/frames.jsonl")
    args = ap.parse_args()

    rows = [r["row"] for off in range(0, 900, 100) for r in get(ROWS.format(off=off))["rows"]]
    cache_path = f"{HERE}/data/frames_wiki.json.gz"
    cache = json.load(gzip.open(cache_path, "rt")) if os.path.exists(cache_path) else {}
    wanted = {l for r in rows for l in links_of(r)}
    if wanted - set(cache):
        cache.update({l: v for l, v in hf_articles().items() if l in wanted})
        json.dump(cache, gzip.open(cache_path, "wt"))
    links = sorted(wanted - set(cache))
    print(f"{len(rows)} questions, {len(links)} articles to fetch", flush=True)
    failed = 0
    with ThreadPoolExecutor(2) as ex:
        for k, (link, res) in enumerate(zip(links, ex.map(article, links)), 1):
            if res is None:
                failed += 1
            else:
                cache[link] = res
            if k % 200 == 0 or k == len(links):          # save as we go, so a crash keeps what was fetched
                json.dump(cache, gzip.open(cache_path, "wt"))
                print(f"fetched {k} of {len(links)} articles ({failed} failed)", flush=True)

    counts, cands = collections.Counter(), []
    for r in rows:
        links = [l for l in links_of(r) if l in cache]
        docs = [(cache[l][0], p) for l in links for p in cache[l][1]]
        if not docs:
            counts["no article text"] += 1
            continue
        top = bm25_top(r["Prompt"], docs, args.paras)
        titles = [f"{t} ({i})" for i, (t, _) in enumerate(top)]          # one heading per paragraph
        sents, _ = flatten(titles, [split_sentences(p) for _, p in top])
        if ntok("\n".join(s for _, _, s in sents)) > args.max_tokens:
            counts["too long"] += 1
            continue
        cands.append({"id": f"frames_{r['Unnamed: 0']}", "q": r["Prompt"], "a": r["Answer"], "source": "frames",
                      "type": r["reasoning_types"], "sents": sents, "gold": []})
    counts["candidates"] = len(cands)

    reader = Chat(f"{HERE}/data/cache_eval_reader.json", budget=0.10, url=OPENROUTER, key=openrouter_key())
    with ThreadPoolExecutor(16) as ex:
        blind = list(ex.map(lambda it: reader(args.reader, BLIND_PROMPT.format(q=it["q"]), 32), cands))
    reader.save()
    items = [it for it, p in zip(cands, blind) if not right(p, it["a"])]
    counts["reader knew it without documents"] = len(cands) - len(items)
    with open(args.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"frames: {len(items)} items -> {args.out}")
    print(f"filters: {dict(counts)}   reader spend ${reader.total():.4f}")


if __name__ == "__main__":
    main()
