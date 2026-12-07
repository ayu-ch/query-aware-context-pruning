"""Shared by the data builder and the eval, so training and testing see the exact same prompt."""
import functools, re, unicodedata

PICK_PROMPT = """Below are numbered sentences from several documents, and a question.
List the numbers of the sentences someone needs to answer the question. Keep as few as possible, but keep every sentence that is needed. Some questions need two facts from two different documents.
Reply with only the numbers, comma-separated, like: 3, 17

Sentences:
{sents}

Question: {q}
Numbers:"""


def flatten(titles, paragraphs, supporting=None):
    """10 paragraphs -> one numbered list of (paragraph, title, sentence), plus gold numbers."""
    sents, where = [], {}
    for p, (title, ss) in enumerate(zip(titles, paragraphs)):
        for j, s in enumerate(ss):
            if s.strip():
                where[(title, j)] = len(sents)
                sents.append((p, title, s.strip()))
    gold = sorted({where[k] for k in (supporting or []) if k in where})
    return sents, gold


def pick_prompt(sents, question):
    """Each paragraph under a '# Title' header, then its sentences as '[number] text'."""
    lines, last = [], None
    for i, (p, t, s) in enumerate(sents):
        if p != last:
            lines.append(f"\n# {t}")
            last = p
        lines.append(f"[{i}] {s}")
    return PICK_PROMPT.format(sents="\n".join(lines).strip(), q=question)


def parse_pick(text, n):
    """'18, 22' -> [18, 22]. Ignores numbers that don't exist."""
    return sorted({int(x) for x in re.findall(r"\d+", text) if int(x) < n})


def context(sents, keep):
    """Kept sentences grouped under their paragraph title, in document order: what the reader sees."""
    paras = {}
    for i in sorted(keep):
        p, title, s = sents[i]
        paras.setdefault((p, title), []).append(s)
    return "\n\n".join(f"{t}: {' '.join(ss)}" for (_, t), ss in paras.items())


READ_PROMPT = """Answer the question using the documents. Reply with only the answer, a few words, no explanation.

Documents:
{ctx}

Question: {q}
Answer:"""


def norm(s):
    """Lowercase, dashes become spaces, other punctuation is dropped (curly quotes too), drop a/an/the.
    Dashes split words so 'Anabolic-androgenic' matches 'anabolic androgenic' (deleting them glued the words).
    Other punctuation is deleted so 'U.S.' still matches 'US'."""
    s = unicodedata.normalize("NFKC", s.lower())
    s = "".join(" " if unicodedata.category(c) == "Pd" else c for c in s
                if unicodedata.category(c) == "Pd" or not unicodedata.category(c).startswith("P"))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    return 0.0 if common == 0 else 2 * common / (len(p) + len(g))


def right(pred, gold):
    """Looser than the pilot: either answer may contain the other as whole words, or they share most words.
    So 'Reggie Jackson' counts for 'Reginald Martinez "Reggie" Jackson'. gold may be a list of valid answers
    (TriviaQA's aliases): any one counts."""
    if isinstance(gold, list):
        return any(right(pred, g) for g in gold)
    p, g = norm(pred), norm(gold)
    if not p or not g:
        return False
    return f" {g} " in f" {p} " or f" {p} " in f" {g} " or f1(pred, gold) >= 0.6


@functools.cache
def _tokenizer():
    """Qwen3's tokenizer (the reader's), downloaded once from the Hugging Face Hub (~11 MB)."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    return Tokenizer.from_file(hf_hub_download("Qwen/Qwen3-14B", "tokenizer.json"))


def ntok(text):
    """Number of Qwen3 tokens in text."""
    return len(_tokenizer().encode(text).ids)


ABBREV = re.compile(r"(\b[A-Z]|\b(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|Mt|No|vs|Co|Inc|Ltd|Gen|Col|Lt|Sgt|Capt|Rev|Prof))\.$")


def split_sentences(text):
    """Split at . ! ? followed by a space and a capital, digit or quote, but not after 'U.S.' or 'Dr.'."""
    out, start = [], 0
    for m in re.finditer(r"[.!?][\"')\]]?\s+(?=[A-Z0-9\"'(])", text):
        if not ABBREV.search(text[start:m.start() + 1]):
            out.append(text[start:m.end()].strip())
            start = m.end()
    out.append(text[start:].strip())
    return [x for x in out if x]


def musique_row(r):
    """MuSiQue row -> the HotpotQA layout: titles, sentence lists, (title, sentence) labels, type."""
    titles, paras, labels = [], [], set()
    for p in r["paragraphs"]:
        ss = split_sentences(p["paragraph_text"])
        title = f"{p['title']} ({p['idx']})"      # titles repeat in MuSiQue, the index keeps them apart
        titles.append(title); paras.append(ss)
        if p["is_supporting"]:
            labels |= {(title, j) for j in range(len(ss))}
    hops = r["id"].split("__")[0]                  # '2hop', '3hop1', '4hop3', ...
    return titles, paras, labels, hops
