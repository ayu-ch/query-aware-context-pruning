"""Published compressors on the same eval items, as baselines for the picker.

    pip install llmlingua nltk
    python baselines.py --items data/eval_qwen_qwen3-14b.jsonl --tag fixed
    python eval.py --contexts-file eval_results/ctx_provence-t0.1_fixed.json --tag provence-t0.1

Methods:
  provence-t0.1, provence-t0.5  Provence (naver/provence-reranker-debertav3-v1, ICLR 2025, 430M DeBERTa-v3).
      Question-aware sentence pruning, one paragraph at a time. 0.1 is the authors' recommended conservative
      threshold, 0.5 their higher-compression setting. Title kept as the first sentence (Wikipedia mode).
  llmlingua2-r0.07, llmlingua2-r0.33  LLMLingua-2 (microsoft/llmlingua-2-xlm-roberta-large-meetingbank,
      ACL 2024). Question-blind token dropping. Rate 0.07 matches the picker's ~7% of tokens, 0.33 is a common 3x setting.
  recomp-k2, recomp-k4  RECOMP extractive compressor trained on HotpotQA (fangyuan/hotpotqa_extractive_compressor,
      ICLR 2024, 110M Contriever-style BERT). Question and each sentence are embedded separately (mean pooling),
      ranked by dot product, and the top k sentences are kept in document order. Trained on the same dataset as the
      picker, so this is the fairest fight.
  rerank-k3, rerank-k5  A cross-encoder reranker (BAAI/bge-reranker-v2-m3, 568M) scores (question, sentence) pairs
      and keeps the top k sentences in document order: the simple baseline a RAG system already has.

Writes eval_results/ctx_<method>_<tag>.json = {"method", "items", "contexts": {id: text the reader gets}}.
"""
import argparse, json, os
from common import context

HERE = os.path.dirname(os.path.abspath(__file__))


def paragraphs(sents):
    """[(title, [sentence, ...])] in document order."""
    out, last = [], None
    for p, t, s in sents:
        if p != last:
            out.append((t, []))
            last = p
        out[-1][1].append(s)
    return out


def run_provence(items, thresholds):
    from transformers import AutoModel
    model = AutoModel.from_pretrained("naver/provence-reranker-debertav3-v1", trust_remote_code=True).to("cuda").eval()
    res = {t: {} for t in thresholds}
    # All questions in one call per threshold: one question per call left the GPU idle (30 min for 400 items).
    qs = [it["q"] for it in items]
    ctxs = [[f"{t}. " + " ".join(ss) for t, ss in paragraphs(it["sents"])] for it in items]
    for th in thresholds:
        out = model.process(qs, ctxs, threshold=th, always_select_title=True, batch_size=64, enable_warnings=False)
        for it, pruned in zip(items, out["pruned_context"]):
            res[th][it["id"]] = "\n\n".join(p.strip() for p in pruned if p.strip())
    return {f"provence-t{th}": v for th, v in res.items()}


def run_llmlingua2(items, rates):
    from llmlingua import PromptCompressor
    comp = PromptCompressor(model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
                            use_llmlingua2=True, device_map="cuda")
    res = {}
    for r in rates:
        res[f"llmlingua2-r{r}"] = {
            it["id"]: comp.compress_prompt(context(it["sents"], range(len(it["sents"]))), rate=r,
                                           force_tokens=["\n", "?", ".", "!", ","])["compressed_prompt"]
            for it in items}
    return res


def keep_top(items, scores, ks, name):
    """Top k sentences by score, in document order, formatted like the picker's context."""
    out = {f"{name}-k{k}": {} for k in ks}
    for it, sc in zip(items, scores):
        order = sorted(range(len(sc)), key=lambda i: -sc[i])
        for k in ks:
            out[f"{name}-k{k}"][it["id"]] = context(it["sents"], order[:k])
    return out


def run_recomp(items, ks):
    import torch
    from transformers import AutoModel, AutoTokenizer
    name = "fangyuan/hotpotqa_extractive_compressor"
    tok, model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to("cuda").eval()

    def embed(texts):
        out = []
        for i in range(0, len(texts), 64):
            b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            with torch.no_grad():
                h = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append((h * m).sum(1) / m.sum(1))          # Contriever mean pooling
        return torch.cat(out)

    scores = []
    for it in items:
        q = embed([it["q"]])
        s = embed([f"{t}: {x}" for _, t, x in it["sents"]])
        scores.append((s @ q[0]).tolist())
    return keep_top(items, scores, ks, "recomp")


def run_rerank(items, ks):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    name = "BAAI/bge-reranker-v2-m3"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, torch_dtype=torch.float16).to("cuda").eval()
    scores = []
    for it in items:
        pairs = [[it["q"], f"{t}: {x}"] for _, t, x in it["sents"]]
        sc = []
        for i in range(0, len(pairs), 64):
            b = tok(pairs[i:i + 64], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            with torch.no_grad():
                sc += model(**b).logits.view(-1).float().tolist()
        scores.append(sc)
    return keep_top(items, scores, ks, "rerank")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=f"{HERE}/data/eval_qwen_qwen3-14b.jsonl")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--methods", default="provence,llmlingua2,recomp,rerank")
    args = ap.parse_args()
    items = [json.loads(line) for line in open(args.items)][:args.n]
    for it in items:
        it["sents"] = [tuple(s) for s in it["sents"]]
    methods = args.methods.split(",")
    out = {}
    if "provence" in methods:
        out.update(run_provence(items, [0.1, 0.5]))
    if "llmlingua2" in methods:
        out.update(run_llmlingua2(items, [0.07, 0.33]))
    if "recomp" in methods:
        out.update(run_recomp(items, [2, 4]))
    if "rerank" in methods:
        out.update(run_rerank(items, [3, 5]))
    for name, ctxs in out.items():
        path = f"{HERE}/eval_results/ctx_{name}_{args.tag}.json"
        json.dump({"method": name, "items": args.items, "contexts": ctxs}, open(path, "w"), indent=1)
        print(f"{name}: {len(ctxs)} contexts -> {path}")


if __name__ == "__main__":
    main()
