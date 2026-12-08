"""Speed: is picker + reader faster than the reader on full documents? Same GPU, one model at a time.

    python speed.py picker --adapter adapters/v3        # time the picker on every set
    python speed.py reader                              # time the reader on full documents and on the v3 picks
    python speed.py report                              # combine into eval_results/speed.json and a table

Two measurements per set (10, 30 and 50 paragraphs):
  latency     one question at a time (batch 1), median wall time over --n-latency questions: what one user waits
  throughput  all 400 questions at once: questions per second, what a busy server gets

The reader is Qwen/Qwen3-14B-AWQ (4-bit, fits a 16 GB GPU). The accuracy numbers elsewhere use the full-precision
Qwen3-14B on OpenRouter. For timing only, the 4-bit model reads the same inputs and writes about as many tokens.
Thinking is off everywhere. Greedy decoding. The picker writes at most 40 tokens, the reader at most 32.
"""
import argparse, json, os, statistics, time
from common import READ_PROMPT, context, parse_pick, pick_prompt

HERE = os.path.dirname(os.path.abspath(__file__))
PICKER = "Qwen/Qwen3-1.7B"
READER = "Qwen/Qwen3-14B-AWQ"
SETS = {"10 paragraphs": ("data/eval_qwen_qwen3-14b.jsonl", "eval_results/picks_fixed_v3.json"),
        "30 paragraphs": ("data/long_p30.jsonl", "eval_results/picks_long_p30_v3.json"),
        "50 paragraphs": ("data/long_p50.jsonl", "eval_results/picks_long_p50_v3.json")}


def load(path, n=400):
    items = [json.loads(line) for line in open(f"{HERE}/{path}")][:n]
    for it in items:
        it["sents"] = [tuple(s) for s in it["sents"]]
    return items


def timed(llm, prompts, params, lora=None, n_latency=50):
    """(median seconds for one request alone, questions per second for all at once, mean output tokens)."""
    chat = lambda ps: llm.chat([[{"role": "user", "content": p}] for p in ps], params, lora_request=lora,
                               chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    chat(prompts[:4])                                       # warm-up (CUDA graphs, caches)
    one = []
    for p in prompts[:n_latency]:
        t = time.perf_counter()
        chat([p])
        one.append(time.perf_counter() - t)
    t = time.perf_counter()
    outs = chat(prompts)
    total = time.perf_counter() - t
    out_toks = statistics.mean(len(o.outputs[0].token_ids) for o in outs)
    return statistics.median(one), len(prompts) / total, out_toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["picker", "reader", "report"])
    ap.add_argument("--adapter", default="adapters/v3")
    ap.add_argument("--n-latency", type=int, default=50)
    args = ap.parse_args()
    out_path = f"{HERE}/eval_results/speed_{args.stage}.json"
    if args.stage == "report":
        return report()
    from vllm import LLM, SamplingParams
    res = {}
    if args.stage == "picker":
        from vllm.lora.request import LoRARequest
        llm = LLM(model=PICKER, max_model_len=16384, enable_lora=True, max_lora_rank=32,
                  gpu_memory_utilization=0.85, seed=0)
        lora = LoRARequest("picker", 1, args.adapter)
        for name, (items_path, _) in SETS.items():
            prompts = [pick_prompt(it["sents"], it["q"]) for it in load(items_path)]
            res[name] = timed(llm, prompts, SamplingParams(temperature=0, max_tokens=40), lora, args.n_latency)
            print(name, "picker: latency %.3fs, %.1f questions/s, %.1f output tokens" % res[name], flush=True)
    else:
        # 16 GB card: at 0.85 the KV cache (1.34 GiB) was smaller than one 12k-token request (1.88 GiB), and at 0.93
        # a later allocation outside vLLM failed. 0.90 with 11,776 tokens (longest prompt about 10,800) fits both.
        llm = LLM(model=READER, max_model_len=11776, gpu_memory_utilization=0.90, seed=0)
        params = SamplingParams(temperature=0, max_tokens=32)
        for name, (items_path, picks_path) in SETS.items():
            items = load(items_path)
            replies = json.load(open(f"{HERE}/{picks_path}"))["replies"]
            full = [READ_PROMPT.format(ctx=context(it["sents"], range(len(it["sents"]))), q=it["q"]) for it in items]
            picked = [READ_PROMPT.format(ctx=context(it["sents"], parse_pick(replies[it["id"]], len(it["sents"]))),
                                         q=it["q"]) for it in items]
            res[name] = {"full": timed(llm, full, params, None, args.n_latency),
                         "picked": timed(llm, picked, params, None, args.n_latency)}
            for k, v in res[name].items():
                print(name, f"reader on {k}: latency %.3fs, %.1f questions/s, %.1f output tokens" % v, flush=True)
    json.dump(res, open(out_path, "w"), indent=1)


def report():
    p = json.load(open(f"{HERE}/eval_results/speed_picker.json"))
    r = json.load(open(f"{HERE}/eval_results/speed_reader.json"))
    rows = {}
    print("| documents | full: latency | picker + reader: latency | speed-up | full: questions/s | picker + reader: questions/s | speed-up |")
    print("|---|---|---|---|---|---|---|")
    for name in SETS:
        lf, tf = r[name]["full"][0], r[name]["full"][1]
        lp = p[name][0] + r[name]["picked"][0]
        tp = 1 / (1 / p[name][1] + 1 / r[name]["picked"][1])      # one GPU does both stages in turn
        rows[name] = {"latency_full_s": lf, "latency_pipeline_s": lp, "throughput_full_qps": tf, "throughput_pipeline_qps": tp}
        print(f"| {name} | {lf * 1000:.0f} ms | {lp * 1000:.0f} ms | {lf / lp:.1f}x | {tf:.1f} | {tp:.1f} | {tp / tf:.1f}x |")
    json.dump(rows, open(f"{HERE}/eval_results/speed.json", "w"), indent=1)


if __name__ == "__main__":
    main()
