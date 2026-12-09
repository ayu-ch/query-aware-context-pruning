# Sentence picker: a 1.7B model that decides what a big model needs to read

A small model (Qwen3-1.7B with a LoRA adapter, trained with Halo) reads a question and a set of numbered
sentences from several documents, and replies with only the sentence numbers needed to answer it, e.g. `18, 22`.
A script copies those sentences, and a big reader model (Qwen3-14B) answers from them instead of from the full documents.

The current best adapter is **v4b** (Dec 9). With its picks, the Qwen3-14B reader is **more accurate than with the
full documents** on five of seven test sets, while it reads about 100 tokens instead of 1,400 to 7,000:

| test set (400 questions each, FRAMES 732) | full documents | v4b picks | picks − full (95% CI) | reader tokens | compute saving |
|---|---|---|---|---|---|
| HotpotQA, fixed eval | 73.5% | **80.0%** | **+6.5** (+2.5 .. +10.5) | 96 vs 1,395 | 4.5x |
| HotpotQA, fresh dev questions | 72.8% | **76.0%** | +3.2 (−0.5 .. +7.5) | 100 vs 1,405 | 4.5x |
| 2WikiMultihopQA, fresh dev questions | 53.8% | **70.5%** | **+16.8** (+11.5 .. +21.8) | 103 vs 1,007 | |
| 30 paragraphs per question | 68.2% | **76.5%** | **+8.3** (+4.0 .. +12.8) | 99 vs 4,183 | 6.4x |
| 50 paragraphs per question | 67.0% | **73.8%** | **+6.8** (+2.5 .. +11.2) | 97 vs 7,035 | 7.0x |
| MuSiQue (never trained on, 2 to 4 steps) | 42.5% | 35.2% | −7.3 (−12.8 .. −2.5) | 120 vs 2,556 | 5.4x |
| FRAMES (never trained on, 2 to 15 Wikipedia articles, top 20 paragraphs) | 37.2% | 26.8% | −10.4 (−13.4 .. −7.2) | 146 vs 2,746 | 5.1x |

- The compute saving counts the picker's own work (prefill FLOPs of 1.7B over the full input plus 14B over the picks).
- Against four published compressors and rerankers (Provence, LLMLingua-2, RECOMP, bge-reranker) the picker is first on
  five of six sets. The strongest, a reranker keeping 5 sentences, uses twice the tokens and is 4 to 9 points behind
  on HotpotQA, but 10.5 points ahead on MuSiQue (see [Against published compressors](#against-published-compressors)).
- The picks carry over to readers the picker never trained with: Llama 3.1 8B +6.0, Gemma 3 27B +3.0, Mistral Small
  24B +1.0, and even Qwen3-235B and Llama 3.3 70B stay level with full documents (+1.5, +0.7).
- End to end on one RTX 5070 Ti, picker plus reader answers 2.2x (10 paragraphs) to 4.3x (50 paragraphs) faster
  than the reader on full documents, and serves 4.6x to 5.4x more questions per second.
- General skills: no drop (IFEval +2.0, MMLU +4.0, GSM8K +0.3, BFCL 0.0 against the base model).
- The open weakness is questions that need many facts: MuSiQue's 3- and 4-step questions and FRAMES. v4b keeps about
  3 sentences whatever the question needs.
  v5 adds MuSiQue training rows for this (see [Status and next steps](#status-and-next-steps)).

How it got here: v1 (HotpotQA only) gained +6.2 but broke general skills (tool calls −52.5, math −14.3). v3 mixed in
1,000 of the base model's own answers to everyday prompts and fixed that, but fell 5.8 points behind full documents
at 50 paragraphs. v4b added 10,000 new HotpotQA, 10,000 2WikiMultihopQA and 4,000 long-input rows, all checked by the
reader. See [v4b](#v4b-the-current-best) for details and the sections below it for v1 to v3.

Status: being prepared for the Halo competition (post-training track `ft-hf`). See
[Status and next steps](#status-and-next-steps).

---

## Why

Long contexts are the expensive part of retrieval-augmented generation (RAG). A search step returns ten
passages, and the big model pays to read all of them although the answer usually sits in two or three sentences.
Reading costs grow with every token, and distractor passages also make the answer worse.

The picker sits between search and the big model:

```
question + 10 retrieved passages  ──>  1.7B picker  ──>  "18, 22"  ──>  copy sentences 18 and 22  ──>  14B reader  ──>  answer
            (~1,650 tokens)              (cheap)        (a few tokens)        (~100 tokens)                (expensive)
```

Three properties follow from the design:

- **It cannot invent text.** The picker only outputs numbers. A script copies the original sentences, so the
  reader sees exact source text, never a paraphrase.
- **Little decoding.** The picker writes about 6 tokens. Compressors that rewrite the text pay for long,
  slow generation on every request.
- **Less leaves the machine.** With the picker running locally, only the kept sentences (about 7% of the
  document tokens) reach a hosted reader. Everything else stays local.

The picker reads the question. Question-blind compressors (LLMLingua-2) cannot know which of ten passages
matter. On our eval the picker keeps exactly the needed paragraphs for 89% of bridge questions and 96% of
comparison questions. A question-blind guess that follows title links gets 44% and 0%.

## Results

### v4b: the current best

**Data** (`build_v4.py`, 43,450 rows): v3's rows (18,460 HotpotQA + 1,000 rehearsal) plus 9,994 new HotpotQA and
9,996 2WikiMultihopQA train questions and 4,000 long-input rows (30 or 50 paragraphs, built from those new questions
with paragraphs from other training questions). Every new question passed the reader check first: the local Qwen3-14B-AWQ
answers it right from its labeled sentences alone (HotpotQA 91.9%, 2Wiki 92.9% kept, $0 on our own GPU).

**Training** (`modal_train.py --max-length 16384`): the same LoRA recipe as v3, 1,087 steps of 65,536 packed tokens,
38 minutes on one H100 (about $2.90). Eval loss 0.116 (step 300) -> 0.088 (end).

**MuSiQue by number of steps** (the one set where v4b loses):

| steps | questions | full documents | v4b picks | sentences kept |
|---|---|---|---|---|
| 2 | 193 | 49.7% | 49.2% | 2.6 |
| 3 | 143 | 37.8% | 23.8% | 2.6 |
| 4 | 64 | 31.2% | 18.8% | 2.9 |

The picker is level on 2-step questions and loses on longer chains because it keeps about the same number of
sentences for every question. Its training questions (HotpotQA, 2Wiki) almost all need two facts. It touches every
supporting paragraph in only 23% of MuSiQue questions.

**Other readers** (fixed eval, same v4b picks, none of these readers were used in training):

| reader | full documents | v4b picks | picks − full (95% CI) | best possible (labeled) |
|---|---|---|---|---|
| Qwen3-14B (training reader) | 73.5% | 80.0% | +6.5 (+2.5 .. +10.5) | 86.8% |
| Llama 3.1 8B | 69.2% | 75.2% | +6.0 (+2.0 .. +10.2) | 82.5% |
| Gemma 3 27B | 74.5% | 77.5% | +3.0 (−0.5 .. +6.8) | 83.8% |
| Mistral Small 3.2 24B | 78.2% | 79.2% | +1.0 (−2.5 .. +4.8) | 87.5% |
| Llama 3.3 70B | 78.5% | 79.2% | +0.7 (−2.8 .. +4.2) | 86.2% |
| Qwen3-235B-A22B | 78.0% | 79.5% | +1.5 (−2.0 .. +5.0) | 84.8% |
| Qwen3-235B-A22B, 50 paragraphs | 76.0% | 74.8% | −1.2 (−5.2 .. +2.8) | 84.8% |

Weaker readers gain the most: distractor text hurts them more. Strong readers stay level, so for them the picker is
a pure cost cut: the reader reads about 100 tokens instead of 1,400 (or 7,000).

**Speed** (`speed.py`, one RTX 5070 Ti, picker Qwen3-1.7B + v3 adapter in bf16, reader Qwen3-14B-AWQ, vLLM):

| documents | full: latency | picker + reader: latency | speed-up | full: questions/s | picker + reader: questions/s | speed-up |
|---|---|---|---|---|---|---|
| 10 paragraphs | 519 ms | 240 ms | 2.2x | 2.1 | 9.4 | 4.6x |
| 30 paragraphs | 1,511 ms | 419 ms | 3.6x | 0.7 | 3.6 | 5.4x |
| 50 paragraphs | 2,682 ms | 629 ms | 4.3x | 0.4 | 2.0 | 5.4x |

Latency is the median of 50 single questions, batch 1. Questions per second sends all 400 at once and counts the
two stages back to back (throughput 1 / (1/picker + 1/reader)), so a server that runs them side by side does better.
The picker writes 8 to 13 tokens. At 10 paragraphs about half the latency is the picker.

### Fixed eval: 400 HotpotQA dev questions, reader Qwen3-14B (thinking off)

| what the reader gets | right | context tokens | needed sentences kept | all needed kept |
|---|---|---|---|---|
| full documents (10 paragraphs) | 73.5% | 1,395 | 100% | 100% |
| human-labeled sentences (best possible pick) | 86.8% | 101 | 100% | 100% |
| untrained Qwen3-1.7B picks | 54.0% | 146 | 45% | 14% |
| **trained picker (v1, this repo)** | **79.8%** | **97** | 81% | 59% |

- Trained picker minus full documents: **+6.2 points, 95% CI +2.5 to +10.0** (paired bootstrap over questions).
- Per question: 276 right both ways, 43 right only with the picks, 18 right only with full documents, 63 wrong both ways.
- Rerun on a different machine and vLLM version (RTX 5070 Ti, vLLM 0.31.0, versus an L4 on Modal with vLLM 0.34.0):
  386 of 400 picks identical, 80.2% right (+6.8 points). Untrained model 53.2%. The result holds across setups.
- Training checkpoints (same eval, for information only, the final one is the one we report):
  step 100: 73.0%, step 200: 78.8%, step 300: 81.0%, step 397 (final): 79.8%.

Why can fewer sentences beat the full documents? HotpotQA's ten paragraphs include eight distractors chosen to
look relevant. The reader gets confused by them. With only the needed sentences it answers better. The labeled
sentences row (86.8%) shows how much room is left.

### Fresh items: questions nobody has seen

`make_eval.py` builds new eval sets with the same filters. Results with seed 1, 400 questions each:

| set | full documents | labeled sentences | untrained 1.7B | **trained picker** | picker − full (95% CI) | picker − untrained | compute saving |
|---|---|---|---|---|---|---|---|
| fixed eval (HotpotQA dev) | 73.5% | 86.8% | 54.0% | **79.8%** | +6.2 (+2.5 .. +10.0) | +25.8 | 4.5x |
| fresh HotpotQA (unseen dev rows) | 72.8% | 84.0% | 50.7% | **74.5%** | +1.7 (−2.2 .. +6.0) | +23.8 | 4.5x |
| fresh 2WikiMultihopQA (never trained on) | 53.8% | 77.8% | 36.0% | **56.5%** | +2.7 (−2.8 .. +8.0) | +20.5 | 3.9x |

The adapters trained with rehearsal data (see [General skills](#general-skills)) on the same three sets, picker minus
full documents in brackets (95% CI):

| adapter | rehearsal rows | fixed eval | fresh HotpotQA | fresh 2Wiki | general check |
|---|---|---|---|---|---|
| v1 | 0 | 79.8% (+6.2, +2.5 .. +10.0) | 74.5% (+1.7) | 56.5% (+2.7) | fails |
| **v3** | **1,000** | **77.2% (+3.7, −0.2 .. +8.0)** | **72.8% (0.0, −4.0 .. +4.2)** | **53.8% (0.0, −5.5 .. +5.5)** | **passes** |
| v2, step 300 of 426 | 4,000 | 75.8% (+2.2) | 71.0% (−1.8) | 50.7% (−3.0) | passes |
| v2, full run | 4,000 | 73.8% (+0.3) | 69.8% (−3.0) | 51.5% (−2.2) | passes |

v3 matches full documents on every set while reading 14x fewer tokens (4.4x less compute), and it is 19 to 23
points above the untrained model. More rehearsal rows cost picking accuracy, and finishing the 4,000-row run did not
help (the extra steps were mostly rehearsal tokens).

### Other readers

The picker was trained and filtered with Qwen3-14B as the reader. Do its picks help other models too? Same 400
fixed questions, same picks (v2 step 300), four readers from four model families:

| reader | full documents | picks | picks − full (95% CI) |
|---|---|---|---|
| Qwen3-14B (the training reader) | 73.5% | 75.8% | +2.2 (−2.2 .. +7.0) |
| Llama 3.1 8B | 69.2% | 72.0% | +2.7 (−1.8 .. +7.8) |
| Mistral Small 3.2 24B | 78.2% | 77.2% | −1.0 (−4.8 .. +2.8) |
| Gemma 3 27B | 74.5% | 70.5% | −4.0 (−8.2 .. +0.2) |

The picks carry over: every reader is within noise of its full-documents score with 14x fewer tokens, so the picker
does not need retraining per reader. The smallest reader gains the most, the Gemma reader is the weakest case.
(`eval.py --reader <model> --items data/eval_qwen_qwen3-14b.jsonl`: the same questions for every reader.)

What this shows:
- Against the untrained model the gain is large everywhere (+20 to +26 points), also on a dataset with other
  question templates that the picker never saw.
- Against full documents the picker is at least as accurate on every set. It is clearly better on the fixed set
  and level within noise on the two fresh sets. The safe claim is **the same accuracy as full documents for
  about 4x less compute**, not higher accuracy.
- On 2Wiki the picker keeps 71% of the needed sentences (81% on HotpotQA) and the labeled row is 21 points
  higher, so out-of-distribution recall is the main room for improvement.

### Longer documents

`make_long.py` gives the same 400 fixed questions 30 or 50 paragraphs instead of 10, adding real paragraphs from
other questions (shuffled, needed sentences renumbered). Picks with `gpu_picks.py --max-model-len 16384`.

| paragraphs (document tokens) | full documents | labeled | untrained 1.7B | v2 full | **v3** | v3 − full (95% CI) | compute saving |
|---|---|---|---|---|---|---|---|
| 10 (1,395) | 73.5% | 86.8% | 54.0% | 73.8% | **77.2%** | +3.7 (−0.2 .. +8.0) | 4.4x |
| 30 (4,183) | 68.2% | 86.0% | 42.0% | 61.8% | **68.8%** | +0.5 (−4.5 .. +5.5) | 6.4x |
| 50 (7,035) | 67.0% | 86.2% | 38.0% | 56.0% | **61.3%** | −5.8 (−10.8 .. −1.0) | 6.9x |

- More distractors hurt the full-documents reader (73.5% to 67.0%), while the labeled sentences stay at 86%.
  So a perfect picker would gain more the longer the documents get.
- The compute saving grows with length, as expected (4.4x to 6.9x).
- But v3 was trained only on 10-paragraph inputs (under 3,500 tokens). Its recall of needed sentences falls
  from 78% to 68% and 64%, and at 50 paragraphs it is clearly below full documents. Training on long inputs is the fix.

### Does the picker use the question?

Same fixed eval, same trained picker, question blanked out of its prompt (the reader still gets the question):

| picker input | right | needed sentences kept |
|---|---|---|
| sentences + question | 79.8% | 81% |
| sentences only | 49.8% | 51% |

Without the question it falls 30 points, below the untrained model with the question. The picks depend on the question,
not on a fixed habit such as "keep the first sentence of each paragraph".

### Against published compressors

All six test sets, the same Qwen3-14B reader, and the same documents and question for every method. The settings
were chosen to land near the picker's token budget and near each method's own defaults.

| method | what it does | size |
|---|---|---|
| Provence (ICLR 2025) | DeBERTa-v3 sentence pruner that reads the question, keeps sentences above a threshold (0.1 or 0.5) | 430M |
| LLMLingua-2 (Findings of ACL 2024) | XLM-RoBERTa token dropper that does not see the question, keeps 33% or 7% of the tokens | 560M |
| RECOMP extractive (ICLR 2024) | Contriever sentence scorer trained on HotpotQA, keeps the top 2 or 4 sentences | 110M |
| bge-reranker-v2-m3 (BAAI 2024) | cross-encoder reranker, scores every sentence against the question, keeps the top 3 or 5 | 568M |

Right answers (%), 400 questions per set. Tokens are the context the reader gets.

| method | tokens, fixed set | tokens, 50 paragraphs | HotpotQA fixed | HotpotQA fresh | 2Wiki | 30 paragraphs | 50 paragraphs | MuSiQue |
|---|---|---|---|---|---|---|---|---|
| full documents | 1,395 | 7,035 | 73.5 | 72.8 | 53.8 | 68.2 | 67.0 | 42.5 |
| **picker v4b** | **96** | **97** | **80.0** | **76.0** | **70.5** | **76.5** | **73.8** | 35.2 |
| reranker, top 5 | 203 | 203 | 71.2 | 69.2 | 44.2 | 69.8 | 69.5 | **45.8** |
| reranker, top 3 | 124 | 124 | 66.8 | 59.5 | 31.8 | 65.2 | 65.5 | 39.8 |
| Provence 0.1 | 180 | 192 | 70.2 | 68.0 | 42.0 | 68.8 | 69.2 | 37.0 |
| Provence 0.5 | 87 | 88 | 56.5 | 57.0 | 25.8 | 56.8 | 55.8 | 29.2 |
| RECOMP, top 4 | 161 | 161 | 63.5 | 59.0 | 43.0 | 62.5 | 63.2 | 33.2 |
| RECOMP, top 2 | 83 | 83 | 56.0 | 54.0 | 28.5 | 56.5 | 55.2 | 27.0 |
| LLMLingua-2, 33% | 516 | 2,586 | 54.5 | 52.0 | 34.8 | 51.0 | 44.8 | 30.0 |
| LLMLingua-2, 7% | 93 | 461 | 12.2 | 14.2 | 11.8 | 12.0 | 8.5 | 6.8 |

The strongest competitor is the plain reranker keeping 5 sentences. The picker against it, question by question:

| test set | picker v4b − reranker top 5 (95% CI) |
|---|---|
| HotpotQA, fixed eval | **+8.8** (+5.0 .. +13.0) |
| HotpotQA, fresh dev questions | **+6.8** (+2.5 .. +11.2) |
| 2WikiMultihopQA, fresh dev questions | **+26.2** (+21.0 .. +31.5) |
| 30 paragraphs per question | **+6.8** (+2.5 .. +11.2) |
| 50 paragraphs per question | +4.2 (−0.2 .. +8.5) |
| MuSiQue | **−10.5** (−15.8 .. −4.5) |

- On the four HotpotQA sets the picker leads the reranker by 4 to 9 points with half its tokens. The lead is clear
  on three of them, and at 50 paragraphs the interval just touches zero.
- RECOMP was trained on HotpotQA, so those sets are its home ground too, and the picker is still 11 to 17 points
  ahead of its better setting (top 4).
- At the picker's own budget (about 90 tokens) the gap is 20 points or more: Provence 0.5, RECOMP top 2 and
  LLMLingua-2 7% get 56.5%, 56.0% and 12.2% on the fixed set, against 80.0%.
- 2Wiki: the picker trained on other 2Wiki train questions and the other methods did not, so part of the 26 points
  is home advantage.
- MuSiQue: the picker loses to the reranker (top 5 and top 3) and to Provence 0.1. The reranker keeps 5 sentences
  where the picker keeps about 2.6, and MuSiQue's 3- and 4-step questions need more. v5 trains on exactly this.
- With 30 and 50 paragraphs, even the reranker and Provence 0.1 are level with or slightly above full documents
  (+0.5 to +2.5, not significant). Long inputs full of distractors hurt the reader, so any focused method gains there.
- LLMLingua-2 does not see the question, so it cannot tell the needed paragraphs from the distractors. At 7% of the
  tokens it keeps a little of everything, and the answer is usually lost.
- The competitors are smaller models (110M to 568M against 1.7B), so they cost less to run. The compute saving in the
  tables above counts the picker's own cost.
  Code: `baselines.py` writes the contexts, and `eval.py --contexts-file` scores them.

### General skills

Halo judging reruns general benchmarks on the submitted adapter, and a large drop disqualifies. `general_check.py`
runs four of them on the base model and with the adapter. Thinking is off and decoding is greedy. The prompts
are the same for both.

| task | n | base Qwen3-1.7B | v1 | v1 − base (95% CI) |
|---|---|---|---|---|
| instruction following (IFEval, strict prompt-level) | 300 | 68.0% | 58.7% | −9.3 (−14.7 .. −4.0) |
| general knowledge (MMLU, letter answer) | 400 | 47.0% | 51.5% | +4.5 (−0.2 .. +9.0) |
| math (GSM8K, final number) | 300 | 84.0% | 69.7% | −14.3 (−19.7 .. −9.0) |
| tool use (BFCL v3 simple, `<tool_call>` JSON) | 200 | 90.0% | 37.5% | −52.5 (−59.5 .. −45.0) |

**v1 fails this check.** It was trained only on replies like `18, 22`, and that habit leaked everywhere.
It writes tool calls as bare JSON without the `<tool_call>` tags, cuts math reasoning short, and drops format rules.
(The MMLU gain is the same habit: the base model sometimes starts with words instead of the letter, while the
adapter answers with the letter at once.)

**Quick fix tested: scale the adapter down.** vLLM multiplies the LoRA update by alpha / r, so lowering
`lora_alpha` in `adapter_config.json` weakens the adapter without retraining. Picker accuracy on the fixed eval and
the change on each general task (base model rerun in the same batch, so its numbers differ slightly from the table above):

| adapter strength | picker right | IFEval | MMLU | GSM8K | BFCL simple |
|---|---|---|---|---|---|
| 1.0 (v1 as trained) | 79.8% | −9.3 | +4.5 | −14.3 | −52.5 |
| 0.75 | 77.5% | −5.3 (−10.0 .. −1.0) | +7.5 | −3.3 | −6.5 (−11.5 .. −1.5) |
| 0.5 | 73.2% | −2.3 (−6.0 .. +1.7) | +6.0 | −1.7 (−5.7 .. +2.7) | −1.0 (−5.0 .. +3.0) |
| 0.25 | 65.8% | 0.0 | +3.5 | −2.7 | +1.0 |

At 0.5 no task drops beyond noise, but the picker falls to the full-documents level (73.2% vs 73.5%). It still uses 15x
fewer tokens and 4.5x less compute, but the accuracy gain is gone. Scaling is also a manual step after the Halo
recipe, which a retrain by the judges would not include.

**The real fix (v2): rehearsal data.** `build_general.py` asks the *base* model 4,000 everyday prompts and
keeps its own answers. Those rows are mixed into the picker data, so the adapter learns "answer as before" for
anything that is not a picking prompt (self-distillation, as in SDFT, Yang et al., ACL 2024). Sources: chat
(UltraChat 200k), instruction following with format rules (Tulu 3 persona IF), math (GSM8K *train*, only answers
with the right final number), and tool calls (ToolACE, only replies whose every `<tool_call>` is valid JSON naming a
listed function). None of them is a set the check above tests on. A test confirmed that Halo's training template and the
template vLLM serves render tool prompts identically (20 of 20 ToolACE rows).
A 13-word overlap check against the IFEval, BFCL and GSM8K test prompts dropped 1 of the 4,000 rows.

v2 result (checkpoint 300 of 426: the first run stopped there when the Modal client lost its login, see `modal_train.py`):

| task | base (rerun alongside) | v2 step 300 | v2 − base (95% CI) | v1 − base, for comparison |
|---|---|---|---|---|
| IFEval | 66.7% | 68.7% | +2.0 (−1.7 .. +5.7) | −9.3 |
| MMLU | 47.2% | 50.0% | +2.8 (+0.2 .. +5.2) | +4.5 |
| GSM8K | 83.7% | 84.0% | +0.3 (−3.0 .. +3.7) | −14.3 |
| BFCL simple | 90.0% | 90.5% | +0.5 (−1.5 .. +3.0) | −52.5 |

The drift is gone. The price is picking accuracy: 75.8% on the fixed set (v1 79.8%), and the share of needed
sentences kept fell from 81% to 76%. The likely cause is the loss balance: training averages the loss over all
answer tokens, and the rehearsal answers hold 1,348,652 of them against 122,666 for the picks (92% versus 8%).
So the picking signal was about 12x weaker than in v1. Halo has no per-row loss weighting for SFT, so the fix is
fewer rehearsal rows.

v3 and the full v2 run (both trained with `modal run --detach`, Dec 9) settle it:

| task | v2 full (4,000 rows) − base | v3 (1,000 rows, 250 per source) − base |
|---|---|---|
| IFEval | +3.0 (−0.3 .. +6.7) | 0.0 (−3.3 .. +3.7) |
| MMLU | +2.5 (+0.0 .. +5.0) | +3.7 (+0.8 .. +6.8) |
| GSM8K | −1.3 (−5.0 .. +2.0) | +0.3 (−3.3 .. +4.0) |
| BFCL simple | +0.5 (−2.0 .. +3.0) | +1.0 (−2.0 .. +4.0) |
| picker, fixed set | 73.8% | **77.2%** |

1,000 rehearsal rows are enough to remove the drift, and they cost far less picking accuracy than 4,000.
Command: `python build_general.py --mix --rehearsal-per-source 250 --mix-out data/sft_train_v3.jsonl`, then
`modal run --detach modal_train.py --run-name v3 --data sft_train_v3.jsonl` (402 steps, 15 minutes, $1.21).

### Compute

Prefill compute is estimated as 2 × non-embedding parameters × input tokens (the attention term is ignored,
which favors long inputs, so the real saving is a little larger). Qwen3-1.7B has 1.4B non-embedding
parameters and Qwen3-14B 13.2B (model cards).

| | reader input tokens | picker input tokens | relative prefill compute |
|---|---|---|---|
| full documents | 1,443 | 0 | 13.2 × 1,443 = 19,048 |
| with the picker | 145 | 1,657 | 1.4 × 1,657 + 13.2 × 145 = 4,234 |

That is **4.5x less**. Using the nominal sizes (1.7B and 14B) instead gives 4.2x. Reader input includes its
48-token instruction and the question. The picker reads more tokens than the reader saves, but it is 9x smaller.
Latency for a single request improves less than compute (the picker runs first, then the reader). That has
not been measured yet.

## How it was built

### Data (`build_sft.py`, `verify_sft.py`)

1. **Source:** 20,000 questions sampled (seed 0) from the HotpotQA *train* split (distractor setting), from the
   Hugging Face datasets server. HotpotQA labels the supporting sentences for every question by hand.
2. **Rows:** each question becomes one chat row. User: the numbered sentences grouped under `# Title` headers,
   then the question (`common.pick_prompt`, the same prompt the eval uses). Assistant: the labeled sentence numbers.
   - Half the rows keep the ten paragraphs as given. The other half drop some distractor paragraphs and shuffle
     the order, so the model does not learn one fixed layout.
   - Dropped: questions that also appear in the eval pool (exact match), labels that point at a missing
     sentence (2), prompts over 3,500 tokens (21). 19,977 rows remain.
3. **Verification:** the reader (Qwen3-14B) answers each training question from the labeled sentences only.
   Rows where it fails are dropped (the label is wrong, or the answer string differs from what the sentences say).
   **18,460 rows kept (92.4%)**. The mix of question types and difficulty levels is unchanged by this filter.
   File: `data/sft_train_verified.jsonl`.

Prompt length: mean 1,378 tokens, 95th percentile 2,161. Labeled sentences per row: 2 (77%), 3 (22%), 4 or more (8%).

### Training (`modal_train.py`)

Halo 1.3.0 (`whitehalo.sft`) from the public image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, one H100 on Modal.

| setting | value |
|---|---|
| base model | Qwen/Qwen3-1.7B (revision 70d244cc) |
| method | LoRA SFT, loss on the assistant reply only |
| LoRA | r 32, alpha 64, dropout 0.05, all linear layers (q, k, v, o, gate, up, down) |
| chat template | Qwen3's own (`qwen3-native.jinja`), thinking off, the same rendering vLLM serves |
| batch | 8 packed sequences of 4,096 tokens × 2 accumulation = about 45 questions per step |
| schedule | 1 epoch = 397 steps, learning rate 1e-4 cosine, 20 warmup steps |
| seed | 0 |
| held-out split | 1% of rows (eval loss 0.148 at step 100, 0.114 at the end) |
| time and cost | 15 minutes on one H100, about $1.20 |

Command: `modal run --detach modal_train.py --run-name v1`. The adapter lands in the Modal volume `halo-runs` under
`/checkpoints/v1/checkpoint-397`.

### Eval (`eval.py`, `make_eval.py`, `gpu_picks.py`)

- **Fixed set** (`data/eval_qwen_qwen3-14b.jsonl`, first 400 used): HotpotQA *dev* questions (the first 1,000
  validation rows), minus yes/no questions (a reader guesses half of them with no documents), minus questions
  the reader answers right with no documents at all (otherwise deleting everything would score).
- **Fresh sets** (`make_eval.py --source hotpot|2wiki --seed N`): new questions of the same kind, with the same
  filters. `hotpot` draws from HotpotQA validation rows 1,000 to 7,404, which the project never read.
  `2wiki` draws from 2WikiMultihopQA, which has other question templates (compositional, inference,
  comparison, bridge-comparison) in the same format. The picker never trained on 2Wiki.
- **Scoring:** the reader gets a short answer prompt (`common.READ_PROMPT`). An answer counts as right if,
  after lowercasing and removing punctuation and articles, either answer contains the other as whole words, or
  their word-overlap F1 is at least 0.6. So "Reggie Jackson" counts for "Reginald Martinez "Reggie" Jackson".
  Dashes count as spaces ("Anabolic-androgenic" = "anabolic androgenic").
- **Picks:** greedy decoding, thinking off, at most 40 new tokens. If a reply has no usable number, the reader gets
  the full documents (this happened 0 times for the trained picker).

## Reproduce

```bash
# picks on any GPU with vLLM (writes eval_results/picks_<tag>_<adapter>.json)
python gpu_picks.py --adapters none,path/to/adapter --tag fixed
python gpu_picks.py --items data/fresh_hotpot_s1.jsonl --adapters none,path/to/adapter --tag fresh_hotpot_s1

# score with the reader (OpenRouter by default, key in ../halo/.env as OPENROUTER_API_KEY)
python eval.py --picks-file eval_results/picks_fixed_v1.json --tag v1
python eval.py --items data/fresh_hotpot_s1.jsonl --picks-file eval_results/picks_fresh_hotpot_s1_v1.json --tag fresh-v1

# rescore from cached reader answers only, never spends
CACHE_ONLY=1 python eval.py --picks-file ... --tag ...

# fresh items
python make_eval.py --source hotpot --seed 2
python make_eval.py --source 2wiki --seed 2

# general skills, base vs adapter (needs pip install "lm_eval[ifeval]")
python general_check.py --adapters none,path/to/adapter --tag v1

# baselines (needs pip install llmlingua, and transformers for Provence)
python baselines.py --tag fixed     # all four settings: provence t0.1/t0.5, llmlingua2 r0.07/r0.33
python eval.py --contexts-file eval_results/ctx_provence-t0.1_fixed.json --tag base-provence-t0.1

# v2 data: rehearsal rows on a GPU, then the mix, then training
python build_general.py --n-each 1000
python build_general.py --mix
modal run --detach modal_train.py --run-name v2 --data sft_train_v2.jsonl
```

A local reader works too: serve Qwen/Qwen3-14B with vLLM and pass `--reader-url http://localhost:8000/v1/chat/completions`.

## Files

| file | what it does |
|---|---|
| `common.py` | prompts, sentence numbering, answer checking, token counting. Shared by data and eval |
| `build_sft.py` | downloads 20,000 HotpotQA train questions and writes the training rows |
| `verify_sft.py` | keeps rows whose labeled sentences let the reader answer right |
| `modal_train.py` | trains the LoRA with Halo on a Modal H100 |
| `modal_picks.py` | picks on a Modal L4 (the first runs) |
| `gpu_picks.py` | picks on any GPU with vLLM, also the no-question ablation |
| `eval.py` | scores picks with the reader, prints accuracy, tokens, CI and compute ratio |
| `make_eval.py` | fresh eval items (HotpotQA unseen rows, or 2WikiMultihopQA) |
| `general_check.py` | IFEval, MMLU, GSM8K and BFCL-simple on the base model and the adapter |
| `baselines.py` | Provence, LLMLingua-2, RECOMP (HotpotQA extractive) and bge-reranker top-k contexts for the same eval items |
| `build_general.py` | rehearsal rows (the base model's own answers) and the v2/v3 training mixes |
| `make_long.py` | longer-context eval: the same questions with 30 or 50 paragraphs |
| `build_rl.py` | RL data: sampled picks for new questions, scored by the reader, in Halo's offline GRPO format |
| `build_v4.py` | v4 data: new HotpotQA and 2Wiki rows and long-input rows, checked by a local reader, mixed with v3's rows |
| `build_v5.py` | v5 data: MuSiQue train questions with one labeled sentence per reasoning step, mixed with v4's rows |
| `make_frames.py` | FRAMES eval set: hard questions over 2 to 15 Wikipedia articles, top 20 paragraphs by BM25 |
| `speed.py` | latency and throughput of the picker and the reader on one GPU, full documents vs picks |
| `api.py` | chat API client with disk cache, spending stop, retries and a `CACHE_ONLY=1` switch |

## Spending so far

| where | what | cost |
|---|---|---|
| OpenRouter | pilot (two readers), training-data verification, all evals, fresh-set filtering, baselines, other readers, big readers (70B, 235B) | about $2.60 (the key has used $2.86 in all, about $2.70 left of its $6 limit on Dec 9) |
| Modal | smoke runs + v1 training on H100 | $1.42 |
| Modal | picks on L4 (base, smoke, 4 checkpoints) | $0.20 |
| Modal | v2 first run (stopped at step 300 by a client error) | $1.05 |
| Modal | v2 full run and v3, in parallel | $1.26 + $1.21 |
| Modal | v4 (Dec 9): first try stopped by an eval out-of-memory at step 100, a launch error, a run stopped at step 382 by the workspace spend limit | $0.41 + $0.01 + $1.19 |
| Modal | v4b, the full v4 run | about $2.90 |
| | **Modal total for the compressor** | **about $9.70** |
| kratos (own GPU) | picks rerun, fresh sets, ablation, general checks, baselines, scaled adapters, rehearsal data, long-context picks, RL samples, v4 and v5 data checks, speed test | $0 |

A reader eval of 400 questions costs about $0.02 (Qwen3-14B on OpenRouter, answers cached on disk, so a rescore is free).

## Status and next steps

Done:
- Data pipeline, Halo training run (v1), one-command eval with a fixed set, results above.
- Checker fix for dashes (Dec 8). All earlier results were rescored from cached reader answers at no cost.
  Old numbers are kept in `eval_results/old_checker/`.
- Fresh-item generator with two sources, two fresh sets of 400 built.
- Reproducibility check on a second machine and vLLM version.

- Fresh sets scored (HotpotQA unseen, 2Wiki out of distribution), no-question ablation, baselines (Dec 8).
- General-skills check: v1 fails it (tool use −52.5). Scaled adapters tested: 0.5 is safe but loses the accuracy gain.

- Rehearsal data and three runs with it (Dec 8-9). v3 passes the general check and is the current best adapter.
- Other readers (Llama, Mistral, Gemma): the picks carry over.

- v4 data and run (Dec 9): long inputs and 2Wiki rows. v4b beats full documents on five of six sets and keeps
  general skills. Speed test, other readers, big readers (70B, 235B), published compressors on all sets.
- MuSiQue (never trained on) added as a test set, which showed the 3- and 4-step weakness.

Next:
1. v5 (`build_v5.py`): 9,101 MuSiQue train candidates (all 3- and 4-step questions and 4,000 2-step ones), one
   labeled sentence per reasoning step, reader-checked, added to v4's rows. MuSiQue dev then becomes an
   in-distribution test, and FRAMES (`make_frames.py`) becomes the never-trained-on test.
2. RL stage (`build_rl.py`). Pilot done (Dec 9, $0.27 reader): one sampled v3 pick lets the reader answer 75.8%
   right and the best of 8 picks 89.8%. That 14-point gap is the room RL can use. Next: sample with the best SFT
   adapter, merge it into the base model, then Halo offline GRPO.
3. Hugging Face uploads (adapter, data, eval sets), writeup, demo Space, Halo submission files.

## Known limitations

- Only multi-hop Wikipedia questions so far. Other document types (manuals, code, chat logs) are untested.
- The picker was trained for one reader (Qwen3-14B). With v4b, five other readers (8B to 235B) are level with or
  above full documents, but no reader outside the Qwen family was used for the reader check.
- Questions that chain 3 or 4 facts (MuSiQue): v4b keeps too few sentences and loses 7 points to full documents.
- In 41% of questions the picker misses at least one labeled sentence, yet the reader is still right more
  often than with full documents. Better recall is the main room for improvement (the labeled row is 7 points higher).
- Sentence splitting comes from the dataset. Real documents need a sentence splitter first.
- The answer checker does not match singular and plural ("tennis players" fails against "former tennis player").
  Rescored from cache with a plural-tolerant variant, all scores rise by up to 2 points, but picks minus full
  documents barely moves (v3: +3.8 -> +3.5 fixed, 0.0 -> −0.2 fresh HotpotQA, 0.0 -> 0.0 fresh 2Wiki).
  The weakness hits both sides equally, so the comparisons hold.
