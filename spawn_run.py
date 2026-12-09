"""Start a training function on Modal that runs entirely server side: no local client stays connected.

    modal deploy modal_train.py && modal deploy modal_rl.py          # once, after any change to either file
    python spawn_run.py train v5-06b-mix /mnt/halo/data/sft_train_v5_06b2.jsonl.gz 16384 Qwen/Qwen3-0.6B
    python spawn_run.py rl rl2-v5 checkpoints/v5/checkpoint-1336 /mnt/halo/data/rl_offline_grpo_v5_r2.jsonl 2e-5 1.0 0.05
    python spawn_run.py eval        # modal_eval.py: fold the adapters, then picks + general checks on 4 H100s at once

Why: `modal run --detach` still ties the job to the local client. When the laptop slept, the client's login token
expired ("AuthError: Jwt is expired") and Modal stopped RL round 2 at step 136 and the 0.6B retrain at step 713.
A spawned call on a deployed app keeps running whatever the laptop does. Both functions resume from the run's
newest checkpoint, so a spawn after a stop continues where it left off. Data must already be on the volume.
Follow with: modal app logs compressor-train   (or compressor-rl)
"""
import sys
import modal

kind, args = sys.argv[1], sys.argv[2:]
if kind == "train":
    run, data, max_length, base = args
    f = modal.Function.from_name("compressor-train", "train")
    call = f.spawn(run, data, True, int(max_length), base)        # with_tools: every data row since v2 has a "tools" column
elif kind == "eval":
    fn = lambda name: modal.Function.from_name("compressor-eval", name)
    fn("prepare").remote(
        folds=[("checkpoints/v5/checkpoint-1336", "checkpoints/rl2-v5/checkpoint-156", "v5rl2", 1.0),
               ("checkpoints/v5/checkpoint-1336", "checkpoints/rl-v5/checkpoint-133", "v5rl-s75", 0.75)],
        copies=[("checkpoints/v5-06b-mix/checkpoint-1335", "v5-06b-mix")])
    # v5rl-s75 rides along with v5rl2: same vLLM start, and its picks on 5 sets can be checked against kratos's
    for call in (fn("picks").spawn(["v5rl2", "v5rl-s75"]),
                 fn("picks").spawn(["v5-06b-mix"], "Qwen/Qwen3-0.6B"),
                 fn("general").spawn(["v5rl2"], "v5rl2"),
                 fn("general").spawn(["v5-06b-mix"], "v5-06b-mix", "Qwen/Qwen3-0.6B")):
        print(f"spawned call {call.object_id}")
    sys.exit()
else:
    run, adapter, data, lr, epochs, kl = args
    f = modal.Function.from_name("compressor-rl", "train")
    call = f.spawn(run, adapter, data, float(lr), float(epochs), float(kl))
print(f"spawned {kind} {run}: call {call.object_id}")
