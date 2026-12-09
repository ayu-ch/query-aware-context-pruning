"""RL for the picker: Halo offline GRPO on reader-scored picks, on one Modal H100.

    modal run --detach modal_rl.py --adapter checkpoints/v5/checkpoint-1336 --data rl_offline_grpo_v4b.jsonl --run-name rl1
    modal run --detach modal_rl.py --adapter checkpoints/v5/checkpoint-1336 --data rl_offline_grpo_v5_r2.jsonl \
        --run-name rl2-v5 --kl-beta 0.05 --timeout-min 80        # round 2

1. The SFT adapter is merged into Qwen3-1.7B (Halo's merge_peft_adapters.py), once per adapter, into
   /mnt/halo/merged/<run>-<step>. That merged model is where RL starts.
2. Offline GRPO trains a fresh LoRA on top of it. Each data row is one question with 8 sampled picks and their
   rewards from build_rl.py: 1 if the reader answers right from the picked sentences, minus 0.05 per 100 tokens.

Choices:
- advantage_method z_norm, not Halo's default quantile_norm. Ranks spread every group over the same fixed scale, so
  in a group with 3 right picks and 5 wrong ones, the shortest wrong pick ranks 4th of 8 and gets a positive
  advantage. That would teach "fewer sentences", the opposite of what MuSiQue needs. z_norm keeps right vs wrong as
  the main signal, and the token cost only separates picks inside each side.
- kl_beta: 0 in round 1 (rl-v5). That run gained on FRAMES (+4.0) and 50 paragraphs (+5.0) but tool calls fell 4.5
  (BFCL simple) and 2Wiki 3.0, so round 2 (--kl-beta 0.05) charges every token for moving away from the merged SFT
  picker (the reference is the same model with the RL adapter switched off) and adds 2Wiki questions.
- The two adapters fold into one: SFT (r 32) and RL (r 32), both alpha 64, add up exactly to a rank-64 LoRA on the
  base model (A stacked, B side by side, alpha 128), so the final picker is one adapter (see fold_adapters.py).
"""
from pathlib import Path

import modal

HERE = Path(__file__).parent
BASE_MODEL = "Qwen/Qwen3-1.7B"
SEED = 0

app = modal.App("compressor-rl")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env({
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
        "HALO_IN_CONTAINER": "1",
    })
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=70 * 60,
              retries=modal.Retries(max_retries=1, initial_delay=10.0))
def train(run_name: str, adapter: str, data_path: str, lr: float, epochs: float, kl_beta: float = 0.0) -> int:
    import os, subprocess
    import whitehalo as wh

    os.environ["HALO_SCRATCH"] = "/mnt/halo"          # see modal_train.py: Modal's read-only debug mount
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "merged"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    merged = Path("/mnt/halo/merged") / adapter.strip("/").replace("checkpoints/", "").replace("/", "-")
    if not (merged / "config.json").exists():
        subprocess.run(["python", "scripts/after_training/merge_peft_adapters.py",
                        "--adapter_dir", f"/mnt/halo/{adapter}", "--output_dir", str(merged)], check=True)
        volume.commit()
    print(f"RL starts from {merged}", flush=True)

    out = Path(f"/mnt/halo/checkpoints/{run_name}")
    resume = any(out.glob("checkpoint-*/trainer_state.json"))
    entry = lambda k, v: wh.ConfigEntry(key=k, value=v)
    cfg = wh.InlineConfig(
        model_name_or_path=str(merged),
        output_dir=out,
        dataset=(data_path,),
        extra=(
            *([entry("resume_from_checkpoint", True)] if resume else []),
            # Same template as SFT, so a pick is scored in exactly the text the picker was trained and served on.
            entry("chat_template", "jinja-templates/qwen3/qwen3-native.jinja"),
            entry("force_chat_template", True),
            entry("test_size", 0.05),
            entry("advantage_method", "z_norm"),
            entry("loss_type", "dapo"),
            entry("kl_beta", kl_beta),
            entry("initial_min_log_prob", -0.5),
            # MuSiQue prompts reach about 5,000 tokens. A pick is a few numbers (sampled with max_tokens 40).
            entry("max_prompt_length", 8192),
            entry("max_completion_length", 48),
            entry("use_peft", True),
            entry("lora_r", 32),
            entry("lora_alpha", 64),
            entry("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
            # 64 rows (8 questions x 8 picks) per optimizer step.
            entry("per_device_train_batch_size", 4),
            entry("per_device_eval_batch_size", 4),
            entry("gradient_accumulation_steps", 16),
            entry("num_train_epochs", epochs),
            entry("learning_rate", lr),
            entry("weight_decay", 0.01),
            entry("lr_scheduler_type", "cosine"),
            entry("warmup_steps", 10),
            entry("gradient_checkpointing", True),
            entry("seed", SEED),
            entry("eval_strategy", "steps"),
            entry("eval_steps", 50),
            entry("save_strategy", "steps"),
            entry("save_steps", 50),
            entry("save_only_model", True),
            entry("logging_steps", 5),
            entry("logging_first_step", True),
            entry("report_to", "none"),
            entry("remove_unused_columns", False),
            entry("dataloader_drop_last", True),
        ),
    )
    result = wh.grpo(cfg, mode=wh.GrpoMode.OFFLINE)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(run_name: str = "rl1", adapter: str = "checkpoints/v5/checkpoint-1336",
         data: str = "rl_offline_grpo_v4b.jsonl", lr: float = 2e-5, epochs: float = 1.0, timeout_min: int = 40,
         kl_beta: float = 0.0):
    src = HERE / "data" / data
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(src), f"/data/{data}")
    print(f"uploaded {src.name} -> halo-runs:/data/{data}")
    # Spend guard: about $0.066 per minute on an H100, so the default 40 minutes caps a run near $2.65.
    rc = train.with_options(timeout=timeout_min * 60).remote(run_name, adapter, f"/mnt/halo/data/{data}", lr, epochs, kl_beta)
    if rc != 0:
        raise SystemExit(rc)
    print(f"RL adapter saved in halo-runs:/checkpoints/{run_name} (on top of the merged {adapter})")
