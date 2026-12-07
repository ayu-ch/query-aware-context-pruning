"""Train the compressor with Halo (LoRA SFT on Qwen3-1.7B) on one Modal H100.

    modal run --detach modal_train.py                       # uploads the data, trains, saves the adapter in the volume
    modal run --detach modal_train.py --run-name v2 --data sft_train_v2.jsonl    # v2: picker + rehearsal rows
    modal run --detach modal_train.py --run-name v4 --data sft_train_v4.jsonl.gz --max-length 16384 --timeout-min 60
    modal run --detach modal_train.py --run-name v5-0.6b --base-model Qwen/Qwen3-0.6B --data sft_train_v5.jsonl.gz --max-length 16384 --timeout-min 50

--detach keeps the job running if the local client disconnects. Without it, a client error ends the job:
our first v2 run stopped after step 300 of 426 when the client's login token expired ("Jwt is expired").

The job runs Halo 1.3.0 from Halo's public image (what the judges rerun), with the training data uploaded
to the Modal volume "halo-runs". The LoRA adapter lands in /mnt/halo/checkpoints/<run-name> in that volume.
"""
from pathlib import Path

import modal

HERE = Path(__file__).parent
BASE_MODEL = "Qwen/Qwen3-1.7B"
DATA = "sft_train_verified.jsonl"
SEED = 0

app = modal.App("compressor-train")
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


# Spend guard: an H100 is about $3.95/hr, so 19 minutes caps a run near $1.35. v1 trained in 15 minutes and v2
# (8% more tokens) in about 16. Checkpoints are saved every 100 steps, so a run cut by the timeout still leaves one.
# One retry: Modal cancelled v5 at step 307 on its side ("Runner terminated"), and with the resume below a retry
# continues from the last checkpoint instead of failing on the non-empty output directory.
@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=70 * 60,
              retries=modal.Retries(max_retries=1, initial_delay=10.0))
def train(run_name: str, data_path: str, with_tools: bool = False, max_length: int = 4096,
          base_model: str = BASE_MODEL) -> int:
    import os
    import whitehalo as wh

    # whitehalo picks the largest mount with >20 GB free as scratch. Modal containers now also have a read-only
    # /__modal/.debug_shell mount that wins that pick, so name the volume explicitly.
    os.environ["HALO_SCRATCH"] = "/mnt/halo"
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    if data_path.endswith(".gz"):          # v4 data is 280 MB, sent gzipped (98 MB) and unpacked here
        import gzip, shutil
        with gzip.open(data_path, "rb") as f, open(data_path[:-3], "wb") as g:
            shutil.copyfileobj(f, g)
        data_path = data_path[:-3]
    os.chdir("/workspace")
    entry = lambda k, v: wh.ConfigEntry(key=k, value=v)
    # A run name that already has checkpoints continues from the newest one. Checkpoints hold only the adapter
    # (save_only_model), so Halo restores the LR schedule and skips the steps already done, and Adam's moments
    # start again from zero.
    out = Path(f"/mnt/halo/checkpoints/{run_name}")
    resume = any(out.glob("checkpoint-*/trainer_state.json"))
    if resume:
        print(f"resuming {run_name} from its newest checkpoint", flush=True)
    cfg = wh.InlineConfig(
        model_name_or_path=base_model,
        output_dir=Path(f"/mnt/halo/checkpoints/{run_name}"),
        dataset=(data_path,),
        extra=(
            *([entry("resume_from_checkpoint", True)] if resume else []),
            # Data: {"prompt": [user, assistant]} rows. Loss only on the assistant reply.
            entry("conversation_field", "prompt"),
            entry("assistant_message_template", "<|im_start|>assistant\n"),
            # Qwen3's own template, so training renders exactly what vLLM serves with thinking off.
            entry("chat_template", "jinja-templates/qwen3/qwen3-native.jinja"),
            entry("force_chat_template", True),
            # v2 data has a "tools" column (JSON string, null for rows without tools) that the template renders.
            *([entry("tools_field", "tools")] if with_tools else []),
            entry("test_size", 0.01),
            # LoRA on every linear layer.
            entry("use_peft", True),
            entry("lora_r", 32),
            entry("lora_alpha", 64),
            entry("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
            # 65,536 tokens per step (16 packed rows of 4,096, about 45 questions), one pass over the data.
            # Long inputs (v4) need a longer max_length: the per-device batch shrinks so a step holds the same tokens.
            entry("max_length", max_length),
            entry("packing", True),
            entry("per_device_train_batch_size", 8 * 4096 // max_length),
            # Eval loss upcasts the logits of a whole batch to fp32: 8 rows x 16,384 tokens x 152k vocab is 74 GiB,
            # which crashed the first v4 run at its first eval (step 100). One row is about 9 GiB.
            entry("per_device_eval_batch_size", 8 if max_length <= 4096 else 1),
            entry("gradient_accumulation_steps", 2),
            entry("num_train_epochs", 1.0),
            entry("learning_rate", 1.0e-4),
            entry("lr_scheduler_type", "cosine"),
            entry("warmup_steps", 20),
            entry("gradient_checkpointing", True),
            entry("seed", SEED),
            entry("eval_strategy", "steps"),
            # Eval pauses training (about 10% of a v4 run at every 100 steps), so long runs eval every 300.
            entry("eval_steps", 100 if max_length <= 4096 else 300),
            # Halo saves only through checkpoints ("no" also skips the final save): every 100 steps + the end.
            entry("save_strategy", "steps"),
            entry("save_steps", 100),
            entry("save_only_model", True),
            entry("logging_steps", 10),
            entry("report_to", "none"),
        ),
    )
    result = wh.sft(cfg)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(run_name: str = "v1", max_rows: int = 0, data: str = DATA, max_length: int = 4096, timeout_min: int = 19,
         base_model: str = BASE_MODEL):
    # --base-model Qwen/Qwen3-0.6B: the small picker. It reads the whole input, so its size sets most of our compute.
    src = HERE / "data" / data
    name = data if not max_rows else data.replace(".jsonl", f"_{max_rows}.jsonl")
    if max_rows:
        tmp = HERE / "data" / name
        with open(src) as f, open(tmp, "w") as g:
            for i, line in enumerate(f):
                if i >= max_rows:
                    break
                g.write(line)
        src = tmp
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(src), f"/data/{name}")
    print(f"uploaded {src.name} -> halo-runs:/data/{name}")
    import gzip
    with (gzip.open(src, "rt") if name.endswith(".gz") else open(src)) as f:
        with_tools = '"tools":' in f.readline()
    # Spend guard per run: about $0.066 per minute on an H100, so --timeout-min 60 caps a run near $4.
    rc = train.with_options(timeout=timeout_min * 60).remote(run_name, f"/mnt/halo/data/{name}", with_tools, max_length,
                                                                  base_model)
    if rc != 0:
        raise SystemExit(rc)
    print(f"adapter saved in halo-runs:/checkpoints/{run_name}")
