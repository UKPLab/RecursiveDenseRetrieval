# Recursive Dense Retrieval — training package

The trainer of RDR-8B and the 32-GPU Determined experiment that ran it.

```
training/
├── README.md                                        <- this file
├── trainer/
│   └── train_qwen3_gritlm_style_Clean_ds55lazy.py    <- the trainer (single file, no local imports)
└── determined_experiment_qwen3_multinode_ds552raw_8B/
    ├── experiment.yaml               Determined job: 32 slots, pool, bind mounts, entrypoint
    ├── run_multinode.sh              all hyperparameters + FSDP/NCCL env (read this first)
    ├── submit_experiment.sh          convenience wrapper for `det experiment create`
    ├── startup-hook.sh               per-container setup
    ├── train_wrapper.sh              launch shim
    ├── write_bashrc.py               conda/env bootstrap on the nodes
    └── accelerate_config_fsdp_multinode.yaml
```

The trainer is a single file with no project-local imports, only PyTorch, Transformers, Datasets,
NumPy, wandb and (optionally) `grad_cache`. Its code is the code that trained RDR-8B; since then only
comments and docstrings were shortened (the original file has sha256
`08dfcf6ded1eaca25c9cb9bc13dab1a103554fa66e2c81208e4781ff5b56ea70`). It is adapted from the training
code of GritLM (MIT License); see [`NOTICE`](NOTICE).

> The experiment reads its cluster paths from environment variables: `RDR_WORKSPACE` (the
> shared workspace with this repository, caches and outputs), `RDR_PYTHON_ENV` (the Python
> environment) and `RDR_TRAIN_DATA` (the training set). Set them in `experiment.yaml`. See
> [Porting to another cluster](#porting-to-another-cluster).

---

## Data contract

Training data is a HuggingFace `datasets` directory loaded with `load_from_disk`
(memory-mapped Arrow; the trainer renders rows on demand). Recognised columns:

| Column | Required | Meaning |
|---|---|---|
| `Query` | ✅ | query text |
| `Query_Instruction` | | task instruction for the query; empty ⇒ bare query |
| `Document` | ✅ | positive passage |
| `Document_Instruction` | | instruction for the positive; **empty in the RRW training set (RAW)** |
| `Hard_Negative_1` | ✅ | first hard negative |
| `Hard_Negative_1_Instruction` | | must match the positive's rendering |
| `Hard_Negative_2` | only if `train_group_size ≥ 3` | second hard negative |
| `Hard_Negative_2_Instruction` | | as above |
| `Source` | | provenance tag, used for reporting/analysis |

Hard requirement: `{Query, Document, Hard_Negative_1}` must exist or the trainer raises.

### How text is rendered

```python
# query side
query = f"Instruct: {Query_Instruction}\nQuery: {Query}"   if Query_Instruction else Query
# passage side (positive and every negative, identically)
passage = f"Instruct: {instruction}\n{text}"               if instruction else text
```

Two invariants that matter for correctness:

1. **The positive and its negatives must share the same instruction treatment.** If the
   positive carries an instruction and the negatives do not, the instruction becomes a
   trivial shortcut and the contrastive signal is corrupted.
2. **The RRW training set has empty document-side instructions (RAW).** The three
   `*_Instruction` document fields are blank, so passages render as raw text. The
   original strings are preserved in `*_meta` columns for inspection — the trainer
   ignores those. This is deliberate: the evaluation convention encodes documents raw,
   so training raw removes a train/eval mismatch.

---

## `train_group_size`

Use `--train_group_size 2` (one positive, one hard negative) with the RRW training set. The multi-hop
rows (about 43%) have no `Hard_Negative_2`, and with `train_group_size >= 3` the trainer drops every row
without it. In-batch and cross-device negatives (`--negatives_cross_device`) add further negatives.

---

## Reference run (what produced the numbers)

From `run_multinode.sh`; this run produced RDR-8B (checkpoint 2,319).

| Setting | Value | Note |
|---|---|---|
| Base model | `Qwen/Qwen3-Embedding-8B` | |
| Dataset | RRW training set (RAW documents) | 4,749,724 rows |
| Epochs | 1 | ⇒ 2,319 optimizer steps |
| Effective batch | **2048** | `per_device 4 × grad_accum 16 × 32 GPUs` |
| Learning rate | `1e-5` | `warmup_stable_decay`, warmup ratio 0.1, `min_lr_ratio 0.0` |
| Weight decay | 0.01 | |
| `train_group_size` | **2** | see above |
| Temperature | 0.02 | InfoNCE |
| Cross-device negatives | on | |
| Pooling | `lasttoken`, `--normalized` | left padding |
| Lengths | query 4096, passage 2048 | |
| Precision | bf16 | `flash_attention_2` |
| Seed | 42 | |
| Parallelism | FSDP `FULL_SHARD`, wrap `Qwen3DecoderLayer` | activation checkpointing **off** |

LR schedule length is **computed at launch** from the dataset length, so changing the
dataset automatically re-sizes warmup/stable/decay. Don't hardcode step counts.

### GradCache: `per_device_train_batch_size` is *not* the batch size

The trainer repurposes `per_device_train_batch_size` as the **GradCache chunk size**,
and pins the effective batch to `per_device × grad_accum × world_size`. So
`per_device=4, grad_accum=16, 32 GPUs` ⇒ effective 2048, processed in chunks of 4.
To cut memory, lower `per_device` and raise `grad_accum` by the same factor — the
effective batch, the LR schedule and the step count all stay identical.

### Checkpointing and preemption

```
--save_steps 50  --persistent_checkpoint_steps 50
--save_total_limit 3  --optimizer_state_save_limit 2  --save_optimizer_state True
```

`OUTPUT_DIR` is stable (no timestamp) and `--continue_from == --output_dir`, so a
restart finds the newest checkpoint with optimizer state and resumes automatically;
a fresh directory starts from the base model. Worst-case loss on preemption is the
steps since the last save.

An 8B checkpoint with optimizer state takes about 117 GB (`model.safetensors` 30 GB,
`pytorch_model_fsdp.bin` 30 GB, `optimizer.bin` 57 GB); with the limits above the run needs about 400 GB
of disk at peak. Only the newest checkpoint keeps `model.safetensors`; the older ones keep
`pytorch_model_fsdp.bin`, which `from_pretrained` cannot load, so evaluate a checkpoint while it is
the newest or convert it.

---

## Running it

### On Determined (as used)

```bash
cd determined_experiment_qwen3_multinode_ds552raw_8B
# set RDR_WORKSPACE / RDR_PYTHON_ENV / RDR_TRAIN_DATA and the <...> placeholders in experiment.yaml
det experiment create experiment.yaml .      # or: ./submit_experiment.sh
```

Requirements: `slots_per_trial: 32` available in the pool, the workspace bind-mounted at
the same path on every node, and `Qwen/Qwen3-Embedding-8B` present in the HF cache.

Keep the Hugging Face cache inside the workspace (`HF_HOME`); the container's `$HOME` is small.

### Without Determined (plain torchrun)

The trainer is an ordinary `torchrun` target. One 8-GPU node:

```bash
export ACCELERATE_USE_FSDP=true FSDP_SHARDING_STRATEGY=FULL_SHARD \
       FSDP_AUTO_WRAP_POLICY=TRANSFORMER_BASED_WRAP \
       FSDP_TRANSFORMER_CLS_TO_WRAP=Qwen3DecoderLayer \
       FSDP_USE_ORIG_PARAMS=true FSDP_SYNC_MODULE_STATES=true \
       FSDP_ACTIVATION_CHECKPOINTING=false FSDP_STATE_DICT_TYPE=FULL_STATE_DICT

torchrun --nproc_per_node=8 trainer/train_qwen3_gritlm_style_Clean_ds55lazy.py \
  --model_name_or_path Qwen/Qwen3-Embedding-8B \
  --train_data /path/to/rrw \
  --output_dir /path/to/output --continue_from /path/to/output \
  --do_train --num_train_epochs 1 \
  --per_device_train_batch_size 4 --gradient_accumulation_steps 64 \
  --learning_rate 1e-5 --weight_decay 0.01 \
  --lr_scheduler_type warmup_stable_decay --warmup_ratio 0.1 \
  --train_group_size 2 --temperature 0.02 --negatives_cross_device \
  --pooling_method lasttoken --normalized --bf16 \
  --attn_implementation flash_attention_2 \
  --query_max_len 4096 --passage_max_len 2048 \
  --save_steps 50 --persistent_checkpoint_steps 50 \
  --save_total_limit 3 --optimizer_state_save_limit 2 --save_optimizer_state True \
  --dataloader_drop_last --dataloader_num_workers 0 --seed 42 --report_to wandb
```

`grad_accum` is raised to 64 to keep the effective batch at 2048 on 8 GPUs
(`4 × 64 × 8`). Match the effective batch if you want comparable numbers, otherwise the
LR schedule no longer corresponds.

### Getting the data

The RRW training set is released separately; the link follows with the data release. It is a
`datasets` directory:

```python
from datasets import load_from_disk
ds = load_from_disk("/path/to/rrw")      # 4,749,724 rows
```

---

## Running an ablation

- Copy the experiment folder and give the run a new `run_name` and `WANDB_RUN_ID`.
- Keep the effective batch at 2048 unless the batch is the ablation; it determines the LR schedule
  and the step count.
- Compare final checkpoints, and check the row count after filtering.
- Evaluate with [`../reproduce/`](../reproduce/README.md) (the `rdr` package) and the same document
  rendering in every arm.

---

## Porting to another cluster

Cluster-specific values live in exactly three places:

1. `experiment.yaml` — `slots_per_trial`, `resource_pool`, `workspace`/`project`,
   `bind_mounts`, and the `RDR_WORKSPACE`, `RDR_PYTHON_ENV` and `RDR_TRAIN_DATA` variables
   (the `<...>` placeholders).
2. `run_multinode.sh` — reads those variables; optional `RDR_OUTPUT_DIR`, `RUN_NAME` and
   `WANDB_RUN_ID`; the FSDP/NCCL env block.
3. `setup_det_env.sh` — `DET_MASTER`, the address of your Determined master.

Everything else is portable. The trainer takes no cluster-specific arguments.

## License

The trainer is adapted from GritLM (https://github.com/ContextualAI/gritlm, MIT License), whose GradCache
training loop follows the Trainer of Hugging Face Transformers (Apache License 2.0). The notices are in
[`NOTICE`](NOTICE).
