# Training scripts

Activate your Python environment and set `STUDENT_MODEL` and `DATA_ROOT` to
the absolute paths of your base model and dataset before training.

| Script | Function |
| --- | --- |
| `run-qwen35-4b-mm-opd.sh` | Qwen3.5-4B, no thinking, frozen teacher, residual-corrected target |
| `run-qwen35-9b-mm-opd.sh` | Qwen3.5-9B, no thinking, frozen teacher, residual-corrected target |
| `merge_checkpoint.sh` | Export FSDP checkpoints as Hugging Face safetensors |
| `setup_verl.sh` | Install the bundled verl package |

## Common settings

The paper uses eight H20 GPUs on one node. Both scripts train for one epoch
with thinking disabled, a frozen teacher, and Jensen-Shannon divergence.
Use a new `EXPERIMENT_NAME` for each independent run. By default, checkpoints
are stored in `checkpoints/mm_opd/<experiment_name>/` and Hydra logs in
`outputs/`.

| Variable | Meaning | 4B/9B default |
| --- | --- | --- |
| `STUDENT_MODEL` | Base model directory | `/path/to/Qwen3.5-4B` or `/path/to/Qwen3.5-9B` |
| `DATA_ROOT` | Dataset root for Parquet files and relative image paths | `/path/to/MM-OPD-32K` |
| `ACTOR_LR` | Learning rate | `1e-6` |
| `TRAIN_BATCH_SIZE` | Prompts per training batch | `256` |
| `ROLLOUT_N` | Responses per prompt | `2` |
| `MAX_RESPONSE_LENGTH` | Maximum response tokens | `8192` |
| `SELF_DISTILLATION_TOPK` | Number of teacher-selected vocabulary tokens | `100` |
| `MMOPD_DIVERGENCE_TARGET_WEIGHT` | `0` for forward KL, `0.5` for JSD, `1` for reverse KL | `0.5` |
| `MMOPD_RESIDUAL_TANH_SCALE` | Residual saturation scale | `10.0` |
| `TEACHER_MODE` | `frozen`, `ema`, or `current` | `frozen` |
| `TEACHER_UPDATE_RATE` | EMA update rate | `0.05` in EMA mode |
| `SELF_DISTILLATION_IS_CLIP` | Maximum importance-sampling weight | `2.0` |
| `TEST_FREQ` | Validation interval in steps, disabled at `-1` | `-1` |
| `TRAINER_LOGGER` | Log outputs | `["console"]` |

The 4B script uses `DO_OFFLOAD` for parameters, activations, and optimizer
states. The 9B script controls optimizer states separately with
`OPTIMIZER_OFFLOAD`, which defaults to `False`.

The residual-corrected target requires `objective=distill_loss`,
`token_strategy=topk`, `topk_source=teacher`, `teacher_include_image=True`,
and a frozen or EMA teacher. `MMOPD_OPD_KL_COEF` applies only to `grpo_opd`.

## Overriding a run

Trailing Hydra arguments take precedence over the script defaults and
environment variables. This example sets a learning rate of `5e-7` and stops
after ten steps.

```bash
STUDENT_MODEL=/path/to/Qwen3.5-9B DATA_ROOT=/path/to/MM-OPD-32K \
  EXPERIMENT_NAME=mmopd_9b_10_steps ACTOR_LR=5e-7 \
  bash scripts/run-qwen35-9b-mm-opd.sh trainer.total_training_steps=10
```

The default logger writes to the console. To log to W&B as well, configure
your credentials in the environment and set `TRAINER_LOGGER='["console","wandb"]'`.

## Custom data

All training scripts read `chart/chart.parquet`, `general/general.parquet`,
and `reason/reason.parquet` under `DATA_ROOT`. The loader removes the leading
`MM-OPD-32K/` from image paths and resolves them under `DATA_ROOT` for both
student and teacher inputs. Absolute image paths and image URLs are supported.
No preprocessing or parquet rewriting is needed when moving the dataset.

Use `TRAIN_FILES` and `VAL_FILES` to override the Parquet file lists.
Each record needs `question`, `image`, `teacher_info`, and `answer`.
The `image` field accepts a path, an image record, or a list of images.
Put the caption or drawing code in `teacher_info`. The `data_source` field
is optional. When calling `python -m mm_opd.trainer.main_ppo` directly, pass
`+data.data_root=/path/to/MM-OPD-32K` for relative paths.

Pure distillation skips rewards and advantages. For reward-based objectives
or validation, the [VQA reward](../mm_opd/rewards/match_reward.py) supports
an optional semantic judge configured via `MMOPD_LLM_API_BASE`,
`MMOPD_LLM_JUDGE_MODEL`, and `MMOPD_LLM_API_KEY`.

## Model export

`BASE_MODEL` must name the original local model directory so missing untrained
weights can be restored:

```bash
BASE_MODEL=/path/to/Qwen3.5-4B \
  bash scripts/merge_checkpoint.sh /path/to/global_step_N /path/to/exported_model
```
