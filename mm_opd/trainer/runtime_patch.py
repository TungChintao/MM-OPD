"""Add MM-OPD losses, teacher forwards, and reward-free training to verl."""

from __future__ import annotations

import math
import os
from contextlib import contextmanager, nullcontext
from typing import Any, Callable, ContextManager, Optional

import torch
import torch.nn.functional as F
from tensordict import TensorDict

from mm_opd.losses.mmopd import (
    compute_full_vocab_penalty,
    compute_mmopd_loss,
    compute_sampled_token_penalty,
    compute_topk_penalty,
    update_ema_parameters,
)


_REWARD_FREE_MMOPD_KEY = "mmopd_reward_free_distill"


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def _is_reward_free_mmopd_distill_config(config: Any) -> bool:
    actor_config = _cfg_get(_cfg_get(config, "actor_rollout_ref", {}), "actor", {})
    policy_loss_config = _cfg_get(actor_config, "policy_loss", {})
    if _cfg_get(policy_loss_config, "loss_mode", "vanilla") != "mmopd":
        return False
    self_distillation_config = _cfg_get(actor_config, "self_distillation", {})
    return _cfg_get(self_distillation_config, "objective", "distill_loss") == "distill_loss"


def _has_reward_free_mmopd_marker(data: Any) -> bool:
    if bool(getattr(data, "meta_info", {}).get(_REWARD_FREE_MMOPD_KEY, False)):
        return True
    non_tensor_batch = getattr(data, "non_tensor_batch", {})
    marker = non_tensor_batch.get(_REWARD_FREE_MMOPD_KEY) if hasattr(non_tensor_batch, "get") else None
    if marker is None:
        return False
    if hasattr(marker, "all"):
        try:
            return bool(marker.all())
        except Exception:
            return False
    return bool(marker)


def _is_mmopd_actor_config(actor_config: Any) -> bool:
    if actor_config is None:
        return False
    return _cfg_get(actor_config.policy_loss, "loss_mode", "vanilla") == "mmopd"


def _actor_config_from_loss_function(loss_function: Callable) -> Any:
    if not hasattr(loss_function, "keywords"):
        return None
    return loss_function.keywords.get("config")


def _patch_core_algos() -> None:
    import verl.trainer.ppo.core_algos as core_algos

    core_algos.compute_mmopd_loss = compute_mmopd_loss
    exported = list(getattr(core_algos, "__all__", []))
    if "compute_mmopd_loss" not in exported:
        exported.append("compute_mmopd_loss")
        core_algos.__all__ = exported


def _patch_reward_free_mmopd_trainer() -> None:
    """Bypass task reward and advantage computation for pure MM-OPD distillation."""

    import verl.trainer.ppo.ray_trainer as ray_trainer
    from verl import DataProto
    from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    if getattr(ray_trainer, "_mm_opd_reward_free_patched", False):
        return

    original_agent_compute_score = AgentLoopWorker._compute_score
    original_compute_reward_colocate = RayPPOTrainer._compute_reward_colocate
    original_compute_advantage = ray_trainer.compute_advantage

    async def _compute_score(self, outputs, kwargs):
        if _is_reward_free_mmopd_distill_config(self.config):
            final_output = outputs[-1]
            final_output.reward_score = 0.0
            final_output.extra_fields[_REWARD_FREE_MMOPD_KEY] = True
            final_output.metrics.compute_score = 0.0
            return
        return await original_agent_compute_score(self, outputs, kwargs)

    def _compute_reward_colocate(self, batch: DataProto):
        if _is_reward_free_mmopd_distill_config(self.config):
            # Keep the rollout marker in non_tensor_batch to avoid duplicate TensorDict keys.
            rm_scores = torch.zeros_like(batch.batch["responses"], dtype=torch.float32)
            return DataProto.from_dict(tensors={"rm_scores": rm_scores})
        return original_compute_reward_colocate(self, batch)

    def compute_advantage(data: DataProto, *args, **kwargs) -> DataProto:
        if _has_reward_free_mmopd_marker(data):
            reward_tensor = data.batch.get("token_level_rewards", None)
            if reward_tensor is None:
                reward_tensor = data.batch.get("token_level_scores", None)
            if reward_tensor is None:
                reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
                data.batch["token_level_scores"] = reward_tensor
                data.batch["token_level_rewards"] = reward_tensor
            zero_advantages = torch.zeros_like(reward_tensor)
            data.batch["advantages"] = zero_advantages
            data.batch["returns"] = zero_advantages
            return data
        return original_compute_advantage(data, *args, **kwargs)

    AgentLoopWorker._compute_score = _compute_score
    RayPPOTrainer._compute_reward_colocate = _compute_reward_colocate
    ray_trainer.compute_advantage = compute_advantage
    ray_trainer._mm_opd_reward_free_patched = True


def _patch_fsdp_engine() -> None:
    import verl.utils.tensordict_utils as tu
    from verl.utils.device import get_device_id, get_device_name
    from verl.utils.tensordict_utils import maybe_fix_3d_position_ids
    from verl.workers.engine.fsdp import transformer_impl
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    from verl.workers.engine.utils import postprocess_batch_func, prepare_micro_batches
    from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding

    if getattr(FSDPEngineWithLMHead, "_mm_opd_loss_patched", False):
        return

    original_prepare_model_outputs = FSDPEngineWithLMHead.prepare_model_outputs
    original_train_batch = FSDPEngineWithLMHead.train_batch

    def set_self_distillation_teacher(self, teacher_module: Optional[torch.nn.Module]) -> None:
        self.self_distillation_teacher_module = teacher_module

    def _response_topk_to_rmpad(self, micro_batch: TensorDict, topk_indices: torch.Tensor) -> torch.Tensor:
        input_ids = micro_batch["input_ids"]
        if not input_ids.is_nested:
            raise ValueError("response top-k alignment expects no-padding nested input_ids.")

        seq_lens = input_ids.offsets().diff().to(device=topk_indices.device, dtype=torch.long)
        response_ids = micro_batch["responses"]
        if response_ids.is_nested:
            response_lens = response_ids.offsets().diff().to(device=topk_indices.device, dtype=torch.long)
        else:
            response_mask = micro_batch.get("response_mask", None)
            if response_mask is None:
                raise ValueError("response_mask is required to align teacher top-k indices.")
            response_lens = response_mask.sum(dim=-1).to(device=topk_indices.device, dtype=torch.long)

        attention_mask = micro_batch.get("attention_mask", None)
        prompt_ids = micro_batch.get("prompts", None)
        if attention_mask is not None and prompt_ids is not None and not prompt_ids.is_nested:
            prompt_width = prompt_ids.shape[1]
            prompt_lens = attention_mask[:, :prompt_width].sum(dim=-1).to(device=topk_indices.device, dtype=torch.long)
        else:
            prompt_lens = seq_lens - response_lens

        total_nnz = int(seq_lens.sum().item())
        topk = topk_indices.shape[-1]
        values = torch.zeros((total_nnz, topk), device=topk_indices.device, dtype=topk_indices.dtype)
        offsets = input_ids.offsets().to(device=topk_indices.device, dtype=torch.long)
        for i in range(topk_indices.shape[0]):
            resp_len = int(response_lens[i].item())
            if resp_len <= 0:
                continue
            start = int(offsets[i].item() + prompt_lens[i].item() - 1)
            end = start + resp_len
            if start < int(offsets[i].item()) or end > int(offsets[i + 1].item()):
                raise ValueError(
                    f"Invalid response top-k alignment for sample {i}: start={start}, end={end}, "
                    f"sequence=({int(offsets[i].item())}, {int(offsets[i + 1].item())})."
                )
            values[start:end] = topk_indices[i, :resp_len].to(device=values.device)
        return values

    def _response_rmpad_locations(
        self, micro_batch: TensorDict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        input_ids = micro_batch["input_ids"]
        if not input_ids.is_nested:
            raise ValueError("response full-vocab alignment expects no-padding nested input_ids.")

        device = input_ids.values().device
        seq_lens = input_ids.offsets().diff().to(device=device, dtype=torch.long)
        response_ids = micro_batch["responses"]
        if response_ids.is_nested:
            response_lens = response_ids.offsets().diff().to(device=device, dtype=torch.long)
            max_response_len = int(tu.get_non_tensor_data(data=micro_batch, key="max_response_len", default=-1))
            if max_response_len < 0:
                max_response_len = int(response_lens.max().item()) if response_lens.numel() > 0 else 0
        else:
            response_mask = micro_batch.get("response_mask", None)
            if response_mask is None:
                raise ValueError("response_mask is required to align full-vocab log-probs.")
            response_lens = response_mask.sum(dim=-1).to(device=device, dtype=torch.long)
            max_response_len = int(response_ids.shape[1])

        attention_mask = micro_batch.get("attention_mask", None)
        prompt_ids = micro_batch.get("prompts", None)
        if attention_mask is not None and prompt_ids is not None and not prompt_ids.is_nested:
            prompt_width = prompt_ids.shape[1]
            prompt_lens = attention_mask[:, :prompt_width].sum(dim=-1).to(device=device, dtype=torch.long)
        else:
            prompt_lens = seq_lens - response_lens

        offsets = input_ids.offsets().to(device=device, dtype=torch.long)
        row_indices = []
        batch_indices = []
        response_positions = []
        for i in range(int(seq_lens.numel())):
            resp_len = int(response_lens[i].item())
            if resp_len <= 0:
                continue
            start = int(offsets[i].item() + prompt_lens[i].item() - 1)
            end = start + resp_len
            if start < int(offsets[i].item()) or end > int(offsets[i + 1].item()):
                raise ValueError(
                    f"Invalid response full-vocab alignment for sample {i}: start={start}, end={end}, "
                    f"sequence=({int(offsets[i].item())}, {int(offsets[i + 1].item())})."
                )
            row_indices.append(torch.arange(start, end, device=device, dtype=torch.long))
            batch_indices.append(torch.full((resp_len,), i, device=device, dtype=torch.long))
            response_positions.append(torch.arange(resp_len, device=device, dtype=torch.long))

        if not row_indices:
            empty = torch.empty((0,), device=device, dtype=torch.long)
            return empty, empty, empty, max_response_len
        return torch.cat(row_indices), torch.cat(batch_indices), torch.cat(response_positions), max_response_len

    def _append_self_distillation_outputs(self, output, output_args, micro_batch: TensorDict) -> dict[str, torch.Tensor]:
        self_distillation_topk = tu.get_non_tensor_data(micro_batch, key="self_distillation_topk", default=None)
        gather_topk_indices = micro_batch.get("gather_topk_indices", None)
        self_distillation_full_vocab = tu.get_non_tensor_data(
            micro_batch, key="self_distillation_full_vocab", default=False
        )
        calculate_vocab_mean_logp = tu.get_non_tensor_data(
            micro_batch,
            key="calculate_vocab_mean_logp",
            default=False,
        )
        if (
            self_distillation_topk is None
            and gather_topk_indices is None
            and not self_distillation_full_vocab
            and not calculate_vocab_mean_logp
        ):
            return {}
        if tu.get_non_tensor_data(micro_batch, key="use_fused_kernels", default=False):
            raise NotImplementedError("MM-OPD loss distillation support requires use_fused_kernels=False.")
        if self.use_ulysses_sp:
            raise NotImplementedError("MM-OPD loss distillation support does not support Ulysses SP yet.")

        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        input_ids = micro_batch["input_ids"]
        if use_remove_padding:
            logits_rmpad = output.logits.squeeze(0)
            temperature_rmpad = output_args["temperature_rmpad"].to(logits_rmpad.device)
            temperature_rmpad = temperature_rmpad.clamp(min=1e-8).to(logits_rmpad.dtype)
            cu_seqlens = input_ids.offsets()
        else:
            logits = output.logits
            temperature = output_args["temperature"].to(logits.device)
            cu_seqlens = input_ids.offsets()
            seq_lengths = cu_seqlens.diff()
            starts = torch.zeros_like(seq_lengths, dtype=torch.int64)
            logits = torch.nested.narrow(logits, 1, starts, seq_lengths, layout=torch.jagged)
            logits_rmpad = torch.cat([item for item in logits.unbind()])
            if temperature.dim() == 0:
                temperature = temperature.repeat(seq_lengths.shape[0])
            if temperature.dim() == 1:
                temperature_rmpad = torch.cat(
                    [temperature[i].expand(int(seq_lengths[i].item())) for i in range(seq_lengths.shape[0])]
                )
            else:
                temperature = torch.nested.narrow(temperature, 1, starts, seq_lengths, layout=torch.jagged)
                temperature_rmpad = torch.cat([item for item in temperature.unbind()])
            temperature_rmpad = temperature_rmpad.clamp(min=1e-8).to(logits_rmpad.dtype)

        row_chunk_size = int(os.environ.get("MMOPD_LOGIT_ROW_CHUNK_SIZE", "1024"))
        if row_chunk_size <= 0:
            row_chunk_size = logits_rmpad.shape[0]

        model_output = {}
        if self_distillation_full_vocab:
            row_indices, batch_indices, response_positions, max_response_len = self._response_rmpad_locations(
                micro_batch
            )
            batch_size = int(cu_seqlens.numel() - 1)
            all_logps = logits_rmpad.new_zeros((batch_size, max_response_len, logits_rmpad.shape[-1]))
            for start in range(0, row_indices.shape[0], row_chunk_size):
                end = min(start + row_chunk_size, row_indices.shape[0])
                selected_rows = row_indices[start:end]
                logits_chunk = logits_rmpad.index_select(0, selected_rows)
                logits_chunk = logits_chunk / temperature_rmpad.index_select(0, selected_rows).unsqueeze(-1)
                logps_chunk = F.log_softmax(logits_chunk, dim=-1).to(logits_rmpad.dtype)
                all_logps[batch_indices[start:end], response_positions[start:end]] = logps_chunk
            model_output["all_logps"] = all_logps

        if self_distillation_topk is None and gather_topk_indices is None:
            return model_output

        topk_logps_chunks = []
        vocab_mean_logp_chunks = []
        if gather_topk_indices is None:
            topk_indices_chunks = []
            topk = min(int(self_distillation_topk), logits_rmpad.shape[-1])
            for start in range(0, logits_rmpad.shape[0], row_chunk_size):
                end = min(start + row_chunk_size, logits_rmpad.shape[0])
                logits_chunk = logits_rmpad[start:end] / temperature_rmpad[start:end].unsqueeze(-1)
                if calculate_vocab_mean_logp:
                    vocab_mean_logp_chunks.append(
                        logits_chunk.mean(dim=-1)
                        - torch.logsumexp(logits_chunk, dim=-1)
                    )
                topk_logits_chunk, topk_indices_chunk = torch.topk(logits_chunk, topk, dim=-1)
                logsumexp_chunk = torch.logsumexp(logits_chunk, dim=-1, keepdim=True)
                topk_logps_chunks.append(topk_logits_chunk - logsumexp_chunk)
                topk_indices_chunks.append(topk_indices_chunk)
            topk_indices_rmpad = torch.cat(topk_indices_chunks, dim=0)
        else:
            topk_indices_rmpad = self._response_topk_to_rmpad(micro_batch, gather_topk_indices)
            for start in range(0, logits_rmpad.shape[0], row_chunk_size):
                end = min(start + row_chunk_size, logits_rmpad.shape[0])
                logits_chunk = logits_rmpad[start:end] / temperature_rmpad[start:end].unsqueeze(-1)
                if calculate_vocab_mean_logp:
                    vocab_mean_logp_chunks.append(
                        logits_chunk.mean(dim=-1)
                        - torch.logsumexp(logits_chunk, dim=-1)
                    )
                topk_indices_chunk = topk_indices_rmpad[start:end]
                topk_logits_chunk = torch.gather(logits_chunk, dim=-1, index=topk_indices_chunk)
                logsumexp_chunk = torch.logsumexp(logits_chunk, dim=-1, keepdim=True)
                topk_logps_chunks.append(topk_logits_chunk - logsumexp_chunk)

        topk_logps_rmpad = torch.cat(topk_logps_chunks, dim=0)
        model_output["topk_logps"] = torch.nested.nested_tensor_from_jagged(topk_logps_rmpad, cu_seqlens)
        if calculate_vocab_mean_logp:
            vocab_mean_logp_rmpad = torch.cat(
                vocab_mean_logp_chunks,
                dim=0,
            )
            model_output["vocab_mean_logp"] = (
                torch.nested.nested_tensor_from_jagged(
                    vocab_mean_logp_rmpad,
                    cu_seqlens,
                )
            )
        if gather_topk_indices is None:
            model_output["topk_indices"] = torch.nested.nested_tensor_from_jagged(topk_indices_rmpad, cu_seqlens)
        return model_output

    def prepare_model_outputs(self, output, output_args, micro_batch: TensorDict, logits_processor_func):
        mmopd_outputs = _append_self_distillation_outputs(self, output, output_args, micro_batch)
        model_output = original_prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func)
        model_output.update(mmopd_outputs)
        return model_output

    def _forward_mmopd_micro_batch(
        self,
        micro_batch: TensorDict,
        *,
        module: Optional[torch.nn.Module] = None,
        topk: Optional[int] = None,
        gather_topk_indices: Optional[torch.Tensor] = None,
        full_vocab: bool = False,
        calculate_entropy: bool = False,
        calculate_vocab_mean_logp: bool = False,
    ) -> dict[str, torch.Tensor]:
        if self.use_ulysses_sp:
            raise NotImplementedError("MM-OPD loss currently does not support Ulysses sequence parallelism.")
        if self.engine_config.use_fused_kernels:
            raise NotImplementedError("MM-OPD loss requires actor_rollout_ref.model.use_fused_kernels=False.")

        if topk is not None:
            tu.assign_non_tensor(micro_batch, self_distillation_topk=topk)
        if gather_topk_indices is not None:
            micro_batch["gather_topk_indices"] = gather_topk_indices.to(micro_batch["input_ids"].device)
            tu.assign_non_tensor(micro_batch, self_distillation_topk=gather_topk_indices.shape[-1])
        if full_vocab:
            tu.assign_non_tensor(micro_batch, self_distillation_full_vocab=True)
        if calculate_entropy:
            tu.assign_non_tensor(micro_batch, calculate_entropy=True)
        if calculate_vocab_mean_logp:
            tu.assign_non_tensor(
                micro_batch,
                calculate_vocab_mean_logp=True,
            )

        model_inputs, output_args = self.prepare_model_inputs(micro_batch=micro_batch)
        target_module = module or self.module
        autocast_dtype = getattr(self, "_autocast_dtype", torch.bfloat16)
        autocast_ctx: ContextManager = (
            nullcontext()
            if autocast_dtype == torch.float32
            else torch.autocast(device_type=get_device_name(), dtype=autocast_dtype)
        )
        with autocast_ctx:
            raw_output = target_module(**model_inputs, use_cache=False)
            return self.prepare_model_outputs(
                output=raw_output,
                output_args=output_args,
                micro_batch=micro_batch,
                logits_processor_func=None,
            )

    def _build_teacher_micro_batch(self, micro_batch: TensorDict) -> TensorDict:
        required_keys = (
            "teacher_prompts",
            "teacher_responses",
            "teacher_input_ids",
            "teacher_attention_mask",
            "teacher_position_ids",
            "teacher_response_mask",
        )
        missing = [key for key in required_keys if key not in micro_batch.keys()]
        if missing:
            raise KeyError(f"MM-OPD loss is missing teacher batch keys: {missing}")

        teacher_batch = TensorDict(
            {
                "prompts": micro_batch["teacher_prompts"],
                "responses": micro_batch["teacher_responses"],
                "input_ids": micro_batch["teacher_input_ids"],
                "attention_mask": micro_batch["teacher_attention_mask"],
                "position_ids": micro_batch["teacher_position_ids"],
                "response_mask": micro_batch["teacher_response_mask"],
            },
            batch_size=micro_batch.batch_size,
            device=micro_batch.device,
        )
        teacher_multi_modal_inputs = tu.get(micro_batch, "teacher_multi_modal_inputs", default=None)
        if teacher_multi_modal_inputs is not None:
            tu.assign_non_tensor(teacher_batch, multi_modal_inputs=teacher_multi_modal_inputs)
        for key in (
            "use_remove_padding",
            "pad_mode",
            "temperature",
            "sp_size",
            "use_fused_kernels",
            "use_dynamic_bsz",
        ):
            if key in micro_batch.keys():
                tu.assign_non_tensor(teacher_batch, **{key: tu.get(micro_batch, key)})
        teacher_batch = left_right_2_no_padding(teacher_batch)
        maybe_fix_3d_position_ids(teacher_batch)
        return teacher_batch

    def _build_privilege_micro_batch(
        self,
        micro_batch: TensorDict,
    ) -> TensorDict:
        required_keys = (
            "privilege_prompts",
            "privilege_input_ids",
            "privilege_attention_mask",
            "privilege_position_ids",
            "teacher_responses",
            "teacher_response_mask",
        )
        missing = [
            key for key in required_keys if key not in micro_batch.keys()
        ]
        if missing:
            raise KeyError(
                "Residual-corrected loss is missing privilege-only batch keys: "
                f"{missing}"
            )

        privilege_batch = TensorDict(
            {
                "prompts": micro_batch["privilege_prompts"],
                "responses": micro_batch["teacher_responses"],
                "input_ids": micro_batch["privilege_input_ids"],
                "attention_mask": micro_batch[
                    "privilege_attention_mask"
                ],
                "position_ids": micro_batch["privilege_position_ids"],
                "response_mask": micro_batch["teacher_response_mask"],
            },
            batch_size=micro_batch.batch_size,
            device=micro_batch.device,
        )
        for key in (
            "use_remove_padding",
            "pad_mode",
            "temperature",
            "sp_size",
            "use_fused_kernels",
            "use_dynamic_bsz",
        ):
            if key in micro_batch.keys():
                tu.assign_non_tensor(
                    privilege_batch,
                    **{key: tu.get(micro_batch, key)},
                )
        privilege_batch = left_right_2_no_padding(privilege_batch)
        maybe_fix_3d_position_ids(privilege_batch)
        return privilege_batch

    def _update_self_distillation_teacher(self, actor_config) -> None:
        sd_config = actor_config.self_distillation
        if sd_config.teacher_mode in {"frozen", "current"}:
            return
        if sd_config.teacher_mode != "ema":
            raise NotImplementedError("MM-OPD currently supports only ema, frozen, or current teacher modes.")
        teacher_module = getattr(self, "self_distillation_teacher_module", None)
        if teacher_module is None:
            raise ValueError("MM-OPD loss requires a separate self-teacher module.")
        update_ema_parameters(teacher_module, self.module, update_rate=sd_config.teacher_update_rate)

    def _union_topk_indices(
        self,
        student_topk_indices: torch.Tensor,
        teacher_topk_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if student_topk_indices.shape != teacher_topk_indices.shape:
            raise ValueError(
                "student and teacher top-k indices must have the same shape for union support, "
                f"got {student_topk_indices.shape} and {teacher_topk_indices.shape}."
            )
        combined = torch.cat([student_topk_indices, teacher_topk_indices], dim=-1)
        support_mask = torch.ones_like(combined, dtype=torch.bool)
        for pos in range(1, combined.shape[-1]):
            duplicate = (combined[..., :pos] == combined[..., pos : pos + 1]).any(dim=-1)
            support_mask[..., pos] = ~duplicate
        return combined.masked_fill(~support_mask, 0), support_mask

    def _masked_metric_mean(self, values: torch.Tensor, loss_mask: torch.Tensor) -> float:
        metric_mask = loss_mask.to(device=values.device, dtype=values.dtype)
        return ((values * metric_mask).sum() / metric_mask.sum().clamp(min=1.0)).detach().item()

    def _mmopd_mode_metrics(self, sd_config) -> dict[str, float]:
        objective_code = {"distill_loss": 0.0, "grpo_opd": 1.0, "rlsd": 2.0}
        strategy_code = {"topk": 0.0, "sampled_token": 1.0, "full_vocab": 2.0}
        topk_source_code = {"student": 0.0, "teacher": 1.0, "union": 2.0}
        return {
            "actor/mmopd_objective": objective_code.get(sd_config.objective, -1.0),
            "actor/mmopd_token_strategy": strategy_code.get(sd_config.token_strategy, -1.0),
            "actor/mmopd_topk_source": topk_source_code.get(sd_config.topk_source, -1.0),
            "actor/mmopd_residual_corrected": float(
                _cfg_get(sd_config, "target_reformulation", "teacher")
                == "residual_corrected"
            ),
            "actor/mmopd_residual_tanh_scale": float(
                _cfg_get(sd_config, "residual_tanh_scale", 10.0)
            ),
        }

    def _add_tensor_metric_means(
        self,
        metrics: dict[str, Any],
        tensor_metrics: dict[str, torch.Tensor],
        loss_mask: torch.Tensor,
    ) -> None:
        for key, value in tensor_metrics.items():
            metrics[f"mmopd_loss/{key}_mean"] = self._masked_metric_mean(value, loss_mask)

    def _maybe_clip_mmopd_opd_token_penalty(
        self,
        penalty: torch.Tensor,
        loss_mask: torch.Tensor,
        sd_config,
        metrics: dict[str, Any],
    ) -> torch.Tensor:
        opd_token_clip = _cfg_get(sd_config, "opd_token_clip", None)
        if opd_token_clip is None:
            return penalty

        clip_value = float(opd_token_clip)
        if clip_value <= 0:
            raise ValueError(f"self_distillation.opd_token_clip must be positive, got {clip_value}")

        clip_mask = (penalty > clip_value).to(penalty.dtype)
        metrics["mmopd_loss/opd_token_clip"] = clip_value
        metrics["mmopd_loss/opd_token_clip_frac"] = self._masked_metric_mean(clip_mask, loss_mask)
        metrics["mmopd_loss/opd_penalty_unclipped_mean"] = self._masked_metric_mean(penalty, loss_mask)
        return penalty.clamp(max=clip_value)

    def _apply_self_distillation_mask(
        self,
        value: torch.Tensor,
        response_mask: torch.Tensor,
        self_distillation_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        loss_mask = response_mask
        if self_distillation_mask is not None:
            loss_mask = loss_mask * self_distillation_mask.unsqueeze(1)
        return value * loss_mask.to(device=value.device, dtype=value.dtype), loss_mask

    @contextmanager
    def _temporary_policy_loss_mode(self, actor_config, mode: str):
        policy_loss = actor_config.policy_loss
        try:
            old_mode = policy_loss.get("loss_mode", "vanilla")
        except AttributeError:
            old_mode = getattr(policy_loss, "loss_mode", "vanilla")

        def set_mode(value: str) -> None:
            object.__setattr__(policy_loss, "loss_mode", value)

        set_mode(mode)
        try:
            yield
        finally:
            set_mode(old_mode)

    @contextmanager
    def _temporary_eval(self, module: torch.nn.Module):
        was_training = module.training
        module.eval()
        try:
            yield
        finally:
            module.train(was_training)

    def _compute_mmopd_forward_bundle(
        self,
        micro_batch: TensorDict,
        teacher_batch: TensorDict,
        *,
        teacher_module: torch.nn.Module,
        sd_config,
        calculate_entropy: bool,
        privilege_batch: Optional[TensorDict] = None,
    ) -> dict[str, Any]:
        token_strategy = sd_config.token_strategy
        topk_source = sd_config.topk_source
        target_reformulation = _cfg_get(
            sd_config,
            "target_reformulation",
            "teacher",
        )

        if token_strategy == "sampled_token":
            student_output = self._forward_mmopd_micro_batch(
                micro_batch,
                calculate_entropy=calculate_entropy,
            )
            with torch.no_grad(), self._temporary_eval(teacher_module):
                teacher_output = self._forward_mmopd_micro_batch(
                    teacher_batch,
                    module=teacher_module,
                )
            return {
                "student_output": student_output,
                "teacher_output": teacher_output,
                "student_log_probs": no_padding_2_padding(student_output["log_probs"], micro_batch),
                "teacher_log_probs": no_padding_2_padding(teacher_output["log_probs"], teacher_batch),
                "student_topk_log_probs": None,
                "teacher_topk_log_probs": None,
                "clean_topk_log_probs": None,
                "privilege_topk_log_probs": None,
                "teacher_vocab_mean_logp": None,
                "privilege_vocab_mean_logp": None,
                "student_all_log_probs": None,
                "teacher_all_log_probs": None,
                "topk_mask": None,
            }

        if token_strategy == "full_vocab":
            student_output = self._forward_mmopd_micro_batch(
                micro_batch,
                full_vocab=True,
                calculate_entropy=calculate_entropy,
            )
            with torch.no_grad(), self._temporary_eval(teacher_module):
                teacher_output = self._forward_mmopd_micro_batch(
                    teacher_batch,
                    full_vocab=True,
                    module=teacher_module,
                )
            return {
                "student_output": student_output,
                "teacher_output": teacher_output,
                "student_log_probs": no_padding_2_padding(student_output["log_probs"], micro_batch),
                "teacher_log_probs": no_padding_2_padding(teacher_output["log_probs"], teacher_batch),
                "student_topk_log_probs": None,
                "teacher_topk_log_probs": None,
                "clean_topk_log_probs": None,
                "privilege_topk_log_probs": None,
                "teacher_vocab_mean_logp": None,
                "privilege_vocab_mean_logp": None,
                "student_all_log_probs": student_output["all_logps"],
                "teacher_all_log_probs": teacher_output["all_logps"],
                "topk_mask": None,
            }

        topk = int(sd_config.distillation_topk)
        clean_topk_log_probs = None
        privilege_topk_log_probs = None
        teacher_vocab_mean_logp = None
        privilege_vocab_mean_logp = None
        if topk_source == "student":
            student_output = self._forward_mmopd_micro_batch(
                micro_batch,
                topk=topk,
                calculate_entropy=calculate_entropy,
            )
            student_topk_log_probs = no_padding_2_padding(student_output["topk_logps"], micro_batch)
            student_topk_indices = no_padding_2_padding(student_output["topk_indices"], micro_batch)
            with torch.no_grad(), self._temporary_eval(teacher_module):
                teacher_output = self._forward_mmopd_micro_batch(
                    teacher_batch,
                    gather_topk_indices=student_topk_indices,
                    module=teacher_module,
                )
            teacher_topk_log_probs = no_padding_2_padding(teacher_output["topk_logps"], teacher_batch)
            topk_mask = None
        elif topk_source == "teacher":
            with torch.no_grad(), self._temporary_eval(teacher_module):
                teacher_output = self._forward_mmopd_micro_batch(
                    teacher_batch,
                    topk=topk,
                    module=teacher_module,
                    calculate_vocab_mean_logp=(
                        target_reformulation == "residual_corrected"
                    ),
                )
            teacher_topk_log_probs = no_padding_2_padding(teacher_output["topk_logps"], teacher_batch)
            teacher_topk_indices = no_padding_2_padding(teacher_output["topk_indices"], teacher_batch)
            student_output = self._forward_mmopd_micro_batch(
                micro_batch,
                gather_topk_indices=teacher_topk_indices,
                calculate_entropy=calculate_entropy,
            )
            student_topk_log_probs = no_padding_2_padding(student_output["topk_logps"], micro_batch)
            topk_mask = None
            if target_reformulation == "residual_corrected":
                if privilege_batch is None:
                    raise ValueError(
                        "residual_corrected requires a privilege-only micro-batch."
                    )
                # B and R use exactly the same detached teacher snapshot and
                # response prefix as T. Only their conditioning views differ.
                with torch.no_grad(), self._temporary_eval(teacher_module):
                    clean_output = self._forward_mmopd_micro_batch(
                        micro_batch,
                        gather_topk_indices=teacher_topk_indices,
                        module=teacher_module,
                    )
                    privilege_output = self._forward_mmopd_micro_batch(
                        privilege_batch,
                        gather_topk_indices=teacher_topk_indices,
                        module=teacher_module,
                        calculate_vocab_mean_logp=True,
                    )
                clean_topk_log_probs = no_padding_2_padding(
                    clean_output["topk_logps"],
                    micro_batch,
                )
                privilege_topk_log_probs = no_padding_2_padding(
                    privilege_output["topk_logps"],
                    privilege_batch,
                )
                teacher_vocab_mean_logp = no_padding_2_padding(
                    teacher_output["vocab_mean_logp"],
                    teacher_batch,
                )
                privilege_vocab_mean_logp = no_padding_2_padding(
                    privilege_output["vocab_mean_logp"],
                    privilege_batch,
                )
        elif topk_source == "union":
            with torch.no_grad(), self._temporary_eval(self.module):
                student_probe = self._forward_mmopd_micro_batch(
                    micro_batch,
                    topk=topk,
                )
            with torch.no_grad(), self._temporary_eval(teacher_module):
                teacher_probe = self._forward_mmopd_micro_batch(
                    teacher_batch,
                    topk=topk,
                    module=teacher_module,
                )
            student_topk_indices = no_padding_2_padding(student_probe["topk_indices"], micro_batch)
            teacher_topk_indices = no_padding_2_padding(teacher_probe["topk_indices"], teacher_batch)
            union_indices, topk_mask = self._union_topk_indices(student_topk_indices, teacher_topk_indices)
            student_output = self._forward_mmopd_micro_batch(
                micro_batch,
                gather_topk_indices=union_indices,
                calculate_entropy=calculate_entropy,
            )
            with torch.no_grad(), self._temporary_eval(teacher_module):
                teacher_output = self._forward_mmopd_micro_batch(
                    teacher_batch,
                    gather_topk_indices=union_indices,
                    module=teacher_module,
                )
            student_topk_log_probs = no_padding_2_padding(student_output["topk_logps"], micro_batch)
            teacher_topk_log_probs = no_padding_2_padding(teacher_output["topk_logps"], teacher_batch)
        else:
            raise ValueError(f"Unsupported MM-OPD topk_source={topk_source!r}.")

        return {
            "student_output": student_output,
            "teacher_output": teacher_output,
            "student_log_probs": no_padding_2_padding(student_output["log_probs"], micro_batch),
            "teacher_log_probs": no_padding_2_padding(teacher_output["log_probs"], teacher_batch),
            "student_topk_log_probs": student_topk_log_probs,
            "teacher_topk_log_probs": teacher_topk_log_probs,
            "clean_topk_log_probs": clean_topk_log_probs,
            "privilege_topk_log_probs": privilege_topk_log_probs,
            "teacher_vocab_mean_logp": teacher_vocab_mean_logp,
            "privilege_vocab_mean_logp": privilege_vocab_mean_logp,
            "student_all_log_probs": None,
            "teacher_all_log_probs": None,
            "topk_mask": topk_mask,
        }

    def train_batch(self, data: TensorDict, loss_function: Callable) -> dict:
        if _is_mmopd_actor_config(_actor_config_from_loss_function(loss_function)):
            return self._train_batch_mmopd(data=data, loss_function=loss_function)
        return original_train_batch(self, data=data, loss_function=loss_function)

    def _train_batch_mmopd(self, data: TensorDict, loss_function: Callable) -> dict:
        actor_config = _actor_config_from_loss_function(loss_function)
        if actor_config is None:
            raise ValueError("MM-OPD loss requires ppo_loss partial with actor config.")
        if actor_config.use_kl_loss:
            raise NotImplementedError("MM-OPD loss does not support actor.use_kl_loss=True.")

        tu.assign_non_tensor(data, sp_size=self.ulysses_sequence_parallel_size)
        batch_num_tokens = data["loss_mask"].sum().to(get_device_id())
        torch.distributed.all_reduce(
            batch_num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
        )
        tu.assign_non_tensor(data, batch_num_tokens=batch_num_tokens.item())
        tu.assign_non_tensor(data, dp_size=self.get_data_parallel_size())

        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )
        output_lst = []
        self.optimizer_zero_grad()

        sd_config = actor_config.self_distillation
        teacher_module = getattr(self, "self_distillation_teacher_module", None)
        if sd_config.teacher_mode == "current":
            teacher_module = self.module
        elif teacher_module is None:
            raise ValueError("MM-OPD loss requires a separate self-teacher module.")
        if sd_config.teacher_mode != "current":
            teacher_module.eval()

        scaler = getattr(self, "scaler", None)
        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            response_mask = micro_batch["response_mask"].to(torch.float32)
            old_log_probs = micro_batch.get("old_log_probs", None)
            rollout_is_weights = micro_batch.get("rollout_is_weights", None)
            self_distillation_mask = micro_batch.get("self_distillation_mask", None)
            teacher_batch = self._build_teacher_micro_batch(micro_batch)
            target_reformulation = _cfg_get(
                sd_config,
                "target_reformulation",
                "teacher",
            )
            privilege_batch = None
            if target_reformulation == "residual_corrected":
                privilege_batch = self._build_privilege_micro_batch(
                    micro_batch
                )

            bundle = self._compute_mmopd_forward_bundle(
                micro_batch,
                teacher_batch,
                teacher_module=teacher_module,
                sd_config=sd_config,
                calculate_entropy=tu.get_non_tensor_data(micro_batch, key="calculate_entropy", default=False),
                privilege_batch=privilege_batch,
            )
            student_output = bundle["student_output"]

            if sd_config.objective == "distill_loss":
                mmopd_loss, mmopd_metrics = compute_mmopd_loss(
                    student_log_probs=bundle["student_log_probs"],
                    teacher_log_probs=bundle["teacher_log_probs"],
                    response_mask=response_mask,
                    self_distillation_config=sd_config,
                    old_log_probs=old_log_probs,
                    student_all_log_probs=bundle["student_all_log_probs"],
                    teacher_all_log_probs=bundle["teacher_all_log_probs"],
                    student_topk_log_probs=bundle["student_topk_log_probs"],
                    teacher_topk_log_probs=bundle["teacher_topk_log_probs"],
                    clean_topk_log_probs=bundle["clean_topk_log_probs"],
                    privilege_topk_log_probs=bundle[
                        "privilege_topk_log_probs"
                    ],
                    teacher_vocab_mean_logp=bundle[
                        "teacher_vocab_mean_logp"
                    ],
                    privilege_vocab_mean_logp=bundle[
                        "privilege_vocab_mean_logp"
                    ],
                    topk_mask=bundle["topk_mask"],
                    self_distillation_mask=self_distillation_mask,
                    loss_agg_mode=actor_config.loss_agg_mode,
                    rollout_is_weights=rollout_is_weights,
                    dp_size=data["dp_size"],
                    batch_num_tokens=data["batch_num_tokens"],
                    global_batch_size=tu.get_non_tensor_data(data=data, key="global_batch_size", default=None),
                    loss_scale_factor=actor_config.loss_scale_factor,
                )

                metrics = {
                    "actor/pg_loss": mmopd_loss.detach().item(),
                    "actor/mmopd_loss": mmopd_loss.detach().item(),
                }
                metrics.update(self._mmopd_mode_metrics(sd_config))
                metrics.update(mmopd_metrics)

                entropy = student_output.get("entropy", None)
                loss = mmopd_loss
                if entropy is not None and actor_config.entropy_coeff != 0:
                    entropy = no_padding_2_padding(entropy, micro_batch)
                    from verl.trainer.ppo.core_algos import agg_loss

                    entropy_loss = agg_loss(
                        loss_mat=entropy,
                        loss_mask=response_mask,
                        loss_agg_mode=actor_config.loss_agg_mode,
                        dp_size=data["dp_size"],
                        batch_num_tokens=data["batch_num_tokens"],
                        global_batch_size=tu.get_non_tensor_data(data=data, key="global_batch_size", default=None),
                        loss_scale_factor=actor_config.loss_scale_factor,
                    )
                    loss = loss - actor_config.entropy_coeff * entropy_loss
                    metrics["actor/entropy_loss"] = entropy_loss.detach().item()
            elif sd_config.objective == "grpo_opd":
                if "advantages" not in micro_batch.keys():
                    raise KeyError("MM-OPD grpo_opd objective requires advantages in the actor micro-batch.")
                if sd_config.token_strategy == "topk":
                    opd_penalty, penalty_metrics = compute_topk_penalty(
                        bundle["student_topk_log_probs"].detach(),
                        bundle["teacher_topk_log_probs"].detach(),
                        sd_config,
                        topk_mask=bundle["topk_mask"],
                    )
                elif sd_config.token_strategy == "full_vocab":
                    opd_penalty, penalty_metrics = compute_full_vocab_penalty(
                        bundle["student_all_log_probs"].detach(),
                        bundle["teacher_all_log_probs"].detach(),
                        sd_config,
                    )
                else:
                    opd_penalty = compute_sampled_token_penalty(
                        bundle["student_log_probs"].detach(),
                        bundle["teacher_log_probs"].detach(),
                    )
                    penalty_metrics = {"opd_penalty": opd_penalty.detach()}

                opd_penalty_for_adv, loss_mask = self._apply_self_distillation_mask(
                    opd_penalty.detach(),
                    response_mask,
                    self_distillation_mask,
                )
                clip_metrics = {}
                if sd_config.token_strategy in {"topk", "full_vocab"} and _cfg_get(
                    sd_config,
                    "opd_token_clip",
                    None,
                ) is not None:
                    opd_penalty_for_adv = self._maybe_clip_mmopd_opd_token_penalty(
                        opd_penalty_for_adv,
                        loss_mask,
                        sd_config,
                        metrics=clip_metrics,
                    )
                    penalty_metrics = dict(penalty_metrics)
                    penalty_metrics["opd_penalty"] = opd_penalty_for_adv.detach()
                micro_batch["advantages"] = micro_batch["advantages"] - sd_config.opd_kl_coef * opd_penalty_for_adv.to(
                    micro_batch["advantages"].dtype
                )
                base_policy_loss_mode = _cfg_get(sd_config, "base_policy_loss_mode", "vanilla")
                with self._temporary_policy_loss_mode(actor_config, base_policy_loss_mode):
                    loss, metrics = loss_function(
                        model_output=student_output,
                        data=micro_batch,
                        dp_group=self.get_data_parallel_group(),
                    )
                metrics.update(self._mmopd_mode_metrics(sd_config))
                self._add_tensor_metric_means(metrics, penalty_metrics, loss_mask)
                metrics.update(clip_metrics)
                metrics["mmopd_loss/opd_kl_coef"] = sd_config.opd_kl_coef
            elif sd_config.objective == "rlsd":
                if "advantages" not in micro_batch.keys():
                    raise KeyError("MM-OPD rlsd objective requires advantages in the actor micro-batch.")

                advantages = micro_batch["advantages"]
                loss_mask = response_mask
                if self_distillation_mask is not None:
                    loss_mask = loss_mask * self_distillation_mask.unsqueeze(1)

                evidence_log_ratio = (bundle["teacher_log_probs"].detach() - bundle["student_log_probs"].detach()).clamp(
                    min=-20.0,
                    max=20.0,
                )
                direction = torch.sign(advantages.detach()).to(evidence_log_ratio.dtype)
                raw_weight = torch.exp((direction * evidence_log_ratio).clamp(min=-20.0, max=20.0))

                rlsd_clip = _cfg_get(sd_config, "rlsd_clip", 0.2)
                clipped_weight = raw_weight
                if rlsd_clip is not None:
                    clip_value = float(rlsd_clip)
                    if not 0.0 <= clip_value < 1.0:
                        raise ValueError(f"self_distillation.rlsd_clip must be in [0,1), got {clip_value}")
                    clipped_weight = raw_weight.clamp(min=1.0 - clip_value, max=1.0 + clip_value)

                rlsd_lambda = float(_cfg_get(sd_config, "rlsd_lambda", 0.5))
                if not 0.0 <= rlsd_lambda <= 1.0:
                    raise ValueError(f"self_distillation.rlsd_lambda must be in [0,1], got {rlsd_lambda}")
                rlsd_weight = 1.0 + rlsd_lambda * (clipped_weight - 1.0)
                active_mask = loss_mask.to(device=rlsd_weight.device, dtype=torch.bool)
                rlsd_weight = torch.where(active_mask, rlsd_weight, torch.ones_like(rlsd_weight))
                micro_batch["advantages"] = advantages * rlsd_weight.to(advantages.dtype)

                base_policy_loss_mode = _cfg_get(sd_config, "base_policy_loss_mode", "vanilla")
                with self._temporary_policy_loss_mode(actor_config, base_policy_loss_mode):
                    loss, metrics = loss_function(
                        model_output=student_output,
                        data=micro_batch,
                        dp_group=self.get_data_parallel_group(),
                    )
                metrics.update(self._mmopd_mode_metrics(sd_config))
                metrics["mmopd_loss/rlsd_lambda"] = rlsd_lambda
                metrics["mmopd_loss/rlsd_evidence_log_ratio_mean"] = self._masked_metric_mean(
                    evidence_log_ratio,
                    loss_mask,
                )
                metrics["mmopd_loss/rlsd_raw_weight_mean"] = self._masked_metric_mean(raw_weight, loss_mask)
                metrics["mmopd_loss/rlsd_weight_mean"] = self._masked_metric_mean(rlsd_weight, loss_mask)
                metrics["mmopd_loss/rlsd_adv_abs_mean_before"] = self._masked_metric_mean(
                    advantages.detach().abs(),
                    loss_mask,
                )
                metrics["mmopd_loss/rlsd_adv_abs_mean_after"] = self._masked_metric_mean(
                    micro_batch["advantages"].detach().abs(),
                    loss_mask,
                )
                if rlsd_clip is not None:
                    clip_value = float(rlsd_clip)
                    clipped = (raw_weight < 1.0 - clip_value) | (raw_weight > 1.0 + clip_value)
                    metrics["mmopd_loss/rlsd_clip"] = clip_value
                    metrics["mmopd_loss/rlsd_clip_frac"] = self._masked_metric_mean(
                        clipped.to(raw_weight.dtype),
                        loss_mask,
                    )
            else:
                raise ValueError(f"Unsupported MM-OPD objective={sd_config.objective!r}.")

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            output_lst.append({"model_output": {}, "loss": loss.detach().item(), "metrics": metrics})

        grad_norm = self.optimizer_step()
        if isinstance(grad_norm, torch.Tensor):
            grad_norm_value = float(grad_norm.detach().float().item())
        else:
            grad_norm_value = float(grad_norm)
        if math.isfinite(grad_norm_value):
            self._update_self_distillation_teacher(actor_config)
        outputs = postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)
        if self.is_mp_src_rank_with_outputs():
            outputs["metrics"]["grad_norm"] = grad_norm_value
        return outputs

    FSDPEngineWithLMHead.set_self_distillation_teacher = set_self_distillation_teacher
    FSDPEngineWithLMHead._response_topk_to_rmpad = _response_topk_to_rmpad
    FSDPEngineWithLMHead._response_rmpad_locations = _response_rmpad_locations
    FSDPEngineWithLMHead._forward_mmopd_micro_batch = _forward_mmopd_micro_batch
    FSDPEngineWithLMHead._build_teacher_micro_batch = _build_teacher_micro_batch
    FSDPEngineWithLMHead._build_privilege_micro_batch = (
        _build_privilege_micro_batch
    )
    FSDPEngineWithLMHead._update_self_distillation_teacher = _update_self_distillation_teacher
    FSDPEngineWithLMHead._union_topk_indices = _union_topk_indices
    FSDPEngineWithLMHead._masked_metric_mean = _masked_metric_mean
    FSDPEngineWithLMHead._mmopd_mode_metrics = _mmopd_mode_metrics
    FSDPEngineWithLMHead._add_tensor_metric_means = _add_tensor_metric_means
    FSDPEngineWithLMHead._maybe_clip_mmopd_opd_token_penalty = _maybe_clip_mmopd_opd_token_penalty
    FSDPEngineWithLMHead._apply_self_distillation_mask = _apply_self_distillation_mask
    FSDPEngineWithLMHead._temporary_policy_loss_mode = _temporary_policy_loss_mode
    FSDPEngineWithLMHead._temporary_eval = _temporary_eval
    FSDPEngineWithLMHead._compute_mmopd_forward_bundle = _compute_mmopd_forward_bundle
    FSDPEngineWithLMHead.prepare_model_outputs = prepare_model_outputs
    FSDPEngineWithLMHead.train_batch = train_batch
    FSDPEngineWithLMHead._train_batch_mmopd = _train_batch_mmopd
    FSDPEngineWithLMHead._mm_opd_loss_patched = True
    transformer_impl.update_ema_parameters = update_ema_parameters


def _patch_accelerate_init_on_device() -> None:
    """Initialize parameters on a device using supported constructor arguments.

    Forward only ``requires_grad`` so Hugging Face metadata such as
    ``_is_hf_initialized`` is not passed to ``torch.nn.Parameter``.
    """

    from contextlib import contextmanager

    import accelerate.big_modeling as big_modeling
    import torch
    import torch.nn as nn

    if getattr(big_modeling.init_on_device, "_mm_opd_loss_patched", False):
        return

    @contextmanager
    def init_on_device(device, include_buffers: Optional[bool] = None):
        from accelerate.utils import parse_flag_from_env
        from accelerate.utils.versions import is_torch_version

        if include_buffers is None:
            include_buffers = parse_flag_from_env("ACCELERATE_INIT_INCLUDE_BUFFERS", False)
        if is_torch_version(">=", "2.0") and include_buffers:
            with device:
                yield
            return

        old_register_parameter = nn.Module.register_parameter
        if include_buffers:
            old_register_buffer = nn.Module.register_buffer

        def register_empty_parameter(module, name, param):
            old_register_parameter(module, name, param)
            if param is not None:
                param_cls = type(module._parameters[name])
                kwargs = {"requires_grad": param.requires_grad}
                module._parameters[name] = param_cls(
                    module._parameters[name].to(device), **kwargs
                )

        def register_empty_buffer(module, name, buffer, persistent=True):
            old_register_buffer(module, name, buffer, persistent=persistent)
            if buffer is not None:
                module._buffers[name] = module._buffers[name].to(device)

        try:
            nn.Module.register_parameter = register_empty_parameter
            if include_buffers:
                nn.Module.register_buffer = register_empty_buffer
            yield
        finally:
            nn.Module.register_parameter = old_register_parameter
            if include_buffers:
                nn.Module.register_buffer = old_register_buffer

    init_on_device._mm_opd_loss_patched = True
    big_modeling.init_on_device = init_on_device


def install_verl_runtime_patches() -> None:
    """Register MM-OPD training functions and model initialization fixes."""

    _patch_accelerate_init_on_device()
    _patch_core_algos()
    _patch_reward_free_mmopd_trainer()
    _patch_fsdp_engine()
