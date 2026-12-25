"""Privileged teacher-prompt tensor construction for MM-OPD loss."""

from __future__ import annotations

from typing import Any, Optional

import ray
import torch

from mm_opd.prompting.teacher_view import (
    build_privilege_only_messages,
    build_teacher_messages,
)
from verl.experimental.agent_loop import AgentLoopManager, AgentLoopWorker
from verl.utils.chat_template import apply_chat_template
from verl.utils.tokenizer import build_multimodal_processor_inputs, normalize_token_ids


def _normalize_scalar(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y"}:
            return True
        if normalized in {"false", "0", "no", "n", ""}:
            return False
    return bool(value)


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "items"):
        return {key: item for key, item in value.items()}
    return dict(value)


class PrivilegedTeacherWorkerMixin:
    """Build teacher and privilege-only inputs for distillation."""

    def __init__(self, config, llm_client, teacher_client=None, *args, **kwargs):
        mm_opd_config = config.get("mm_opd", {})
        sd_config = config.actor_rollout_ref.actor.get("self_distillation", {})
        self.mm_opd_loss_enabled = config.actor_rollout_ref.actor.policy_loss.loss_mode == "mmopd"
        self.mm_opd_teacher_include_image = _as_bool(
            sd_config.get("teacher_include_image", mm_opd_config.get("teacher_include_image", True))
        )
        self.mm_opd_target_reformulation = str(
            sd_config.get("target_reformulation", "teacher")
        )
        self.mm_opd_max_teacher_prompt_length = int(
            mm_opd_config.get("max_teacher_prompt_length", config.actor_rollout_ref.rollout.prompt_length)
        )

        super().__init__(config, llm_client, teacher_client, *args, **kwargs)
        self.apply_chat_template_kwargs = config.data.get("apply_chat_template_kwargs", {})
        teacher_apply_chat_template_kwargs = mm_opd_config.get("teacher_apply_chat_template_kwargs", None)
        if teacher_apply_chat_template_kwargs is None:
            self.teacher_apply_chat_template_kwargs = self.apply_chat_template_kwargs
        else:
            self.teacher_apply_chat_template_kwargs = {
                **_as_dict(self.apply_chat_template_kwargs),
                **_as_dict(teacher_apply_chat_template_kwargs),
            }

    def _teacher_record(self, sample_kwargs: Optional[dict[str, Any]]) -> dict[str, Any]:
        if sample_kwargs is None:
            raise ValueError("Privileged teacher prompting requires per-sample dataset fields.")
        record = {
            "question": _normalize_scalar(sample_kwargs.get("question")),
            "image": _normalize_scalar(sample_kwargs.get("image")),
            "images": _normalize_scalar(sample_kwargs.get("images", sample_kwargs.get("image"))),
            "teacher_info": _normalize_scalar(sample_kwargs.get("teacher_info")),
            "answer": _normalize_scalar(sample_kwargs.get("answer")),
            "data_source": _normalize_scalar(sample_kwargs.get("data_source")),
        }
        return record

    def _teacher_should_include_image(self) -> bool:
        return self.mm_opd_teacher_include_image

    def _teacher_multi_modal_data(self, output, record: dict[str, Any]) -> dict[str, Any]:
        if not self._teacher_should_include_image():
            return {}
        images = (output.multi_modal_data or {}).get("images") or record.get("images")
        if hasattr(images, "tolist"):
            images = images.tolist()
        if not images:
            raise ValueError(
                "MM-OPD teacher_include_image=True requires image data, "
                "but the shared student image field is empty."
            )
        record["images"] = images
        return {"images": images}

    def _teacher_mm_processor_kwargs(
        self,
        output,
        teacher_multi_modal_data: dict[str, Any],
    ) -> dict[str, Any]:
        if output.mm_processor_kwargs is not None:
            return output.mm_processor_kwargs
        return self._get_mm_processor_kwargs(
            teacher_multi_modal_data.get("audios") if teacher_multi_modal_data else None
        )

    def _encode_messages(
        self,
        output,
        messages: list[dict[str, Any]],
        multi_modal_data: dict[str, Any],
        *,
        view_name: str,
        text_only: bool = False,
    ) -> tuple[list[int], dict[str, torch.Tensor], dict[str, Any]]:
        if text_only and multi_modal_data:
            raise ValueError(f"Text-only {view_name} views cannot contain multimodal data.")
        if multi_modal_data and self.processor is None:
            raise ValueError(
                f"Image-bearing {view_name} views require a multimodal "
                "student processor."
            )

        mm_processor_kwargs = (
            {}
            if text_only
            else self._teacher_mm_processor_kwargs(
                output,
                multi_modal_data,
            )
        )
        if self.processor is not None:
            raw_prompt = apply_chat_template(
                self.processor,
                messages,
                add_generation_prompt=True,
                tokenize=False,
                **self.teacher_apply_chat_template_kwargs,
            )
            model_inputs = build_multimodal_processor_inputs(
                self.processor,
                text=[raw_prompt],
                images=multi_modal_data.get("images"),
                videos=multi_modal_data.get("videos"),
                audio=multi_modal_data.get("audios"),
                mm_processor_kwargs=mm_processor_kwargs,
            )
            prompt_ids = normalize_token_ids(model_inputs.pop("input_ids"))
            model_inputs.pop("attention_mask", None)
            multi_modal_inputs = {}
            if len(model_inputs) > 0:
                multi_modal_inputs = dict(model_inputs.convert_to_tensors("pt"))
                image_grid_thw = multi_modal_inputs.get("image_grid_thw")
                if image_grid_thw is not None:
                    images_seqlens = torch.repeat_interleave(
                        image_grid_thw[:, 1] * image_grid_thw[:, 2],
                        image_grid_thw[:, 0],
                    )
                    multi_modal_inputs["images_seqlens"] = images_seqlens
        else:
            prompt_ids = normalize_token_ids(
                apply_chat_template(
                    self.tokenizer,
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    **self.teacher_apply_chat_template_kwargs,
                )
            )
            multi_modal_inputs = {}

        if len(prompt_ids) > self.mm_opd_max_teacher_prompt_length:
            raise ValueError(
                f"{view_name} prompt has {len(prompt_ids)} tokens, exceeding "
                f"mm_opd.max_teacher_prompt_length={self.mm_opd_max_teacher_prompt_length}."
            )
        return prompt_ids, multi_modal_inputs, mm_processor_kwargs

    def _encode_teacher_prompt(
        self,
        output,
        record: dict[str, Any],
        teacher_multi_modal_data: dict[str, Any],
    ) -> tuple[list[int], dict[str, torch.Tensor], dict[str, Any]]:
        messages = build_teacher_messages(
            record,
            teacher_include_image=self.mm_opd_teacher_include_image,
        )
        return self._encode_messages(
            output,
            messages,
            teacher_multi_modal_data,
            view_name="privileged teacher",
        )

    def _encode_privilege_only_prompt(
        self,
        output,
        record: dict[str, Any],
    ) -> tuple[list[int], dict[str, torch.Tensor], dict[str, Any]]:
        return self._encode_messages(
            output,
            build_privilege_only_messages(record),
            {},
            view_name="privilege-only",
            text_only=True,
        )

    async def _compute_teacher_logprobs(
        self,
        output,
        prompt_ids: list[int],
        response_ids: list[int],
        validate: bool,
        sample_kwargs: Optional[dict[str, Any]] = None,
    ) -> None:
        if not self.mm_opd_loss_enabled or validate:
            return

        record = self._teacher_record(sample_kwargs)
        record["images"] = (output.multi_modal_data or {}).get("images") or record.get("images")
        teacher_multi_modal_data = self._teacher_multi_modal_data(output, record)
        teacher_prompt_ids, teacher_multi_modal_inputs, teacher_mm_processor_kwargs = self._encode_teacher_prompt(
            output,
            record,
            teacher_multi_modal_data,
        )
        privilege_prompt = None
        if self.mm_opd_target_reformulation == "residual_corrected":
            privilege_prompt = self._encode_privilege_only_prompt(
                output,
                record,
            )

        prompt_output = self._pad_token_ids(
            teacher_prompt_ids,
            max_length=self.mm_opd_max_teacher_prompt_length,
            padding_side="left",
            return_attention_mask=True,
        )
        response_output = self._pad_token_ids(
            response_ids,
            max_length=self.rollout_config.response_length,
            padding_side="right",
            return_attention_mask=True,
        )
        response_mask_output = self._pad_token_ids(
            output.response_mask,
            max_length=self.rollout_config.response_length,
            padding_side="right",
            return_attention_mask=False,
        )

        teacher_attention_mask = torch.cat([prompt_output["attention_mask"], response_output["attention_mask"]], dim=1)
        teacher_input_ids = torch.cat([prompt_output["input_ids"], response_output["input_ids"]], dim=1)
        teacher_response_mask = response_mask_output["input_ids"] * response_output["attention_mask"]
        teacher_position_ids = self._compute_position_ids(
            teacher_input_ids,
            teacher_attention_mask,
            teacher_multi_modal_inputs,
            teacher_mm_processor_kwargs,
        )

        output.extra_fields["teacher_prompts"] = prompt_output["input_ids"]
        output.extra_fields["teacher_responses"] = response_output["input_ids"]
        output.extra_fields["teacher_input_ids"] = teacher_input_ids
        output.extra_fields["teacher_attention_mask"] = teacher_attention_mask
        output.extra_fields["teacher_position_ids"] = teacher_position_ids
        output.extra_fields["teacher_response_mask"] = teacher_response_mask
        output.extra_fields["self_distillation_mask"] = torch.ones(1, dtype=torch.float32)
        if teacher_multi_modal_inputs:
            output.extra_fields["teacher_multi_modal_inputs"] = teacher_multi_modal_inputs
        if privilege_prompt is not None:
            (
                privilege_prompt_ids,
                privilege_multi_modal_inputs,
                privilege_mm_processor_kwargs,
            ) = privilege_prompt
            privilege_prompt_output = self._pad_token_ids(
                privilege_prompt_ids,
                max_length=self.mm_opd_max_teacher_prompt_length,
                padding_side="left",
                return_attention_mask=True,
            )
            privilege_attention_mask = torch.cat(
                [
                    privilege_prompt_output["attention_mask"],
                    response_output["attention_mask"],
                ],
                dim=1,
            )
            privilege_input_ids = torch.cat(
                [
                    privilege_prompt_output["input_ids"],
                    response_output["input_ids"],
                ],
                dim=1,
            )
            privilege_position_ids = self._compute_position_ids(
                privilege_input_ids,
                privilege_attention_mask,
                privilege_multi_modal_inputs,
                privilege_mm_processor_kwargs,
            )
            output.extra_fields["privilege_prompts"] = (
                privilege_prompt_output["input_ids"]
            )
            output.extra_fields["privilege_input_ids"] = privilege_input_ids
            output.extra_fields["privilege_attention_mask"] = (
                privilege_attention_mask
            )
            output.extra_fields["privilege_position_ids"] = (
                privilege_position_ids
            )


class MMOPDAgentLoopWorker(PrivilegedTeacherWorkerMixin, AgentLoopWorker):
    """Agent-loop worker with privileged teacher context."""

    _SELF_DISTILLATION_TENSOR_KEYS = (
        "teacher_prompts",
        "teacher_responses",
        "teacher_input_ids",
        "teacher_attention_mask",
        "teacher_position_ids",
        "teacher_response_mask",
        "privilege_prompts",
        "privilege_input_ids",
        "privilege_attention_mask",
        "privilege_position_ids",
        "self_distillation_mask",
    )

    def _postprocess(self, inputs, input_non_tensor_batch: dict | None = None, validate: bool = False):
        data = super()._postprocess(
            inputs=inputs,
            input_non_tensor_batch=input_non_tensor_batch,
            validate=validate,
        )
        if not self.mm_opd_loss_enabled:
            return data

        for key in self._SELF_DISTILLATION_TENSOR_KEYS:
            if key in data.batch.keys():
                continue
            values = data.non_tensor_batch.pop(key, None)
            if values is None:
                continue
            if not all(isinstance(value, torch.Tensor) for value in values):
                raise TypeError(f"MM-OPD expected tensor extra field {key!r}, got non-tensor values.")
            data.batch[key] = torch.cat(list(values), dim=0)
        data.check_consistency()
        return data


class MMOPDAgentLoopManager(AgentLoopManager):
    """Create MM-OPD rollout workers."""

    def __init__(self, *args, **kwargs):
        self.agent_loop_workers_class = ray.remote(MMOPDAgentLoopWorker)
        super().__init__(*args, **kwargs)
