"""MM-OPD prompt construction and teacher-output alignment helpers."""

from __future__ import annotations

from typing import Any, Mapping

import torch


def required_columns() -> set[str]:
    return {"question", "image", "teacher_info", "answer"}


def _as_text(value: Any, field_name: str) -> str:
    if value is None:
        raise ValueError(f"MM-OPD field {field_name!r} must not be null.")
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    text = str(value).strip()
    if not text:
        raise ValueError(f"MM-OPD field {field_name!r} must not be empty.")
    return text


def _image_value(record: Mapping[str, Any]) -> Any:
    return record.get("image")


def validate_record(record: Mapping[str, Any]) -> None:
    missing = sorted(required_columns() - set(record))
    if missing:
        raise KeyError(f"MM-OPD record is missing required fields: {missing}.")

    _as_text(record["question"], "question")
    _as_text(record["answer"], "answer")
    _as_text(record["teacher_info"], "teacher_info")

    images = _image_value(record)
    if images is None or len(images) == 0:
        raise ValueError("MM-OPD field 'image' must contain at least one student-side image.")


def build_student_messages(record: Mapping[str, Any]) -> list[dict[str, str]]:
    """Build the visual student prompt while preserving one placeholder per image."""
    question = _as_text(record.get("question"), "question")
    images = _image_value(record)
    if isinstance(images, (str, Mapping)):
        images = [images]
    if images is None or len(images) == 0:
        raise ValueError("MM-OPD field 'image' must contain at least one student-side image.")
    content = "\n".join(["<image>"] * len(images) + [question])
    return [{"role": "user", "content": content}]


def build_teacher_messages(
    record: Mapping[str, Any],
    *,
    teacher_include_image: bool = True,
) -> list[dict[str, Any]]:
    """Build the teacher input from image, privileged notes, and question."""
    validate_record(record)

    question = _as_text(record["question"], "question")
    teacher_info = _as_text(record["teacher_info"], "teacher_info")

    text = f"{teacher_info}\n{question}"

    if teacher_include_image:
        images = _image_value(record)
        if isinstance(images, (str, Mapping)):
            images = [images]
        image_content = [{"type": "image"} for _ in images]
        content: str | list[dict[str, str]] = [*image_content, {"type": "text", "text": text}]
    else:
        content = text
    return [{"role": "user", "content": content}]


def build_privilege_only_messages(
    record: Mapping[str, Any],
) -> list[dict[str, str]]:
    """Build a text-only teacher view containing ``teacher_info``.

    Scoring uses the same student-generated response prefix as the other views.
    """

    validate_record(record)
    teacher_info = _as_text(record["teacher_info"], "teacher_info")
    return [{"role": "user", "content": teacher_info}]


def align_teacher_response_outputs(
    teacher_ids: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    *,
    teacher_prompt_length: int,
    student_prompt_length: int,
    response_length: int,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align privileged-prompt teacher scores with the student's prompt width.

    The trainer masks prompt tokens, so prompt rows are placeholders. Response rows
    retain the teacher scores for the student's sampled response.
    """
    if teacher_ids.shape != teacher_logprobs.shape:
        raise ValueError(
            f"Teacher ids and logprobs must have the same shape, got {teacher_ids.shape} and {teacher_logprobs.shape}."
        )
    if teacher_ids.ndim != 2:
        raise ValueError(f"Expected rank-2 teacher outputs [sequence, topk], got shape {teacher_ids.shape}.")

    expected_length = teacher_prompt_length + response_length
    if teacher_ids.shape[0] != expected_length:
        raise ValueError(
            f"Teacher output sequence length {teacher_ids.shape[0]} does not match "
            f"teacher_prompt_length + response_length ({expected_length})."
        )

    response_slice = slice(teacher_prompt_length, expected_length)
    prefix_ids = torch.full(
        (student_prompt_length, teacher_ids.shape[1]),
        fill_value=pad_token_id,
        dtype=teacher_ids.dtype,
        device=teacher_ids.device,
    )
    prefix_logprobs = torch.zeros(
        (student_prompt_length, teacher_logprobs.shape[1]),
        dtype=teacher_logprobs.dtype,
        device=teacher_logprobs.device,
    )
    return (
        torch.cat([prefix_ids, teacher_ids[response_slice]], dim=0),
        torch.cat([prefix_logprobs, teacher_logprobs[response_slice]], dim=0),
    )
