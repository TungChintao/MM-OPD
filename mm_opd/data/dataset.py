"""Load MM-OPD samples and preserve privileged fields for the teacher."""

from __future__ import annotations

import copy
import inspect
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from verl.utils.dataset.rl_dataset import RLHFDataset

from mm_opd.prompting.teacher_view import (
    build_student_messages,
    required_columns,
    validate_record,
)


def _ensure_supported_verl_dataset() -> None:
    missing = [
        name
        for name in ("_build_messages", "_process_multi_modal_info", "process_multi_modal_info")
        if not hasattr(RLHFDataset, name)
    ]
    if missing:
        raise ImportError(
            "MM-OPD requires the vendored verl RLHFDataset multimodal helpers, "
            f"but {RLHFDataset.__module__}.RLHFDataset is missing {missing}. "
            "Run scripts/setup_verl.sh in the target environment or ensure "
            "MM-OPD/verl is before other verl checkouts on PYTHONPATH."
        )
    signature = inspect.signature(RLHFDataset._build_messages)
    if "key" not in signature.parameters:
        raise ImportError(
            "MM-OPD requires RLHFDataset._build_messages(example, key). "
            f"Found signature {signature}; ensure MM-OPD/verl is the active verl checkout."
        )


_ensure_supported_verl_dataset()


def _resolve_image_value(value: Any, *, data_root: Path | None) -> Any:
    """Resolve local image paths under the dataset root, including nested records."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, str):
        path = Path(value)
        if path.is_absolute() or urlsplit(value).scheme:
            return value
        if data_root is None:
            raise ValueError(
                "Relative MM-OPD image paths require data.data_root. "
                "Set +data.data_root=/path/to/MM-OPD-32K when launching training."
            )
        if path.parts and path.parts[0] == "MM-OPD-32K":
            path = Path(*path.parts[1:])
        return str(data_root / path)
    if isinstance(value, dict):
        image = dict(value)
        for key in ("image", "image_url"):
            if isinstance(image.get(key), str):
                image[key] = _resolve_image_value(image[key], data_root=data_root)
        return image
    if isinstance(value, (list, tuple)):
        return [_resolve_image_value(image, data_root=data_root) for image in value]
    return value


def _normalize_image_value(value: Any, *, max_pixels: int | None = None) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    image_kwargs: dict[str, int] = {}
    if max_pixels is not None:
        image_kwargs["max_pixels"] = max_pixels
    if isinstance(value, str):
        return [{"image": value, **image_kwargs}]
    if isinstance(value, dict):
        item = dict(value)
        for key, item_value in image_kwargs.items():
            item.setdefault(key, item_value)
        return [item]
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list):
        normalized = []
        for item in value:
            if isinstance(item, str):
                normalized.append({"image": item, **image_kwargs})
            else:
                item = dict(item) if isinstance(item, dict) else item
                if isinstance(item, dict):
                    for key, item_value in image_kwargs.items():
                        item.setdefault(key, item_value)
                normalized.append(item)
        return normalized
    raise TypeError(f"MM-OPD field 'image' must be a path, dict, or list, got {type(value).__name__}.")


class MMOPDDataset(RLHFDataset):
    """Generate student image prompts while preserving teacher-only metadata."""

    def __init__(self, data_files, tokenizer, config, processor=None, max_samples=-1):
        data_root = config.get("data_root", None)
        self.mm_opd_data_root = Path(data_root).expanduser().resolve() if data_root else None
        self.mm_opd_image_max_pixels = None
        if config is not None:
            max_pixels = config.get("mm_opd_image_max_pixels", None)
            if max_pixels is None:
                max_pixels = (config.get("mm_processor_kwargs", {}) or {}).get("max_pixels", None)
            if max_pixels is not None:
                self.mm_opd_image_max_pixels = int(max_pixels)
        super().__init__(
            data_files=data_files,
            tokenizer=tokenizer,
            config=config,
            processor=processor,
            max_samples=max_samples,
        )

    def _read_files_and_tokenize(self):
        super()._read_files_and_tokenize()
        missing = sorted(required_columns() - set(self.dataframe.column_names))
        if missing:
            raise KeyError(f"MM-OPD dataset is missing required columns: {missing}.")

    def _build_messages(self, example: dict[str, Any], key: str):
        if key != self.prompt_key:
            return RLHFDataset._build_messages(self, example, key=key)

        row = copy.deepcopy(example)
        row["image"] = _resolve_image_value(row.get("image"), data_root=self.mm_opd_data_root)
        row[self.image_key] = _normalize_image_value(
            row.get("image"),
            max_pixels=self.mm_opd_image_max_pixels,
        )
        row["image"] = row[self.image_key]
        row[self.prompt_key] = build_student_messages(row)
        return RLHFDataset._build_messages(self, row, key=self.prompt_key)

    @classmethod
    def _process_multi_modal_info(cls, messages, image_patch_size, config):
        return RLHFDataset._process_multi_modal_info(messages, image_patch_size=image_patch_size, config=config)

    @classmethod
    async def process_multi_modal_info(cls, messages, image_patch_size, config):
        return await RLHFDataset.process_multi_modal_info(messages, image_patch_size=image_patch_size, config=config)

    def __getitem__(self, item):
        raw_record = self.dataframe[item]
        validate_record(raw_record)
        raw_record["image"] = _resolve_image_value(raw_record["image"], data_root=self.mm_opd_data_root)
        row = super().__getitem__(item)
        for field in ("question", "image", "teacher_info", "answer", "data_source"):
            if field in raw_record:
                row[field] = raw_record[field]
        if "data_source" not in row:
            row["data_source"] = "mm_opd"
        row["reward_model"] = {"ground_truth": raw_record["answer"]}
        if "extra_info" not in row or row["extra_info"] is None:
            row["extra_info"] = {}
        row["extra_info"].update({"question": raw_record["question"]})
        return row
