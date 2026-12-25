"""MM-OPD training configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mm_opd.losses.mmopd import MMOPDLossConfig
from verl.workers.config import FSDPActorConfig


def _to_plain_dict(value: Any) -> dict[str, Any]:
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return dict(OmegaConf.to_container(value, resolve=True))
    except Exception:
        pass
    return dict(value)


@dataclass
class MMOPDFSDPActorConfig(FSDPActorConfig):
    """FSDP actor config with MM-OPD loss fields."""

    self_distillation: MMOPDLossConfig = field(default_factory=MMOPDLossConfig)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.self_distillation, MMOPDLossConfig):
            object.__setattr__(self, "self_distillation", MMOPDLossConfig(**_to_plain_dict(self.self_distillation)))
        if self.policy_loss.loss_mode == "mmopd":
            if self.strategy not in {"fsdp", "fsdp2"}:
                raise NotImplementedError("actor.policy_loss.loss_mode=mmopd currently supports only FSDP/FSDP2.")
            if self.self_distillation.token_strategy == "topk":
                if self.self_distillation.distillation_topk is None:
                    raise NotImplementedError("MM-OPD top-k loss requires self_distillation.distillation_topk.")
