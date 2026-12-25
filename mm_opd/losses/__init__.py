"""Loss implementations for MM-OPD."""

from mm_opd.losses.mmopd import (
    MMOPDLossConfig,
    compute_full_vocab_penalty,
    compute_mmopd_loss,
    compute_residual_target_topk_penalty,
    compute_sampled_token_penalty,
    compute_topk_distillation_loss,
    compute_topk_penalty,
    resolve_teacher_mode,
    update_ema_parameters,
)

__all__ = [
    "MMOPDLossConfig",
    "compute_full_vocab_penalty",
    "compute_mmopd_loss",
    "compute_residual_target_topk_penalty",
    "compute_sampled_token_penalty",
    "compute_topk_distillation_loss",
    "compute_topk_penalty",
    "resolve_teacher_mode",
    "update_ema_parameters",
]
