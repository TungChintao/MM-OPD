"""MM-OPD distillation losses and teacher configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

import torch


@dataclass
class MMOPDLossConfig:
    """Configure distillation objectives, token support, and teacher updates."""

    objective: str = "distill_loss"
    token_strategy: str = "topk"
    topk_source: str = "student"
    opd_kl_coef: float = 0.1
    base_policy_loss_mode: str = "vanilla"
    teacher_mode: Optional[str] = None
    teacher_path: Optional[str] = None
    teacher_update_rate: float = 0.05
    divergence_target_weight: float = 0.5  # 0: forward KL, 0.5: JSD, 1: reverse KL
    distillation_topk: Optional[int] = 100
    distillation_add_tail: bool = True
    opd_token_clip: Optional[float] = None
    is_clip: Optional[float] = 2.0
    rlsd_clip: Optional[float] = 0.2
    rlsd_lambda: float = 0.5
    teacher_include_image: bool = True
    target_reformulation: str = "teacher"
    residual_tanh_scale: float = 10.0  # gamma in gamma * tanh(residual / gamma)

    def __post_init__(self) -> None:
        if self.objective not in {"distill_loss", "grpo_opd", "rlsd"}:
            raise ValueError(
                "self_distillation.objective must be 'distill_loss', 'grpo_opd', or 'rlsd', "
                f"got {self.objective!r}"
            )
        if self.token_strategy not in {"topk", "sampled_token", "full_vocab"}:
            raise ValueError(
                "self_distillation.token_strategy must be 'topk', 'sampled_token', or 'full_vocab', "
                f"got {self.token_strategy!r}"
            )
        if self.topk_source not in {"student", "teacher", "union"}:
            raise ValueError(
                "self_distillation.topk_source must be 'student', 'teacher', or 'union', "
                f"got {self.topk_source!r}"
            )
        if self.target_reformulation not in {"teacher", "residual_corrected"}:
            raise ValueError(
                "self_distillation.target_reformulation must be 'teacher' or "
                f"'residual_corrected', got {self.target_reformulation!r}"
            )
        if self.objective == "grpo_opd" and self.opd_kl_coef <= 0:
            raise ValueError(f"self_distillation.opd_kl_coef must be positive, got {self.opd_kl_coef}")
        if not self.base_policy_loss_mode:
            raise ValueError("self_distillation.base_policy_loss_mode must not be empty.")
        if not 0.0 <= self.divergence_target_weight <= 1.0:
            raise ValueError(f"self_distillation.divergence_target_weight must be in [0,1], got {self.divergence_target_weight}")
        if self.token_strategy == "sampled_token" and self.objective != "rlsd" and self.divergence_target_weight != 1.0:
            raise ValueError("sampled-token MM-OPD supports only reverse KL; set self_distillation.divergence_target_weight=1.0.")
        if self.token_strategy == "sampled_token" and self.objective != "rlsd" and self.topk_source != "student":
            raise ValueError("self_distillation.topk_source is only meaningful for top-k distillation.")
        teacher_mode, teacher_path = resolve_teacher_mode(
            teacher_mode=self.teacher_mode,
            teacher_path=self.teacher_path,
        )
        object.__setattr__(self, "teacher_mode", teacher_mode)
        object.__setattr__(self, "teacher_path", teacher_path)
        if self.target_reformulation == "residual_corrected":
            if self.objective != "distill_loss":
                raise ValueError(
                    "residual_corrected requires objective='distill_loss'."
                )
            if self.token_strategy != "topk":
                raise ValueError(
                    "residual_corrected requires token_strategy='topk'."
                )
            if self.topk_source != "teacher":
                raise ValueError(
                    "residual_corrected requires topk_source='teacher'."
                )
            if teacher_mode == "current":
                raise ValueError(
                    "residual_corrected requires teacher_mode='frozen' or 'ema'."
                )
            if not self.teacher_include_image:
                raise ValueError(
                    "residual_corrected requires teacher_include_image=True so "
                    "the privileged teacher sees image + question + privilege."
                )
            if self.residual_tanh_scale <= 0:
                raise ValueError(
                    "self_distillation.residual_tanh_scale must be positive, "
                    f"got {self.residual_tanh_scale}"
                )
        if not 0.0 <= self.teacher_update_rate <= 1.0:
            raise ValueError(
                f"self_distillation.teacher_update_rate must be in [0,1], got {self.teacher_update_rate}"
            )
        if self.token_strategy == "topk":
            if self.distillation_topk is None:
                raise ValueError("top-k MM-OPD requires self_distillation.distillation_topk.")
            if self.distillation_topk <= 0:
                raise ValueError(f"self_distillation.distillation_topk must be positive, got {self.distillation_topk}")
        if self.opd_token_clip is not None and self.opd_token_clip <= 0:
            raise ValueError(f"self_distillation.opd_token_clip must be positive, got {self.opd_token_clip}")
        if self.is_clip is not None and self.is_clip <= 0:
            raise ValueError(f"self_distillation.is_clip must be positive, got {self.is_clip}")
        if self.rlsd_clip is not None and not 0.0 <= self.rlsd_clip < 1.0:
            raise ValueError(f"self_distillation.rlsd_clip must be in [0,1), got {self.rlsd_clip}")
        if not 0.0 <= self.rlsd_lambda <= 1.0:
            raise ValueError(f"self_distillation.rlsd_lambda must be in [0,1], got {self.rlsd_lambda}")


@torch.no_grad()
def update_ema_parameters(teacher_module: torch.nn.Module, student_module: torch.nn.Module, update_rate: float) -> None:
    """Update teacher parameters with an EMA of student parameters."""

    if not 0.0 <= update_rate <= 1.0:
        raise ValueError(f"EMA update_rate must be in [0, 1], got {update_rate}")
    for teacher_param, student_param in zip(teacher_module.parameters(), student_module.parameters(), strict=True):
        teacher_param.data.mul_(1.0 - update_rate).add_(student_param.data.to(teacher_param.device), alpha=update_rate)
    for teacher_buffer, student_buffer in zip(teacher_module.buffers(), student_module.buffers(), strict=True):
        teacher_buffer.data.copy_(student_buffer.data.to(teacher_buffer.device))


def _masked_sum(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    try:
        import verl.utils.torch_functional as verl_F

        return verl_F.masked_sum(values, mask)
    except Exception:
        return (values * mask).sum()


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return _masked_sum(values, mask) / mask.sum().clamp(min=1.0)


def _agg_loss(
    loss_mat: torch.Tensor,
    loss_mask: torch.Tensor,
    loss_agg_mode: str,
    *,
    dp_size: int = 1,
    batch_num_tokens: Optional[int] = None,
    global_batch_size: Optional[int] = None,
    loss_scale_factor: Optional[int] = None,
) -> torch.Tensor:
    try:
        from verl.trainer.ppo.core_algos import agg_loss

        return agg_loss(
            loss_mat=loss_mat,
            loss_mask=loss_mask,
            loss_agg_mode=loss_agg_mode,
            dp_size=dp_size,
            batch_num_tokens=batch_num_tokens,
            global_batch_size=global_batch_size,
            loss_scale_factor=loss_scale_factor,
        )
    except Exception:
        return _masked_sum(loss_mat, loss_mask) / loss_mask.sum().clamp(min=1.0)


def _config_value(config: Any, key: str, default: Any = None) -> Any:
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def resolve_teacher_mode(
    *,
    teacher_mode: Optional[str] = None,
    teacher_path: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    """Resolve teacher mode and optional model path."""

    mode = teacher_mode or "ema"
    path = teacher_path or None
    if path == "":
        path = None

    if mode not in {"ema", "frozen", "current"}:
        raise ValueError("self_distillation.teacher_mode must be 'ema', 'frozen', or 'current', " f"got {mode!r}")

    if mode != "frozen" and path is not None:
        raise ValueError("self_distillation.teacher_path is only supported when teacher_mode='frozen'.")

    return mode, path


def _valid_support_mask(log_probs: torch.Tensor, support_mask: Optional[torch.Tensor]) -> torch.Tensor:
    if support_mask is None:
        return torch.ones_like(log_probs, dtype=torch.bool)
    return support_mask.to(device=log_probs.device, dtype=torch.bool)


def _mask_log_probs(log_probs: torch.Tensor, support_mask: torch.Tensor) -> torch.Tensor:
    neg_inf = torch.finfo(log_probs.dtype).min
    return torch.where(support_mask, log_probs, torch.full_like(log_probs, neg_inf))


def _add_tail_bucket(log_probs: torch.Tensor, support_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    masked_log_probs = _mask_log_probs(log_probs, support_mask)
    log_s = torch.logsumexp(masked_log_probs, dim=-1, keepdim=True)
    log_s = torch.clamp(log_s, max=-1e-7)
    tail_log = torch.log(-torch.expm1(log_s))
    tail_mask = torch.ones_like(tail_log, dtype=torch.bool)
    return torch.cat([masked_log_probs, tail_log], dim=-1), torch.cat([support_mask, tail_mask], dim=-1)


def _renorm_log_probs(log_probs: torch.Tensor, support_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    masked_log_probs = _mask_log_probs(log_probs, support_mask)
    log_z = torch.logsumexp(masked_log_probs, dim=-1, keepdim=True)
    return masked_log_probs - log_z, support_mask


def _kl_from_log_probs(
    target_log_probs: torch.Tensor,
    input_log_probs: torch.Tensor,
    support_mask: torch.Tensor,
) -> torch.Tensor:
    target_prob = torch.where(support_mask, torch.exp(target_log_probs), torch.zeros_like(target_log_probs))
    diff = torch.where(support_mask, target_log_probs - input_log_probs, torch.zeros_like(target_log_probs))
    return target_prob * diff


def _distillation_divergence(
    target_log_probs: torch.Tensor,
    input_log_probs: torch.Tensor,
    support_mask: torch.Tensor,
    divergence_target_weight: float,
) -> torch.Tensor:
    """Return coordinate-wise KL/JSD used by MM-OPD."""

    if divergence_target_weight == 0.0:
        return _kl_from_log_probs(
            target_log_probs,
            input_log_probs,
            support_mask,
        )
    if divergence_target_weight == 1.0:
        return _kl_from_log_probs(
            input_log_probs,
            target_log_probs,
            support_mask,
        )

    alpha = input_log_probs.new_tensor(divergence_target_weight)
    mixture_log_probs = torch.logsumexp(
        torch.stack(
            [
                input_log_probs + torch.log1p(-alpha),
                target_log_probs + torch.log(alpha),
            ]
        ),
        dim=0,
    )
    kl_target = _kl_from_log_probs(
        target_log_probs,
        mixture_log_probs,
        support_mask,
    )
    kl_input = _kl_from_log_probs(
        input_log_probs,
        mixture_log_probs,
        support_mask,
    )
    return torch.lerp(kl_input, kl_target, alpha)


def _full_vocab_chunk_size(vocab_size: int) -> int:
    chunk_size = int(os.environ.get("MMOPD_FULL_VOCAB_CHUNK_SIZE", "8192"))
    if chunk_size <= 0:
        return vocab_size
    return min(chunk_size, vocab_size)


class _FullVocabPenalty(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        student_log_probs: torch.Tensor,
        teacher_log_probs: torch.Tensor,
        divergence_target_weight: float,
        chunk_size: int,
    ) -> torch.Tensor:
        ctx.divergence_target_weight = float(divergence_target_weight)
        ctx.chunk_size = int(chunk_size)
        ctx.save_for_backward(student_log_probs, teacher_log_probs)

        alpha = ctx.divergence_target_weight
        penalty = student_log_probs.new_zeros(student_log_probs.shape[:-1])
        for start in range(0, student_log_probs.shape[-1], ctx.chunk_size):
            end = min(start + ctx.chunk_size, student_log_probs.shape[-1])
            student_chunk = student_log_probs[..., start:end]
            teacher_chunk = teacher_log_probs[..., start:end]
            if alpha == 0.0:
                penalty = penalty + (torch.exp(teacher_chunk) * (teacher_chunk - student_chunk)).sum(dim=-1)
            elif alpha == 1.0:
                penalty = penalty + (torch.exp(student_chunk) * (student_chunk - teacher_chunk)).sum(dim=-1)
            else:
                mixture_log_probs = torch.logaddexp(
                    student_chunk + torch.log1p(student_chunk.new_tensor(-alpha)),
                    teacher_chunk + torch.log(teacher_chunk.new_tensor(alpha)),
                )
                penalty = penalty + (
                    (1.0 - alpha) * torch.exp(student_chunk) * (student_chunk - mixture_log_probs)
                    + alpha * torch.exp(teacher_chunk) * (teacher_chunk - mixture_log_probs)
                ).sum(dim=-1)
        return penalty

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        student_log_probs, teacher_log_probs = ctx.saved_tensors
        alpha = ctx.divergence_target_weight
        chunk_size = ctx.chunk_size
        needs_student_grad, needs_teacher_grad = ctx.needs_input_grad[:2]

        grad_student = torch.empty_like(student_log_probs) if needs_student_grad else None
        grad_teacher = torch.empty_like(teacher_log_probs) if needs_teacher_grad else None
        grad_scale = grad_output.unsqueeze(-1)

        for start in range(0, student_log_probs.shape[-1], chunk_size):
            end = min(start + chunk_size, student_log_probs.shape[-1])
            student_chunk = student_log_probs[..., start:end]
            teacher_chunk = teacher_log_probs[..., start:end]
            if alpha == 0.0:
                student_grad_chunk = -torch.exp(teacher_chunk)
                teacher_grad_chunk = torch.exp(teacher_chunk) * (teacher_chunk - student_chunk + 1.0)
            elif alpha == 1.0:
                student_grad_chunk = torch.exp(student_chunk) * (student_chunk - teacher_chunk + 1.0)
                teacher_grad_chunk = -torch.exp(student_chunk)
            else:
                mixture_log_probs = torch.logaddexp(
                    student_chunk + torch.log1p(student_chunk.new_tensor(-alpha)),
                    teacher_chunk + torch.log(teacher_chunk.new_tensor(alpha)),
                )
                student_grad_chunk = (1.0 - alpha) * torch.exp(student_chunk) * (
                    student_chunk - mixture_log_probs
                )
                teacher_grad_chunk = alpha * torch.exp(teacher_chunk) * (teacher_chunk - mixture_log_probs)

            if grad_student is not None:
                grad_student[..., start:end] = grad_scale.to(student_grad_chunk.dtype) * student_grad_chunk
            if grad_teacher is not None:
                grad_teacher[..., start:end] = grad_scale.to(teacher_grad_chunk.dtype) * teacher_grad_chunk

        return grad_student, grad_teacher, None, None


def compute_sampled_token_penalty(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Return the sampled-token log-probability difference for reverse KL."""

    return student_log_probs - teacher_log_probs


def compute_topk_penalty(
    student_topk_log_probs: torch.Tensor,
    teacher_topk_log_probs: torch.Tensor,
    self_distillation_config: Any,
    *,
    topk_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute per-token top-k KL/JSD penalty and tensor metrics."""

    if student_topk_log_probs.shape != teacher_topk_log_probs.shape:
        raise ValueError(
            "student_topk_log_probs and teacher_topk_log_probs must have the same shape, "
            f"got {student_topk_log_probs.shape} and {teacher_topk_log_probs.shape}."
        )

    support_mask = _valid_support_mask(student_topk_log_probs, topk_mask)
    student_masked = _mask_log_probs(student_topk_log_probs, support_mask)
    teacher_masked = _mask_log_probs(teacher_topk_log_probs, support_mask)
    student_topk_mass = torch.exp(torch.logsumexp(student_masked, dim=-1))
    teacher_topk_mass = torch.exp(torch.logsumexp(teacher_masked, dim=-1))

    if _config_value(self_distillation_config, "distillation_add_tail", True):
        student_distill_log_probs, distill_mask = _add_tail_bucket(student_topk_log_probs, support_mask)
        teacher_distill_log_probs, _ = _add_tail_bucket(teacher_topk_log_probs, support_mask)
    else:
        student_distill_log_probs, distill_mask = _renorm_log_probs(student_topk_log_probs, support_mask)
        teacher_distill_log_probs, _ = _renorm_log_probs(teacher_topk_log_probs, support_mask)

    divergence_target_weight = float(_config_value(self_distillation_config, "divergence_target_weight", 0.5))
    if divergence_target_weight == 0.0:
        kl_loss = _kl_from_log_probs(teacher_distill_log_probs, student_distill_log_probs, distill_mask)
    elif divergence_target_weight == 1.0:
        kl_loss = _kl_from_log_probs(student_distill_log_probs, teacher_distill_log_probs, distill_mask)
    else:
        alpha = torch.tensor(
            divergence_target_weight,
            dtype=student_distill_log_probs.dtype,
            device=student_distill_log_probs.device,
        )
        mixture_log_probs = torch.logsumexp(
            torch.stack(
                [
                    student_distill_log_probs + torch.log1p(-alpha),
                    teacher_distill_log_probs + torch.log(alpha),
                ]
            ),
            dim=0,
        )
        kl_teacher = _kl_from_log_probs(teacher_distill_log_probs, mixture_log_probs, distill_mask)
        kl_student = _kl_from_log_probs(student_distill_log_probs, mixture_log_probs, distill_mask)
        kl_loss = torch.lerp(kl_student, kl_teacher, alpha)

    support_size = support_mask.float().sum(dim=-1)
    metrics = {
        "opd_penalty": kl_loss.sum(-1).detach(),
        "topk_mass_student": student_topk_mass.detach(),
        "topk_mass_teacher": teacher_topk_mass.detach(),
        "tail_mass_student": (1.0 - student_topk_mass).clamp(min=0.0).detach(),
        "tail_mass_teacher": (1.0 - teacher_topk_mass).clamp(min=0.0).detach(),
        "union_support_size": support_size.detach(),
    }
    return kl_loss.sum(-1), metrics


def compute_residual_target_topk_penalty(
    student_topk_log_probs: torch.Tensor,
    teacher_topk_log_probs: torch.Tensor,
    clean_topk_log_probs: torch.Tensor,
    privilege_topk_log_probs: torch.Tensor,
    teacher_vocab_mean_logp: torch.Tensor,
    privilege_vocab_mean_logp: torch.Tensor,
    self_distillation_config: Any,
    *,
    topk_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    r"""Compute the top-k distillation loss with a residual-corrected teacher target.

    The same teacher scores the same student-generated prefix under three
    inputs. T uses the image, privileged information, and question. R uses
    only the privileged information. B uses the image and question.
    On the teacher-selected support K, the residual scale
    :math:`\gamma` is set by ``residual_tanh_scale``.

    .. math::

        \pi_K(v) \propto B(v)
        \exp\left[\gamma
        \tanh\left(\frac{
        \log T(v)-\log R(v)-\mathbb{E}_{u\in V}
        [\log T(u)-\log R(u)]}{\gamma}\right)\right].

    When a tail bucket is enabled, let
    :math:`M_B=\sum_{v\in K}B(v)` and use

    .. math::

        q(v)=M_B\pi_K(v)\ (v\in K),\qquad
        q(\mathrm{tail})=1-M_B.

    The vocabulary mean is supplied as a scalar computed from full logits
    during the T/R forwards.  With ``distillation_add_tail=True``, the
    privileged residual changes only the relative probabilities inside the
    observed top-k support. The total top-k mass and tail probability are
    taken from the clean teacher ``B``.
    """

    expected = student_topk_log_probs.shape
    view_shapes = {
        "teacher": teacher_topk_log_probs.shape,
        "clean": clean_topk_log_probs.shape,
        "privilege": privilege_topk_log_probs.shape,
    }
    if any(shape != expected for shape in view_shapes.values()):
        raise ValueError(
            "student, teacher, clean, and privilege top-k log-probabilities "
            f"must have the same shape, got student={expected}, "
            + ", ".join(
                f"{name}={shape}" for name, shape in view_shapes.items()
            )
            + "."
        )
    expected_mean_shape = expected[:-1]
    if (
        teacher_vocab_mean_logp.shape != expected_mean_shape
        or privilege_vocab_mean_logp.shape != expected_mean_shape
    ):
        raise ValueError(
            "teacher and privilege vocabulary-mean log-probabilities must "
            f"have shape {expected_mean_shape}, got "
            f"{teacher_vocab_mean_logp.shape} and "
            f"{privilege_vocab_mean_logp.shape}."
        )
    support_mask = _valid_support_mask(
        student_topk_log_probs,
        topk_mask,
    )
    student_mass = torch.exp(
        torch.logsumexp(
            _mask_log_probs(
                student_topk_log_probs.detach(),
                support_mask,
            ),
            dim=-1,
        )
    )
    teacher_mass = torch.exp(
        torch.logsumexp(
            _mask_log_probs(
                teacher_topk_log_probs.detach(),
                support_mask,
            ),
            dim=-1,
        )
    )
    clean_mass = torch.exp(
        torch.logsumexp(
            _mask_log_probs(
                clean_topk_log_probs.detach(),
                support_mask,
            ),
            dim=-1,
        )
    )
    privilege_mass = torch.exp(
        torch.logsumexp(
            _mask_log_probs(
                privilege_topk_log_probs.detach(),
                support_mask,
            ),
            dim=-1,
        )
    )
    with torch.no_grad():
        vocabulary_center = (
            teacher_vocab_mean_logp.detach()
            - privilege_vocab_mean_logp.detach()
        ).unsqueeze(-1)
        centered_residual = torch.where(
            support_mask,
            teacher_topk_log_probs.detach()
            - privilege_topk_log_probs.detach()
            - vocabulary_center,
            torch.zeros_like(teacher_topk_log_probs),
        )
        tanh_scale = float(
            _config_value(
                self_distillation_config,
                "residual_tanh_scale",
                10.0,
            )
        )
        if tanh_scale <= 0:
            raise ValueError(
                "self_distillation.residual_tanh_scale must be positive, "
                f"got {tanh_scale}"
            )
        saturated_residual = torch.where(
            support_mask,
            centered_residual.new_tensor(tanh_scale)
            * torch.tanh(
                centered_residual
                / centered_residual.new_tensor(tanh_scale)
            ),
            torch.zeros_like(centered_residual),
        )
        target_head_conditional, _ = _renorm_log_probs(
            clean_topk_log_probs.detach() + saturated_residual,
            support_mask,
        )

    add_tail = bool(
        _config_value(
            self_distillation_config,
            "distillation_add_tail",
            True,
        )
    )
    if add_tail:
        student_log_probs, distill_mask = _add_tail_bucket(
            student_topk_log_probs,
            support_mask,
        )
        clean_log_probs, _ = _add_tail_bucket(
            clean_topk_log_probs.detach(),
            support_mask,
        )
        clean_head_log_mass = torch.logsumexp(
            _mask_log_probs(
                clean_topk_log_probs.detach(),
                support_mask,
            ),
            dim=-1,
            keepdim=True,
        )
        target_head_log_probs = (
            target_head_conditional + clean_head_log_mass
        )
        target_log_probs = torch.cat(
            [
                target_head_log_probs,
                clean_log_probs[..., -1:],
            ],
            dim=-1,
        )
    else:
        student_log_probs, distill_mask = _renorm_log_probs(
            student_topk_log_probs,
            support_mask,
        )
        clean_log_probs, _ = _renorm_log_probs(
            clean_topk_log_probs.detach(),
            support_mask,
        )
        target_log_probs = target_head_conditional

    divergence_target_weight = float(
        _config_value(
            self_distillation_config,
            "divergence_target_weight",
            0.5,
        )
    )
    coordinate_loss = _distillation_divergence(
        target_log_probs,
        student_log_probs,
        distill_mask,
        divergence_target_weight,
    )
    penalty = coordinate_loss.sum(dim=-1)
    target_kl_clean = _kl_from_log_probs(
        target_log_probs,
        clean_log_probs,
        distill_mask,
    ).sum(dim=-1)
    valid_head_count = support_mask.sum(dim=-1).clamp(min=1)
    residual_abs_mean = (
        centered_residual.abs().sum(dim=-1) / valid_head_count
    )
    residual_over_scale_fraction = (
        (
            centered_residual.abs()
            > centered_residual.new_tensor(tanh_scale)
        )
        & support_mask
    ).sum(dim=-1) / valid_head_count
    metrics = {
        "opd_penalty": penalty.detach(),
        "residual_target_penalty": penalty.detach(),
        "residual_abs": residual_abs_mean.detach(),
        "residual_over_tanh_scale_fraction": (
            residual_over_scale_fraction.detach()
        ),
        "residual_target_kl_clean": target_kl_clean.detach(),
        "residual_tanh_scale": torch.full_like(
            penalty,
            tanh_scale,
        ).detach(),
        "topk_mass_student": student_mass.detach(),
        "topk_mass_teacher": teacher_mass.detach(),
        "topk_mass_clean": clean_mass.detach(),
        "topk_mass_privilege": privilege_mass.detach(),
        "tail_mass_student": (
            1.0 - student_mass
        ).clamp(min=0.0).detach(),
        "tail_mass_teacher": (
            1.0 - teacher_mass
        ).clamp(min=0.0).detach(),
        "tail_mass_clean": (
            1.0 - clean_mass
        ).clamp(min=0.0).detach(),
        "tail_mass_privilege": (
            1.0 - privilege_mass
        ).clamp(min=0.0).detach(),
        "union_support_size": support_mask.float().sum(dim=-1).detach(),
    }
    return penalty, metrics


def compute_full_vocab_penalty(
    student_all_log_probs: torch.Tensor,
    teacher_all_log_probs: torch.Tensor,
    self_distillation_config: Any,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute per-token full-vocabulary KL/JSD penalty."""

    if student_all_log_probs.shape != teacher_all_log_probs.shape:
        raise ValueError(
            "student_all_log_probs and teacher_all_log_probs must have the same shape, "
            f"got {student_all_log_probs.shape} and {teacher_all_log_probs.shape}."
        )

    divergence_target_weight = float(_config_value(self_distillation_config, "divergence_target_weight", 0.5))
    chunk_size = _full_vocab_chunk_size(student_all_log_probs.shape[-1])
    penalty = _FullVocabPenalty.apply(student_all_log_probs, teacher_all_log_probs, divergence_target_weight, chunk_size)
    metrics = {"opd_penalty": penalty.detach()}
    return penalty, metrics


def _maybe_clip_opd_token_penalty(
    per_token_loss: torch.Tensor,
    loss_mask: torch.Tensor,
    self_distillation_config: Any,
    metrics: dict[str, Any],
) -> torch.Tensor:
    opd_token_clip = _config_value(self_distillation_config, "opd_token_clip", None)
    if opd_token_clip is None:
        return per_token_loss

    clip_value = float(opd_token_clip)
    if clip_value <= 0:
        raise ValueError(f"self_distillation.opd_token_clip must be positive, got {clip_value}")

    clip_mask = (per_token_loss > clip_value).to(per_token_loss.dtype)
    metrics["mmopd_loss/opd_token_clip"] = clip_value
    metrics["mmopd_loss/opd_token_clip_frac"] = _masked_mean(clip_mask, loss_mask).detach().item()
    metrics["mmopd_loss/raw_opd_token_unclipped_mean"] = _masked_mean(
        per_token_loss,
        loss_mask,
    ).detach().item()
    return per_token_loss.clamp(max=clip_value)


def compute_topk_distillation_loss(
    student_topk_log_probs: torch.Tensor,
    teacher_topk_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    self_distillation_config: Any,
    *,
    topk_mask: Optional[torch.Tensor] = None,
    loss_agg_mode: str = "token-mean",
    dp_size: int = 1,
    batch_num_tokens: Optional[int] = None,
    global_batch_size: Optional[int] = None,
    loss_scale_factor: Optional[int] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Aggregate top-k distillation penalty into a scalar loss."""

    per_token_loss, tensor_metrics = compute_topk_penalty(
        student_topk_log_probs,
        teacher_topk_log_probs,
        self_distillation_config,
        topk_mask=topk_mask,
    )
    metrics = {
        f"mmopd_loss/{key}_mean": _masked_mean(value, response_mask).detach().item()
        for key, value in tensor_metrics.items()
    }
    if _config_value(self_distillation_config, "opd_token_clip", None) is not None:
        per_token_loss = _maybe_clip_opd_token_penalty(
            per_token_loss,
            response_mask,
            self_distillation_config,
            metrics,
        )
    loss = _agg_loss(
        loss_mat=per_token_loss,
        loss_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        dp_size=dp_size,
        batch_num_tokens=batch_num_tokens,
        global_batch_size=global_batch_size,
        loss_scale_factor=loss_scale_factor,
    )
    return loss, metrics


def compute_mmopd_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    self_distillation_config: Any,
    old_log_probs: Optional[torch.Tensor] = None,
    student_all_log_probs: Optional[torch.Tensor] = None,
    teacher_all_log_probs: Optional[torch.Tensor] = None,
    student_topk_log_probs: Optional[torch.Tensor] = None,
    teacher_topk_log_probs: Optional[torch.Tensor] = None,
    clean_topk_log_probs: Optional[torch.Tensor] = None,
    privilege_topk_log_probs: Optional[torch.Tensor] = None,
    teacher_vocab_mean_logp: Optional[torch.Tensor] = None,
    privilege_vocab_mean_logp: Optional[torch.Tensor] = None,
    topk_mask: Optional[torch.Tensor] = None,
    self_distillation_mask: Optional[torch.Tensor] = None,
    loss_agg_mode: str = "token-mean",
    rollout_is_weights: Optional[torch.Tensor] = None,
    dp_size: int = 1,
    batch_num_tokens: Optional[int] = None,
    global_batch_size: Optional[int] = None,
    loss_scale_factor: Optional[int] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute MM-OPD actor-side self-distillation loss.

    Top-k distillation compares every view on one shared support selected by
    ``topk_source`` in the actor update path.
    """

    metrics: dict[str, Any] = {}

    loss_mask = response_mask
    if self_distillation_mask is not None:
        loss_mask = loss_mask * self_distillation_mask.unsqueeze(1)

    token_strategy = _config_value(self_distillation_config, "token_strategy", "topk")
    if token_strategy == "topk":
        if student_topk_log_probs is None or teacher_topk_log_probs is None:
            raise ValueError("top-k distillation requires student_topk_log_probs and teacher_topk_log_probs.")
        target_reformulation = _config_value(
            self_distillation_config,
            "target_reformulation",
            "teacher",
        )
        if target_reformulation == "residual_corrected":
            required_views = {
                "clean_topk_log_probs": clean_topk_log_probs,
                "privilege_topk_log_probs": privilege_topk_log_probs,
                "teacher_vocab_mean_logp": teacher_vocab_mean_logp,
                "privilege_vocab_mean_logp": privilege_vocab_mean_logp,
            }
            missing_views = [
                name for name, value in required_views.items()
                if value is None
            ]
            if missing_views:
                raise ValueError(
                    "residual-corrected distillation is missing required views: "
                    f"{missing_views}."
                )
            raw_per_token_loss, tensor_metrics = (
                compute_residual_target_topk_penalty(
                    student_topk_log_probs,
                    teacher_topk_log_probs,
                    clean_topk_log_probs,
                    privilege_topk_log_probs,
                    teacher_vocab_mean_logp,
                    privilege_vocab_mean_logp,
                    self_distillation_config,
                    topk_mask=topk_mask,
                )
            )
        else:
            raw_per_token_loss, tensor_metrics = compute_topk_penalty(
                student_topk_log_probs,
                teacher_topk_log_probs,
                self_distillation_config,
                topk_mask=topk_mask,
            )
        for key, value in tensor_metrics.items():
            metrics[f"mmopd_loss/{key}_mean"] = _masked_mean(value, loss_mask).detach().item()
        if _config_value(self_distillation_config, "opd_token_clip", None) is not None:
            raw_per_token_loss = _maybe_clip_opd_token_penalty(
                raw_per_token_loss,
                loss_mask,
                self_distillation_config,
                metrics,
            )
    elif token_strategy == "sampled_token":
        if float(_config_value(self_distillation_config, "divergence_target_weight", 1.0)) != 1.0:
            raise ValueError("sampled-token MM-OPD supports only reverse KL; set self_distillation.divergence_target_weight=1.0.")
        penalty = compute_sampled_token_penalty(student_log_probs, teacher_log_probs)
        raw_per_token_loss = penalty.detach() * student_log_probs
        metrics["mmopd_loss/opd_penalty_mean"] = _masked_mean(penalty.detach(), loss_mask).detach().item()
    elif token_strategy == "full_vocab":
        if student_all_log_probs is None or teacher_all_log_probs is None:
            raise ValueError("full-vocab distillation requires student_all_log_probs and teacher_all_log_probs.")
        raw_per_token_loss, tensor_metrics = compute_full_vocab_penalty(
            student_all_log_probs,
            teacher_all_log_probs,
            self_distillation_config,
        )
        for key, value in tensor_metrics.items():
            metrics[f"mmopd_loss/{key}_mean"] = _masked_mean(value, loss_mask).detach().item()
        if _config_value(self_distillation_config, "opd_token_clip", None) is not None:
            raw_per_token_loss = _maybe_clip_opd_token_penalty(
                raw_per_token_loss,
                loss_mask,
                self_distillation_config,
                metrics,
            )
    else:
        raise ValueError(f"Unsupported MM-OPD token_strategy={token_strategy!r}.")

    weighted_per_token_loss = raw_per_token_loss

    is_clip = self_distillation_config.is_clip
    if is_clip is not None:
        if old_log_probs is None:
            raise ValueError("old_log_probs is required for distillation IS ratio.")

        negative_approx_kl = (student_log_probs - old_log_probs).detach()
        negative_approx_kl = torch.clamp(negative_approx_kl, min=-20.0, max=20.0)
        ratio = torch.exp(negative_approx_kl).clamp(max=is_clip)
        weighted_per_token_loss = weighted_per_token_loss * ratio

    if rollout_is_weights is not None:
        weighted_per_token_loss = weighted_per_token_loss * rollout_is_weights

    valid_token_count = loss_mask.sum().clamp(min=1.0)
    metrics["mmopd_loss/raw_distillation_token_mean"] = (
        _masked_sum(raw_per_token_loss, loss_mask) / valid_token_count
    ).detach().item()
    metrics["mmopd_loss/weighted_distillation_token_mean"] = (
        _masked_sum(weighted_per_token_loss, loss_mask) / valid_token_count
    ).detach().item()
    if self_distillation_mask is None:
        metrics["mmopd_loss/self_distillation_mask.mean()"] = 1.0
    else:
        metrics["mmopd_loss/self_distillation_mask.mean()"] = self_distillation_mask.float().mean().detach().item()
    metrics["mmopd_loss/num_distill_tokens"] = loss_mask.sum().detach().item()

    loss = _agg_loss(
        loss_mat=weighted_per_token_loss,
        loss_mask=loss_mask,
        loss_agg_mode=loss_agg_mode,
        dp_size=dp_size,
        batch_num_tokens=batch_num_tokens,
        global_batch_size=global_batch_size,
        loss_scale_factor=loss_scale_factor,
    )
    return loss, metrics
