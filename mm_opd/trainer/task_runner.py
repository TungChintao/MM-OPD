"""Launch-time validation for MM-OPD's actor-side self-teacher path."""

from __future__ import annotations

from typing import Any

import ray

from mm_opd.losses.mmopd import resolve_teacher_mode
from verl.trainer.main_ppo import TaskRunner


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def is_mmopd_loss(config: Any) -> bool:
    return _cfg_get(config.actor_rollout_ref.actor.policy_loss, "loss_mode", "vanilla") == "mmopd"


class MMOPDTaskRunner(TaskRunner):
    """Skip native teacher-pool allocation for actor-side MM-OPD distillation."""

    def _validate_mmopd_loss(self, config: Any) -> None:
        if not is_mmopd_loss(config):
            return
        if config.distillation.enabled:
            raise ValueError(
                "MM-OPD loss uses actor-side self-teacher. Set distillation.enabled=False; "
                "verl's native distillation teacher pool is an external-teacher algorithm."
            )
        if config.actor_rollout_ref.actor.strategy not in {"fsdp", "fsdp2"}:
            raise NotImplementedError("MM-OPD loss currently supports only FSDP/FSDP2 actor strategies.")
        sd_config = _cfg_get(config.actor_rollout_ref.actor, "self_distillation", {})
        teacher_mode, _ = resolve_teacher_mode(
            teacher_mode=_cfg_get(sd_config, "teacher_mode", None),
            teacher_path=_cfg_get(sd_config, "teacher_path", None),
        )
        objective = _cfg_get(sd_config, "objective", "distill_loss")
        token_strategy = _cfg_get(sd_config, "token_strategy", "topk")
        topk_source = _cfg_get(sd_config, "topk_source", "student")
        target_reformulation = _cfg_get(
            sd_config,
            "target_reformulation",
            "teacher",
        )
        if objective not in {"distill_loss", "grpo_opd", "rlsd"}:
            raise ValueError(f"Unsupported MM-OPD objective={objective!r}.")
        if token_strategy not in {"topk", "sampled_token", "full_vocab"}:
            raise ValueError(f"Unsupported MM-OPD token_strategy={token_strategy!r}.")
        if topk_source not in {"student", "teacher", "union"}:
            raise ValueError(f"Unsupported MM-OPD topk_source={topk_source!r}.")
        if target_reformulation not in {"teacher", "residual_corrected"}:
            raise ValueError(
                "Unsupported MM-OPD target_reformulation="
                f"{target_reformulation!r}."
            )
        if target_reformulation == "residual_corrected":
            if objective != "distill_loss":
                raise ValueError(
                    "MM-OPD residual_corrected requires objective='distill_loss'."
                )
            if token_strategy != "topk" or topk_source != "teacher":
                raise ValueError(
                    "MM-OPD residual_corrected requires token_strategy='topk' "
                    "and topk_source='teacher'."
                )
            if teacher_mode == "current":
                raise ValueError(
                    "MM-OPD residual_corrected requires a frozen or EMA teacher."
                )
            if not bool(
                _cfg_get(sd_config, "teacher_include_image", True)
            ):
                raise ValueError(
                    "MM-OPD residual_corrected requires "
                    "teacher_include_image=True."
                )
            if float(
                _cfg_get(sd_config, "residual_tanh_scale", 10.0)
            ) <= 0:
                raise ValueError(
                    "MM-OPD residual_tanh_scale must be positive."
                )
        if token_strategy == "sampled_token" and objective != "rlsd" and _cfg_get(sd_config, "divergence_target_weight", 1.0) != 1.0:
            raise ValueError("MM-OPD sampled-token mode supports only divergence_target_weight=1.0 reverse KL.")
        if objective == "grpo_opd" and _cfg_get(sd_config, "opd_kl_coef", 0.0) <= 0:
            raise ValueError("MM-OPD grpo_opd mode requires self_distillation.opd_kl_coef > 0.")
        opd_token_clip = _cfg_get(sd_config, "opd_token_clip", None)
        if opd_token_clip is not None and float(opd_token_clip) <= 0:
            raise ValueError("MM-OPD self_distillation.opd_token_clip must be positive.")
        rlsd_clip = _cfg_get(sd_config, "rlsd_clip", 0.2)
        if rlsd_clip is not None and not 0.0 <= float(rlsd_clip) < 1.0:
            raise ValueError("MM-OPD self_distillation.rlsd_clip must be in [0,1).")
        rlsd_lambda = float(_cfg_get(sd_config, "rlsd_lambda", 0.5))
        if not 0.0 <= rlsd_lambda <= 1.0:
            raise ValueError("MM-OPD self_distillation.rlsd_lambda must be in [0,1].")
        if config.actor_rollout_ref.model.get("lora_adapter_path") is not None:
            raise NotImplementedError("MM-OPD loss does not support LoRA adapter ref-in-actor mode yet.")

    def add_actor_rollout_worker(self, config):
        # Register workers that initialize MM-OPD model functions on every Ray process.
        from verl.single_controller.ray import RayWorkerGroup
        from verl.trainer.ppo.ray_trainer import Role
        from verl.trainer.ppo.utils import need_reference_policy
        from mm_opd.workers import MMOPDActorRolloutRefWorker

        actor_rollout_cls = MMOPDActorRolloutRefWorker
        ray_worker_group_cls = RayWorkerGroup

        if is_mmopd_loss(config):
            role = Role.ActorRolloutRef
        else:
            lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
            if lora_rank <= 0:
                lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
            ref_in_actor = (
                lora_rank > 0
                or config.actor_rollout_ref.model.get("lora_adapter_path") is not None
            )
            if need_reference_policy(config) and not ref_in_actor:
                role = Role.ActorRolloutRef
            else:
                role = Role.ActorRollout
        self.role_worker_mapping[role] = ray.remote(actor_rollout_cls)
        self.mapping[role] = "global_pool"
        return actor_rollout_cls, ray_worker_group_cls

    def add_teacher_model_resource_pool(self, config):
        if is_mmopd_loss(config):
            return
        return super().add_teacher_model_resource_pool(config)

    def run(self, config):
        if is_mmopd_loss(config):
            from mm_opd.trainer.runtime_patch import install_verl_runtime_patches

            install_verl_runtime_patches()
        self._validate_mmopd_loss(config)
        return super().run(config)
