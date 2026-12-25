"""Initialize actor, rollout, and teacher models for MM-OPD."""

from __future__ import annotations

from copy import deepcopy

from omegaconf import open_dict
from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker


def _cfg_get(config, key: str, default=None):
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


class MMOPDActorRolloutRefWorker(ActorRolloutRefWorker):
    """Actor/rollout/ref worker that wires the ref model as the self-teacher."""

    def _build_fixed_teacher_worker(self, teacher_path: str) -> TrainingWorker:
        from verl.utils.config import omega_conf_to_dataclass
        from verl.workers.config import ActorConfig, HFModelConfig, MtpConfig, TrainingWorkerConfig

        teacher_model_config = deepcopy(self.config.model)
        with open_dict(teacher_model_config):
            teacher_model_config.path = teacher_path
            teacher_model_config.hf_config_path = teacher_path
            teacher_model_config.tokenizer_path = teacher_path
            for key in (
                "local_path",
                "local_hf_config_path",
                "local_tokenizer_path",
                "hf_config",
                "generation_config",
                "tokenizer",
                "processor",
                "architectures",
            ):
                if key in teacher_model_config:
                    teacher_model_config[key] = None

        model_config: HFModelConfig = omega_conf_to_dataclass(teacher_model_config)
        model_config.mtp = MtpConfig(enable=False)

        ref_config: ActorConfig = omega_conf_to_dataclass(self.config.ref)
        ref_config.model_config = model_config
        teacher_training_config = TrainingWorkerConfig(
            model_type=ref_config.model_config.get("model_type", "language_model"),
            model_config=ref_config.model_config,
            engine_config=deepcopy(ref_config.engine),
            optimizer_config=None,
            checkpoint_config=ref_config.checkpoint,
        )
        teacher_training_config.engine_config.forward_only = True
        teacher_training_config.engine_config.use_dynamic_bsz = self.config.ref.use_dynamic_bsz
        teacher_training_config.engine_config.infer_max_token_len_per_gpu = self.config.ref.ppo_max_token_len_per_gpu
        teacher_training_config.engine_config.infer_micro_batch_size_per_gpu = (
            self.config.ref.ppo_micro_batch_size_per_gpu
        )
        teacher_training_config.engine_config.use_remove_padding = model_config.get("use_remove_padding", False)

        teacher_worker = TrainingWorker(config=teacher_training_config)
        teacher_worker.reset()
        return teacher_worker

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        from mm_opd.losses.mmopd import resolve_teacher_mode
        from mm_opd.trainer.runtime_patch import install_verl_runtime_patches

        install_verl_runtime_patches()
        result = super().init_model()

        if _cfg_get(self.config.actor.policy_loss, "loss_mode", "vanilla") != "mmopd":
            return result

        sd_config = _cfg_get(self.config.actor, "self_distillation", {})
        teacher_mode, teacher_path = resolve_teacher_mode(
            teacher_mode=_cfg_get(sd_config, "teacher_mode", None),
            teacher_path=_cfg_get(sd_config, "teacher_path", None),
        )
        if teacher_mode == "current":
            self.actor.engine.set_self_distillation_teacher(None)
            return result

        if teacher_mode == "frozen" and teacher_path:
            self.mmopd_fixed_teacher = self._build_fixed_teacher_worker(teacher_path)
            self.actor.engine.set_self_distillation_teacher(self.mmopd_fixed_teacher.engine.module)
            return result

        if self.ref is None:
            raise ValueError(
                "actor.policy_loss.loss_mode=mmopd with self-teacher modes requires "
                "ActorRolloutRefWorker to build a reference model for self-teacher."
            )
        self.actor.engine.set_self_distillation_teacher(self.ref.engine.module)
        return result
