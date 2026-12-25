"""Launch distributed MM-OPD training from a Hydra configuration."""

from __future__ import annotations

import hydra


@hydra.main(config_path="../../verl/verl/trainer/config", config_name="ppo_trainer", version_base=None)
def main(config) -> None:
    import ray

    from mm_opd.trainer.runtime_patch import install_verl_runtime_patches
    from mm_opd.trainer.task_runner import MMOPDTaskRunner
    from verl.experimental.reward_loop import migrate_legacy_reward_impl
    from verl.trainer.main_ppo import run_ppo
    from verl.utils.device import auto_set_device

    auto_set_device(config)
    config = migrate_legacy_reward_impl(config)
    install_verl_runtime_patches()
    task_runner_class = ray.remote(num_cpus=1)(MMOPDTaskRunner)
    run_ppo(config, task_runner_class=task_runner_class)


if __name__ == "__main__":
    main()
