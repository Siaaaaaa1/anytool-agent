import random
from pathlib import Path

import hydra
import numpy as np
import ray
import torch
from verl.trainer.main_ppo import run_ppo
from verl.trainer.main_ppo_v0 import TaskRunner
from verl.trainer.ppo.utils import need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device

CONFIG = Path(__file__).resolve().parents[1] / "third_party/verl/verl/trainer/config"


class AppWorldRunner(TaskRunner.__ray_metadata__.modified_class):
    def run(self, config):
        import verl.trainer.ppo.ray_trainer as trainer
        from advantage import compute_advantage

        random.seed(config.data.seed)
        np.random.seed(config.data.seed)
        torch.manual_seed(config.data.seed)
        trainer.compute_advantage = compute_advantage
        return super().run(config)


@hydra.main(config_path=str(CONFIG), config_name="_generated_ppo_trainer", version_base=None)
def main(config):
    auto_set_device(config)
    validate_config(config, use_reference_policy=need_reference_policy(config), use_critic=False)
    run_ppo(config, task_runner_class=ray.remote(AppWorldRunner))


if __name__ == "__main__":
    main()
