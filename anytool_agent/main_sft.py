"""
anytool_agent/main_sft.py
Supervised fine-tuning (SFT) entry point for AnyToolAgent.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import os
import torch
import hydra
from omegaconf import DictConfig, OmegaConf
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

# ---------------------------------------------------------------------------
#
# ---------------------------------------------------------------------------
from verl.trainer import fsdp_sft_trainer as _sft_module

_orig_fit   = _sft_module.FSDPSFTTrainer.fit
_orig_stack = torch.stack


def _stack_guard(tensors, *args, **kwargs):
    if isinstance(tensors, (list, tuple)) and len(tensors) == 0:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.warning(
            "[SFT] torch.stack received an empty list — the validation set produced 0 batches."
            "Possible cause: all validation samples exceeded max_length and were filtered."
            "Returning val_loss=0.0 as a placeholder; training results are unaffected."
        )
        return torch.tensor(0.0, device=device)
    return _orig_stack(tensors, *args, **kwargs)


def _patched_fit(self):
    torch.stack = _stack_guard
    try:
        _orig_fit(self)
    finally:
        torch.stack = _orig_stack


_sft_module.FSDPSFTTrainer.fit = _patched_fit
# ---------------------------------------------------------------------------

from verl.trainer.fsdp_sft_trainer import run_sft


@hydra.main(config_path="../config", config_name="anytool_agent_sft", version_base=None)
def main(config: DictConfig) -> None:

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if local_rank == 0:
        print("=" * 60)
        print("AnyTool-Agent SFT configuration summary")
        print("=" * 60)
        print(OmegaConf.to_yaml(config))

    run_sft(config)


if __name__ == "__main__":
    main()
