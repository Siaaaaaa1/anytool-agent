"""
anytool_agent/module/task_manager/__main__.py
Module: __main__.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from anytool_agent.module.task_manager import run_task_manager
import hydra


@hydra.main(config_path="../../../config", config_name="script_config", version_base=None)
def main(config):
    run_task_manager(config)

if __name__ == "__main__":
    main()