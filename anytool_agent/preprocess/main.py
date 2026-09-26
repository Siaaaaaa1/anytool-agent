"""
anytool_agent/preprocess/main.py
Module: main.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

# anytool_agent/preprocess/main.py

import os
import sys

if __package__ is None:
    print(" ERROR: run this script as a module.")
    print(" Correct usage: run python -m anytool_agent.preprocess.main from the project root.")
    sys.exit(1)

try:
    from anytool_agent.preprocess.generators import ToolManualGenerator, TaskAppLabeler
except ImportError as e:
    print(f" Module import failed: {e}")
    print("Ensure appworld is installed and the environment is configured correctly.")
    sys.exit(1)

def main():
    print(" Starting AppWorld data preprocessing pipeline")
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(current_dir, "output")
    
    manual_gen = ToolManualGenerator(output_dir=output_dir)
    manual_gen.generate(filename="appworld_tool_manual.json")

    # train.txt -> "train"
    # dev.txt -> "dev"
    # test_challenge.txt -> "test_challenge"
    # test_normal.txt -> "test_normal"
    target_splits = ["train", "dev", "test_challenge", "test_normal"]
    
    labeler = TaskAppLabeler(output_dir=output_dir)
    labeler.run(
        splits=target_splits, 
        filename_prefix="task_app_labels"
    )

    print("\n All tasks have completed.")

if __name__ == "__main__":
    main()