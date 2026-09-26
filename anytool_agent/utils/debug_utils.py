"""
anytool_agent/utils/debug_utils.py
Module: debug_utils.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import os
import json
import time
import threading
from typing import Any, Dict

try:
    from omegaconf import DictConfig, ListConfig, OmegaConf
except ImportError:
    DictConfig = ListConfig = OmegaConf = None

_log_lock = threading.Lock()

def _json_serializer(obj):



    if OmegaConf is not None and isinstance(obj, (DictConfig, ListConfig)):
        return OmegaConf.to_container(obj, resolve=True)
    
    try:
        return str(obj)
    except Exception:
        return "<Unserializable Object>"

def debug_log(config: Any, log_name: str, data: Dict[str, Any]):








    enabled = False
    try:
        if isinstance(config, dict):
            enabled = config.get("debug_log", False)
        else:
            enabled = getattr(config, "debug_log", False)
    except Exception:
        pass

    if not enabled:
        return

    log_dir = "./logs"
    try:
        os.makedirs(log_dir, exist_ok=True)
    except Exception as e:
        print(f"[DebugLog Error] Failed to create log dir: {e}")
        return
    
    date_str = time.strftime("%Y-%m-%d")
    filename = os.path.join(log_dir, f"{log_name}_{date_str}.jsonl")
    
    entry = {
        "timestamp": time.time(),
        "time_str": time.strftime("%Y-%m-%d %H:%M:%S"),
        **data
    }
    
    with _log_lock:
        try:
            with open(filename, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=_json_serializer, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[DebugLog Error] Write failed: {e}")