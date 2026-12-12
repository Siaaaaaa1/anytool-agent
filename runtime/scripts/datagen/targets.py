import json
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

CATALOG = Path(os.environ.get("ANYTOOL_CATALOG", "inputs/catalog"))
AW_LABELS = CATALOG / "task_app_labels_train.json"
AW_NONBIZ = {"supervisor", "api_docs"}
AW_EXCLUDED_APPS = {"amazon"}
API_CALL = re.compile(r"apis\.(\w+)\.\w+\(")


@lru_cache(maxsize=1)
def appworld_targets():
    rows = json.loads(AW_LABELS.read_text())
    apps = [set(row["NeededApps"]) - AW_NONBIZ for row in rows]
    counts = Counter(app for row in apps for app in row)
    return dict(
        apps={app: n / len(rows) for app, n in counts.items()},
        multi=sum(len(row) > 1 for row in apps) / len(rows),
    )


def aw_sft_features(row):
    apps = {
        app
        for message in row.get("messages", [])
        if message["role"] == "assistant"
        for app in API_CALL.findall(message["content"])
    } - AW_NONBIZ
    return dict(apps=apps, multi=len(apps) > 1)
