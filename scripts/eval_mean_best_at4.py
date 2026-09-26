#!/usr/bin/env python3
"""
scripts/eval_mean_best_at4.py
Compute AppWorld/BFCL val mean@4 (avg@4) / best@4 + bootstrap 95% CI.

Usage:
  python3 scripts/eval_mean_best_at4.py <validation_log.jsonl> [<log2.jsonl> ...]
  (Multiple files are merged, e.g. sharded 0.jsonl 1.jsonl)

Each line in val_log is a rollout record with fields:
  task_id, acc (0/1 binary), task_sample_index (0..n-1).

mean@4 = mean over tasks of mean(acc per task)
best@4 = mean over tasks of max(acc per task)
bootstrap: resample task set 1000 times for 95% CI.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""
import json
import sys
import statistics
from collections import defaultdict

def load_records(paths):
    per_task = defaultdict(list)  # task_id -> [acc, ...]
    for p in paths:
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            tid = r.get("task_id")
            acc = r.get("acc", None)
            if acc is None:
                s = r.get("score", r.get("reward", 0))
                acc = 1.0 if float(s) > 0 else 0.0
            per_task[tid].append(float(acc))
    return per_task

def metrics(per_task):
    task_means = {t: statistics.mean(v) for t, v in per_task.items()}
    task_bests = {t: max(v) for t, v in per_task.items()}
    mean_at = statistics.mean(task_means.values()) if task_means else 0.0
    best_at = statistics.mean(task_bests.values()) if task_bests else 0.0
    return mean_at, best_at, task_means, task_bests

def bootstrap_ci(task_means, task_bests, n_boot=1000, seed=42):
    import random
    rnd = random.Random(seed)
    tids = list(task_means.keys())
    n = len(tids)
    if n == 0:
        return (0, 0, 0, 0)
    mean_boots, best_boots = [], []
    for _ in range(n_boot):
        sample = [rnd.choice(tids) for _ in range(n)]
        mean_boots.append(statistics.mean(task_means[t] for t in sample))
        best_boots.append(statistics.mean(task_bests[t] for t in sample))
    mean_boots.sort(); best_boots.sort()
    lo_m, hi_m = mean_boots[int(0.025*n)], mean_boots[int(0.975*n)]
    lo_b, hi_b = best_boots[int(0.025*n)], best_boots[int(0.975*n)]
    return lo_m*100, hi_m*100, lo_b*100, hi_b*100

def main():
    paths = sys.argv[1:]
    if not paths:
        print(__doc__); sys.exit(1)
    per_task = load_records(paths)
    mean_at, best_at, task_means, task_bests = metrics(per_task)
    lo_m, hi_m, lo_b, hi_b = bootstrap_ci(task_means, task_bests)
    n_tasks = len(per_task)
    n_rollouts = sum(len(v) for v in per_task.values())
    print(f"tasks: {n_tasks}  rollouts: {n_rollouts}  (n_per_task ~ {n_rollouts/max(n_tasks,1):.1f})")
    print(f"mean@4 (avg@4): {mean_at*100:.1f}  [{lo_m:.1f}, {hi_m:.1f}]")
    print(f"best@4       : {best_at*100:.1f}  [{lo_b:.1f}, {hi_b:.1f}]")
    n_solved = sum(1 for t,v in per_task.items() if max(v) > 0)
    print(f"tasks solved (best>0): {n_solved}/{n_tasks} = {n_solved/max(n_tasks,1)*100:.1f}%")

if __name__ == "__main__":
    main()
