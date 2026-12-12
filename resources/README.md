# AnyTool-Agent · AppWorld training data

This release contains 977 supervised demonstrations and 60 synthetic reinforcement learning tasks for [AnyTool-Agent](https://arxiv.org/abs/2612.12533). It uses only official AppWorld training sandboxes. The paper reports results on the original training data. The curated release has not been used to measure those scores.

## Local use

From this directory, run the following command with [uv](https://docs.astral.sh/uv/). It creates a new private directory and checks the encrypted bundle and every extracted file. No model, GPU or API key is required.

```bash
uv run --no-project --python 3.11 --with appworld==0.1.3.post1 --with fastapi==0.110.3 python unpack.py --out private-inputs
```

The training repository installs these files automatically when you run `train.py`. Use its AppWorld setup and matching reward code to execute the tasks. The standalone archive contains the data and extraction utility.

| File under `private-inputs/` | Records | Purpose |
| --- | ---: | --- |
| `sft/train.jsonl` | 928 | Supervised fine-tuning |
| `sft/validation.jsonl` | 49 | Checkpoint selection |
| `rl/train.jsonl` | 60 | Synthetic reinforcement learning tasks |

## Records

Each UTF-8 JSON line represents one example. Use `id` as the unique record key. Multiple examples can share a `task_id` because it identifies the initial AppWorld sandbox.

- **SFT** records contain `query` and `messages`. The conversation includes the system prompt, the user instruction, assistant Python actions and tool observations. Supervise only assistant turns. Keep the supplied split to preserve disjoint simulated accounts and sandbox IDs.
- **RL** records contain `query`, a Python reference in `ground_truth` and the outcome conditions in `metadata.critical_gt_diff`. Initialize the environment with `metadata.env_sandbox_id`. Give the policy the instruction and environment observations. Keep the reference and grading metadata private during rollouts.

The 60 tasks cover 43 training sandboxes. Of these tasks, 47 require a state change, 10 require a numerical answer and 3 require both. The training repository combines them with the 90 official AppWorld training tasks. Official evaluation splits are distributed by AppWorld separately.

## Data use

See [LICENSE](LICENSE) and the AppWorld notices included in each split directory. Keep extracted records and derived data private. Public redistribution of protected AppWorld material must use its encrypted bundle format. Please cite [AnyTool-Agent](CITATION.bib) and [AppWorld](https://github.com/StonyBrookNLP/appworld).
