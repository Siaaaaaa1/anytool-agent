<img src="docs/assets/framework.svg" width="258" align="right" alt="API selection, sandbox execution and action credit">

# AnyTool-Agent

**API-Guided Tool Use for Data-Scarce Ecosystems via Execution-Grounded Policy Optimization**

[Paper](https://arxiv.org/abs/2612.12533) · [PDF](https://arxiv.org/pdf/2612.12533) · [Project page](https://siaaaaaa1.github.io/anytool-agent/) · [BibTeX](CITATION.bib) · [Chinese README](README.zh-CN.md)

AnyTool-Agent builds tasks from API specifications, verifies demonstrations in a sandbox and uses execution feedback to assign credit to individual actions. This release follows the **Qwen3.5-9B training and evaluation procedure on AppWorld** with curated training inputs. No teacher API key is required for the default run.

<br clear="right">

| AppWorld test-normal · Qwen3.5-9B | avg@4 | best@4 |
| --- | ---: | ---: |
| SFT | 55.21% | 80.95% |
| SFT + Vanilla GRPO | 75.15% | 91.67% |
| **SFT + EGPO** | **80.36%** | **92.26%** |

[Table 3](https://arxiv.org/pdf/2612.12533#page=6) reports these scores for the original training data. We select the RL checkpoint by avg@4 on the development split. The evaluator computes both metrics from the same four rollouts per test task. Model performance on the curated inputs has yet to be measured.

## Curated training data

The [dataset guide](resources/README.md) describes the three JSONL files and the record IDs. The training command installs them under `runs/appworld/inputs/`. The optional synthesis catalog and grader counterexamples are stored separately.

- **SFT** includes 977 demonstrations across all 90 official training sandboxes. Each conversation was replayed with fresh tool observations. Training and validation use separate simulated accounts.
- **RL** adds 60 tasks on 43 training sandboxes. Each has a reference program and a counterexample that completes successfully but violates the task. Counterexamples run only during the optional data check.
- [Outcome checks](runtime/anytool/outcomes.py) compare changed records, including identities, file contents and scheduling details. The curated tasks add checks for relevant API reads to support numeric answers. Tasks that also request an action must satisfy both conditions. The official AppWorld evaluation splits and graders are unchanged.

## Quickstart

Run commands from the repository root. Preview the pipeline with Python 3.12 and no dependencies.

```bash
python train.py --base-model /models/Qwen3.5-9B \
  --appworld-root /benchmarks/appworld --out runs/appworld --dry-run
```

### Check the data on CPU

Install [uv](https://docs.astral.sh/uv/). The setup script creates a separate Python 3.11 environment and downloads [AppWorld](https://github.com/StonyBrookNLP/appworld) into `.appworld/`. To reuse a workspace, export `APPWORLD_ROOT` as its absolute path in both terminals and pass it to `--appworld-root` below.

```bash
bash setup.sh --data-only
.venv-appworld/bin/python inputs.py --out runs/appworld --replay
```

This check runs 120 programs in fresh sandboxes. It requires all 60 references to pass and all 60 completed counterexamples to fail the task checks. Training automatically checks bundle integrity, conversation structure and split boundaries. The optional replay needs no model or service.

### Train and evaluate

Use one Linux host with eight CUDA GPUs and a CUDA 13-compatible driver. Allow space for the base weights and intermediate FSDP checkpoints. The training stack uses Python 3.12 and the bundled [veRL lockfile](third_party/verl/uv.lock). The base model and official benchmark are external downloads.

In the first terminal, install the dependencies and leave the AppWorld service running on `127.0.0.1:8095`.

```bash
bash setup.sh
bash runtime/env_service/launch_script/appworld_single.sh
```

In the second terminal, download the pinned [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) snapshot or set `MODEL` to an existing local copy.

```bash
export MODEL="$PWD/models/Qwen3.5-9B"
third_party/verl/.venv/bin/hf download Qwen/Qwen3.5-9B \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir "$MODEL"
third_party/verl/.venv/bin/python train.py --base-model "$MODEL" \
  --appworld-root "$PWD/.appworld" --out runs/appworld
```

| Stage | Fixed inputs and selection | Output under `runs/appworld/` |
| --- | --- | --- |
| [SFT](sft/train.py) | 928 training and 49 validation conversations. Train on assistant tokens for five epochs and keep the lowest validation cross-entropy. | `sft/shared_hf/` |
| [EGPO](rl/advantage.py) | 90 official training tasks and 60 synthetic tasks. Sample eight trajectories per group. Evaluate every five updates over 60 updates and select the highest avg@4 on 57 development tasks, breaking ties by earliest step. | `rl/selected.json` and `model/` |
| [Evaluation](rl/appworld_loop.py) | 168 test-normal tasks, four rollouts each at temperature 0.7. `avg_at_4` is the fraction of successful rollouts. `best_at_4` is the fraction of tasks solved at least once. | `evaluation/metrics.json`, as fractions |

For individual stages, append `--stage sft`, `--stage rl` or `--stage evaluate` in that order, keeping the same arguments. Use a fresh output directory when changing inputs. See [data preparation](prepare.py) and [RL settings](rl/overrides.json) for the exact configuration.

### Evaluate an exported policy

With the service running, point `--checkpoint` at a local Hugging Face export. The release contains no trained weights.

```bash
third_party/verl/.venv/bin/python train.py --stage evaluate \
  --checkpoint runs/appworld/model --appworld-root "$PWD/.appworld" --out runs/eval
```

### Optional synthesis

To generate a new dataset, set `DASHSCOPE_API_KEY` privately and add `--regenerate` to the training command with a new `--out` path. This invokes Qwen3-Max through DashScope and incurs API charges. Add `--stage synthesize` to generate data only. Keep `--regenerate` for subsequent stages using that directory. [The generator](runtime/scripts/datagen/paper_loop.py) checks entity availability, filters demonstrations and replays reference programs before admitting RL tasks.

## Citation and data use

Please cite [AnyTool-Agent](CITATION.bib) and acknowledge [AppWorld](https://github.com/StonyBrookNLP/appworld) when using the benchmark. The training bundle follows [AppWorld's encrypted redistribution terms](https://github.com/StonyBrookNLP/appworld#-license). Keep decrypted files and run outputs private. See [third-party notices](THIRD_PARTY_NOTICES.md).

To preview the project page locally, open [docs/index.html](docs/index.html). Run `python -m unittest discover -s tests -v` for the dependency-free tests.
