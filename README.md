<div align="center">

<h1>AnyTool-Agent</h1>

<h3>API-Guided Tool Use for Data-Scarce Ecosystems via Execution-Grounded Policy Optimization</h3>

<p>
  <a href="https://arxiv.org"><b>Paper</b></a> &nbsp;•&nbsp;
  <a href="#quick-start"><b>Quick Start</b></a> &nbsp;•&nbsp;
  <a href="#main-results"><b>Results</b></a> &nbsp;•&nbsp;
  <a href="#method"><b>Method</b></a> &nbsp;•&nbsp;
  <a href="#citation"><b>Citation</b></a>
</p>

---

</div>

AnyTool-Agent adapts LLM agents to **new API ecosystems** with scarce supervision. It combines:

1. **API-Guided Data Synthesis** — selects target API combinations from specifications, constructs tasks bottom-up, and retains executable reference trajectories that pass a semantic completion check. Covers **2.4×** more distinct APIs than random exploration at the same task budget.

2. **EGPO (Execution-Grounded Policy Optimization)** — multiplicatively reweights the GRPO outcome advantage using sandbox execution feedback against reference trajectories. Concentrates the update on rare, correct API calls rather than redundant loops.

With **Qwen3-4B-Instruct-2507**, AnyTool-Agent reaches **55.2% avg@4** and **77.4% best@4** on AppWorld, and **60.4% avg@4** and **74.0% best@4** on BFCL multi-turn. Relative to Vanilla GRPO from the same SFT initialization, EGPO improves avg@4 by **5.5** points on AppWorld and **5.7** points on BFCL. The full pipeline improves AppWorld avg@4 by **49.8** points over the 5.4% zero-shot baseline. With **Qwen3-8B-Base**, the same protocol improves avg@4 over Vanilla GRPO by **11.2** points on AppWorld (36.6% to 47.8%) and **4.8** points on BFCL (55.8% to 60.6%).

---

## Main Results

### AppWorld & BFCL (Table 1)

| Method | Model | AppWorld avg@4 | AppWorld best@4 | BFCL avg@4 | BFCL best@4 |
|--------|-------|:--------------:|:---------------:|:----------:|:-----------:|
| Zero-shot | Qwen3-4B-Instruct-2507 | 5.4 | 11.9 | 22.3 | 28.4 |
| + Data Synthesis + SFT | Qwen3-4B-Instruct-2507 | 18.5 | 28.4 | 40.8 | 58.9 |
| + Vanilla GRPO | Qwen3-4B-Instruct-2507 | 49.7 | 70.8 | 54.7 | 70.2 |
| + DAPO | Qwen3-4B-Instruct-2507 | 51.8 | 75.0 | 55.7 | 67.8 |
| + GSPO | Qwen3-4B-Instruct-2507 | 52.5 | 72.0 | 58.0 | 70.8 |
| **+ EGPO (Ours)** | Qwen3-4B-Instruct-2507 | **55.2** | **77.4** | **60.4** | **74.0** |

### AppWorld & BFCL, Qwen3-8B-Base (Table 1)

| Method | Model | AppWorld avg@4 | AppWorld best@4 | BFCL avg@4 | BFCL best@4 |
|--------|-------|:--------------:|:---------------:|:----------:|:-----------:|
| Zero-shot | Qwen3-8B-Base | 6.5 | 14.3 | 38.5 | 54.0 |
| + Data Synthesis + SFT | Qwen3-8B-Base | 15.5 | 29.2 | 52.1 | 66.3 |
| + Vanilla GRPO | Qwen3-8B-Base | 36.6 | 64.3 | 55.8 | 72.2 |
| + DAPO | Qwen3-8B-Base | 42.0 | 68.5 | 59.0 | 69.8 |
| + GSPO | Qwen3-8B-Base | 42.7 | 65.5 | 58.6 | 72.3 |
| **+ EGPO (Ours)** | Qwen3-8B-Base | **47.8** | **70.8** | **60.6** | **73.0** |

> AppWorld reports Task Goal Completion. BFCL reports multi-turn accuracy. All rows use avg@4 and best@4 with n=4 rollouts at temperature 0.7. Policy-optimization methods share an SFT initialization, an RL pool, and group size N=8. The two backbones are not a size comparison: Qwen3-4B-Instruct-2507 is instruction-tuned and Qwen3-8B-Base is not.

### Key Findings

- **Data coverage**: 325 distinct APIs covered vs. 135 for random exploration (2.4× at 800 tasks)
- **Credit reallocation**: redundant-loop rate drops from 10.2% to 6.4%; state-changing write calls rise from 2.44 to 3.25 per trajectory
- **All-zero group reduction**: SFT alone reduces zero-gradient groups from ~64% to ~41% (Qwen3-4B)

---

## Method

### Pipeline Overview

```
API Specs ──► API-Guided ──► Filter + Verify ──► SFT ──► EGPO RL
              Data Synthesis     (sandbox re-exec)           │
                    │                                         │
                    └─── Reference Trajectory τ*_GT ─────────┘
                         (used for step-level credit in EGPO)
```

### EGPO: Execution-Grounded Policy Optimization

EGPO does **not** add a process term to the outcome advantage. Execution feedback rescales that advantage across actions.

1. **Action score** (Equation 1). For action \(t\),

   `r_proc = w_api·r_api + w_hal·r_hal + w_fmt·r_fmt`

   - `r_api`: the first hit on a reference API receives type-scaled credit (write +1.0, read +0.8, specification-query +0.5). A repeat hit receives 0.8× that credit only when both the arguments and the observation change; otherwise it receives 0.
   - `r_hal`: the hallucination term. Three or more consecutive calls to the same API, or three or more empty steps, score −2. An error on a reference API scores −1.0. In the training config this channel is `w_rep`.
   - `r_fmt`: an action that does not contain exactly one valid API-call block scores −2.
   - Scarcity (Equation 2): for API \(c\) in a group of \(N\) rollouts, `ω_c = clip((1 − μ_c) / (σ_c + ε), 0, κ)` with `κ = 5`. The multiplier scales that API's reference-match contribution before the contributions are summed into `r_api`.

2. **Clip and center.** `r_soft = clip(r_proc, −1, 1)`, then subtract the trajectory mean `r̄_soft`.

3. **Multiplicative reweighting** (Equations 3–4). Let `A_o` be the GRPO outcome advantage, normalized by the group mean only:

   `δ = α · sgn(A_o) · (r_soft − r̄_soft)`

   `A_s = A_o · (1 + δ)`

   When `1 + δ > 0`, every action keeps the sign of `A_o`. Because the centered scores sum to zero, the action advantages sum to `T · A_o`.

### Hyperparameters (Table 3)

| Parameter | Value |
|-----------|:-----:|
| Algorithm | GRPO |
| Group size N | 8 |
| Train batch size | 64 |
| Learning rate | 5×10⁻⁷ |
| KL penalty β | 0.01 |
| Temperature | 0.7 |
| Max prompt / response length | 4096 / 20480 |
| Normalization | Mean-only |
| KL loss type | Forward KL |
| Reweighting strength α | 0.6 |
| Scarcity cap κ | 5.0 |
| Action-score weights (w_api, w_hal, w_fmt) | 1.0 each |
| PPO clip ratio | 0.2 / 0.3 |
| Validation | every 5 steps, n=4, temp=0.7 |
| Gradient clipping | 5.0 |
| Tensor parallelism | 2 |
| Max env workers | 64 |

---

## Quick Start

### Installation

```bash
git clone <repo_url>
cd AnyTool-Agent
# Review copies should be made with `git archive`, not by zipping a
# working tree that still contains .git.
pip install -r requirements.txt
```

### Environment Setup

```bash
cp .env.example .env
# Fill in: WANDB_API_KEY, DASHSCOPE_API_KEY, APPWORLD_PATH
```

### One-Click Full Pipeline

Reproduce the main AppWorld experiment (Table 1):

```bash
bash scripts/run_full_pipeline.sh ./models/Qwen3-4B-Instruct-2507 appworld
```

This runs all three stages:
1. **Data Synthesis** → generates tasks + reference trajectories
2. **SFT** → fine-tunes the backbone (5 epochs)
3. **EGPO RL** → reinforcement learning (peaks at step 60)

### Datasets

<details>
<summary><b>AppWorld</b></summary>

```bash
pip install appworld
appworld install
appworld download data
```

If `appworld download data` did not use the package default root, set it in `.env`:
```bash
APPWORLD_PATH=<path_to_appworld_data>
```
The launch scripts export that value as `APPWORLD_ROOT`.

AppWorld provides 9 interconnected applications (Amazon, Gmail, Phone, Spotify, Venmo, etc.)
exposing 457 APIs over a shared SQLite-backed state. The RL pool is the 90 official train tasks
plus 60 synthesized tasks built from that split and the public API specifications (150 total).
The dev split (57 tasks) is used only for checkpoint selection. Final numbers are reported on
the test-normal split (168 tasks × 4 rollouts). Synthesized tasks, training trajectories, and
reference trajectories come only from the train split.

</details>

<details>
<summary><b>BFCL (Berkeley Function Calling Leaderboard)</b></summary>

```bash
# scripts start this automatically when the checkout is missing
git clone --depth 1 https://github.com/ShishirPatil/gorilla.git \
    env_service/environments/bfcl/gorilla-main
```

BFCL multi-turn tasks contain 2–5 function calls. Official evaluation queries
and reference solutions are not used for SFT or RL. Training tasks are
synthesized; checkpoint selection uses a synthetic holdout (`data.val_type=val`).
Final numbers use the official instances (`VAL_TYPE=eval bash scripts/run_rl_egpo.sh ...`).

</details>

### Run Stages Individually

<details>
<summary><b>Stage 1: Data Synthesis</b></summary>

```bash
# Start env service
python -m env_service.env_service --env appworld --port 8080 &

# Generate tasks + reference trajectories
bash scripts/run_data_synthesis.sh appworld 800
```

</details>

<details>
<summary><b>Stage 2: Supervised Fine-Tuning</b></summary>

```bash
torchrun --standalone --nproc_per_node=8 \
    -m anytool_agent.main_sft \
    --config-path=config \
    --config-name=anytool_agent_sft \
    model.partial_pretrain=./models/Qwen3-4B-Instruct-2507 \
    data.train_files=sft_data/appworld_sft_train.parquet \
    data.val_files=sft_data/appworld_sft_val.parquet \
    trainer.total_epochs=5 \
    trainer.experiment_name=anytool_sft_4b
```

</details>

<details>
<summary><b>Stage 3: EGPO Reinforcement Learning</b></summary>

```bash
# Start env service
python -m env_service.env_service --env appworld --port 8080 &

# Run EGPO (all hyperparameters from Table 3 are in the script)
bash scripts/run_rl_egpo.sh checkpoints/anytool_sft_4b appworld egpo_4b
```

</details>

<details>
<summary><b>Evaluation</b></summary>

```bash
# Compute avg@4 and best@4 on a validation log.
python scripts/eval_mean_best_at4.py \
    experiments/egpo_4b/validation_log/60.jsonl

# AppWorld dev selects the checkpoint. Final test-normal numbers:
#   VAL_TYPE=test_normal bash scripts/run_rl_egpo.sh <ckpt> appworld egpo_4b
# The paper's selected AppWorld test checkpoint for Qwen3-4B-Instruct-2507
# reports avg@4 = 55.2 and best@4 = 77.4.
```

</details>

---

## Project Structure

```
AnyTool-Agent/
├── anytool_agent/              # Core framework
│   ├── main_ppo.py             # RL training entry (EGPO)
│   ├── main_sft.py             # SFT training entry
│   ├── client/                 # LLM & environment clients
│   ├── module/
│   │   ├── agent_flow/         # Think-Act-Observe loop
│   │   ├── context_manager/    # Context templates (linear, think, clip, ...)
│   │   ├── env_manager/        # Parallel rollout collection
│   │   ├── task_manager/       # Task orchestration & reward graders
│   │   └── trainer/            # EGPO PPO trainer + async vLLM server
│   ├── schema/                 # Data models (Task, Trajectory, Sample)
│   └── utils/                  # Tokenization, metrics, logging
├── env_service/                # Sandbox environment (FastAPI + Ray)
│   ├── env_service.py          # HTTP service managing sandbox lifecycle
│   ├── base.py                 # Abstract environment interface
│   └── environments/
│       ├── appworld/           # AppWorld (9 apps, 457 APIs)
│       └── bfcl/               # BFCL multi-turn function calling
├── verl/                       # RL infrastructure (modified verl)
├── config/                     # Hydra configs (Table 3 hyperparameters)
├── scripts/                    # Run & evaluation scripts
├── tests/                      # Unit tests
└── docs/
```

---

## Compute Cost

| Stage | Wall-clock | GPU-hours |
|-------|:----------:|:---------:|
| SFT (1,868 trajectories, 5 epochs) | ~2.6h | 21 |
| EGPO RL (to peak step 60) | ~39h | 312 |
| **Total** | **~42h** | **333** |

> Hardware: 8×NVIDIA A800 (80GB), FSDP + vLLM, tensor parallelism = 2

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{anytoolagent2027,
  title     = {AnyTool-Agent: API-Guided Tool Use for Data-Scarce Ecosystems via Execution-Grounded Policy Optimization},
  author    = {Anonymous},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
}
```

## Acknowledgments

We thank the open-source community for foundational work. Training uses [verl](https://github.com/volcengine/verl) with vLLM. AppWorld and BFCL are used under their respective licenses.

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.
