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

With **Qwen3-4B-Instruct-2507**, AnyTool-Agent reaches **55.2% avg@4** and **77.4% best@4** on AppWorld — **+49.8 points** above zero-shot and **+5.5 points** above outcome-only GRPO from the same SFT.

---

## Main Results

### AppWorld & BFCL (Table 1)

| Method | Model | AppWorld avg@4 | AppWorld best@4 | BFCL avg@4 | BFCL best@4 |
|--------|-------|:--------------:|:---------------:|:----------:|:-----------:|
| Zero-shot | Qwen3-4B-Instruct | 5.4 | 11.9 | 8.1 | 13.8 |
| + Data Synthesis + SFT | Qwen3-4B-Instruct | 18.5 | 28.4 | 40.8 | 58.9 |
| + Vanilla GRPO | Qwen3-4B-Instruct | 49.7 | 70.8 | 54.7 | 70.2 |
| + DAPO | Qwen3-4B-Instruct | 51.8 | 75.0 | 55.7 | 67.8 |
| + GSPO | Qwen3-4B-Instruct | 52.5 | 72.0 | 58.0 | 70.8 |
| **+ EGPO (Ours)** | Qwen3-4B-Instruct | **55.2** | **77.4** | **60.4** | **74.0** |

> All rows use the same evaluation protocol: avg/best@4 (n=4, temp=0.7). GRPO group size N=8.

### Key Findings

- **Data coverage**: 325 distinct APIs covered vs. 135 for random exploration (2.4× at 800 tasks)
- **Credit reallocation**: redundant-loop rate drops from 10.2% → 6.4%; state-changing write calls per trajectory increase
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

EGPO does **not** add a process term to the outcome advantage. Instead, it uses execution feedback to **rescale** the outcome advantage among actions:

1. **Process reward** (per step):
   - `r_api`: API-hit reward — first hit on a reference API gets positive credit; subsequent calls get discounted credit if observation changes, or a repetition penalty if identical
   - `r_rep`: repetition penalty (≥3 consecutive same-API calls or empty steps)
   - `r_fmt`: format penalty (exactly one valid API-call block required)
   - Combined: `r_raw = w_api·r_api + w_rep·r_rep + w_fmt·r_fmt`
   - Scarcity weighting: APIs rare in the group get higher weight; APIs in nearly every rollout get lower weight

2. **Soft clipping + centering**: `r_soft = clip(r_raw, -1, 1)`, then mean-centered per trajectory

3. **Multiplicative reweighting**:
   - `A_s = A_o × (1 + α · (r_soft - mean(r_soft)))`
   - With positive weights, each action advantage preserves the **sign** of `A_o`
   - Mean centering preserves the **sum** of action advantages

### Hyperparameters (Table 3)

| Parameter | Value |
|-----------|:-----:|
| Algorithm | GRPO |
| Group size N | 8 |
| Train batch size | 64 |
| Learning rate | 5×10⁻⁷ |
| KL penalty β | 0.01 |
| KL loss type | kl |
| Temperature | 0.7 |
| Max prompt / response length | 4096 / 20480 |
| Reweighting strength α | 0.6 |
| Process weights (w_api, w_rep, w_fmt) | 1.0 each |
| Validation | every 5 steps, n=4, temp=0.7 |
| Gradient clipping | 5.0 |
| Entropy coefficient | 0.001 |
| PPO clip ratio | 0.2 / 0.2 / 0.30 |

---

## Quick Start

### Installation

```bash
git clone <repo_url>
cd AnyTool-Agent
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

Set the data path in `.env`:
```bash
APPWORLD_PATH=<path_to_appworld_data>
```

AppWorld provides 9 interconnected applications (Amazon, Gmail, Phone, Spotify, Venmo, etc.)
exposing 457 APIs over a shared SQLite-backed state. The test set (168 tasks) is used
for final evaluation; the train split (90 tasks) is used for RL training.

</details>

<details>
<summary><b>BFCL (Berkeley Function Calling Leaderboard)</b></summary>

```bash
git clone https://github.com/ShishirPatil/gorilla.git
# Place under env_service/environments/bfcl/gorilla-main/
```

BFCL multi-turn tasks typically contain 2–5 function calls. No human-annotated
training trajectories are used.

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
# Compute avg@4 / best@4 with bootstrap 95% CI
python scripts/eval_mean_best_at4.py \
    experiments/egpo_4b/validation_log/60.jsonl

# Expected output:
#   mean@4 (avg@4): 55.2  [47.8, 62.5]
#   best@4       : 77.4  [70.8, 83.3]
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
│       ├── bfcl/               # BFCL multi-turn function calling
│       └── tau2/               # Tau-2 user simulation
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

We thank the open-source community for foundational work. This project benefits from infrastructure inspired by [verl](https://github.com/volcengine/verl) and [AgentEvolver](https://github.com/Ablibaba/AgentEvolver). AppWorld, BFCL, and Tau-2 datasets are used under their respective licenses.

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.
