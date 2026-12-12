<img src="docs/assets/framework.svg" width="258" align="right" alt="API 选择、沙箱执行和动作级信用分配">

# AnyTool-Agent

**API-Guided Tool Use for Data-Scarce Ecosystems via Execution-Grounded Policy Optimization**

[论文](https://arxiv.org/abs/2612.12533) · [PDF](https://arxiv.org/pdf/2612.12533) · [中文项目主页](https://siaaaaaa1.github.io/anytool-agent/zh/) · [BibTeX](CITATION.bib) · [English](README.md)

AnyTool-Agent 从 API 规范出发构造任务，在沙箱中验证示范轨迹，再根据执行反馈分配每个动作的训练信号。本仓库沿用 **Qwen3.5-9B 在 AppWorld 上的训练与评估流程**，默认使用随仓库提供的精选训练数据，无需教师模型密钥。

<br clear="right">

| AppWorld test-normal · Qwen3.5-9B | avg@4 | best@4 |
| --- | ---: | ---: |
| SFT | 55.21% | 80.95% |
| SFT + Vanilla GRPO | 75.15% | 91.67% |
| **SFT + EGPO** | **80.36%** | **92.26%** |

上表引用[论文表 3](https://arxiv.org/pdf/2612.12533#page=6) 中基于原训练数据得到的结果。训练脚本按开发集 avg@4 选择 RL 检查点，评估脚本对每道测试题采样四次，用同一组轨迹计算两项指标。尚未使用精选数据重新训练和评测模型。

## 精选训练数据

[数据集说明](resources/README.md)列出了三个 JSONL 文件和样本编号的用法。训练命令会自动把数据解包到 `runs/appworld/inputs/`，其中 `sft/train.jsonl` 用于训练，`sft/validation.jsonl` 用于验证，`rl/train.jsonl` 存放合成任务。生成数据所用的 API 目录和判分反例单独存放。

- **SFT** 包含 977 条示范，覆盖全部 90 个官方训练沙箱。每条轨迹都经过重新执行，工具观测来自新回放。训练和验证使用不同的模拟账户。
- **RL** 在 43 个训练沙箱中提供 60 道合成题。每题配有一个参考程序和一个能够正常执行到结束、但违反任务要求的反例。反例仅用于可选的数据检查。
- [判分代码](runtime/anytool/outcomes.py) 核对发生变化的记录，包括对象身份、文件内容和日程设置。精选任务增加了对数字答案的检查，要求有相关 API 读取记录。需要同时回答和操作的任务必须满足两项条件。官方评测集及其判分逻辑保持不变。

## 快速开始

在仓库根目录执行以下命令。用 Python 3.12 即可预览完整流程，无需安装训练依赖。

```bash
python train.py --base-model /models/Qwen3.5-9B \
  --appworld-root /benchmarks/appworld --out runs/appworld --dry-run
```

### 在 CPU 上检查数据

先安装 [uv](https://docs.astral.sh/uv/)。安装脚本会创建独立的 Python 3.11 环境，并将官方 [AppWorld](https://github.com/StonyBrookNLP/appworld) 数据下载至 `.appworld/`。如已有数据，请在两个终端中都将 `APPWORLD_ROOT` 设为包含 `data/` 的工作目录绝对路径，并将下文的 `--appworld-root` 参数改为该路径。

```bash
bash setup.sh --data-only
.venv-appworld/bin/python inputs.py --out runs/appworld --replay
```

这一步会在全新沙箱中执行 120 个程序。60 个参考程序必须全部通过，60 个反例必须正常执行到结束并被判为未完成目标。训练入口会自动检查数据包完整性、对话结构和数据集划分。可选回放无需模型或常驻服务。

### 训练与评估

使用一台配备八张 CUDA GPU 的 Linux 主机，驱动需支持 CUDA 13。请为基础模型和 FSDP 中间检查点预留磁盘空间。训练环境使用 Python 3.12 和随仓库提供的 [veRL 依赖锁文件](third_party/verl/uv.lock)。基础模型和官方基准数据需要单独下载。

在第一个终端安装依赖，启动 AppWorld 服务并保持运行。服务默认监听 `127.0.0.1:8095`。

```bash
bash setup.sh
bash runtime/env_service/launch_script/appworld_single.sh
```

在第二个终端下载指定版本的 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)。如已有该版本，可将 `MODEL` 指向本地目录并跳过下载。

```bash
export MODEL="$PWD/models/Qwen3.5-9B"
third_party/verl/.venv/bin/hf download Qwen/Qwen3.5-9B \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir "$MODEL"
third_party/verl/.venv/bin/python train.py --base-model "$MODEL" \
  --appworld-root "$PWD/.appworld" --out runs/appworld
```

| 阶段 | 数据及选择规则 | `runs/appworld/` 下的产物 |
| --- | --- | --- |
| [SFT](sft/train.py) | 使用 928 条训练对话和 49 条验证对话。仅对助手输出计算损失，训练五轮，保留验证集交叉熵最低的模型。 | `sft/shared_hf/` |
| [EGPO](rl/advantage.py) | 使用 90 个官方训练任务和 60 个合成任务，每组采样八条轨迹。共更新 60 步，每五步在 57 个开发集任务上评估一次，按 avg@4 选优，并列时取最早的检查点。 | `rl/selected.json` 和 `model/` |
| [评估](rl/appworld_loop.py) | 在 168 个 test-normal 任务上以温度 0.7 各采样四次。`avg_at_4` 表示成功轨迹占比，`best_at_4` 表示至少成功一次的任务占比。 | `evaluation/metrics.json`，按小数记录 |

如需分阶段运行，保持其他参数不变，依次添加 `--stage sft`、`--stage rl` 和 `--stage evaluate`。更换输入时请使用新输出目录。具体实现见[数据准备](prepare.py)和[强化学习配置](rl/overrides.json)。

### 直接评估已导出的模型

保持 AppWorld 服务运行，将 `--checkpoint` 指向本地 Hugging Face 格式的模型目录。仓库未附训练后的权重。

```bash
third_party/verl/.venv/bin/python train.py --stage evaluate \
  --checkpoint runs/appworld/model --appworld-root "$PWD/.appworld" --out runs/eval
```

### 可选的数据生成

如需重新合成数据，请通过私有环境变量设置 `DASHSCOPE_API_KEY`，在训练命令中加入 `--regenerate`，并为 `--out` 指定新目录。此路径会通过 DashScope 调用 Qwen3-Max 并产生费用。如仅需生成数据，再加 `--stage synthesize`。后续使用该目录时请保留 `--regenerate`。[生成器](runtime/scripts/datagen/paper_loop.py)会检查任务实体、筛选示范轨迹，并在合成任务进入强化学习训练集前回放其参考程序。

## 引用与数据使用

引用信息见 [AnyTool-Agent](CITATION.bib)。使用基准时请同时注明 [AppWorld](https://github.com/StonyBrookNLP/appworld)。训练数据包遵循 [AppWorld 的加密分发要求](https://github.com/StonyBrookNLP/appworld#-license)，请勿公开解密后的数据和运行产物。其他依赖见[第三方声明](THIRD_PARTY_NOTICES.md)。

在本地打开 [docs/index.html](docs/index.html) 即可预览项目主页。执行 `python -m unittest discover -s tests -v` 可运行无需额外依赖的测试。
