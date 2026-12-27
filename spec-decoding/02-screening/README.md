# K3 投机解码方法筛查

## 1. 筛查结果

普通 decode 单步耗时按仓库参考数据计算为 100.8 ms。

```text
dflash2: shortlist (drafts 7, likely 1.40, best 1.91)
mtp: shortlist (drafts 2, likely 1.15, best 1.38)
ngram: drop (drafts 1, likely 0.93, best 1.02)
```

| method | drafts | prompts | tokens/step | step cost, likely | speedup best | likely | today |
|---|---|---|---|---|---|---|---|
| ngram | 1 | code | 1.16 | 1.24 | 1.02 | 0.93 | 0.82 |
| ngram | 1 | all | 1.15 | 1.23 | 1.02 | 0.93 | 0.82 |
| ngram | 1 | math | 1.23 | 1.30 | 1.06 | 0.95 | 0.81 |
| ngram | 1 | summary | 1.14 | 1.24 | 1.01 | 0.92 | 0.81 |
| ngram | 1 | chat | 1.08 | 1.17 | 0.99 | 0.92 | 0.82 |
| ngram | 3 | code | 1.21 | 1.48 | 0.94 | 0.82 | 0.69 |
| ngram | 3 | all | 1.22 | 1.48 | 0.94 | 0.82 | 0.70 |
| ngram | 3 | math | 1.35 | 1.60 | 0.99 | 0.84 | 0.70 |
| ngram | 3 | summary | 1.23 | 1.49 | 0.94 | 0.82 | 0.70 |
| ngram | 3 | chat | 1.10 | 1.36 | 0.91 | 0.81 | 0.70 |
| ngram | 7 | code | 1.22 | 1.89 | 0.79 | 0.65 | 0.47 |
| ngram | 7 | all | 1.23 | 1.89 | 0.80 | 0.65 | 0.48 |
| ngram | 7 | math | 1.40 | 2.12 | 0.83 | 0.66 | 0.47 |
| ngram | 7 | summary | 1.25 | 1.93 | 0.79 | 0.65 | 0.47 |
| ngram | 7 | chat | 1.10 | 1.67 | 0.79 | 0.66 | 0.49 |
| mtp | 1 | all | 1.76 | 1.60 | 1.28 | 1.10 | 0.90 |
| mtp | 2 | all | 2.33 | 2.02 | 1.38 | 1.15 | 0.91 |
| mtp | 3 | all | 2.76 | 2.42 | 1.40 | 1.14 | 0.91 |
| dflash2 | 3 | all | 3.13 | 2.32 | 1.71 | 1.35 | 0.97 |
| dflash2 | 3 | code | 3.20 | 2.32 | 1.75 | 1.38 | 1.00 |
| dflash2 | 3 | math | 3.41 | 2.34 | 1.85 | 1.46 | 1.06 |
| dflash2 | 3 | chat | 2.47 | 2.28 | 1.38 | 1.08 | 0.78 |
| dflash2 | 7 | all | 4.66 | 3.32 | 1.91 | 1.40 | 0.89 |
| dflash2 | 7 | code | 4.88 | 3.32 | 2.00 | 1.47 | 0.93 |
| dflash2 | 7 | math | 5.59 | 3.37 | 2.25 | 1.66 | 1.05 |
| dflash2 | 7 | chat | 3.01 | 3.22 | 1.28 | 0.93 | 0.58 |

## 2. 数据来源

| 数据 | 来源 |
|---|---|
| 专家重叠 | Qwen4 在编译机 CPU 上对 12 条提示词做贪心生成，每条最多 128 个新 token。按连续 token 的窗口统计各 MoE 层使用的不同专家数。 |
| n-gram | 在同一批实测贪心输出上，用 1、3、7 个草稿离线模拟。 |
| MTP | 只有一张可见 GPU，低于两张空闲卡的要求，跳过第 4 步。采用 llama.cpp 单条重复 JSON 提示词的 2.76 token/step（3 个草稿），其余草稿数按脚本的几何模型估算。 |
| DFlash2 | 使用第三方文章公布的贪心解码 NVFP4 量化版接受长度，未经独立核实。 |
| 多行验证及状态复制 | K3 SSH 公钥认证失败，跳过第 5 步。采用仓库公开的 K3 结果和脚本中标明的各情景假设。 |

参考来源见 [Qwen4 K3 基线](../../docs/K3Qwen4MoE.md)、[既有筛查记录](../../.agents/skills/llm-inference-optimization/references/spacemit-k3-rejected-ideas.md) 和 [DFlash2 第三方文章](https://www.mindstudio.ai/blog/qwen4-35b-dflash2-speculative-decoding/)。

## 3. 专家重叠和多行耗时

| 提示词类别 | W=1 | W=2 | W=3 | W=4 | W=8 |
|---|---:|---:|---:|---:|---:|
| all | 8.00 | 12.65 | 16.47 | 19.81 | 30.47 |
| code | 8.00 | 12.69 | 16.42 | 19.73 | 30.33 |
| math | 8.00 | 12.83 | 16.84 | 20.32 | 31.78 |
| summary | 8.00 | 12.84 | 16.91 | 20.52 | 32.05 |
| chat | 8.00 | 12.26 | 15.72 | 18.65 | 27.71 |

K3 多行耗时和状态复制实测无数据。计算读取脚本内置的验证与复制耗时估算。

## 4. K3 剩余内存

任务 01 没有生成五轮测速的 `mem.txt`。MTP 草稿层估计约需 0.6 GB，DFlash2 草稿模型估计约需 0.3 GB。缺少运行期最低可用内存，无法判断是否能容纳任一种草稿。

## 5. 实际执行的命令

```bash
cd "$HOME/spec-decoding/screen"
python3 -m py_compile scripts/*.py
python3 scripts/prompts.py data/prompts.jsonl
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
conda run -n buddy python -m venv "$HOME/spec-decoding/venv-hf"
"$HOME/spec-decoding/venv-hf/bin/pip" install transformers==5.26.0 accelerate torch
"$HOME/spec-decoding/venv-hf/bin/pip" install tiktoken
conda run -n buddy python -m venv "$HOME/spec-decoding/venv-vllm"
"$HOME/spec-decoding/venv-vllm/bin/pip" install uv
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=64 HF_HUB_OFFLINE=1 \
  taskset -c 0-63 "$HOME/spec-decoding/venv-hf/bin/python" -u scripts/overlap.py \
  "$HOME/spec-decoding/models/Qwen4-35B-A3B" data/prompts.jsonl data 128 > logs/overlap.log 2>&1
python3 scripts/ngram.py data/tokens.jsonl data/ngram.json | tee logs/ngram.log
python3 scripts/screen.py data | tee data/screen.txt
```

环境与命令调整包括在独立 Python 环境中补装分词器所需的 `tiktoken`，设置离线模式复用本地模型，用 CPU 亲和性限制采样到 64 个逻辑 CPU，并在后台运行带时限的采样。未启动 GPU 服务。

提交版脚本按仓库 Ruff 规则调整了格式和文件打开方式。复核了提示词、离线模拟和筛查结果，计算逻辑与原附录一致。
