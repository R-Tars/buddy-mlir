# K3 投机解码方法筛查

## 1. 筛查结果

普通 decode 单步耗时按仓库参考数据计算为 100.8 ms。

```text
dflash2: shortlist (drafts 7, today 0.87, dense 1.23, likely 1.39, best 1.96)
mtp: undecided (drafts 3, today 0.85, dense 0.97, likely 1.10, best 1.40)
ngram: drop (drafts 1, today 0.79, dense 0.88, likely 0.89, best 1.01)
```

| method | drafts | prompts | tokens/step | step cost, likely | speedup today | dense | likely | best |
|---|---|---|---|---|---|---|---|---|
| ngram | 1 | code | 1.16 | 1.29 | 0.79 | 0.89 | 0.90 | 1.01 |
| ngram | 1 | all | 1.15 | 1.29 | 0.79 | 0.88 | 0.89 | 1.01 |
| ngram | 1 | math | 1.23 | 1.36 | 0.79 | 0.89 | 0.90 | 1.05 |
| ngram | 1 | summary | 1.14 | 1.29 | 0.79 | 0.88 | 0.88 | 1.00 |
| ngram | 1 | chat | 1.08 | 1.21 | 0.80 | 0.87 | 0.89 | 0.98 |
| ngram | 3 | code | 1.21 | 1.52 | 0.66 | 0.72 | 0.80 | 0.94 |
| ngram | 3 | all | 1.22 | 1.52 | 0.66 | 0.73 | 0.80 | 0.95 |
| ngram | 3 | math | 1.35 | 1.66 | 0.65 | 0.73 | 0.81 | 0.99 |
| ngram | 3 | summary | 1.23 | 1.54 | 0.66 | 0.73 | 0.80 | 0.94 |
| ngram | 3 | chat | 1.10 | 1.39 | 0.67 | 0.73 | 0.79 | 0.91 |
| ngram | 7 | code | 1.22 | 1.91 | 0.46 | 0.58 | 0.64 | 0.81 |
| ngram | 7 | all | 1.23 | 1.91 | 0.47 | 0.59 | 0.65 | 0.82 |
| ngram | 7 | math | 1.40 | 2.15 | 0.46 | 0.59 | 0.65 | 0.85 |
| ngram | 7 | summary | 1.25 | 1.95 | 0.46 | 0.58 | 0.64 | 0.81 |
| ngram | 7 | chat | 1.10 | 1.68 | 0.49 | 0.60 | 0.65 | 0.80 |
| mtp | 1 | all | 1.76 | 1.71 | 0.86 | 1.01 | 1.03 | 1.26 |
| mtp | 2 | all | 2.33 | 2.12 | 0.87 | 1.01 | 1.10 | 1.38 |
| mtp | 3 | all | 2.76 | 2.51 | 0.85 | 0.97 | 1.10 | 1.40 |
| dflash2 | 3 | all | 3.13 | 2.41 | 0.91 | 1.14 | 1.30 | 1.72 |
| dflash2 | 3 | code | 3.20 | 2.41 | 0.93 | 1.17 | 1.33 | 1.76 |
| dflash2 | 3 | math | 3.41 | 2.43 | 0.98 | 1.23 | 1.40 | 1.86 |
| dflash2 | 3 | chat | 2.47 | 2.36 | 0.73 | 0.92 | 1.05 | 1.39 |
| dflash2 | 7 | all | 4.66 | 3.36 | 0.87 | 1.23 | 1.39 | 1.96 |
| dflash2 | 7 | code | 4.88 | 3.36 | 0.91 | 1.29 | 1.45 | 2.06 |
| dflash2 | 7 | math | 5.59 | 3.42 | 1.03 | 1.45 | 1.63 | 2.31 |
| dflash2 | 7 | chat | 3.01 | 3.24 | 0.58 | 0.83 | 0.93 | 1.32 |

`today` 只用仓库现有内核；`dense` 假设写了新的稠密层小行数内核；`likely` 假设 MoE 也写了新的小行数内核；`best` 是只受读权重限制的理想情况。后三列是估算。

旧版把 MTP 2 个草稿写成 likely 1.15，是脚本缺 3 行实测值时误用了理想值，已改正。

## 2. 数据来源

| 数据 | 来源 |
|---|---|
| 专家重叠 | Qwen4 在编译机 CPU 上对 12 条提示词做贪心生成，每条最多 128 个新 token。按连续 token 的窗口统计各 MoE 层使用的不同专家数。 |
| n-gram | 在同一批实测贪心输出上，用 1、3、7 个草稿离线模拟。 |
| MTP | 只有一张可见 GPU，低于两张空闲卡的要求，跳过第 4 步。采用 llama.cpp 单条重复 JSON 提示词的 2.76 token/step（3 个草稿），其余草稿数按脚本的几何模型估算。 |
| DFlash2 | 使用第三方文章公布的贪心解码 NVFP4 量化版接受长度，未经独立核实。 |
| 多行验证及状态复制 | 使用本轮 K3 实测的 MoE（W=1、2、3、4、8）、GDR（同样宽度）、RVV 稠密层（W=1、4、8）和状态复制耗时。MoE 与稠密层用相对单行耗时，GDR 用一次调用的绝对毫秒数 `gdr_ms`。W=3 的 RVV 稠密层按 W=4 计费。 |

参考来源见 [Qwen4 K3 基线](../../docs/K3Qwen4MoE.md)、[既有筛查记录](../../.agents/skills/llm-inference-optimization/references/spacemit-k3-rejected-ideas.md) 和 [DFlash2 第三方文章](https://www.mindstudio.ai/blog/qwen4-35b-dflash2-speculative-decoding/)。

## 3. 专家重叠和多行耗时

| 提示词类别 | W=1 | W=2 | W=3 | W=4 | W=8 |
|---|---:|---:|---:|---:|---:|
| all | 8.00 | 12.65 | 16.47 | 19.81 | 30.47 |
| code | 8.00 | 12.69 | 16.42 | 19.73 | 30.33 |
| math | 8.00 | 12.83 | 16.84 | 20.32 | 31.78 |
| summary | 8.00 | 12.84 | 16.91 | 20.52 | 32.05 |
| chat | 8.00 | 12.26 | 15.72 | 18.65 | 27.71 |

| K3 内核 | W=1 ms | W=2 ms | W=3 ms | W=4 ms | W=8 ms |
|---|---:|---:|---:|---:|---:|
| moe | 0.807708 | 2.142250 | 3.191917 | 3.166708 | 4.568250 |
| gdr | 0.219771 | 0.224313 | 0.252708 | 0.269187 | 0.381604 |
| dense_rvv | 0.535583 | — | — | 1.006791 | 1.935480 |
| 8 线程 memcpy，62.9 MB | — | — | — | — | 5.607563 |

每项使用八个 A100 核，热身 10 次、采样 50 次、取中位数。MoE 依次用 8、13、16、20、30 个不同的路由专家，另计共享专家。W=3 的宿主仿真相对最大误差为 0.000691102，低于 1e-2。W=3 实测 3.191917 ms，为单行的 3.951820 倍。

复测 W=1、2、4、8 的 MoE 中位数与 `bench-raw.csv` 相比分别为 −1.01%、−1.56%、−2.10%、−1.27%，符合 10% 要求。首轮 W=3 比 W=4 慢 0.008562 ms，复测仍慢 0.025209 ms，两轮均未通过 W=3 介于 W=2 和 W=4 的检查。保留实测数值，用复测数据重算。GDR 单行耗时 × 30 为 6.593 ms，与 4.6 ms 参考值的差异已知，这次按任务要求使用 GDR 的绝对毫秒数。

任务 001 的 `data/bench-first.csv` 和 `data/bench-raw.csv` 保留。此次首轮和复测各 700 个样本分别存于 `data/bench-w3-first.csv` 和 `data/bench-w3.csv`。`data/bench.json` 的数值全部来自本次复测。

## 4. K3 剩余内存

任务 01 的 `mem.txt` 最小可用内存是 1767 MB（`free -m`）。两种草稿模型的估算开销分别为 MTP 约 0.6 GB、DFlash2 约 0.3 GB，均低于这个观测值。该比较未覆盖未来实现的附加内存分配。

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

K3 多行基准的执行命令如下。构建脚本读取原模型 Ninja 目标的参数，用 `kernels_a100` 与 `kernels_ime` 编译现有内核。

```bash
cd "$HOME/spec-decoding/buddy-mlir"
export PYTHONPATH="$PWD/build/python_packages"
B=spec-decoding/02-screening/bench
OUT="$HOME/spec-decoding/002-kernel-build"
OVERLAP="$HOME/spec-decoding/screen/data/overlap.json"
.venv/bin/python "$B/build.py" "$OUT" "$OVERLAP"
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 .venv/bin/python "$B/validate.py" "$OUT" "$OVERLAP"
rsync -av "$OUT/qwen4-kernel-bench" k3:qwen4/qwen4-kernel-bench-w3
# K3 上通过 SSH 运行短时测速，标准输出记录为 CSV。
cd "$HOME/qwen4"
echo 1000 > /proc/self/oom_score_adj
echo 0 > /proc/set_ai_thread
BUDDY_ARENA_PREFAULT_MB=32 OMP_NUM_THREADS=8 BUDDY_THREAD_POOL_THREADS=8   ./qwen4-kernel-bench-w3 > logs/002-bench-w3-2.csv 2> logs/002-bench-w3-2.err
# 返回编译机，取回并处理 CSV 后重算筛查。
python3 "$B/summarize.py" spec-decoding/02-screening/data --keep-retest
python3 spec-decoding/02-screening/scripts/screen.py spec-decoding/02-screening/data
```
