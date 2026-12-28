# K3 投机解码方法筛查

## 1. 筛查结果

普通 decode 单步耗时按仓库参考数据计算为 100.8 ms。

```text
dflash2: shortlist (drafts 7, likely 1.16, best 1.47)
mtp: undecided (drafts 2, likely 1.15, best 1.36)
ngram: drop (drafts 1, likely 0.81, best 0.87)
```

| method | drafts | prompts | tokens/step | step cost, likely | speedup best | likely | today |
|---|---|---|---|---|---|---|---|
| ngram | 1 | code | 1.16 | 1.43 | 0.87 | 0.81 | 0.72 |
| ngram | 1 | all | 1.15 | 1.42 | 0.87 | 0.81 | 0.72 |
| ngram | 1 | math | 1.23 | 1.53 | 0.87 | 0.80 | 0.70 |
| ngram | 1 | summary | 1.14 | 1.43 | 0.86 | 0.80 | 0.71 |
| ngram | 1 | chat | 1.08 | 1.31 | 0.87 | 0.82 | 0.74 |
| ngram | 3 | code | 1.21 | 1.72 | 0.79 | 0.70 | 0.64 |
| ngram | 3 | all | 1.22 | 1.72 | 0.79 | 0.71 | 0.64 |
| ngram | 3 | math | 1.35 | 1.91 | 0.80 | 0.71 | 0.63 |
| ngram | 3 | summary | 1.23 | 1.75 | 0.78 | 0.70 | 0.64 |
| ngram | 3 | chat | 1.10 | 1.54 | 0.79 | 0.71 | 0.65 |
| ngram | 7 | code | 1.22 | 2.21 | 0.66 | 0.55 | 0.44 |
| ngram | 7 | all | 1.23 | 2.20 | 0.66 | 0.56 | 0.45 |
| ngram | 7 | math | 1.40 | 2.51 | 0.67 | 0.56 | 0.44 |
| ngram | 7 | summary | 1.25 | 2.26 | 0.65 | 0.55 | 0.44 |
| ngram | 7 | chat | 1.10 | 1.90 | 0.68 | 0.58 | 0.47 |
| mtp | 1 | all | 1.76 | 1.98 | 0.99 | 0.89 | 0.75 |
| mtp | 2 | all | 2.33 | 2.02 | 1.36 | 1.15 | 0.90 |
| mtp | 3 | all | 2.76 | 2.96 | 1.09 | 0.93 | 0.82 |
| dflash2 | 3 | all | 3.13 | 2.86 | 1.31 | 1.09 | 0.88 |
| dflash2 | 3 | code | 3.20 | 2.86 | 1.34 | 1.12 | 0.90 |
| dflash2 | 3 | math | 3.41 | 2.89 | 1.41 | 1.18 | 0.95 |
| dflash2 | 3 | chat | 2.47 | 2.79 | 1.07 | 0.89 | 0.71 |
| dflash2 | 7 | all | 4.66 | 4.03 | 1.47 | 1.16 | 0.83 |
| dflash2 | 7 | code | 4.88 | 4.03 | 1.54 | 1.21 | 0.87 |
| dflash2 | 7 | math | 5.59 | 4.11 | 1.72 | 1.36 | 0.98 |
| dflash2 | 7 | chat | 3.01 | 3.87 | 1.00 | 0.78 | 0.55 |

## 2. 数据来源

| 数据 | 来源 |
|---|---|
| 专家重叠 | Qwen4 在编译机 CPU 上对 12 条提示词做贪心生成，每条最多 128 个新 token。按连续 token 的窗口统计各 MoE 层使用的不同专家数。 |
| n-gram | 在同一批实测贪心输出上，用 1、3、7 个草稿离线模拟。 |
| MTP | 只有一张可见 GPU，低于两张空闲卡的要求，跳过第 4 步。采用 llama.cpp 单条重复 JSON 提示词的 2.76 token/step（3 个草稿），其余草稿数按脚本的几何模型估算。 |
| DFlash2 | 使用第三方文章公布的贪心解码 NVFP4 量化版接受长度，未经独立核实。 |
| 多行验证及状态复制 | 使用 K3 实测的 MoE、RVV 稠密层和状态复制耗时。 GDR 单行耗时复测仍超出参考容差，筛查采用脚本内置的 GDR 假设。 |

参考来源见 [Qwen4 K3 基线](../../docs/K3Qwen4MoE.md)、[既有筛查记录](../../.agents/skills/llm-inference-optimization/references/spacemit-k3-rejected-ideas.md) 和 [DFlash2 第三方文章](https://www.mindstudio.ai/blog/qwen4-35b-dflash2-speculative-decoding/)。

## 3. 专家重叠和多行耗时

| 提示词类别 | W=1 | W=2 | W=3 | W=4 | W=8 |
|---|---:|---:|---:|---:|---:|
| all | 8.00 | 12.65 | 16.47 | 19.81 | 30.47 |
| code | 8.00 | 12.69 | 16.42 | 19.73 | 30.33 |
| math | 8.00 | 12.83 | 16.84 | 20.32 | 31.78 |
| summary | 8.00 | 12.84 | 16.91 | 20.52 | 32.05 |
| chat | 8.00 | 12.26 | 15.72 | 18.65 | 27.71 |

| K3 内核 | W=1 ms | W=2 ms | W=4 ms | W=8 ms | W=2 / W=1 | W=4 / W=1 | W=8 / W=1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| moe | 0.815937 | 2.176249 | 3.234583 | 4.627126 | 2.667 | 3.964 | 5.671 |
| gdr | 0.234708 | 0.233438 | 0.275834 | 0.393209 | — | — | — |
| dense_rvv | 0.538229 | — | 1.004521 | 1.959958 | — | 1.866 | 3.641 |
| 8 线程 memcpy，62.9 MB | — | — | — | 5.535083 | — | — | — |

每项在 K3 的八个 A100 核上先热身 10 次，再测 50 次取中位数。MoE 按各宽度使用 8、13、20、30 个不同的路由专家，另计共享专家。随机量化权重在 K3 内存中生成，按仓库布局打包，并在编译机逐字节核对与 `pack_q4`、`pack_moe_ime` 的输出一致。W=2、4 的生产形状 MoE 在宿主仿真下相对最大误差分别为 0.000842274 和 0.0010764，均低于 1e-2。

首轮 MoE 单行 × 40 为 32.604 ms，GDR 单行 × 30 为 6.145 ms，后者超出参考值 30%。核对了生成代码中的 GDR 形状和目标编译参数，复测时记录了 CPU 亲和性并显式设置八线程。复测 MoE 单行 × 40 为 32.637 ms，GDR 单行 × 30 为 7.041 ms。单独基准轮换超过 200 MB 的状态，访存条件与整模型剖析不同。 GDR 的实测原始数据保留，计算输入删除了该键。

首轮和复测的 600 个样本分别保存在 `data/bench-first.csv` 和 `data/bench-raw.csv`。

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
OUT="$HOME/spec-decoding/001-kernel-build"
OVERLAP="$HOME/spec-decoding/screen/data/overlap.json"
.venv/bin/python "$B/build.py" "$OUT" "$OVERLAP"
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 .venv/bin/python "$B/validate.py" "$OUT" "$OVERLAP"
rsync -av "$OUT/qwen4-kernel-bench" k3:qwen4/
# K3 上通过后台脚本运行，标准输出记录为 CSV。
cd "$HOME/qwen4"
echo 1000 > /proc/self/oom_score_adj
echo 0 > /proc/set_ai_thread
BUDDY_ARENA_PREFAULT_MB=32 OMP_NUM_THREADS=8 BUDDY_THREAD_POOL_THREADS=8   ./qwen4-kernel-bench > logs/bench-kernels-retest.csv 2> logs/kernels-retest.err
# 返回编译机，取回并处理 CSV 后重算筛查。
python3 "$B/summarize.py" spec-decoding/02-screening/data --discard-inconsistent
python3 spec-decoding/02-screening/scripts/screen.py spec-decoding/02-screening/data
```
