# Qwen4-35B-A3B 在 K3 上的推理基线

## 1. 结果

| 轮次 | 次数 | Prefill（秒） | Decode（token/s） | 生成 token |
|---:|---:|---:|---:|---:|
| 1 | 1 | 6.800 | 10.241 | 128 |
| 1 | 2 | 6.787 | 10.169 | 128 |
| 1 | 3 | 6.798 | 10.229 | 128 |
| 1 | 4 | 6.790 | 10.174 | 128 |
| 1 | 5 | 6.797 | 10.247 | 128 |
| 1 | 中位数 | 6.797 | 10.229 | |
| | 仓库参考值 | 6.63 | 10.10 | 128 |

第 1 轮五次输出的 SHA-256 校验完全一致。

本轮所有速度值均在参考容差内。

## 2. 环境

| 项目 | 编译机 | K3 |
|---|---|---|
| CPU | Intel Xeon Platinum 8575C，192 逻辑 CPU | SpacemiT A100 和 X100，16 核；推理使用 8 个 A100 核 |
| 内存 | 约 1 TiB，cgroup 限额 256 GiB | 31 GiB |
| 系统与内核 | Ubuntu 24.04.3 LTS，6.8.0-155-generic | Bianbu 4.0.1，6.18.3-generic |
| 构建及模型所在文件系统 | OverlayFS | ext4，NVMe |
| buddy-mlir 基准提交 | `1d182f8b291135a2f27dd1cad9ad5aef76c41f18` | 同左 |

## 3. 最低可用内存

五轮测速采样的最低可用内存为 1767 MB。每秒按 `free -m` 的 available 列采样，所有轮次的原始采样随报告提交。

## 4. 执行命令

```bash
ninja -j 96 -C llvm/build check-clang check-mlir check-openmp
ninja -j 96 -C build
ninja -j 96 -C build check-buddy
taskset -c 0-95 make riscv-cli PARALLEL=96
taskset -c 0-95 make riscv-model-qwen4_moe-k3_w4g32 PARALLEL=96 \
  RISCV_MODEL_LOCAL="$HOME/spec-decoding/models/Qwen4-35B-A3B"
sha256sum build-riscv/qwen4_moe-k3_w4g32/models/qwen4_moe/qwen4_moe.rax
cd "$HOME/qwen4"
python3 slow_sha256.py qwen4_moe.rax 50
payload_key=$(./payload-cache-key qwen4_moe.rax)
python3 extract_rax.py qwen4_moe.rax "rax_payload/$payload_key" 40
./run.sh --prompt '用三句话介绍一下 RISC-V。' --max-tokens 200
BUDDY_QWEN4_REASONING=low ./run.sh --prompt '17 乘以 23 等于多少？' --max-tokens 600
BUDDY_QWEN4_TIMING=1 ./run.sh --prompt '用三句话介绍一下 RISC-V。' --max-tokens 200
BUDDY_THREAD_POOL_PROFILE=1 ./run.sh --prompt '用三句话介绍一下 RISC-V。' --max-tokens 200
./bench.sh 628
```

提示词用兼容分词器生成，再用 Buddy 自身的词表和分词器确认含模板长度为 500 token。按计划将总长度设为 628。后台任务通过 PID 和独立退出码文件确认结束。每次运行前校验 payload 路径和文件大小。构建使用隔离的 Conda 库搜索路径，补建原有 RISC-V `ompd` 目标。模型校验和解包使用计划提供的脚本及速率。账号无法读取内核缓冲区，解包后用可读的 ext4 错误计数与 NVMe 状态辅助确认磁盘健康。

## 5. 测试和问题处理

首轮宿主 OpenMP 的 `ompd_dl_service.c` 因找不到 `liblzma` 失败，补齐链接搜索路径后重跑通过。Clang、MLIR 和 Buddy 检查通过。K3 上一次冒烟在高速解包期间中断，本次恢复后先校验 RAX，再限速解包并检查文件，之后才启动模型。恢复后的首个中文输出通顺，但没有介绍 RISC-V。保留了首轮原始输出，并在提示词中明确它是开放指令集架构，复测通过。思考模式、n-gram 耗时统计和线程池统计均通过。
