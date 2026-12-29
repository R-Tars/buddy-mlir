# Qwen4-35B-A3B on the SpacemiT K3 (variant `w4g32`, text only)

The text decoder of Qwen4-35B-A3B runs on the 8 A100 cores of a SpacemiT K3
with the `w4g32` variant of [K3DeepSeekR1.md](K3DeepSeekR1.md): int4
weights with one f16 scale per 32 rows, kernels generated per shape by
`import_model.py`. Prompts are text. The `k3_w4g32_mtp2` variant also
builds the model's multi-token prediction (MTP) layer.

The decoder has 40 layers: 30 Gated DeltaNet (linear attention) layers and
10 sparse-attention layers, each followed by a MoE block of 256 experts (8
per token) plus a shared expert. Its residual stream is 4 streams of 2048
values mixed by gated hyper-connections, and its second layer adds a hashed
n-gram embedding (PLE) from a table of 160 M rows.

## Build

As for Qwen3-VL-30B-A3B ([K3Qwen3VLMoE.md](K3Qwen3VLMoE.md)), with the
`qwen4_moe` spec and a local copy of the HuggingFace checkpoint. The import
needs transformers 5.26 or later (Qwen4-MoE) in the build's Python:

```bash
python3 tools/buddy-codegen/build_model.py \
  --spec models/qwen4_moe/specs/k3_w4g32.json \
  --build-dir build \
  --local-model ${QWEN4_35B_A3B_DIR} \
  --cmake-args=-DBUDDY_RISCV_VLEN=1024 \
  --cmake-args=-DBUDDY_RISCV_ENABLE_ZFH_ZVFH=ON \
  --cmake-args=-DPython3_EXECUTABLE=$(which python) \
  --is-rvv-crosscompile \
  --riscv-gnu-toolchain ${BUILD_RISCV_GNU_TOOLCHAIN_DIR} \
  --riscv-mlir-c-runner-utils ${RISCV_MLIR_C_RUNNER_UTILS} \
  --riscv-llvm-build-dir ${RISCV_LLVM_BUILD_DIR} \
  --buddy-mlir-build-dir ${BUDDY_MLIR_BUILD_DIR}
# -> build/models/qwen4_moe/qwen4_moe.rax
```

The import keeps the weights in bf16, as in the checkpoint, and traces the
graphs as f32 on placeholders that take no memory; it writes the n-gram
table first and frees it. It peaks at ~50 GB of host memory and takes ~10
minutes on a 192-core host (the weights become f32 only when they are
quantized or exported, so the files are those of an f32 load).

## Run

```bash
sh -c 'echo 0 > /proc/set_ai_thread && exec buddy-cli --model qwen4_moe.rax --prompt "..."'
```

The prompt gets the Qwen4 chat scaffold (`Text::tokenizeQwen4`), with the
reasoning effort of `BUDDY_QWEN4_REASONING`: `off` (the default, the
answer without a reasoning block), `low`, `high` or `xhigh`. One prompt
per run: `--chat-template` and `--interactive` are refused (the scaffold
would wrap a template's output a second time). The context is 2048
tokens, prefilled in chunks of 512.

The `.rax` is ~43.6 GB, most of it the int4 weights (20.4 GB, read into
memory) and the n-gram table (21.1 GB, mapped: the rows of each token read
from the disk); `buddy-cli` extracts it on its first run (~44 GB of disk).
The weights and the arena of a 512-token prefill call (7.7 GB, faulted in
when the model loads: `arena_prefault_mb` of the spec) take ~30 GB of the
board's 32 GB.

### Speculative decoding

Use `k3_w4g32_mtp2.json` with the build options above for two MTP drafts
and a three-row verification graph. Set
`--target models/qwen4_moe/qwen4_moe_model.so` to build the model library
and the two MTP weight files, then build the runner and CLI:

```bash
cmake --build build --target models/qwen4_moe/qwen4_moe_runner.so
make riscv-cli
```

An existing, unpacked Qwen4 payload supplies the main weights, n-gram
table, vocabulary and dependencies through its manifest. The two library
overrides point to the MTP build. For a manifest without the MTP constants,
set `BUDDY_QWEN4_MTP_DIR` to the directory containing
`mtp-w4g32-f32.data` and `mtp-w4g32-q4.data`.

```bash
BUDDY_RAX_PAYLOAD_DIR=/path/to/rax_payload \
BUDDY_QWEN4_MTP_DIR=/path/to/mtp-build/models/qwen4_moe \
buddy-cli --model qwen4_moe.rax --model-so /path/to/qwen4_moe_model.so \
  --runner-so /path/to/qwen4_moe_runner.so --draft-tokens 2 --prompt "..."
```

With `--draft-tokens 2`, the MTP layer uses the main model's embedding
table and the first 131072 rows of its LM head. The main model verifies
the drafts and determines the emitted tokens. The default
`--draft-tokens 0` runs ordinary decoding without loading MTP weights.

For replay tests, set `BUDDY_QWEN4_DRAFT_IDS=/path/to/replay.ids` to
override MTP drafting. The replay-only `k3_w4g32_verify3.json` build also
accepts this setting. The file contains whitespace-separated output token
IDs, starting with the token sampled from prefill. Record it for the same
prompt and sampling options with `--draft-tokens 0 --stream-jsonl`.

`BUDDY_QWEN4_TIMING=1` prints speculation statistics on stderr, including
during JSON Lines runs. For MTP runs it also reports average MTP layer and
LM head time per draft, total K/V repair time and total MTP prompt
prefill time. The MTP-enabled runner also reports elapsed prefill and
decode time for plain runs.

For measurements, set `BUDDY_QWEN4_DRAFT_LOG=/path/to/drafts.csv` to save
each MTP round after generation, including the position, confirmed token,
draft IDs, retained rows and each draft's softmax probability over the
LM head prefix. Set `BUDDY_QWEN4_MIN_TOKENS_PER_ROUND=0` to disable
automatic switch-off. By default MTP switches to ordinary decoding when
the last 64 committed verification rounds average fewer than 1.6 tokens.
K3 measurements of 176.1 ms per speculative round and 97.6 ms per
ordinary step give an estimated break-even point of 1.80 tokens per
round. The lower threshold gives acceptance time to recover after a short
dip. When this policy switches off MTP, the runner reports the round and
the number of tokens in its window.

On the K3 deployment, run one prompt with `chat.sh`.

```bash
~/qwen4/chat.sh "Explain how RISC-V extensions work."
~/qwen4/chat.sh --plain "Explain how RISC-V extensions work."
```

The script streams text and finishes with the output token count, decode
tokens per second and tokens per verification round. Plain decoding
reports `n/a` for the round statistic. The script checks available memory
and running model processes before loading the already unpacked weights.
It stops its own model process when available memory falls below 300 MiB,
or below 500 MiB in two consecutive one-second samples.

## How it works

| Step | Where |
| --- | --- |
| The text decoder as one traceable step: every state (KV caches, the convolution and recurrent states of the linear-attention layers, the convolution state of the PLE layer) an explicit input and output, a chunk of tokens with the number of valid ones (the padding rows of the last prefill chunk leave the states unchanged) | `tools/buddy-codegen/qwen4_moe.py` (`Qwen4Step`) |
| The sparse attention: with a context of at most `indexer_budget` (2048) tokens, the indexer selects every position up to the query, so the step attends to all of them and does not compute the indexer | `qwen4_moe.py`, `max_token_len` of the spec |
| The n-gram embedding: the runtime hashes the token history (the same hash as transformers) and looks the 16 rows of each token up in an int8 table it maps from the `.rax` (one f32 scale per row). The table (21 GB) does not fit in memory: before the lookups of a call the session asks for all their pages at once (`madvise(MADV_WILLNEED)`), so that the reads of the disk overlap | `qwen4_moe.ngram_ids`, `models/qwen4_moe/codegen/gen_session.py` |
| Custom ops traced as one node each, replaced by K3 kernels: the gated delta rule with the gated RMSNorm of its output, attention over the KV cache, the q / k norms and partial RoPE of the gated attention with the sigmoid of its gate, the causal convolutions, the group RMSNorms and the mixing / injection of the hyper-connections, the MoE block with its gated shared expert | `frontend/Python/linear_attention.py`, `cache_attention.py`, `hyper_connection.py`, `moe.py`; `k3_w4.py` |
| The arguments and results of the compiled functions (Dynamo orders the inputs by first use), recorded and checked against the exported MLIR; the session is generated from them after the import | `import_model.py` (`write_qwen4_abi`), `gen_session.py` (`SESSION_SCRIPT` of `buddy_add_model`) |
| The MTP layer drafts one token at a time. Two K/V-only graphs populate the prompt cache and repair the cache for committed verification rows. All three graphs share the same packed MTP weights. | `tools/buddy-codegen/qwen4_moe.py` (`Qwen4MtpStep`), `gen_session.py` (`MtpDrafter`) |

The gated delta rule kernel runs each value head's tokens in order: for each
token, one pass over the 128 x 128 state decays it and computes its
prediction of v, a second one adds the update and computes the output; the
state is updated in place.

The MoE blocks run on the matrix engine in prefill and decode (`"moe_ime"`
of the spec, with `"prefill_ime"`): the experts' weights (and the shared
expert, one more expert of the block, weighted by the sigmoid of its gate,
which the kernel computes with the routing) are in the IME layout only
(`pack_moe_ime`; two copies would not fit in the board's memory). The
prefill groups the rows of each expert in blocks of 8 (the rows of one
`smt.vmadot`) and gathers their int8 activations; a step multiplies a row
block by 4 adjacent column blocks (one load of the activations per group for
all of them); the decode runs its one row the same way. The routers are
stored as bf16 (the values of the bf16 checkpoint, exact) and read as f32.
The decay and gate inputs of the linear-attention layers (a few columns)
run as one f32 kernel per layer. A one-row matmul with fewer column tiles
than threads (the low-rank projections of the hyper-connections) splits K
over the threads.

## Results

### Default MTP policy

The default MTP policy was measured on 12 of 12 new prompt pairs. Mean decode speedup was **1.323×** and mean speedup including prefill was **1.230×**. The output token IDs matched in 18/18 completed comparisons.
The three chat prompts averaged 1.017× decode speedup. The two
that switched off MTP finished about 2% slower than plain decoding.

The lowest sampled available memory was 1,262,740 KiB. Peak sampled runner RSS was 30,165,324 KiB for plain decoding and 30,698,512 KiB for MTP. Both `chat.sh` modes completed their smoke runs.

See the [default-policy measurements](../spec-decoding/08-default-policy/data/report.md) for category totals, individual timings and automatic switch-off events.

### Base model

SpacemiT K3, 8 A100 cores, `buddy-cli` greedy, a prompt of 511 tokens
(the chat scaffold included), then 128 generated tokens; December 2026.
Runs vary by ~2% (prefill) and ~0.5% (decode); compare only runs made
together.

| Build | Prefill (s) | Prefill (tok/s) | Decode (tok/s) |
| --- | --- | --- | --- |
| first working build (chunk 64, RVV MoE) | 13.6 | 37.6 | 8.45 |
| f32 kernel for the decay / gate inputs | 12.06 | 42.4 | 8.60 |
| shared expert in the MoE kernel, q / k norm and RoPE kernel | 10.53 | 48.5 | 9.39 |
| chunk 128, split K, n-gram prefetch | 10.29 | 49.7 | 9.74 |
| MoE on the matrix engine, chunk 256 / 512, kernel fixes (below) | 6.55 | 78.0 | 10.05 |
| this build (main), 5 runs | 6.63 | 77.1 | 10.10 |

The last row also has: the causal convolution and `hc_mix` reworked
(rows contiguous, one reduction per slice), the gated delta rule's two
passes over the state fused across consecutive tokens, the hyper-
connection's low-rank projections of a chunk in one parallel loop on the
matrix engine, `hc_post` fused with the next group RMSNorm, the
linear-attention qkv and z as one kernel, the decode's long-input
quantization in parallel, its weight-streaming kernels on 6 of the 8
threads (8 cores streaming read less in all), the arena giving back the
kernels' scratch (a 512-token chunk then fits: 7.7 GB per prefill call)
and faulted in at load.

For reference, SpacemiT publishes 76.82 tok/s prefill and 11.26 tok/s
decode for this model at 512 tokens. Upstream llama.cpp (Q4_0, its
SpacemiT IME backend) crashes on its first compute of this model; its
RVV-only build runs at 0.83 / 0.63 tok/s.

Where a decode step goes (ms per token, thread-pool profile, the profile
adding ~3%): MoE blocks 32.7 (their weights stream at ~23 GB/s), the
linear-attention qkv / z 16.7, LM head 10.7, out / o projections 10.1,
gated delta rule 4.6, the hyper-connections' low-rank projections 8.0,
the attention's projections 4.0, the other kernels ~7, gaps between calls
~7. The weights read per token (~2.0 GB) take ~73 ms at the 27.5 GB/s that
8 streaming cores reach.

Accuracy: logits against transformers (bf16 weights, f32 compute) on the
512-token prompt then 33 generated tokens fed back: mean cosine 0.947,
the argmax the same for 30 of 34 rows (the first working build: 0.949,
27 of 34).

## Tests

- `tests/Python/test_qwen4_moe_import.py`: `Qwen4Step` gives HF's logits for
  a prompt prefilled in padded chunks then decoded, when the context fits
  the sparse attention's budget (and not when it does not); its n-gram hash
  is HF's; the w4g32 import rewrites the gated delta rules, attentions and
  MoE blocks into kernels, exports the weights `gen_config.py` sized, and
  records the functions' arguments and results.
- `tests/Python/test_k3_w4_gdr.py`: the gated delta rule kernel against the
  PyTorch recurrence, decode and prefill, the state in place.
- `tests/Python/test_k3_w4_moe.py`, `test_k3_w4_moe_ime.py`: the MoE kernel
  with a gated shared expert and with a bf16 router; on the matrix engine
  with its step emulated.
- `tests/Python/test_k3_w4_qk_norm_rope.py`, `test_k3_w4_narrow.py`,
  `test_k3_w4_hyper_connection.py`, `test_k3_w4_causal_conv1d.py`: the q / k
  norm and RoPE kernel, the narrow f32 Linears, the hyper-connection and
  convolution kernels.
- `tests/Python/test_k3_w4_linear_attention_rewrite.py`,
  `test_k3_w4_attention_rewrite.py`, `test_k3_w4_hyper_connection_rewrite.py`,
  `test_k3_w4_moe_shared_rewrite.py`: the graph rewrites of those operations
  and the shapes they refuse.
- `tests/Python/test_qwen4_moe_mtp.py` and
  `test_qwen4_moe_mtp_session.py`: MTP import, draft logits against the
  PyTorch reference, generated-token agreement and K/V cache checks
  across prefill, verification and the decode-based prompt tail.
