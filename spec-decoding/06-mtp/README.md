# Qwen4-MoE MTP acceptance with int4 weights

With int4 weights in both models and the full vocabulary, two drafts averaged
**2.345 tokens per round**, above the 2.2 gate. The best modeled setup uses
**2 drafts and the first 131,072 vocabulary entries**. It averaged
2.334 tokens per round and an estimated **1.305×** speedup
over the K3 plain-decode baseline.

## Sequences and reference

The teacher-forced inputs join the prompt IDs from
[screening](../02-screening/data/tokens-off.jsonl) with the ordinary K3
outputs from the [A runs](../05-runtime/data/runs). The merged C++ tokenizer
reproduces every prompt ID. Prompts 3 and 10 end with token 248046, and the
other ten reach the decode position limit. The first output token comes from
prefill. [Tokenizer verification](data/tokenizer-verification.json)

The CPU passes capture the input to `hyper_connection_mixer`. For an
output token at sequence position `i`, the script checks the argmax at
model row `i - 1`. The mismatch positions in the agreement data are
zero-based within each answer. Each gap subtracts the K3 token's CPU logit
from the CPU winner's logit.

| CPU weights | Argmax agrees with K3 | First 16 positions per answer |
| --- | ---: | ---: |
| Original | 3,860/4,267 (90.46%) | 165/192 (85.94%) |
| Int4 | 4,145/4,267 (97.14%) | 189/192 (98.44%) |

Int4 accounts for most of the early divergence. It corrected 25 of the 27
early disagreements with original weights and introduced one. The 122
remaining disagreements over all positions have a median gap of 0.265.
Eight gaps exceed 1.0. The largest is 2.817 at prompt 8, output index 102,
where K3 returned ID 3619 and the CPU returned ID 18550. The larger gaps
warrant checking the K3 numerics. This comparison leaves the effects of
activation quantization, n-gram weight quantization and implementation
differences unresolved.
[Original agreement](data/agreement-original.json) ·
[Int4 agreement and mismatches](data/agreement-int4.json)

## Weight selection

The int4 pass applies the importer's W4G32 quantization and reconstructs
each selected weight as float32. The K3 prefill, decode and verify graphs
each account for 295 quantized linear projections and 40 MoE blocks.
Those blocks quantize 80 routed-expert tensors and 120 shared-expert
tensors. The comparison preserves the numerical values of the 40 bf16
routers and the 406 remaining f32 tensors. The K3 graph omits attention
indexer weights for its supported context length. The CPU uses the
checkpoint n-gram table and float32 activations. K3 also uses int8 n-gram
rows and quantizes activations in its W4G32 kernels.
[Weight inventory](data/weight-selection.json)

The packed check regenerates 23 byte ranges from the checkpoint. It covers
the bf16 routers, two routed experts and the shared expert in each of
layers 0, 20 and 39, plus the first and last 128 rows of the LM head. All
19,365,888 sampled bytes match the local K3 deployment artifact.
[Packed check](data/packed-verification.json)

## Acceptance and latency model

The existing MTP implementation scores drafts against the fixed K3
answers. First-draft accuracy pools all output anchors with a next token.
Mean tokens per round pools the complete rounds visited by the existing
`tokens_per_step` simulation. The head shares the main model's weight
configuration in every case. A vocabulary prefix applies to every draft
in the round.

The two-draft estimate uses 158.0 ms for verification and commit,
96.9 ms per ordinary decode token, and `2.0 + 10.7 × N / 248320` ms per
draft with a vocabulary prefix of length `N`. The one-draft estimate
uses the same 158.0 ms verification cost and charges for one draft. The
three-draft results give acceptance. Four-row verification has no
measured latency.

| Main weights | MTP weights | Vocab prefix | First-draft hit | 1 draft | 2 drafts | 3 drafts |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| original | original | 248,320 | 80.92% | 1.783 | 2.348 | 2.719 |
| int4 | original | 248,320 | 82.00% | 1.806 | 2.358 | 2.740 |
| int4 | int4 | 248,320 | 81.57% | 1.793 | 2.345 | 2.709 |
| int4 | int4 | 131,072 | 81.15% | 1.791 | 2.334 | 2.692 |
| int4 | int4 | 98,304 | 76.59% | 1.739 | 2.223 | 2.506 |
| int4 | int4 | 65,536 | 70.53% | 1.646 | 2.021 | 2.257 |

| Vocab prefix | 1-draft speedup | 2-draft speedup | 2-draft round (ms) |
| ---: | ---: | ---: | ---: |
| 248,320 | 1.018× | 1.239× | 183.400 |
| 131,072 | 1.047× | 1.305× | 173.296 |
| 98,304 | 1.026× | 1.263× | 170.472 |
| 65,536 | 0.979× | 1.168× | 167.648 |

[Acceptance by category and prompt](data/acceptance.json) ·
[Latency estimates](data/speedups.json)

## Reproduce on the build host

Run from the repository root. Set `MODEL` to the original checkpoint
directory, `ARTIFACTS` to the K3 W4G32 model build containing the MLIR
graphs, packed weights and vocabulary, and `WORK` to a scratch directory.
The reference runs used 64 logical CPUs on an Intel Xeon Platinum 8575C,
with Python 3.12, PyTorch 2.16.0+cpu and Transformers 5.26.0.

```sh
D=spec-decoding/06-mtp
mkdir -p "$WORK" "$D/data"
export PYTHONPATH="$PWD/build/python_packages"
export OMP_NUM_THREADS=64 MKL_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
c++ -O2 -std=c++17 -I frontend/Interfaces "$D/bench/prompt-ids.cpp" -o "$WORK/prompt-ids"
python "$D/bench/sequences.py" "$WORK/prompt-ids" "$ARTIFACTS/vocab.txt" \
    "$WORK/sequences.jsonl" "$D/data/tokenizer-verification.json"
taskset -c 0-63 python "$D/bench/audit_packed.py" "$MODEL" "$ARTIFACTS" \
    "$D/data/packed-verification.json"
taskset -c 0-63 python "$D/bench/targets_q4.py" "$MODEL" "$WORK/sequences.jsonl" \
    "$ARTIFACTS" "$WORK" "$D/data"
taskset -c 0-63 python "$D/bench/accept_q4.py" "$MODEL" "$WORK/sequences.jsonl" \
    "$WORK" "$D/data"
```
