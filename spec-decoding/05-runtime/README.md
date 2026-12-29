# Qwen4-MoE replay drafts on K3

The 12 greedy prompts produced identical token IDs with or without replay
drafts with 15% corruption. Median decode throughput was 10.321 token/s without
drafts and 16.254 token/s with corrupted drafts. The first all-correct run
(C/0) reached 18.941 token/s. D/0 disabled speculation after exactly 32 rounds,
and E/0 produced identical token IDs with sampling enabled.

The connection closed while the harness was collecting C/9. Its result is
pending retrieval. D/9, E/9 (plain and speculative), and F (plain and
speculative) remain to be measured.

## Reproduce the comparisons

The [timing table](data/timings.csv) contains all 28 verified runs. Each
directory in `data/runs/` holds the emitted token IDs in `output.ids` and the
original timing lines in `stats.txt`. Runs that received drafts also include
the exact replay file in `draft.ids`. Plain A runs provide the reference IDs
for generating those drafts.

```sh
cmp data/runs/a-9/output.ids data/runs/b-9/output.ids
cmp data/runs/a-0/output.ids data/runs/c-0/output.ids
cmp data/runs/e-plain-0/output.ids data/runs/e-draft-0/output.ids
```

`bench/benchmark-k3.py` drives the comparisons using the prompts in
`02-screening/data/prompts.jsonl`. The seed in the script fixes corruption
locations. `bench/run-on-k3.py` checks the board before each run and samples
available memory once per second. `bench/count-prompt.cpp` counts prompt
tokens with the same vocabulary as the RAX manifest. Build and CLI setup are
described in [K3Qwen4MoE.md](../../docs/K3Qwen4MoE.md).

The minimum observed available memory was 1,417,616 KiB (D/0).
The [disabled-verification check](data/check-toy-off.txt) records all 17
artifact comparisons and the unchanged model library checksum.
