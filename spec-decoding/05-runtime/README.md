# Qwen4-MoE replay drafts on K3

The 12 greedy prompts produced identical token IDs with or without replay
drafts with 15% corruption. Median decode throughput was 10.321 token/s without
drafts and 16.254 token/s with corrupted drafts. The first all-correct run
(C/0) reached 18.941 token/s. D/0 disabled speculation after exactly 32 rounds,
and E/0 produced identical token IDs with sampling enabled.

The follow-up queue recovered C/9 at 18.724 token/s, with all 274 drafts
accepted. D/9 disabled speculation after 32 rounds and matched A/9. The
sampled E/9 runs matched at 9.834 token/s plain and 15.037 token/s with
replay. Both F/6 runs filled the 2,048-token context with identical
output. The drafted run reached 16.456 token/s and used two ordinary
decode steps at the end.

## E/0 sampling rerun

E/0 plain decode ran at **8.960 token/s**, compared with 9.103 in the
original E/0 run and 10.301 in the A/0 greedy run. The E/0 replay rerun
reached 15.586 token/s. Both E/0 reruns reproduced the 402 original
output IDs.

| Run | Decode token/s | n-gram lookup (ms) | Model calls (ms) |
| --- | ---: | ---: | ---: |
| A/0 plain | 10.301 | 425.2 | 38,501.3 |
| E/0 plain, original | 9.103 | 1,771.2 | 42,280.5 |
| E/0 plain, rerun | 8.960 | 1,565.3 | 43,188.6 |

For the plain rerun, the 1-, 5- and 15-minute loads were 6.56, 6.08
and 4.31 before the run, then 8.26, 6.69 and 4.71 after it. The replay
rerun started at 7.30, 6.53 and 4.68 and ended at 6.55, 6.46 and 4.81.
The reported plain decode rate uses the time spent in model calls and
n-gram lookup. Time spent in the sampler is outside those measurements.
Sampling also changes the sequence of tokens processed. The load
averages include the benchmark's own activity, and the original runs have
no comparable before-and-after load samples. The data cannot establish
how much of the difference came from other users' load.
[Plain load before](data/runs/e-plain-0-repeat/load-before.txt) ·
[Plain load after](data/runs/e-plain-0-repeat/load-after.txt)

## Reproduce the comparisons

The [timing table](data/timings.csv) contains 36 verified runs. The eight
queue rows append to the original 28. Each
directory in `data/runs/` holds the emitted token IDs in `output.ids` and the
original timing lines in `stats.txt`. Runs that received drafts also include
the exact replay file in `draft.ids`. Plain A runs provide the reference IDs
for generating those drafts.

```sh
cmp data/runs/a-9/output.ids data/runs/b-9/output.ids
cmp data/runs/a-0/output.ids data/runs/c-0/output.ids
cmp data/runs/e-plain-0/output.ids data/runs/e-draft-0/output.ids
cmp data/runs/a-9/output.ids data/runs/c-9/output.ids
cmp data/runs/a-9/output.ids data/runs/d-9/output.ids
cmp data/runs/e-plain-9/output.ids data/runs/e-draft-9/output.ids
cmp data/runs/f-plain-6/output.ids data/runs/f-draft-6/output.ids
cmp data/runs/e-plain-0/output.ids data/runs/e-plain-0-repeat/output.ids
cmp data/runs/e-draft-0/output.ids data/runs/e-draft-0-repeat/output.ids
```

`bench/benchmark-k3.py` drives the comparisons using the prompts in
`02-screening/data/prompts.jsonl`. The seed in the script fixes corruption
locations. `bench/run-on-k3.py` checks the board before each run and samples
available memory once per second. `bench/count-prompt.cpp` counts prompt
tokens with the same vocabulary as the RAX manifest. Build and CLI setup are
described in [K3Qwen4MoE.md](../../docs/K3Qwen4MoE.md).

The follow-up queue runs the same checks locally via `bash -c`.
`bench/prepare-k3-queue.py` counts prompts and prepares the queue inputs.
`bench/queue-k3.py` runs the cases in order and can export a tar snapshot.
`bench/verify-k3-queue.py` rechecks the snapshot on the build host.
The seven newly executed cases have before-and-after load records.
C/9 was recovered from the earlier run, which did not record those
samples.

The minimum observed available memory was 1,334,528 KiB in the plain E/0
rerun. The minimum in the original 28 runs was 1,417,616 KiB (D/0).
The [disabled-verification check](data/check-toy-off.txt) records all 17
artifact comparisons and the unchanged model library checksum.
