# Strix Halo performance experiments

The baseline is a6a8fec, with the Unicode tokenizer update. Measurements use the Ryzen AI Max+ 395, Radeon 8060S and the two local Qwen4-35B-A3B UD-Q4_K_XL shards. No extra backbone quantization. The W1–W6 prompts now encode to 5,405, 7,752, 106, 62, 72 and 1,932 tokens. Treat the older README figures as historical.

## Running checks

From the project root, with the first GGUF shard in `MODEL`, run

```sh
cmake --build build
./build/test_kernels
./build/test_inference "$MODEL"
./build/strix-qwen4 -m "$MODEL" --quiet --mtp auto -n 256 -f bench/prompts/w6_code_edit.txt
```

For a greedy reference, repeat the last command with `--mtp 0`. Compare both the generated length and token hash. For sampled measurements add `--temp 1 --top-p 0.95 --top-k 20 --seed 42`. Adaptive MTP decisions depend on timing, so sampled hashes can differ between runs. Use `--think` on W3. Keep prompt, output budget, batch size, model and cache conditions fixed within a comparison.

## Isolated measurements

* **Mapped embeddings.** Use `--warm-embeddings` for a persistent server when spare RAM is available. Populating the 11.52 GB Engram mapping took 10.62 s on a partially resident filesystem and 0.21 s with pages already cached. On separate 2,048-token pseudorandom streams, the first Engram gather took 3,852 ms with 31,250 major faults before warmup and 12 ms with zero major faults after it. The same original stream after warming in a fresh process without explicit prefaulting took 85 ms, with zero major faults and 29,967 minor faults. The OS may reclaim these pages. No system cache flush was used.
* **History proposals.** Greedy auto mode can propose a continuation from the last 16,384 committed tokens if six prior tokens, the current root and the first MTP draft match. All proposals pass through normal target verification. Two W6 runs averaged 161.0 to 169.5 tokens/s. The draft portion fell from about 151 to 20 ms. W2–W5 changed by less than 1% in this isolated test.
* **Intermediate prefill chunks.** With eight-token chunks to stress many boundaries, median W3/W4/W5 prefill times fell from 475/274/314 to 452/261/299 ms. Normal 2,048-token chunks save only one output projection per non-final chunk.
* **Exact retries.** With MTP and prefix reuse, a full prompt match needs the final hidden state, output head and last MTP slot. After an unrelated turn, first callback time on W6 fell from 1,175 to 4.05 ms, including restore. Seeded stochastic requests keep the strict-prefix path because replaying one position can change the draft distribution.
* **Short greedy completions.** Three runs per limit on W4 and W5 at 2, 4, 6 and 8 output tokens. With a two-token limit, median W5 decode time after prefill fell from 35.5 to 17.9 ms. At eight tokens it fell from 35.2 to 34.0 ms. These are decode-only timings.
* **Checkpoint churn.** With 190 MiB for one checkpoint and 18 shared KV blocks, 40 synthetic overlapping saves took 73.05 ms before and 29.70 ms after, using the median of three warm rounds. A 90 MiB cache now retains an 82.23 MiB checkpoint when an extension would require 94.95 MiB.

## Experiments left out

* Moving eight-row embedding gathers off OpenMP was within noise. Parking workers immediately also gave no consistent decode advantage.
* HIP Graphs were slower on short JSON and code runs. A dedicated two-row MoE specialization changed throughput by less than 0.5% on W3–W5 at fixed K=1.
* Draft vocabularies of 16,384 and 65,536 gave mixed results. Keep the 32,768 default.
* A 4,096-token batch reduced W2 prefill from 5,687 to 5,551 ms but changed both W1 and W2 greedy hashes at 96 tokens. Keep 2,048 as the default.

## Whole workload cross-check

One paired run per mode after warming the filesystem cache, baseline a6a8fec to f309de4. Same loaded weights per build, MTP resident even in the raw control, prefix reuse off, context 16,384, batch 2,048, no explicit embedding warmup. The diagnostic driver switched draft depth between requests. No system clock or power changes. Values below are decode tokens/s excluding the first token.

| Workload | Limit | Raw before / after | Greedy auto before / after | Sampled T=1 before / after |
|---|---:|---:|---:|---:|
| W1 | 220 | 52.79 / 52.65 | 96.82 / 96.83 | 101.10 / 100.95 |
| W2 | 220 | 52.61 / 52.61 | 138.78 / 140.14 | 127.78 / 127.62 |
| W3 | 384 | 54.27 / 54.24 | 107.82 / 107.84 | 101.58 / 100.38 |
| W4 | 256 | 54.34 / 54.32 | 94.61 / 94.55 | 100.62 / 100.45 |
| W5 | 256 | 54.44 / 54.46 | 183.68 / 185.15 | 180.57 / 180.95 |
| W6 | 256 | 53.49 / 53.52 | 161.37 / 171.47 | 174.40 / 175.45 |
| Geometric mean | | 53.65 / 53.63 | 126.32 / 127.97 | 126.81 / 126.64 |

Greedy raw and auto hashes matched across both builds on all six outputs (1,592 tokens). W3 sampled outputs differed despite seed 42. The existing time-dependent adaptive controller can consume different numbers of random draws. The separate W4 non-thinking sample at T=0.7 measured 112.36 / 112.15 tokens/s. Treat small changes as noise. The main throughput gain was on the code-edit prompt, where copied spans permit early draft termination.

## Draft-depth screening

A 160-token greedy screen gave these decode rates. Each trial used the same four prompts. A depth-dependent threshold charged more for crossing verification kernel size boundaries. A moving cost estimate combined draft time and incremental verification time. The last trial used a fixed cumulative confidence threshold of 0.47. No alternative consistently beat the existing policy, which remains in place.

| Policy | W3 | W4 | W5 | W6 |
|---|---:|---:|---:|---:|
| Existing | 118.57 | 90.35 | 181.34 | 158.24 |
| Depth-dependent | 114.79 | 88.28 | 181.91 | 164.19 |
| Moving cost | 117.37 | 94.24 | 179.76 | 157.24 |
| Fixed | 111.80 | 92.98 | 186.24 | 154.66 |

An HTTP smoke test with a 1 GiB cache, greedy sampling and warm embeddings repeated the same W6 chat after an unrelated request. The server reported all 1,943 prompt tokens cached, 1.4 ms restore and 3 ms head evaluation. Both 32-token completions were identical. The HTTP template adds tokens relative to the CLI benchmark.
