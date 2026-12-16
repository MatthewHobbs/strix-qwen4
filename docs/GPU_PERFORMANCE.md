# GPU decode experiments on Strix Halo

The reference is dccbc3d. The optimized engine is 96bb1eb. Both used the same UD-Q4_K_XL model, 16,384-token context, 2,048-token prefill batch, and no HIGGS or Turbo requantization. Weights remained resident within each run. The harness disabled prefix reuse and changed MTP depth between requests, keeping MTP weights resident for the raw control. The filesystem cache was warm.

## What changed

* Dense attention skips indexer query projection and query normalization. The keys are still projected, normalized and pooled for subsequent sparse attention.
* Both Top-K passes unroll candidate access so the compiler can keep scores and IDs in registers. The draft head needs only three slots per thread for vocabularies through 49,152. The second pass needs five for the standard K=20. The full target and larger K retain sixteen.
* The MoE router records expert ranks in shared memory. Wave ballots assign one slot per distinct expert in first-appearance order. Slots are populated concurrently, retaining the original order of tokens and weights.
* For sampled automatic MTP, a first draft with probability one and a matching 24-token history can propose more tokens directly from the prompt. The proposal for each copied token has probability one on that ID. The original target acceptance and residual sampling steps are retained. This can change seeded continuations. Greedy and fixed-depth policies are unchanged in this pass.
* Sparse selection exits when exactly 512 scores exceed its threshold. Register tiles retain the scores during the search. For very long contexts the kernel reads excess scores from GPU memory. The scoring arithmetic is unchanged.

## Checks and individual trials

Run from the repository root with the first GGUF shard in `MODEL`.

```sh
cmake --build build
./build/test_kernels
./build/test_inference "$MODEL"
./build/bench_indexer
```

The hardware tests compare Top-K to CPU results for K=1, 20, 21 and 64, including ties, presence penalties, remapped token IDs and the 49,152/49,153 vocabulary boundary. The MoE tests exercise 21 routing patterns, including all 64 experts distinct. The sparse index tests check 56 rows across cache cutoffs through 262,144 positions, including equal scores. A long index test does not establish full-model accuracy at that context length.

Fixed-shape timings below are medians of five rounds following a warmup. The single-row backbone probe used Top-K output and fixed input IDs. It is distinct from end-to-end raw argmax generation.

| Isolated trial | Reference | Trial | Decision |
|---|---:|---:|---|
| Skip unused dense queries, single-row backbone, repeat | 17.83 ms | 17.60 ms | Keep |
| Sorted-list merge in one wave, seven-row Top-K | 150 µs | 150 µs | Drop |
| Fixed candidate slots, stage one, seven-row Top-K | 150 µs | 80 µs | Keep |
| Specialize stage two as well, one-row target Top-K | 33 µs | 28 µs | Keep |
| Pass candidate arrays to a shared inlined helper, seven-row Top-K | 74 µs | 1,004 µs | Drop |
| Separate single-wave draft selector | 39 µs | 40 µs | Drop |
| Compile-time K=2048 / 4096 SQ8 projection sizes, single-row backbone | 17.26 ms | 17.49 / 17.44 ms | Drop |
| GDN scheduling barriers at 16 / 64 instead of 8, single-row backbone | 17.54 ms | 17.54 / 17.50 ms | Drop |
| Parallel MoE grouping, eight-row verification | 33.06 ms | 32.47 ms | Keep |
| Unrolled router winner removal, eight-row verification | 32.64 ms | 32.57 ms | Drop |

The proposal tests used W6, 256 tokens, T=1, K=20, top-p 0.95 and seeds 42–46. The baseline median was 178.58 tokens/s. A 12-token minimum was too permissive and changed output on two of three seeds. The 24-token variant reached 195.56 tokens/s but could copy repetitive JSON generated earlier. Restricting matches to the prompt retained 194.99 tokens/s and restored the JSON result to within 0.3% of the control. All five W6 hashes matched in the retained variant. Some short screening runs overlapped CPU compilation. Use the separate final runs for whole-engine comparisons.

## Sparse indexer

Each entry is the median of five rounds (one untimed warmup). The rows are one query, seven queries and 128 queries. This measures score calculation and selection only. The end-to-end speedup is smaller because decoding also reads the model weights and runs the remaining layers.

| Starting position | One row, µs | Seven rows, µs | 128 rows, µs |
|---|---:|---:|---:|
| 4,096 | 22.63 → 10.18 | 31.78 → 17.97 | 184.89 → 170.22 |
| 8,192 | 35.16 → 13.00 | 51.07 → 27.97 | 356.25 → 341.04 |
| 32,768 | 108.22 → 25.33 | 166.67 → 94.12 | 1,706.89 → 1,437.84 |
| 131,072 | 382.08 → 74.35 | 732.74 → 366.44 | 8,052.76 → 6,960.56 |

All twelve selected-ID hashes matched on both runs. The 131,072-position single-row repeat took 93.74 µs versus 382.23 µs for the reference. Clock and load variation were visible, especially at larger sizes.

At position 131,072, a single row went from 382.08 to 225.51 µs with early exit alone, then to 83.03 µs with a 128-element register tile. Retaining the tile for the first 32,768 scores and reading the remaining scores separately reduced seven-row time from 529.18 to 351.33 µs. An additional four-head score-loop unroll passed synthetic checks but changed W1 and W2 greedy sequences. It was removed. Both original hashes returned.

## Model benchmark

The output limits follow W1–W6 in `bench/bench_realworld.sh`. W3 uses thinking mode. Sampled runs use T=1, top-p 0.95, top-k 20 and seed 42. Decode speed excludes prefill and the first generated token. Each full-length pair was run once with identical prompts. Do not interpret small differences as precise speedups.

| Workload | Raw tokens/s | Sampled MTP tokens/s | Sampled hash |
|---|---:|---:|---|
| W1 HIP audit | 52.68 → 53.23 | 100.89 → 107.12 | Different |
| W2 document | 52.53 → 53.24 | 127.62 → 131.60 | Different |
| W3 reasoning | 54.22 → 55.01 | 100.47 → 102.48 | Different |
| W4 code generation | 54.34 → 55.11 | 100.50 → 100.59 | Different |
| W5 JSON | 54.42 → 55.19 | 180.07 → 185.13 | Same |
| W6 code editing | 53.49 → 54.03 | 175.46 → 195.80 | Same |
| Geometric mean | 53.61 → 54.30 | 126.55 → 131.91 | |

Raw and greedy MTP output lengths and hashes matched the reference raw run on all six workloads, totaling 1,592 tokens. Adaptive stopping depends on observed time and may change seeded outputs. The history proposals can also change which tokens are sampled. Equal greedy outputs do not establish full stochastic distribution equivalence.

A separate long-context check concatenated W2 twice before chat encoding. With 15,492 input tokens and a 128-token limit, raw decode went from 51.82 to 52.99 tokens/s and sampled decode from 113.50 to 116.76 tokens/s. Both hashes matched. Each sampled run accepted 99 of 152 proposed tokens in 29 steps, with draft time dropping from 106.05 to 99.84 ms and verification time from 961.22 to 937.93 ms.

## Non-thinking sampling follow-up

The first W4 non-thinking pair (T=0.7, top-p 0.8, K=20, presence penalty 1.5) fell from 112.19 to 97.69 tokens/s. The sequences differed and the optimized run required 79 verification steps versus 64. Repeating with seeds 42–46 gave medians of 94.95 and 97.84 tokens/s. Four of the five pairs matched both output and step count. Those four improved by 2.42–2.79%. The other pair improved from 88.42 to 103.28 tokens/s with a different sequence.

Fixing draft depth at three for seeds 42–44 produced the same hashes and step counts for each pair. The geometric mean improved from 95.81 to 97.91 tokens/s (+2.18%). This controls for the variability of timing-dependent adaptive proposals.
