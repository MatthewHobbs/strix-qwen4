# Memory traffic, fusion and device sampling on gfx1151

The reference for this pass is 835551b on a Ryzen AI Max+ 395 with Radeon 8060S. Measurements use Qwen4-35B-A3B UD-Q4_K_XL with Engram, the original target precision, 16,384-token context and 2,048-token batch. The main W1–W6 comparison kept the loaded weights resident per build and disabled prefix reuse. It uses warm filesystem pages, the existing output limits, thinking on W3 only, and seed 42 for sampling.

## Individual trials

### Expert reduction and residual update

On eligible decode and verification passes, nine MoE slots now feed the four residual streams directly. This eliminates the standalone output reduction launch and intermediate store. Each stream reads the nine slots, so this trades redundant reads of a small working set for lower dispatch overhead. The code retains the original path for prefill, missing next-layer normalization and rotated inputs.

Seven timed rounds, 1,000 iterations each. Times are median GPU microseconds for the two operations combined, using synthetic inputs. The fused residuals matched the two-kernel reference bit for bit.

| Rows | Separate | Fused |
|---:|---:|---:|
| 1 | 7.703 | 4.934 |
| 2 | 7.369 | 4.875 |
| 3 | 7.416 | 4.965 |
| 4 | 7.461 | 5.065 |
| 5 | 7.528 | 5.176 |
| 6 | 7.560 | 5.203 |
| 7 | 7.653 | 5.449 |
| 8 | 7.737 | 5.692 |

The first prototype aliased the normalized output with the partial sums. Repeated seven- and eight-row logit checks exposed the overlap. The accepted layout reserves the first eight normalized rows (256 KiB) before placing the partial sums, and sizes the partial buffer for the output width. The default peak arena size remains 451.6 MB because the branches share storage.

### Exact scale dictionaries

The first GDN input projection used just 740 distinct FP16 scale bit patterns. All 30 input projections fit 1,024-entry dictionaries. The repacker stores eight low bits and two high bits per code. If there are too many distinct patterns it uses the plain path. Scale values are restored by integer indexing, with no new approximation of the weights.

A rotating GPU benchmark over all 30 input projections compared ordinary scales, separate low/high planes and three indices per 32-bit word. Median milliseconds over seven rounds, three passes each, alternating order:

| Rows | Plain | Low/high planes | Three per word |
|---:|---:|---:|---:|
| 1 | 3.452 | 3.338 | 3.395 |
| 4 | 3.531 | 3.476 | 3.466 |
| 8 | 3.630 | 3.675 | 3.659 |

The repeat single-row result was 3.473 → 3.372 ms. The packed path is used only for one to four rows. Eight-row use and wider loop unrolling were rejected. The SSM output projection trial saved only about 0.01 ms per single-row pass and regressed at eight rows, so its layout is unchanged. All measured projection outputs matched bitwise.

The selected input projections require 784,513,756 bytes of payload plus metadata per compact pass versus 802,160,640 ordinary bytes, a 17,646,884-byte reduction in logical reads. These are representation sizes, not measured DRAM counters. Ordinary scales remain available for larger batches, so the extra persistent allocation is 29,539,036 bytes plus alignment. GPU weight usage rises from 24.67 to 24.69 GB as reported by the engine.

### Embedding transfers

For IQ4_NL the host now transfers 1,152 bytes per 2,048-element row instead of 8,192 expanded bytes. Engram expansion happens on device. The backbone token path expands and broadcasts directly into four residual streams. Other formats keep their fallback. The MTP and DFlash2 embedding paths still accept FP32. At the default batch size the pinned Engram allocation drops from 16 MiB to 2.25 MiB.

The host gather plus GPU staging probes used the W6 prompt repeated in memory, seven rounds with a synchronization per iteration. The times below are microseconds per operation. They include synchronization and are sensitive to GPU clocks. All expanded output bytes were compared.

| Rows | Engram original | FP32 copy kernel | Engram packed | Token original | Token packed + broadcast |
|---:|---:|---:|---:|---:|---:|
| 1 | 9.24 | 8.70 | 7.84 | 35.91 | 23.65 |
| 4 | 9.21 | 12.52 | 8.35 | 42.66 | 24.05 |
| 8 | 12.47 | 15.75 | 8.82 | 52.56 | 36.06 |
| 128 | 152.64 | 157.27 | 22.59 | 444.58 | 63.99 |
| 2,048 | 2,584.07 | 2,049.79 | 464.33 | 5,520.54 | 339.84 |

An alternative that fused attention gating with Q8 quantization changed the short-context seven- and eight-row logits, so it was discarded.

## GPU sampling trials

A separate experimental build on 228b9df compared CPU control, GPU target verification, and chained device sampling. The verification kernel evaluates temperature and filtering, acceptance, residual sampling and bonus selection. The chained version also leaves the secondary MTP proposals and their probability distributions on the device, gathers IQ4_NL token embeddings by device ID and synchronizes once after drafting. It uploads the token embedding table once (about 286 MB). The first draft, random-number stream, Engram history and final state commit stay host-controlled. This is a fixed-depth experiment with the standard top-20 sampler, not a fully autonomous GPU generation loop.

The workload was W4 at T=1 and T=0.7, W5 and W3 at T=1, all with seed 42. Each row compares the geometric mean of those four decode rates. K here is draft depth. The second experiment used a shorter output budget and its own matching control.

| Tokens | K | CPU control | GPU verification | GPU chained | GPU chained with fused lookup |
|---:|---:|---:|---:|---:|---:|
| 192 | 3 | 106.73 | 105.83 | 105.61 | — |
| 192 | 7 | 115.53 | 115.45 | 115.61 | — |
| 128 | 3 | 103.56 | — | — | 103.46 |
| 128 | 7 | 111.65 | — | — | 111.63 |

All 24 candidate runs matched the corresponding control token hashes and draft/acceptance counts. At depth seven the fused lookup reduced draft time from 4.351 to 4.327 ms/step. Verification takes roughly 34 ms/step. No consistent throughput gain justified the extra storage and complexity. The normal CPU-controlled path remains in production code.

## End-to-end decode

Tokens per second excluding prefill. One paired run per workload with the same token limits as the repository suite. Raw uses ordinary greedy decoding. Sampled uses adaptive MTP, T=1, top-k 20, top-p 0.95. The optional warmup flag was off. Clocks were not locked.

| Workload | Output tokens | Raw before → after | Sampled before → after |
|---|---:|---:|---:|
| W1 HIP audit | 220 | 53.20 → 53.74 | 107.13 → 107.08 |
| W2 document | 220 | 53.27 → 53.79 | 131.53 → 131.96 |
| W3 reasoning | 384 | 54.94 → 55.42 | 103.60 → 101.75 |
| W4 code generation | 256 | 55.18 → 55.66 | 100.58 → 100.80 |
| W5 JSON | 256 | 55.22 → 55.63 | 185.48 → 185.38 |
| W6 code edit | 256 | 53.93 → 54.46 | 195.64 → 196.59 |
| Geometric mean | | 54.28 → 54.78 | 132.16 → 131.97 |

All six raw output hashes and lengths matched both the reference and the new greedy MTP run. The sampled W3 output changed with the timing-dependent adaptive policy. The other sampled sequences matched. The extra non-thinking W4 measurement was 97.68 → 97.84 tokens/s. The total raw prefill time for the six prompts was 10,629 → 10,571 ms. Interpret small differences conservatively.

## Validation

Use `cmake --build build`, `./build/test_kernels` and `./build/test_inference "$MODEL"` from the project root. The kernel suite exercises IQ4_NL CPU/GPU parity, all four residual copies, exact SQ8 dictionary capacity, overflow fallback and batch sizes from one through five. Whole-model probes hashed the FP32 logits for one through eight verification rows at start positions zero and 192. Both repeats of every retained step matched the reference. This measures parity to this engine, not to an independent unquantized model.

A fixed-depth follow-up used four 192-token requests per depth (W4 at both temperatures, W5 and W3 at T=1). All eight pairs matched hashes, accepted counts, draft counts and verification steps. At three drafts the geometric mean was 105.38 → 105.81 tokens/s (+0.41%). At seven drafts it was 115.50 → 115.38 tokens/s (−0.10%). These results do not support a broad sampled-generation speedup.

The stock CLI also matched the reference 64-token W4 hashes with default options, HIP Graphs, Engram disabled and HIGGS. The W1 128-token evaluation returned the same NLL 4.21307 and perplexity 67.5634 over 127 scored tokens. A local HTTP smoke test restored all 1,943 prompt tokens and returned the same 32-token output after an intervening request.
