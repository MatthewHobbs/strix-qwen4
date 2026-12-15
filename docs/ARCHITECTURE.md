# `strix-qwen4` — Bare-Metal HIP/C++ Inference Engine for Qwen4-35B-A3B on AMD Ryzen AI Max+ 395 (`gfx1151`)

## 1. Silicon Characterization & Roofline Analysis (Measured on Target Hardware)

All ceilings below were measured directly on this machine (**AMD Ryzen AI Max+ 395**, Radeon 8060S `gfx1151`, 40 CUs / 20 WGPs, up to 2900 MHz, 128 GB unified LPDDR5X-8000, 32 MB MALL, Linux 7.3.8, ROCm 7.17.0):

| Metric | Theoretical Ceiling | Measured (`bench_hw_probe`) | Utilization |
|---|---|---|---|
| LPDDR5X-8000 Streaming Read | 256.0 GB/s (256-bit @ 8000 MT/s) | **240.6 GB/s** | 94.0% |
| LPDDR5X-8000 Read+Write (GDN State) | 256.0 GB/s | **204.7 GB/s** | 80.0% |
| 32 MB On-Die MALL Cache (L3) | ~1.0 TB/s | **955.8 GB/s** | 4.0× DRAM |
| WMMA FP16 → FP32 (`v_wmma_f32_16x16x16_f16_w32`) | ~59.4 TFLOP/s | **51.26 TFLOP/s** | 86.3% |
| WMMA INT8 → INT32 (`v_wmma_i32_16x16x16_iu8_w32`) | ~59.4 TOPS | **53.72 TOPS** | 90.4% |
| VALU INT8 Dot4 (`v_dot4_i32_iu8`) | ~29.7 TOPS | **27.03 TOPS** | 91.0% |
| Large `hipMalloc` Pool (Transparent GTT) | 112 GiB GTT | **40 GB OK @ 236.4 GB/s** | Full BW |

### Critical `gfx1151` Hardware Discoveries Driving the Engine
1. **CPU L3 Coherency Snooping on Unified Memory:** When a 16 MB buffer is initialized by Zen 5 (`memset`), dirty lines reside in Zen 5's 64 MB L3 and throttle the GPU's first read down to **82–145 GB/s** via Infinity Fabric probe/writebacks. All GPU weights, caches, and scratch arenas are allocated and zero-initialized exclusively on the GPU (`hipMalloc` + `hipMemset`), keeping them MALL-hot at **955 GB/s**. Meanwhile, the 20.5B Engram (`per_layer_token_embd`, 11.52 GB in `IQ4_NL`) stays `mmap()`'d on the Zen 5 host—only 16 scattered rows (**1.15 KB/token**) are gathered and staged via an 8 KB pinned transfer, keeping the 32 MB MALL 100% unpolluted.
2. **Power-of-2 DRAM Channel Camping (`2048B` / `4096B` / `8192B` Row Strides):** In tiled prefill GEMMs where all 40 CUs start at `k = 0` on power-of-2 row strides (`2048B`, `4096B`, `8192B`), every workgroup simultaneously hammers the same 1–2 LPDDR5X channels / MALL slices, collapsing cold-MALL bandwidth from `~106 GB/s` down to **`22–30 GB/s`** (**3.2–4.1× loss**). Staggering each M-tile's starting K-offset by 256 bytes (`k_start = ((block_m / BM) * 2) % n_ksteps`, zero extra memory) restores **3.20×** cold-MALL throughput on `hc_down_inject` (`2.12 → 0.66 ms`) and `MoE Router` (`1.16 → 0.36 ms`).
3. **Batch-Invariant Bit-Exact Determinism:** Explicit `fmaf` chains across every dot-product loop, zero-atomic partial-buffer reductions for MoE decode/prefill, read-only `conv_state_in` + tail-copy for parallel GDN Conv1D, fixed 128-token (`32`-block) Split-KV slabs in QSA decode/verify, and a zero-atomic 2-pass prefix-sum top-512 block emitter guarantee **100.000% bit-exact greedy cryptographic hash parity** across Raw (`--mtp 0`), Fixed MTP (`--mtp 3/5`), Adaptive MTP (`--mtp auto`), DFlash2 (`--dflash2`), and `--hip-graph` from 33 tokens all the way past 9,288 tokens.

### Qwen4-35B-A3B Active Footprint & Roofline Ceilings

Model geometry (`Qwen/Qwen4-35B-A3B`, 40 backbone layers + 1 built-in `blk.40` MTP layer):
- `H = 2048`, `hc_count = 4` (`hc_dim = 8192`, `hc_lowrank = 256`), `vocab = 248,320`
- **30× Gated DeltaNet**: `16 K × 128`, `32 V × 128`, `conv_kernel = 4`, sigmoid output gate, FP32 state (`2.0 MB/layer` = `60 MB` total, `120 MB` R+W/step)
- **10× QSA Full Attention**: `16 Q × 256` (interleaved with output sigmoid gate), `2 KV × 256`, RoPE dim 64 (`theta=1e7`), Indexer `4 Q / 1 K × 128`, `compress_ratio = 4`, budget `2048` (`top-512` blocks + tail)
- **40× MoE**: `256` routed experts (`top-8`, `I = 512`) + `1` sigmoid-gated shared expert (`I = 512`)
- **Layer 2 (idx 1) PLE/Engram**: `16` hashed n-gram heads (8 bigram + 8 trigram), `128` dim (`2048` total), dilated causal conv1d (`k=4, d=3`)
- **Layer 41 (idx 40) Native MTP**: `eh_proj (4096→2048 × 4 streams)` → `QSA` → `MoE` → `hc_head_mixer` → shared `lm_head`

| Component (Active / 1 Token) | Params | Native `UD-Q4_K_XL` Bytes | Turbo W4 Bytes |
|---|---:|---:|---:|
| HyperConnections (80 blocks + final mixer) | 342 M | 363 MB (`SQ8`) | 214 MB (`SQ4A`) |
| Gated DeltaNet Projections (30 layers) | 1,011 M | 1,074 MB (`SQ8`) | 632 MB (`SQ4A`) |
| GDN Recurrent State R+W (30 layers, FP32) | — | 126 MB (R+W) | 126 MB (R+W) |
| QSA Projections + Indexer (10 layers) | 286 M | 317 MB (`SQ8`+`F16`) | 191 MB (`SQ4A`) |
| MoE Shared Experts + Routers (40 layers) | 147 M | 176 MB (`SQ8`+`F16`) | 109 MB (`SQ4A`) |
| MoE Active Routed Experts (Top-8 × 40) | 1,007 M | 685 MB (`SQ4A`/`SQ5A`/`SQ6`) | 629 MB (`SQ4A`) |
| PLE Layer 2 Projections (1 layer) | 21 M | 42 MB (`F16`) | 13 MB (`SQ4A`) |
| `lm_head` (`248320 × 2048`) | 509 M | 445 MB (`SQ6`) | 318 MB (`SQ4A`) |
| **Total 1-Token Decode Footprint** | **3.32 B** | **3.23 GB** | **2.23 GB** |
| **Theoretical BW Floor (No Spec, @ 240.6 GB/s)** | — | **13.4 ms (74.5 tok/s)** | **9.3 ms (107.9 tok/s)** |
| **Measured Sustained (`strix-qwen4`, Raw `M=1`)** | — | **18.5 ms (54.1 tok/s)** | **14.3 ms (70.0 tok/s)** |

---

## 2. Engine Architecture & Key `gfx1151` Optimizations

1. **Wave32-Native SoA Quantization Formats (`SQ8_G32`, `SQ4A_G32`, `SQ5A_G32`, `SQ6_G16`):**
   - Repacked once on 32 Zen 5 OpenMP threads from GGUF in **~3.5 s** with zero legacy struct padding.
   - Contiguous 128-bit `uint4` loads across Wave32 aligned directly to `v_dot4_i32_iu8` and `v_wmma_i32_16x16x16_iu8_w32` (zero FP32 dequant in inner dot loops).
   - SWAR 5-bit high-bit expansion (`((m * 0x02040810u) & 0x10101010u)`) unpacks 4 high bits of `SQ5A_G32` in 2 VALU ops.

2. **Peak-BW Decode & Verify GEMV (`src/kernels/gemv_dot4.hip`):**
   - 2-lanes/group contiguous 512B `uint4` loads, power-of-2 channel swizzle, `WPR = 2/4` multi-wave Split-K, Half-Wave `K=256`, paired multi-token (`M_BATCH = 1..8`) VGPR weight reuse, and explicit `fmaf` chains (**0 VGPR spills**).
   - Measured silicon utilization: **235.0 GB/s** on `attn_qkv_gate` (**97.7% of DRAM peak**), **218 GB/s** on `ssm_out`, **232.5 GB/s** (`1.93 ms`) on 248K `lm_head` (**96.6% of DRAM peak**).

3. **Zero-Atomic Deduplicated Decode MoE & `BK_FETCH=256` Grouped Prefill MoE (`src/kernels/moe_fused.hip`):**
   - **Router:** Hardware-coherent 2-kernel `WPR=4` GEMV + 1-block exact top-8 + dedup table builder (zero cross-CU atomics).
   - **Decode / Verify (`M <= 8`):** `WPR=2` Pass 1 (`Gate+Up+SiLU+ActQ8`) + Half-Wave 16-lane `uint4` Pass 2 (`Down`) writing to deterministic slot partial buffers + `moe_reduce_slots_kernel` (**zero `atomicAdd`**, **240.0 GB/s = 99.7% DRAM peak** on `M=6` verify!).
   - **Prefill (`M > 8`, default `max_batch = 2048`):** GPU-native counting sort + adaptive `BM = 16 / 32 / 64` tiling with `BK_FETCH = 256` (full 128B DRAM bursts unpacked in VGPRs into 2× `BK_LDS = 128` WMMA sub-stages), packed `__half2` LDS scales (`<= 32 KB` LDS → 8 waves/SIMD even at `BM=64`, **0 VGPR spills**), per-expert DRAM-channel K-stagger, and zero-atomic deterministic `moe_prefill_reduce_add_kernel` fusing `shexp_gate`.

4. **`BK=128` Pipelined WMMA Prefill GEMMs with DRAM-Channel Stagger (`src/kernels/gemm_wmma.hip`):**
   - `BM=64, BN=128, BK=128` (8 threads/row = full 128B L2/MALL cachelines, L2 block swizzle, register-stage prefetch `g0+4`, back-to-back 8-WMMA issue, 2 WGs/CU at `30.7 KB` LDS, **0 VGPR spills**) reaching **25.7–27.4 TOPS** warm on `SQ8`, **24.9 TOPS** `SQ4A`, **23.9 TOPS** `SQ5A`, and **19.2 TOPS** `SQ6`.
   - `M`-aware dispatch (`narrow_n` only when `grid_large < 64`) + coalesced 16-thread `float4` FP16 loaders + 256B per-M-tile DRAM-channel K-stagger eliminate 3.2–4.1× power-of-2 stride bank conflicts on `hc_down`, `router`, and `idx_q`.

5. **Fused HyperConnections (`src/kernels/hyper_conn.hip`):**
   - Decode (`M <= 8`): Fused `hc_combine_rmsnorm_q8` (eliminating 79 launches & 79 `res_hc` DRAM round-trips) + `hc_up_collapse_hw_q8` (zero `buf_gate_hc_` DRAM traffic).
   - Prefill (`M > 8`): `64×128` (`2×4` warps, `BK=128`, L2 swizzle, stream-channel stagger, `30.6 KB` LDS, **0 VGPR spills**) `hc_up_collapse_wmma_q8` fusing `W_up`, `sigmoid(gate)*xn`, 4-stream mean collapse, and direct `ActQ8` quantization.

6. **Dual-Path Gated DeltaNet (`src/kernels/gated_deltanet.hip`):**
   - **Decode / Verify (`M < 32`):** Fused `gdn_pre_conv_norm_fused_kernel` + 256-block Wave32 register-resident recurrence (**305 GB/s MALL at `M=1`**, `0.0137 ms/layer`; **3.2× amortization at `M=4`**) + O(1) state-pointer swap on full acceptance / MALL micro-replay on partial acceptance.
   - **Prefill (`M >= 32`, up to `M=2048`):** Hardware **FP16 WMMA Chunked-WY (`C = 32`)** computing `K@K^T`, lower-triangular `Q@K^T`, `T@K_sc`, `T@V_sc`, and inter-chunk state transitions in WMMA (**23.7 ms for all 30 layers at `M=512`**), plus race-free read-only `conv_state_in` parallel Conv1D + tail-copy.

7. **Hardware FP16 WMMA FlashAttention-2 + Batch-Invariant Split-KV QSA (`src/kernels/qsa_attention.hip`):**
   - **Prefill (`M >= 16`):**
     - **Dense Causal (`ctx <= 2048`):** `qsa_flash_attn_prefill_dense_wmma_kernel` (`BM=16, BN=32`, 4 Q-heads × 2 D-halves = 8 warps, `Q` & `O` 100% register-resident, `30.75 KB` LDS = 2 WGs/CU, reverse-M wave-tail scheduling, **0 VGPR spills**, `max_err = 5.7e-5`) cutting 10-layer `M=2048` attention from **`149.0 → 36.5 ms` (4.1× faster)**.
     - **Sparse Long-Context (`ctx > 2048`):** `qsa_flash_attn_prefill_sparse_wmma_kernel` (GQA-8 shared sparse blocks × 2 D-halves, `11.4 KB` LDS = 5 WGs/CU, **0 VGPR spills**, `max_err = 1.0e-5`).
   - **Sparse Block Selection (`ctx > 2048`):** Zero-atomic 28-step binary search + deterministic 2-pass prefix-sum emission outputting strictly ascending `out[0] < out[1] < ... < out[511]` (guaranteed exact count, deterministic ties, sequential KV cache prefetch).
   - **Decode / Verify (`M <= 8`):** 40-CU Fixed-128-Token-Slab Split-KV (`0.070 ms/layer` at 8K ctx = **15× faster** than unsplit, 100% `M`-invariant online-softmax tree, HIP-Graph safe!).

8. **Confidence-Gated Adaptive Speculation (`--mtp auto` & `--dflash2-block auto`, default) + Fixed `--hip-graph`:**
   - **1-Pass Exact Online-Softmax Argmax (`src/kernels/quant_act.hip`):** Computes exact `p_top1 = 1 / sum_j exp(v_j - max)` in the same single scan over logits (zero extra DRAM reads).
   - **Adaptive MTP (`--mtp auto`, default):** Drift-calibrated cumulative-probability optimal stopping (`P_cum >= clamp(3.35 * live_tok_per_ms, 0.36, 0.56)`, `K ∈ [1..6]`) automatically drafts `K=1..2` on hard reasoning branches and stretches to `K=5..6` on structured code/JSON—beating fixed `--mtp 3` and `--mtp 5` across **all 5 real-world workloads** with 100% lossless target parity.
   - **Adaptive DFlash2 (`--dflash2-block auto`, default):** Dynamically adapts block size `B ∈ {4, 6, 8}` based on live EMA acceptance, eliminating the `B=8` MoE verify penalty on hard prose (`+25–33%`) while hitting `7.73 / 8.00` tok/step (**194.3 tok/s lossless / 225.4 tok/s `--turbo-w4`**) on structured JSON.
   - **Lossless Hot+Context Draft Vocabulary (`--draft-vocab 32768`) + W4 Draft Head:** Zero extra weight RAM, padded for fixed-size HIP Graph capture. Empirically on ROCm 7.17 / `gfx1151`, Linux HSA user-mode AQL rings already overlap eager async kernel dispatch with DRAM streaming (`~0.2–1.0 ms` faster than `hipGraphLaunch`), so eager remains default with `--hip-graph` fully supported and bit-exact.

---

## 3. Verified Silicon Benchmarks (Real `Qwen4-35B-A3B-UD-Q4_K_XL` Weights)

### A. Compiler Spill Audit & Kernel Verification Suite (`build/test_kernels`)
- **Scratch Spills:** **0 bytes/lane** across 8/9 kernel translation units (`gemv_dot4`, `gemm_wmma`, `moe_fused`, `hyper_conn`, `qsa_attention`, `quant_act`, `ple_engram`, `dflash2`); only 16 bytes/lane in GDN `s[64]` register-resident recurrence (which runs at 305 GB/s MALL).
- **All 5 Unit Tests PASS:**
  - Test 1 (`SQ8`/`SQ4A`/`SQ5A`/`SQ6` GEMV + WMMA): `M=1` up to **638 GB/s** (MALL), `M=4` **343 GB/s**, warm WMMA **25.7–27.4 TOPS** (`SQ8`), **24.9 TOPS** (`SQ4A`), **23.9 TOPS** (`SQ5A`).
  - Test 2 (GDN Register-Resident + Speculative Replay + Chunked-WY WMMA): `out_max_err = 4.77e-7`, `replay_err = 7.45e-9`, `M=1` **0.0137 ms (305 GB/s)**; Chunked-WY WMMA `M=512`: **0.79 ms/L (30L = 23.7 ms)**.
  - Test 3 (PLE Engram Gate + Dilated Conv1D `k=4, d=3`): `max_err = 4.77e-7`.
  - Test 4 (DFlash2 Grouped Conv2 + Sliding-Window GQA + Top-16 + Selector Walk): `WinAttn(2048)` `err = 3.73e-8`, **0.189 ms/L (5L = 0.94 ms)**, selector `7/7 EXACT`.
  - Test 5 (QSA 40-CU Fixed-Slab Split-KV Sparse Attention at `ctx = 8192`): `err = 2.24e-8`, **0.070 ms/L (10L = 0.70 ms)**.

### B. Prefill Scaling (`UD-Q4_K_XL` Lossless, Single-Shot Cold TTFT, `max_batch = 2048`)

| Prompt Length | Previous Best (`max_batch=512`) | Final Optimized (`max_batch=2048`) | Speedup |
|---|---:|---:|---:|
| `N = 512` (Dense QSA) | 560.0 ms (914.2 tok/s) | **404.5 ms (1,265.7 tok/s)** | **1.38×** |
| `N = 1024` (Dense QSA) | ~1,100 ms (~930 tok/s) | **682.4 ms (1,500.7 tok/s)** | **1.61×** |
| `N = 2048` (Dense QSA) | 2,071.8 ms (988.5 tok/s) | **1,251.7 ms (1,636.2 tok/s)** | **1.66×** |
| `N = 6605` (W1 Real Code, Sparse QSA) | 7,638.7 ms (864.7 tok/s) | **4,549.5 ms (1,451.8 tok/s)** | **1.68×** |
| `N = 8192` (Synthetic, Sparse QSA) | ~9,500 ms (~860 tok/s) | **5,503.1 ms (1,488.6 tok/s)** | **1.73×** |
| `N = 9288` (W2 Real Doc, Sparse QSA) | 11,058.4 ms (839.9 tok/s) | **6,491.9 ms (1,430.7 tok/s)** | **1.70×** |

### C. Full 5-Workload Real-World & Long-Context Suite (`bench/bench_realworld.sh`)

Measured on local **AMD Ryzen AI Max+ 395** (lossless `UD-Q4_K_XL` + 20B Engram + 32K+1K DraftVocab; **100% identical greedy FNV-1a hashes** verified across Raw, MTP-auto, MTP-3, and DFlash2-auto on every single workload, including 6.6K and 9.3K sparse QSA long context):

| Workload | Input Ctx | Raw (`--mtp 0`) | **MTP-3 (Lossless)** | **MTP-auto (Lossless)** | **DFlash2-auto (Lossless)** | **Best `--turbo-w4`** | Verified Lossless Hash (4/4 Exact) |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **W1: Long HIP Code Audit** | 6,605 tok | 51.55 tok/s | 90.61 tok/s (`2.81`) | **96.84 tok/s** (`3.20`) | 82.07 tok/s (`2.92`) | **99.13 tok/s** (`MTP-auto`) | `0x2f5e310bcc9e0bac` |
| **W2: Long Doc Needle Q&A** | 9,288 tok | 51.36 tok/s | 106.82 tok/s (`3.31`) | **117.89 tok/s** (`4.19`) | 86.64 tok/s (`3.21`) | **146.52 tok/s** (`MTP-auto`) | `0x3b8dd6ba2b39852c` |
| **W3: `--think` Reasoning** | 116 tok | 53.07 tok/s | 101.93 tok/s (`2.95`) | **106.45 tok/s** (`3.27`) | 104.17 tok/s (`3.51`) | **119.85 tok/s** (`MTP-auto`) | `0x56e33b2a20f11311` |
| **W4: C++20 SPSC Codegen** | 69 tok | 53.27 tok/s | 92.76 tok/s (`2.72`) | **96.49 tok/s** (`2.94`) | 82.38 tok/s (`2.67`) | **114.58 tok/s** (`MTP-auto`) | `0xc02c6209da880354` |
| **W5: Structured JSON** | 81 tok | 53.19 tok/s | 132.05 tok/s (`3.95`) | **150.00 tok/s** (`5.06`) | **194.27 tok/s** (`7.73`) | **225.39 tok/s** (`DF2-auto`) | `0x997247a1c135f333` |

### D. Practical Recommendation on Strix Halo (`240.6 GB/s` LPDDR5X-8000)
- **General-Purpose / Long-Context / Reasoning / Code (Default):** **`--mtp auto`** (built-in `blk.40` with online-softmax optimal stopping) — strictly beats fixed `--mtp 3` and `--mtp 5` across all 5 workloads, requires zero external draft weights, attends across the full QSA sparse KV cache beyond 2,048 tokens, and delivers **96.5–150.0 tok/s lossless** (**99.1–176.2 tok/s `--turbo-w4`**).
- **High-Predictability Structured / JSON / Tool-Calling / Boilerplate:** **`--dflash2 <dir> --dflash2-block auto --dflash2-quant sq4`** — parallel 5-layer block drafting breaks past MTP's sequential draft ceiling (`7.73 / 8.00` tok/step) to hit **194.3 tok/s lossless** (**225.4 tok/s `--turbo-w4`**) while adaptive `B ∈ {4, 6, 8}` protects hard-prompt throughput (`+25–33%` vs fixed `B=8`).

---

## 4. Production Serving, Exact Stochastic Speculation & Hybrid Radix Prefix Cache

1. **Exact 2-Stage GPU Top-K Logit Extraction & Stochastic MTP (`src/kernels/quant_act.hip`, `src/model/qwen4_engine.hip`):**
   - `launch_topk_logits_batch` scans `V = 248,320` logits in a single coalesced global pass (`64` blocks × `256` threads = `≤ 16` elements/thread in VGPRs, fused `presence_penalty` + `repetition_penalty` with per-row speculative batch awareness), running in **25.5 µs/row** (`0.179 ms` for a 7-token verify batch, 0 mismatches vs CPU `std::partial_sort`).
   - Exact Leviathan et al. rejection + residual sampling (`r(x) ∝ max(0, p(x) - q(x))`) guarantees that `--mtp auto` with `W4` draft head + `32K+1K` draft vocab reproduces the **exact target sampling distribution** under Qwen4's model-card settings (`T=1.0, top_p=0.95, top_k=20` for thinking; `T=0.7, top_p=0.80, top_k=20, pres=1.5` for non-thinking).
2. **Hybrid SSM (GDN+PLE) + QSA Radix Prefix Cache (`src/model/prefix_cache.hip`):**
   - Stores 256-token QSA KV blocks (all 11 QSA layers: 10 backbone + MTP `blk.40`) in a content-addressed, reference-counted pinned unified-RAM pool keyed by 128-bit rolling token hashes through `token[(b+1)*256]` (guaranteeing bit-exactness for MTP under arbitrary branching).
   - Pairs shared KV blocks with **63.2 MB pinned recurrent checkpoints** (30 GDN states + 30 Conv1D + PLE Conv + `h_last`) transferred via single-launch `uint4` GPU kernels (**~1.0 ms** same-session rollback with 0 MB KV copy; **~3.5 ms** full 241 MB cross-session restore — **37×** faster follow-up TTFT in `omp` coding sessions).
   - Slab-backed `kv_pool_` supports up to `262,144`–`1,048,576` context without single-BO limits and `0.3 ms` recurrent state resets.
3. **Bare-Metal OpenAI/SSE Server (`src/server/http_server.cpp`):**
   - Pure POSIX sockets + RFC 8259 JSON parser/serializer, piece-cached BPE tokenizer (`~1–3 ms` on 11K-token prompts), exact Qwen4 chat template (`allow_special=false` anti-injection), streaming `<think>` → `reasoning_content` and schema-typed `<tool_call>` XML → OpenAI `tool_calls`, mid-prefill disconnect cancellation, and live `/v1/cache` telemetry.
