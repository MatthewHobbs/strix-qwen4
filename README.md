# `strix-qwen4`

A bare-metal **ROCm / HIP C++20** inference engine built from scratch for **Qwen4-35B-A3B** (hybrid Gated DeltaNet + Qwen Sparse Attention + 4-stream HyperConnections + 256-expert MoE + 20B Engram PLE + native `blk.40` MTP / optional DFlash2) on **AMD Ryzen AI Max+ 395** (Strix Halo, Radeon 8060S / `gfx1151`, 128 GB unified LPDDR5X-8000).

Zero external inference frameworks (no llama.cpp, vLLM, SGLang, PyTorch, or Vulkan wrappers) and zero third-party HTTP/JSON dependencies.

---

## Highlights

* **94–99.7% LPDDR5X-8000 DRAM Bandwidth on Decode & Verify (`gfx1151` Wave32):**
  * **Lossless compact super-block scale packing + Wave8 cooperative `shfl` scale broadcast:** Custom repacked SoA quantization formats (`SQ8_G32`, compact 4.50 bpw `SQ4A_G32`, compact 5.50 bpw `SQ5A_G32`, compact 6.5625 bpw `SQ6_G16`) loaded from Unsloth GGUF (`UD-Q4_K_XL` / `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` / `IQ4_XS` / `IQ4_NL`) cut GPU weight footprint by **-2.07 GB** (`26.74 → 24.67 GB`) with zero FP16 scale pre-multiply rounding, mapped directly to `v_dot4_i32_iu8` and `v_wmma_i32_16x16x16_iu8_w32` with **0 VGPR spills** across 8/9 kernel files.
  * **Opt-in HIGGS Hadamard 4-bit (`--higgs-w4`, `SQ4H_G32`):** 5-cycle Wave32 `FWHT_32` activation rotation + 16-level Lloyd-Max Gaussian codebook decoded purely in registers via hardware `v_perm_b32` (`__builtin_amdgcn_perm`) on dense `Q8_0` backbone projections (keeping all MoE experts, `blk.40` MTP, QSA K/V, `output_hc`, and `lm_head` 100% lossless) — delivers **+20.3% raw decode (`61.7 tok/s`)** and **+5.7% stochastic `T=1.0` `MTP-auto` (`108.5 tok/s`, up to `192.9 tok/s`)** with near-lossless perplexity (`mean ΔNLL = +0.005` vs `--turbo-w4`'s `+0.150`).
  * **Zero-atomic deduplicated MoE decode/verify** (`240.0 GB/s = 99.7%` of measured 240.6 GB/s DRAM ceiling) and **`BK_FETCH=256` grouped WMMA MoE prefill** (`1,430–1,636 tok/s` cold prefill).
  * **Dual-path Gated DeltaNet:** 305 GB/s MALL register-resident recurrence for decode/verify + hardware FP16 WMMA Chunked-WY (`C=32`) for prefill.
  * **Hardware FP16 WMMA FlashAttention-2 + 40-CU Fixed-Slab Split-KV QSA** with deterministic zero-atomic top-512 sparse block selection.
  * **Zero-copy 20B Engram (`per_layer_token_embd`):** stays host `mmap()`'d on Zen 5 (only `1.15 KB/token` gathered across 16 hashed n-gram heads), keeping the 32 MB MALL cache unpolluted.
* **Lossless Adaptive Speculative Decoding (Greedy & Stochastic):**
  * **`--mtp auto` (default):** Native `blk.40` MTP with empirically calibrated confidence gating (`K ∈ [1..7]`, adaptive `mtp_cal ∈ [0.78, 0.96]`) + exact Leviathan et al. rejection & residual sampling via a **26 µs/row** 2-stage GPU Top-K kernel (`V = 248,320`, fused `presence_penalty` & `repetition_penalty`) — **101–186 tok/s lossless** (**123.5 tok/s** 6-workload geomean).
  * **`--dflash2 <dir> --dflash2-block auto`:** Optional parallel 5-layer DFlash2 block-diffusion drafter (`B ∈ {4, 6, 8}`) reaching **194.3 tok/s lossless** (**225.4 tok/s** `--turbo-w4`) on structured JSON.
* **SOTA Hybrid SSM (GDN+PLE) + QSA Radix Prefix Cache (`--cache-ram-gb 12`):**
  * Content-addressed, reference-counted **256-token shared QSA KV blocks** (covering all 10 backbone QSA layers + MTP `blk.40`) paired with **63.2 MB pinned recurrent checkpoints** transferred via single-launch coalesced `uint4` GPU kernels.
  * Automatically checkpoints `# Tools` + `system` boundaries, every message boundary, multi-part/`<system-reminder>` boundaries, and turn boundaries — surviving interleaved utility/subagent calls, ephemeral reminders, cancellations, and rollbacks with **~1.0–3.5 ms restore** and **100% bit-exact parity**.
* **Bare-Metal OpenAI-Compatible HTTP/SSE Server (`--serve`):**
  * Pure POSIX sockets + hand-written RFC 8259 JSON parser/serializer.
  * Exact Qwen4 GGUF chat template (with `allow_special=false` anti-injection on message data), native `<think>` → `reasoning_content`, schema-typed `<tool_call>` XML ↔ OpenAI `tool_calls`, mid-prefill disconnect cancellation, and automatic **Qwen4-35B-A3B model-card sampling defaults** (`Thinking`: `T=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0`; `Non-thinking`: `T=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`).

---

## Verified Silicon Benchmarks (`AMD Ryzen AI Max+ 395`, `gfx1151`)

The tables below predate the tokenizer update. Newer paired measurements are available in the following reports, most recent first.

* [Memory traffic, kernel fusion and GPU sampling](docs/TRAFFIC_AND_SAMPLING.md)
* [GPU decode and sparse indexer experiments](docs/GPU_PERFORMANCE.md)
* [Prompt handling, speculation and cache tests](docs/PERFORMANCE.md)

Measured on **Qwen4-35B-A3B `UD-Q4_K_XL`** + 20B Engram (`24.67 GB` GPU weights lossless; 100% bit-exact greedy FNV-1a hash parity verified between `--mtp 0` and `--mtp auto` on all 6 workloads):

### Real-World & Long-Context Decode Throughput (W1–W6)
| Workload | Input Ctx | Raw (`--mtp 0`, Lossless) | **MTP-auto (Greedy, Lossless)** | **MTP-auto (`T=1.0`, Lossless)** | Raw (`--mtp 0`, `--higgs-w4`) | **MTP-auto (`T=1.0`, `--higgs-w4`)** |
|---|---:|---:|---:|---:|---:|---:|
| W1: Long HIP Code Audit | 6,605 tok | 46.8 tok/s | **103.4 tok/s** (`3.56` tok/step) | 67.9 tok/s | **60.6 tok/s** | **74.6 tok/s** |
| W2: Long Doc Needle Q&A | 9,288 tok | 51.6 tok/s | **129.0 tok/s** (`5.11` tok/step) | **117.6 tok/s** | **60.4 tok/s** | 90.6 tok/s |
| W3: `--think` Reasoning | 116 tok | 50.6 tok/s | **101.2 tok/s** (`3.17` tok/step) | 80.1 tok/s | **62.6 tok/s** | **91.7 tok/s** |
| W4: C++20 SPSC Codegen | 69 tok | 51.8 tok/s | **103.0 tok/s** (`3.19` tok/step) | 79.5 tok/s | **62.8 tok/s** | **86.6 tok/s** |
| W5: Structured JSON | 81 tok | 54.3 tok/s | **185.8 tok/s** (`7.73` tok/step) | 184.2 tok/s | **62.7 tok/s** | **192.9 tok/s** |
| W6: HIP Kernel Edit (`omp`) | 2,436 tok | 53.0 tok/s | **136.8 tok/s** (`5.29` tok/step) | 120.7 tok/s | **61.1 tok/s** | **151.8 tok/s** |
| **6-Workload Geomean** | — | **51.3 tok/s** | **123.5 tok/s** | **102.6 tok/s** | **61.7 tok/s** | **108.5 tok/s** |

*(Objective `M=6` Perplexity via `--eval-ppl 256`: Lossless `UD-Q4_K_XL` W1=`28.87` / W2=`14.71`; `--higgs-w4` W1=`29.77` / W2=`14.42` (`mean ΔNLL = +0.005`); naive `--turbo-w4` W1=`36.53` / W2=`15.69` (`mean ΔNLL = +0.150`).)*

### Cold Prefill (`max_batch = 2048`, Lossless `UD-Q4_K_XL`)
* `2,048` tokens (Dense QSA): **1,636.2 tok/s** (`1,251.7 ms`)
* `6,605` tokens (Sparse QSA): **1,451.8 tok/s** (`4,549.5 ms`)
* `9,288` tokens (Sparse QSA): **1,430.7 tok/s** (`6,491.9 ms`)

### Multi-Turn Agent Harness (`omp`) Radix Prefix Cache
| Scenario | Prompt | Cached | Restore Time | Prefill TTFT |
|---|---:|---:|---:|---:|
| Cold Turn 1 (`omp` system+tools) | 8,945 | 0 (0.0%) | — | 7,049 ms |
| Turn 2 continuation | 9,103 | 8,945 (**98.3%**) | 1.0 ms (`0 MB` KV) | **324 ms** |
| Turn 3 after interleaved utility calls + ephemeral reminder removed | 9,267 | 9,245 (**99.8%**) | 3.5 ms (`241 MB` KV) | **188 ms** (**37.5×** faster) |
| Brand-new session (shared system+tools) | 8,934 | 8,907 (**99.7%**) | 1.0 ms (`0 MB` KV) | **191 ms** (**37×** faster) |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full roofline analysis, kernel designs, and spill audit.

---

## Build

Requires ROCm (tested on ROCm 7.17 / Linux 7.3) with `hipcc`, CMake ≥ 3.22, and OpenMP:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

Run the kernel unit tests & micro-benchmarks:

```bash
./build/test_kernels
```

---

## Usage

### Local HIGGS launcher

With the engine built and both UD-Q4_K_XL shards in
`~/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/`, run `./run-qwen4.sh`.
To use `qwen4` from any working directory, symlink the script into your PATH.

```bash
mkdir -p ~/.local/bin
ln -s "$PWD/run-qwen4.sh" ~/.local/bin/qwen4
```

Wait for `Listening` and connect an OpenAI-compatible Chat Completions client
to `http://127.0.0.1:8080/v1` using `qwen4-35b-a3b`. The launcher enables
HIGGS, automatic MTP, embedding warmup, a 262,144-token context and a 12 GiB
prefix cache. The server selects sampling defaults from the request's thinking
mode. Press Ctrl+C to stop. To use another port, run `QWEN4_PORT=8081 qwen4`
and change the client URL to match.

### 1. OpenAI-Compatible Server (Recommended for Coding Agents like `omp`)

```bash
./build/strix-qwen4 \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -c 262144 \
  -b 2048 \
  --mtp auto \
  --cache-ram-gb 12 \
  --serve 8080
```

Endpoints:
* `POST /v1/chat/completions` (streaming SSE & non-streaming, tool calls, `reasoning_content`, usage + `cached_tokens`)
* `GET /v1/models`
* `GET /v1/cache` (live Radix Prefix Cache occupancy, blocks, hits, misses, evictions)
* `GET /health`

### 2. Example `omp` (`~/.omp/agent/models.yml`) Configuration

```yaml
providers:
  strix:
    baseUrl: "http://127.0.0.1:8080/v1"
    api: "openai-completions"
    auth: "none"
    models:
      - id: "qwen4-35b-a3b"
        name: "Qwen4-35B-A3B (Strix Halo MTP-auto)"
        reasoning: true
        thinking:
          mode: "effort"
          efforts: ["low", "high", "xhigh"]
          defaultLevel: "high"
        input: ["text"]
        tokenizer: "qwen3"
        supportsTools: true
        contextWindow: 262144
        maxTokens: 131072
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }
        compat:
          thinkingFormat: "qwen"
          qwenTemplateReasoningEffort: true
          reasoningContentField: "reasoning_content"
          requiresReasoningContentForToolCalls: true
          supportsReasoningEffort: true
          supportsDeveloperRole: true
          supportsUsageInStreaming: true
          maxTokensField: "max_tokens"
          streamIdleTimeoutMs: 0
```

Then launch:

```bash
omp --model strix/qwen4-35b-a3b
```

### 3. Direct CLI Inference & Benchmarks

```bash
# Lossless MTP-auto with Qwen4 model-card thinking sampling
./build/strix-qwen4 \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -c 32768 -n 512 --mtp auto --think --temp 1.0 --top-p 0.95 --top-k 20 \
  -p "Write a lock-free SPSC ring buffer in C++20."

# Optional near-lossless HIGGS Hadamard 4-bit on Q8_0 dense backbone layers (+20% raw / +6-26% T=1.0)
./build/strix-qwen4 \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -c 32768 -n 512 --mtp auto --higgs-w4 --think --temp 1.0 --top-p 0.95 --top-k 20 \
  -p "Write a lock-free SPSC ring buffer in C++20."

# Run objective cross-entropy perplexity check on a prompt file
./build/strix-qwen4 \
  -m /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -c 8192 --mtp 0 --raw --eval-ppl 256 -f bench/prompts/w1_long_code.txt

# Run full 6-workload real-world benchmark suite
./bench/bench_realworld.sh ./build/strix-qwen4 /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

---

## Benchmark addendum

See [Strix Halo measurements, December 2026](docs/strix-halo-benchmark-addendum.md) for a near-128K recall run, per-request timings, and a coding-agent task with the original fixture, resulting patch, and independent checks.

## Acknowledgements

* Strix Halo unified-memory (GTT) configuration: the kernel/BIOS tweaks that unlock the large GPU-addressable memory pool this engine relies on for long-context and large-model operation are documented by Zypher Systems in [Unlocking the Beast: Pushing AMD Strix Halo to 120GB Unified VRAM under Linux](https://zyphersystems.com/blog/strix-halo-setup/).

---

## License

[MIT](LICENSE)

### Optional embedding warmup

For a long-running server, add `--warm-embeddings` to populate the mapped token
and Engram tables before reporting readiness. On UD-Q4_K_XL these occupy about
11.8 GB of reclaimable file cache. Startup takes longer on a cold filesystem,
but novel prompts avoid scattered disk reads while the pages stay resident.
The default remains demand paging. With `--no-engram` only the token table is
warmed. The warmup log reports elapsed time and any ranges left to demand paging.
