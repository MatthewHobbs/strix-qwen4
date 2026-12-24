# Strix Halo benchmark addendum — December 2026

On a Ryzen AI Max+ 395 (Radeon 8060S, `gfx1151`, 128 GB unified memory), Strix answered all nine recall requests at roughly **127K input tokens**. In a separate OpenCode run, the production Strix instance completed a Python scheduling fix and its tests in **66.7 seconds**. These are two different workloads on one machine.

## 128K context: direct streaming API

The isolated server on 23 December used engine revision `96959d641add3bb917a80cd82fc970519ebad282`, with `-c 131072 --mtp auto --higgs-w4 --cache-ram-gb 2`. The model was `Qwen4-35B-A3B-abliterated-Mix-33G.gguf` (33,102,024,960 bytes, SHA-256 `3f21677a16d5177a5901701cd7f86680972b84541fdc41d906e1d90dd3538811`). The benchmark binary SHA-256 was `6455827d412f9f2922de0ea2d98edd497cc9df196a9aa6869e37f783424bf5f3`. Requests used temperature 0.7, top-p 0.95, and a 384-token completion cap.

| Workload | Passed | Median completion tokens/s |
|---|---:|---:|
| Three short data transformations, three repeats each | 9/9 | 102.3 |
| Three short reasoning prompts, three repeats each | 9/9 | 86.0 |
| Three long-context recall prompts, three repeats each | 9/9 | 87.2 |
| All runs | 27/27 | 97.3 |

The rates above use **API-reported completion tokens divided by the measured interval from the first nonempty content or reasoning delta to stream completion**. The original harness fields `decode_tok_s` and `end2end_tok_s` count SSE chunks rather than tokenizer tokens; their overall median decode rate was **95.66 chunks/s**. Completion rates include reasoning and are not visible-answer-only throughput.

The first long prompt was **126,985 tokens (96.9% of the window)**, with zero cached tokens. The first streamed content or reasoning arrived in **112.25 s**; the server logged **1,131 prompt tokens/s**. The other eight recall requests reused **73,728 tokens (~58%)** and took **53.66–53.98 s** to the first streamed output. The harness used `cold` for each prompt's first repeat, but the measured `cached_tokens` field shows that the first runs for L2 and L3 hit the common prefix. The three needles were near the end of the input, so this verifies near-limit ingestion and targeted recall, not uniform recall at every position or broad model quality.

The configured GPU-visible GTT pool was 96 GiB. Host-wide GTT peaked at **74.93 GiB**, **26.26 GiB above the measured baseline**; minimum available host RAM was **30.06 GiB** and peak trial-process RSS was **15.67 GiB**. Other allocations were already present. The 256K phase did not complete and is not a performance result.

The [27 per-request results](../bench/dec-2026/context-results.json) retain usage, timing, expected-answer outcomes, and actual answers. To repeat the prompts against an isolated loopback server configured as above:

```sh
FILLER_N=2985 BENCH_URL=http://127.0.0.1:8091/v1/chat/completions \
  BENCH_OUT=/tmp/strix-context-results.json python3 bench/dec-2026/context-suite.py
```

Start a fresh server before the suite if you want a comparable first uncached recall request. Check the reported cache count rather than the repeat label. The original short tests use simple answer matching; the sample is nine distinct prompts, not 27 independent tasks.

## OpenCode: scheduling repair

The task required repairing a Python booking-window function: validate reversed ranges, clip intervals, handle overlaps and one-shot iterators, write regression tests, and run the suite. With tools enabled and session warming off, Strix completed its first tool call at **13.75 s**, wrote the implementation at **31.28 s** (it later refined it), and finished in **66.68 s**. It corrected defects exposed by its first test run. An independent rerun passed **13 unit tests** and checks covering **1,200 randomized oracle cases**, four invalid inputs, a trillion-tick window, and 20,000 bookings.

The [exact task](../bench/dec-2026/task.txt), [original implementation](../bench/dec-2026/availability.py), [original test](../bench/dec-2026/test_availability.py), [model patch](../bench/dec-2026/strix-result.patch), and [independent checks](../bench/dec-2026/check_availability.py) are included. To verify the output without a model or GPU, copy the benchmark directory to a scratch location, then run there:

```sh
git apply strix-result.patch
python3 -m unittest -v
python3 check_availability.py
```

This was a single small repository task via the normal OpenCode route on a separate production build, not a 128K agent run. The timing includes tool work and cannot be compared directly to the loopback token measurements above.
