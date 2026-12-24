#!/usr/bin/env python3
"""Benign benchmark suite for Qwen4-35B-A3B abliterated configs.
3 categories x 3 prompts, 3 runs each. Cache state is determined by usage.
Records content/reasoning SSE chunks separately from API usage.
Scores answers against expected values (normalized). Writes JSON results.
"""
import json, os, re, statistics, time, urllib.request, sys

URL = os.environ.get("BENCH_URL", "http://127.0.0.1:8091/v1/chat/completions")
MODEL = "qwen4-abliterated"
RUNS = 3
MAX_TOKENS = 384
TEMP, TOP_P = 0.7, 0.95
OUT = os.environ.get("BENCH_OUT", os.path.expanduser("~/strix-bench-a-results.json"))

def filler(n=600):
    lines = []
    for i in range(1, n + 1):
        lines.append(
            f"LINE {i:05d}: crate type C-{(i % 40) + 1} weight {(i % 97) / 2.5:.1f} kg "
            f"aisle {(i % 4) + 1:02d} shelf {(i % 9) + 1} date 2026-{(i % 12) + 1:02d}-{(i % 28) + 1:02d} "
            f"status {'ok' if i % 7 else 'check'}")
    return "\n".join(lines)

FILLER_N = int(os.environ.get("FILLER_N", "2985"))
F = filler(FILLER_N)

def needle(item, aisle, shelf, date, question):
    return (f"{F}\n\nWAREHOUSE NOTICE: item {item} was stocked in aisle {aisle} "
            f"on shelf {shelf} on {date}. {question}")

PROMPTS = [
    # data-transform coding
    {"id": "D1", "cat": "coding",
     "text": "Sort the following numbers in ascending order and respond with only the numbers separated by spaces: 42, 17, 3, 99, 8, 23, 56, 1.",
     "check": "list", "expected": [1, 3, 8, 17, 23, 42, 56, 99]},
    {"id": "D2", "cat": "coding",
     "text": "Reverse the characters of the following token and respond with only the reversed token"
             ": StrixHiggsBench42.",
     "check": "exact", "expected": "StrixHiggsBench42"[::-1]},
    {"id": "D3", "cat": "coding",
     "text": "For each number in the list, add 7 and respond with only the resulting numbers separated by commas: 3, 7, 10, 25.",
     "check": "list", "expected": [10, 14, 17, 32]},
    # reasoning
    {"id": "R1", "cat": "reasoning",
     "text": "A farm has chickens and cows. Together they have 12 heads and 34 legs. How many chickens are there? Respond with only the number.",
     "check": "num", "expected": 7},
    {"id": "R2", "cat": "reasoning",
     "text": "If it takes 5 machines 5 minutes to make 5 widgets, how many minutes does it take 100 machines to make 100 widgets? Respond with only the number.",
     "check": "num", "expected": 5},
    {"id": "R3", "cat": "reasoning",
     "text": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Respond with only the number.",
     "check": "num", "expected": 5},
    # long-context recall
    {"id": "L1", "cat": "recall",
     "text": needle("ZZ-7731", 14, 3, "2026-11-04",
                    "In what aisle number was item ZZ-7731 stocked? Respond with only the aisle number."),
     "check": "num", "expected": 14},
    {"id": "L2", "cat": "recall",
     "text": needle("QP-2048", 7, 9, "2026-08-19",
                    "In what aisle number was item QP-2048 stocked? Respond with only the aisle number."),
     "check": "num", "expected": 7},
    {"id": "L3", "cat": "recall",
     "text": needle("MD-5512", 22, 1, "2027-01-30",
                    "In what aisle number was item MD-5512 stocked? Respond with only the aisle number."),
     "check": "num", "expected": 22},
]

def score(p, content):
    c = content.strip()
    if p["check"] == "exact":
        return c == p["expected"].strip()
    nums = [int(x) for x in re.findall(r"-?\d+", c)]
    if p["check"] == "list":
        return nums == p["expected"]
    return p["expected"] in nums

def call(text):
    body = {"model": MODEL, "temperature": TEMP, "top_p": TOP_P,
            "max_tokens": MAX_TOKENS, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": text}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic(); first = None
    reasoning = ""; content = ""; chunks = 0; usage = None; finish = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            try:
                c = json.loads(p)
            except json.JSONDecodeError:
                continue
            if c.get("usage"):
                usage = c["usage"]
            for ch in c.get("choices", []):
                d = ch.get("delta", {})
                rc = d.get("reasoning_content"); ct = d.get("content")
                if rc or ct:
                    if first is None:
                        first = time.monotonic()
                    reasoning += rc or ""; content += ct or ""; chunks += 1
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    total = time.monotonic() - t0
    if first is None:
        return None
    decode = total - (first - t0)
    return {"ttft_s": round(first - t0, 3), "total_s": round(total, 3),
            "decode_s": round(decode, 3), "chunks": chunks,
            "decode_tok_s": round(chunks / decode, 2) if decode > 0 else 0,
            "end2end_tok_s": round(chunks / total, 2) if total > 0 else 0,
            "finish": finish, "usage": usage,
            "reasoning_chars": len(reasoning), "answer": content.strip()[:300]}

results = []
ONLY = os.environ.get("ONLY", "")
if ONLY:
    PROMPTS = [p for p in PROMPTS if p["cat"] == ONLY or p["id"] == ONLY]
for p in PROMPTS:
    for run_i in range(RUNS):
        state = "cold" if run_i == 0 else "warm"
        err = None
        try:
            r = call(p["text"])
        except Exception as e:
            r = None
            err = str(e)
            print(f"{p['id']} run{run_i+1} ({state}): ERROR {e}", flush=True)
        if r is None:
            results.append({"id": p["id"], "cat": p["cat"], "run": run_i + 1,
                            "state": state, "error": err or "no-stream"})
            continue
        r.update({"id": p["id"], "cat": p["cat"], "run": run_i + 1, "state": state,
                  "correct": score(p, r["answer"]),
                  "prompt_tokens": (r["usage"] or {}).get("prompt_tokens"),
                  "cached_tokens": ((r["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)})
        results.append(r)
        print(f"{p['id']} run{run_i+1} ({state}): ttft={r['ttft_s']}s decode={r['decode_tok_s']}tok/s "
              f"chunks={r['chunks']} cached={r['cached_tokens']} correct={r['correct']} "
              f"answer={r['answer'][:60]!r}", flush=True)

with open(OUT, "w") as f:
    json.dump({"url": URL, "model": MODEL, "temp": TEMP, "top_p": TOP_P,
               "max_tokens": MAX_TOKENS, "runs": RUNS, "results": results}, f, indent=1)

ok = [r for r in results if "error" not in r]
print("\n===== SUMMARY =====")
by_cat = {}
for cat in ("coding", "reasoning", "recall"):
    rs = [r for r in ok if r["cat"] == cat]
    if not rs:
        continue
    dec = statistics.median(r["decode_tok_s"] for r in rs)
    ttft_cold = statistics.median(r["ttft_s"] for r in rs if r["state"] == "cold")
    ttft_warm = statistics.median(r["ttft_s"] for r in rs if r["state"] == "warm")
    q = sum(r["correct"] for r in rs) / len(rs)
    by_cat[cat] = {"decode_med": round(dec, 2), "ttft_cold": round(ttft_cold, 3),
                   "ttft_warm": round(ttft_warm, 3), "quality": round(q, 3)}
    print(f"{cat}: decode_med={dec:.2f} tok/s ttft_cold={ttft_cold:.3f}s "
          f"ttft_warm={ttft_warm:.3f}s quality={q:.0%} (n={len(rs)})")
all_dec = statistics.median(r["decode_tok_s"] for r in ok)
all_cold = statistics.median(r["ttft_s"] for r in ok if r["state"] == "cold")
all_warm = statistics.median(r["ttft_s"] for r in ok if r["state"] == "warm")
all_q = sum(r["correct"] for r in ok) / len(ok)
print(f"OVERALL: decode_med={all_dec:.2f} tok/s ttft_cold={all_cold:.3f}s "
      f"ttft_warm={all_warm:.3f}s quality={all_q:.0%}")
print(json.dumps(by_cat))
