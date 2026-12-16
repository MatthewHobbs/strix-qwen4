// End-to-end checks for exact retries, cache admission and bounded speculation.
// Run from the project root with the first Qwen4 GGUF shard as the argument.
#include "model/qwen4_engine.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strix;

static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

int main(int argc, char** argv) try {
    check(argc == 2, "Usage: test_inference <first.gguf>");
    EngineOptions opts;
    opts.model_path = argv[1];
    opts.cache_ram_mb = 90;
    opts.max_context = 16384;
    Qwen4Engine engine;
    check(engine.load(opts), "Model load failed");

    using Tokens = std::vector<int32_t>;
    using Clock = std::chrono::steady_clock;
    GenerationStats stats;
    auto run = [&](const Tokens& prompt, int count, bool reuse, SamplingParams sp = {}) {
        stats = {};
        const auto start = Clock::now();
        double first_ms = -1;
        auto output = engine.generate_sampled(prompt, count, sp, stats, [&](int32_t) {
            if (first_ms < 0) {
                first_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            }
            return true;
        }, reuse);
        const auto cache = engine.prefix_cache_stats();
        std::printf("prompt=%zu cached=%d first=%.3fms tokens=%zu cache=%zu/%zu\n",
                    prompt.size(), stats.cached_prompt_tokens, first_ms, output.size(),
                    cache.bytes_used, cache.bytes_budget);
        check(!output.empty() && output.size() <= static_cast<size_t>(count), "Invalid output length");
        check(cache.bytes_used <= cache.bytes_budget, "Cache over budget");
        return output;
    };

    // A 769-token checkpoint fits, a 1281-token extension does not. The
    // rejected admission must leave the earlier shared prefix available.
    Tokens ids(769, 760);
    auto first = run(ids, 1, true);
    ids.resize(1281, 760);
    run(ids, 1, true);
    ids.resize(769);
    check(run(ids, 1, true) == first && stats.cached_prompt_tokens == 769,
          "Oversize admission displaced a reusable checkpoint");

    engine.clear_prefix_cache();
    std::ifstream file("bench/prompts/w4_codegen.txt");
    check(file.good(), "Missing W4 prompt; run from the repository root");
    const std::string text(std::istreambuf_iterator<char>{file}, {});
    const auto prompt = engine.tokenizer().encode_chat(text, "", false);
    const auto reference = run(prompt, 64, false);
    check(reference.size() == 64, "Unexpected early stop");
    // Populate with one output so the turn-end checkpoint cannot evict the prompt.
    check(run(prompt, 1, true).front() == reference.front(), "Cache population changed output");
    for (int n = 1; n <= 9; ++n) {
        const auto result = run(prompt, n, true);
        check(stats.cached_prompt_tokens == static_cast<int>(prompt.size()), "Expected exact hit");
        check(result.size() == static_cast<size_t>(n) &&
              std::equal(result.begin(), result.end(), reference.begin()), "Greedy prefix mismatch");
    }

    auto sampled = SamplingParams::qwen4_non_thinking();
    sampled.seed = 42;
    run(prompt, 1, true, sampled);
    check(stats.cached_prompt_tokens < static_cast<int>(prompt.size()), "Seeded replay changed proposal path");
    sampled.seed = 0;
    run(prompt, 1, true, sampled);
    check(stats.cached_prompt_tokens == static_cast<int>(prompt.size()), "Missing sampled retry");
    check(run(prompt, 64, true) == reference, "Sampled retry contaminated greedy state");
    std::puts("Inference checks passed");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
