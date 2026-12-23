#include "model/qwen4_engine.h"
#include "server/http_server.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static void print_usage(const char* prog) {
    printf("Usage: %s -m <model-00001-of-00002.gguf> [options]\n"
           "Options:\n"
           "  -m, --model <path>         Path to Qwen4-35B-A3B GGUF split 1 (auto-detects split 2 Engram)\n"
           "  -e, --engram <path>        Explicit path to Engram split 2 GGUF\n"
           "  -p, --prompt <text>        User prompt text\n"
           "  -f, --prompt-file <path>   Read prompt text from file\n"
           "  -n, --max-tokens <int>     Max new tokens to generate (default: 128)\n"
           "  -c, --ctx <int>            Max context length (default: 8192; 262144 recommended for server)\n"
           "  -b, --batch <int>          Max prefill chunk size (default: 2048)\n"
           "  --mtp <int|auto>           MTP draft tokens K (0 = disable, auto = confidence-gated 1..7, default: auto)\n"
           "  --dflash2 <dir>            Enable DFlash2 block-diffusion drafter from directory\n"
           "  --dflash2-block <int|auto> Override DFlash2 block size (2..8 or auto, default: auto)\n"
           "  --dflash2-quant <fmt>      DFlash2 weight format: sq8 (default), sq4, or f16\n"
           "  --draft-vocab <int>        Lossless hot+context draft vocab size (default: 32768, 0=full 248K)\n"
           "  --no-draft-lm-w4           Use full precision lm_head during MTP/DFlash2 drafting\n"
           "  --higgs-w4                 HIGGS FWHT_32 Hadamard + Lloyd-Max 4-bit on dense Q8_0 backbone layers (keeps MoE, MTP & lm_head lossless!)\n"
           "  --turbo-w4                 Re-quantize all layers to SQ4A_G32 for peak tok/s\n"
           "  --eval-ppl <int>           Evaluate cross-entropy NLL & Perplexity on first N prompt tokens (chunks of 6)\n"
           "  --warm-embeddings          Read both embedding tables into the OS page cache at startup\n"
           "  --no-engram                Disable 20B Engram PLE table\n"
           "  --hip-graph                Capture 40-layer decode/MTP passes into HIP Graphs\n"
           "  --think                    Enable <think> chain-of-thought mode\n"
           "  --temp <float>             Sampling temperature (0.0 = greedy; model card: 1.0 think / 0.7 non-think)\n"
           "  --top-p <float>            Nucleus sampling top_p (default: 0.95)\n"
           "  --top-k <int>              Top-K sampling cutoff (default: 20)\n"
           "  --min-p <float>            Min-P sampling cutoff (default: 0.0)\n"
           "  --presence-penalty <float> Presence penalty on generated tokens (default: 0.0; 1.5 non-think)\n"
           "  --rep-penalty <float>      Repetition penalty (default: 1.0)\n"
           "  --seed <uint64>            RNG seed (0 = random)\n"
           "  --serve [port]             Run OpenAI-compatible HTTP/SSE server (default port: 8080)\n"
           "  --host <addr>              Bind address for --serve (default: 127.0.0.1)\n"
           "  --model-id <name>          Advertised model ID for --serve (default: qwen4-35b-a3b)\n"
           "  --api-key-file <path>      Require Bearer <key> on protected routes; /health stays open\n"
           "  --cache-ram-gb <float>     Hybrid Radix Prefix Cache RAM budget in GB (default: 12, 0=off)\n"
           "  --raw                      Do not wrap prompt in Qwen4 chat template\n"
           "  --quiet                    Suppress streaming generated tokens (print summary only)\n"
           "  --bench-prefill <int>      Benchmark synthetic prompt prefill of N tokens\n"
           "  -v, --verbose              Verbose load logging\n",
           prog);
}

int main(int argc, char** argv) {
    strix::EngineOptions opts;
    strix::SamplingParams sampling;
    strix::ServerOptions srv_opts;
    bool serve_mode = false;
    std::string prompt = "Explain how AMD RDNA 3.5 unified memory and a 32 MB MALL cache impact LLM decoding throughput in 4 concise bullet points.";
    std::string prompt_file;
    int32_t max_tokens = 128;
    int32_t bench_prefill_n = 0;
    int32_t eval_ppl_n = 0;
    bool enable_think = false;
    bool raw_prompt = false;
    bool quiet = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) opts.model_path = argv[++i];
        else if ((a == "-e" || a == "--engram") && i + 1 < argc) opts.engram_path = argv[++i];
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if ((a == "-f" || a == "--prompt-file") && i + 1 < argc) prompt_file = argv[++i];
        else if ((a == "-n" || a == "--max-tokens") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) opts.max_context = std::atoi(argv[++i]);
        else if ((a == "-b" || a == "--batch") && i + 1 < argc) opts.max_batch = std::atoi(argv[++i]);
        else if (a == "--mtp" && i + 1 < argc) {
            std::string v = argv[++i];
            opts.mtp_draft_k = (v == "auto") ? -1 : std::atoi(v.c_str());
        }
        else if (a == "--dflash2" && i + 1 < argc) opts.dflash2_dir = argv[++i];
        else if (a == "--dflash2-block" && i + 1 < argc) {
            std::string v = argv[++i];
            opts.dflash2_block = (v == "auto") ? -1 : std::atoi(v.c_str());
        }
        else if (a == "--dflash2-quant" && i + 1 < argc) opts.dflash2_quant = argv[++i];
        else if (a == "--draft-vocab" && i + 1 < argc) opts.draft_vocab = std::atoi(argv[++i]);
        else if (a == "--full-draft-vocab") opts.draft_vocab = 0;
        else if (a == "--no-draft-lm-w4") opts.draft_lm_w4 = false;
        else if (a == "--higgs-w4") opts.higgs_w4 = true;
        else if (a == "--turbo-w4") opts.turbo_w4 = true;
        else if (a == "--eval-ppl" && i + 1 < argc) eval_ppl_n = std::atoi(argv[++i]);
        else if (a == "--warm-embeddings") opts.warm_embeddings = true;
        else if (a == "--no-engram") opts.use_engram = false;
        else if (a == "--hip-graph") opts.use_hip_graph = true;
        else if (a == "--no-graph") opts.use_hip_graph = false;
        else if (a == "--think") enable_think = true;
        else if (a == "--temp" && i + 1 < argc) sampling.temperature = std::strtof(argv[++i], nullptr);
        else if (a == "--top-p" && i + 1 < argc) sampling.top_p = std::strtof(argv[++i], nullptr);
        else if (a == "--top-k" && i + 1 < argc) sampling.top_k = std::atoi(argv[++i]);
        else if (a == "--min-p" && i + 1 < argc) sampling.min_p = std::strtof(argv[++i], nullptr);
        else if (a == "--presence-penalty" && i + 1 < argc) sampling.presence_penalty = std::strtof(argv[++i], nullptr);
        else if (a == "--rep-penalty" && i + 1 < argc) sampling.repetition_penalty = std::strtof(argv[++i], nullptr);
        else if (a == "--seed" && i + 1 < argc) sampling.seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--serve") {
            serve_mode = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                srv_opts.port = std::atoi(argv[++i]);
            }
        }
        else if (a == "--host" && i + 1 < argc) srv_opts.host = argv[++i];
        else if (a == "--model-id" && i + 1 < argc) srv_opts.model_id = argv[++i];
        else if (a == "--api-key-file" && i + 1 < argc) srv_opts.api_key_file = argv[++i];
        else if (a == "--cache-ram-gb" && i + 1 < argc) opts.cache_ram_mb = (size_t)(std::strtod(argv[++i], nullptr) * 1024.0);
        else if (a == "--raw") raw_prompt = true;
        else if (a == "--quiet") quiet = true;
        else if (a == "--bench-prefill" && i + 1 < argc) bench_prefill_n = std::atoi(argv[++i]);
        else if (a == "-v" || a == "--verbose") { opts.verbose = true; srv_opts.verbose = true; }
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
    }

    if (opts.model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    strix::Qwen4Engine engine;
    if (!engine.load(opts)) {
        return 1;
    }

    if (serve_mode) {
        return strix::run_http_server(engine, srv_opts);
    }

    if (!prompt_file.empty()) {
        std::ifstream ifs(prompt_file);
        if (!ifs.is_open()) {
            fprintf(stderr, "[strix-qwen4] Failed to open prompt file: %s\n", prompt_file.c_str());
            return 1;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        prompt = ss.str();
    }

    std::vector<int32_t> prompt_ids;
    if (bench_prefill_n > 0) {
        auto base = engine.tokenizer().encode_chat(prompt, "", enable_think);
        prompt_ids.reserve(bench_prefill_n);
        while ((int32_t)prompt_ids.size() < bench_prefill_n) {
            for (int32_t id : base) {
                prompt_ids.push_back(id);
                if ((int32_t)prompt_ids.size() >= bench_prefill_n) break;
            }
        }
    } else if (raw_prompt) {
        prompt_ids = engine.tokenizer().encode(prompt);
    } else {
        prompt_ids = engine.tokenizer().encode_chat(prompt, "", enable_think);
    }

    if (eval_ppl_n > 0) {
        if ((int32_t)prompt_ids.size() > eval_ppl_n) prompt_ids.resize((size_t)eval_ppl_n);
        auto pr = engine.eval_perplexity(prompt_ids, 6);
        printf("  PPL_EVAL: tokens=%d | NLL=%.5f | PPL=%.4f | time=%.1f ms\n",
               pr.n_tokens, pr.nll, pr.ppl, pr.ms);
        return 0;
    }

    if (!quiet) {
        std::string preview = (bench_prefill_n > 0) ? "(synthetic prefill benchmark)"
                            : (prompt.size() > 160 ? (prompt.substr(0, 160) + "...") : prompt);
        printf("\n[Prompt (%zu tokens)] %s\n--- Generation ---\n", prompt_ids.size(), preview.c_str());
        fflush(stdout);
    }

    strix::GenerationStats stats;
    auto generated = engine.generate_sampled(prompt_ids, max_tokens, sampling, stats, [&](int32_t tok_id) -> bool {
        if (!quiet && !engine.tokenizer().is_stop_token(tok_id)) {
            const std::string& piece = engine.tokenizer().decode_token_ref(tok_id);
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
        }
        return true;
    }, /*reuse_prefix=*/false);

    // Compute FNV-1a hash of generated token IDs for instant lossless greedy parity verification
    uint64_t tok_hash = 14695981039346656037ULL;
    for (int32_t id : generated) {
        tok_hash ^= (uint64_t)(uint32_t)id;
        tok_hash *= 1099511628211ULL;
    }

    printf("\n--- Benchmark Summary ---\n");
    printf("  Prefill : %d tokens in %.2f ms  (%.1f tok/s | TTFT = %.2f ms)\n",
           stats.prompt_tokens, stats.prefill_ms, stats.prefill_tok_per_s(), stats.prefill_ms);
    printf("  Decode  : %d tokens in %.2f ms  (%.2f tok/s | %.2f ms/tok) | hash=0x%016llx\n",
           stats.generated_tokens, stats.decode_ms, stats.decode_tok_per_s(),
           stats.generated_tokens > 0 ? (stats.decode_ms / stats.generated_tokens) : 0.0,
           (unsigned long long)tok_hash);
    if (stats.mtp_steps > 0) {
        printf("  Spec[%s]: %d steps | drafted=%d, accepted=%d (%.1f%%) | mean len = %.2f tok/step | draft=%.2f ms/step, verify=%.2f ms/step, commit=%.2f ms/step\n",
               stats.spec_mode.c_str(), stats.mtp_steps, stats.mtp_drafted, stats.mtp_accepted,
               100.0 * stats.mtp_accepted / std::max(1, stats.mtp_drafted),
               stats.mean_accepted_len(),
               stats.draft_ms / stats.mtp_steps,
               stats.verify_ms / stats.mtp_steps,
               stats.commit_ms / stats.mtp_steps);
    }
    return 0;
}
