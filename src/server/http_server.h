#pragma once

#include "model/qwen4_engine.h"
#include <cstdint>
#include <string>

namespace strix {

struct ServerOptions {
    std::string host     = "127.0.0.1";
    int32_t     port     = 8080;
    std::string model_id = "qwen4-35b-a3b";
    bool        verbose  = false;
};

// Bare-metal POSIX HTTP/1.1 + SSE OpenAI-compatible server for Qwen4Engine.
// Supports /health, /v1/models, /v1/chat/completions (streaming & non-streaming),
// Qwen4 native chat template, <think> reasoning_content, <tool_call> XML <-> OpenAI tool_calls,
// official Qwen4 model-card sampling defaults, and incremental prefix-state reuse.
int run_http_server(Qwen4Engine& engine, const ServerOptions& opts);

} // namespace strix
