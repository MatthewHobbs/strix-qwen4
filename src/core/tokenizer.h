#pragma once

#include "core/gguf_loader.h"
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix {

// Clean-room GPT-2 Byte-Level BPE Tokenizer initialized directly from GGUF KV metadata.
class BpeTokenizer {
public:
    bool init(const GgufTokenizerData& data);

    // Encode raw UTF-8 text (allow_special=false prevents prompt injection from user/tool data!)
    std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const;
    void encode_append(const std::string& text, std::vector<int32_t>& out, bool allow_special = false) const;

    // Decode a single token or sequence of tokens back to UTF-8 text
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    // Format a standard Qwen4 chat prompt
    std::vector<int32_t> encode_chat(const std::string& user_prompt,
                                     const std::string& system_prompt = "",
                                     bool enable_thinking = false) const;

    int32_t special_token_id(const std::string& tok) const;
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t think_start_id() const { return think_start_id_; }
    int32_t think_end_id() const { return think_end_id_; }
    int32_t tool_call_start_id() const { return tool_call_start_id_; }
    int32_t tool_call_end_id() const { return tool_call_end_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t vocab_size() const { return (int32_t)id_to_token_.size(); }
    bool    is_stop_token(int32_t id) const;

private:
    void bpe_encode_segment(const std::string& raw_bytes, std::vector<int32_t>& out) const;

    std::vector<std::string>            id_to_token_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first

    std::string byte_to_unicode_[256];
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;

    // Fast piece-level BPE memoization cache (turns 50K-tok multi-turn re-tokenization from ~300ms -> <8ms!)
    mutable std::mutex piece_cache_mtx_;
    mutable std::unordered_map<std::string, std::vector<int32_t>> piece_cache_;

    int32_t eos_id_             = 248046;
    int32_t pad_id_             = 248044;
    int32_t im_start_id_        = 248045;
    int32_t im_end_id_          = 248046;
    int32_t endo_id_            = 248044;
    int32_t think_start_id_     = 248068;
    int32_t think_end_id_       = 248069;
    int32_t tool_call_start_id_ = 248058;
    int32_t tool_call_end_id_   = 248059;
};

} // namespace strix
