#pragma once

#include "core/gguf_loader.h"
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strix {

struct TransparentSvHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
};

struct TransparentSvEqual {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept {
        return a == b;
    }
};

// Clean-room GPT-2 Byte-Level BPE Tokenizer initialized directly from GGUF KV metadata.
class BpeTokenizer {
public:
    bool init(const GgufTokenizerData& data);

    // Encode raw UTF-8 text (allow_special=false prevents prompt injection from user/tool data!)
    std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const;
    void encode_append(std::string_view text, std::vector<int32_t>& out, bool allow_special = false) const;

    // Zero-copy O(1) precomputed single-token decode & multi-token decode
    const std::string& decode_token_ref(int32_t id) const;
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    // Format a standard Qwen4 chat prompt
    std::vector<int32_t> encode_chat(const std::string& user_prompt,
                                     const std::string& system_prompt = "",
                                     bool enable_thinking = false) const;

    int32_t special_token_id(std::string_view tok) const;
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
    void bpe_encode_segment(std::string_view raw_bytes, std::vector<int32_t>& out) const;

    std::vector<std::string> id_to_token_;
    std::vector<std::string> id_to_decoded_; // Precomputed UTF-8 strings -> O(1) zero-copy decode!
    std::vector<uint8_t>     is_normal_tok_; // 1 iff normal BPE vocab token (excludes control/unused tokens for ignore_merges)
    std::unordered_map<std::string, int32_t, TransparentSvHash, TransparentSvEqual> token_to_id_;
    std::unordered_map<std::string, int32_t, TransparentSvHash, TransparentSvEqual> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first

    std::string byte_to_unicode_[256];
    int16_t     unicode_to_byte_[512]; // Flat L1 LUT (all GPT-2 mapped codepoints < 324; -1 = passthrough)

    // Fast piece-level BPE memoization cache with zero-copy string_view lookup!
    mutable std::mutex piece_cache_mtx_;
    mutable std::unordered_map<std::string, std::vector<int32_t>, TransparentSvHash, TransparentSvEqual> piece_cache_;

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
