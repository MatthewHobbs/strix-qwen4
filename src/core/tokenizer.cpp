#include "core/tokenizer.h"

#include <algorithm>
#include <climits>
#include <cstdio>

namespace strix {

static std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back((char)cp);
    } else if (cp < 0x800) {
        s.push_back((char)(0xC0 | (cp >> 6)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back((char)(0xE0 | (cp >> 12)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        s.push_back((char)(0xF0 | (cp >> 18)));
        s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return s;
}

static uint32_t next_utf8_cp(const std::string& s, size_t& i) {
    uint8_t c = (uint8_t)s[i];
    if (c < 0x80) { i += 1; return c; }
    if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
        uint32_t cp = ((c & 0x1F) << 6) | ((uint8_t)s[i + 1] & 0x3F);
        i += 2; return cp;
    }
    if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
        uint32_t cp = ((c & 0x0F) << 12) | (((uint8_t)s[i + 1] & 0x3F) << 6) | ((uint8_t)s[i + 2] & 0x3F);
        i += 3; return cp;
    }
    if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
        uint32_t cp = ((c & 0x07) << 18) | (((uint8_t)s[i + 1] & 0x3F) << 12)
                    | (((uint8_t)s[i + 2] & 0x3F) << 6) | ((uint8_t)s[i + 3] & 0x3F);
        i += 4; return cp;
    }
    i += 1;
    return c;
}

bool BpeTokenizer::init(const GgufTokenizerData& data) {
    // Build GPT-2 byte <-> unicode bijection
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    for (int i = 0; i < 512; ++i) unicode_to_byte_[i] = -1;
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? (uint32_t)b : extra++;
        byte_to_unicode_[b] = cp_to_utf8(cp);
        if (cp < 512) unicode_to_byte_[cp] = (int16_t)b;
    }

    id_to_token_ = data.tokens;
    eos_id_ = data.eos_token_id;
    pad_id_ = data.pad_token_id;

    token_to_id_.clear();
    token_to_id_.reserve(id_to_token_.size() * 2);
    special_tokens_.clear();

    std::vector<uint8_t> is_special_flag(id_to_token_.size(), 0);
    for (int32_t i = 0; i < (int32_t)id_to_token_.size(); ++i) {
        const auto& tok = id_to_token_[i];
        token_to_id_[tok] = i;
        bool is_special = (!data.token_types.empty() && i < (int32_t)data.token_types.size() && data.token_types[i] == 3);
        if (is_special && tok.size() >= 3) {
            is_special_flag[i] = 1;
            special_tokens_.push_back({tok, i});
        }
    }
    // Sort special tokens longest-first for greedy matching
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    // Precompute O(1) zero-copy decoded UTF-8 table for every vocab ID once at startup!
    id_to_decoded_.resize(id_to_token_.size());
    for (size_t id = 0; id < id_to_token_.size(); ++id) {
        const std::string& tok = id_to_token_[id];
        if (is_special_flag[id]) {
            id_to_decoded_[id] = tok;
            continue;
        }
        std::string out;
        out.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            uint32_t cp = next_utf8_cp(tok, i);
            if (cp < 512 && unicode_to_byte_[cp] >= 0) {
                out.push_back((char)unicode_to_byte_[cp]);
            } else {
                out += cp_to_utf8(cp);
            }
        }
        id_to_decoded_[id] = std::move(out);
    }

    if (auto it = token_to_id_.find("<|im_start|>"); it != token_to_id_.end()) im_start_id_ = it->second;
    if (auto it = token_to_id_.find("<|im_end|>"); it != token_to_id_.end()) im_end_id_ = it->second;
    if (auto it = token_to_id_.find("<|endoftext|>"); it != token_to_id_.end()) endo_id_ = it->second;
    if (auto it = token_to_id_.find("<think>"); it != token_to_id_.end()) think_start_id_ = it->second;
    if (auto it = token_to_id_.find("</think>"); it != token_to_id_.end()) think_end_id_ = it->second;
    if (auto it = token_to_id_.find("<tool_call>"); it != token_to_id_.end()) tool_call_start_id_ = it->second;
    if (auto it = token_to_id_.find("</tool_call>"); it != token_to_id_.end()) tool_call_end_id_ = it->second;

    merge_ranks_.clear();
    merge_ranks_.reserve(data.merges.size() * 2);
    for (int32_t r = 0; r < (int32_t)data.merges.size(); ++r) {
        merge_ranks_[data.merges[r]] = r;
    }
    return !id_to_token_.empty();
}

bool BpeTokenizer::is_stop_token(int32_t id) const {
    return id == eos_id_ || id == im_end_id_ || id == endo_id_;
}

static bool is_ascii_alpha(uint8_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80; }
static bool is_ascii_digit(uint8_t c) { return c >= '0' && c <= '9'; }
static bool is_ascii_space(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

void BpeTokenizer::bpe_encode_segment(std::string_view raw, std::vector<int32_t>& out) const {
    if (raw.empty()) return;
    out.reserve(out.size() + raw.size() / 3 + 8);

    std::lock_guard<std::mutex> cache_lk(piece_cache_mtx_);
    std::string key;
    key.reserve(64);
    std::vector<std::string> syms;
    syms.reserve(64);
    std::vector<int32_t> piece_ids;
    piece_ids.reserve(32);

    // Stream GPT-2 / Qwen pre-tokenizer pieces directly via zero-copy string_view!
    size_t pos = 0, n = raw.size();
    while (pos < n) {
        size_t start = pos;
        uint8_t c = (uint8_t)raw[pos];
        if (c == '\n' || c == '\r') {
            while (pos < n && (raw[pos] == '\n' || raw[pos] == '\r')) pos++;
        } else if (c == ' ' || c == '\t') {
            if (pos + 1 < n && is_ascii_alpha((uint8_t)raw[pos + 1])) {
                pos++;
                while (pos < n && is_ascii_alpha((uint8_t)raw[pos])) pos++;
            } else {
                while (pos < n && (raw[pos] == ' ' || raw[pos] == '\t')) pos++;
            }
        } else if (is_ascii_alpha(c)) {
            while (pos < n && is_ascii_alpha((uint8_t)raw[pos])) pos++;
        } else if (is_ascii_digit(c)) {
            pos++; // Qwen splits individual digits!
        } else {
            pos++;
            while (pos < n && !is_ascii_alpha((uint8_t)raw[pos]) && !is_ascii_digit((uint8_t)raw[pos]) && !is_ascii_space((uint8_t)raw[pos])) {
                if (pos - start >= 3) break;
                pos++;
            }
        }

        std::string_view piece = raw.substr(start, pos - start);

        // Zero-copy O(1) piece cache lookup (transparent string_view hash!)
        if (piece.size() <= 64) {
            auto cit = piece_cache_.find(piece);
            if (cit != piece_cache_.end()) {
                out.insert(out.end(), cit->second.begin(), cit->second.end());
                continue;
            }
        }

        // Map each raw byte to GPT-2 unicode symbol (reusing single scratch vector!)
        syms.clear();
        for (char ch : piece) syms.push_back(byte_to_unicode_[(uint8_t)ch]);

        // Iteratively apply lowest-rank BPE merge
        while (syms.size() >= 2) {
            int32_t best_rank = INT_MAX;
            size_t  best_idx  = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                key.assign(syms[i]);
                key.push_back(' ');
                key.append(syms[i + 1]);
                auto it = merge_ranks_.find(key);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx  = i;
                }
            }
            if (best_rank == INT_MAX) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + (ptrdiff_t)(best_idx + 1));
        }

        piece_ids.clear();
        for (const auto& s : syms) {
            auto it = token_to_id_.find(s);
            if (it != token_to_id_.end()) {
                piece_ids.push_back(it->second);
            }
        }
        out.insert(out.end(), piece_ids.begin(), piece_ids.end());

        if (piece.size() <= 64 && piece_cache_.size() < 131072) {
            piece_cache_.emplace(std::string(piece), piece_ids);
        }
    }
}

int32_t BpeTokenizer::special_token_id(std::string_view tok) const {
    auto it = token_to_id_.find(tok);
    return (it != token_to_id_.end()) ? it->second : -1;
}

void BpeTokenizer::encode_append(std::string_view text, std::vector<int32_t>& ids, bool allow_special) const {
    if (text.empty()) return;
    if (!allow_special) {
        bpe_encode_segment(text, ids);
        return;
    }
    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        int32_t matched_id = -1;
        size_t  matched_len = 0;
        if (text[pos] == '<') {
            for (const auto& [st, sid] : special_tokens_) {
                if (pos + st.size() <= text.size() && text.compare(pos, st.size(), st) == 0) {
                    matched_id  = sid;
                    matched_len = st.size();
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            if (pos > plain_start) {
                bpe_encode_segment(text.substr(plain_start, pos - plain_start), ids);
            }
            ids.push_back(matched_id);
            pos += matched_len;
            plain_start = pos;
        } else {
            pos++;
        }
    }
    if (plain_start < text.size()) {
        bpe_encode_segment(text.substr(plain_start), ids);
    }
}

std::vector<int32_t> BpeTokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int32_t> ids;
    ids.reserve(text.size() / 3 + 16);
    encode_append(text, ids, allow_special);
    return ids;
}

const std::string& BpeTokenizer::decode_token_ref(int32_t id) const {
    static const std::string kEmpty;
    if (id < 0 || id >= (int32_t)id_to_decoded_.size()) return kEmpty;
    return id_to_decoded_[id];
}

std::string BpeTokenizer::decode_token(int32_t id) const {
    return decode_token_ref(id);
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string s;
    s.reserve(ids.size() * 4);
    for (int32_t id : ids) s += decode_token_ref(id);
    return s;
}

std::vector<int32_t> BpeTokenizer::encode_chat(
    const std::string& user_prompt,
    const std::string& system_prompt,
    bool enable_thinking) const
{
    std::string prompt;
    if (!system_prompt.empty()) {
        prompt += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
    }
    prompt += "<|im_start|>user\n" + user_prompt + "<|im_end|>\n<|im_start|>assistant\n";
    if (!enable_thinking) {
        prompt += "<think>\n\n</think>\n\n";
    }
    return encode(prompt);
}

} // namespace strix
