#include "core/tokenizer.h"
#include "core/unicode_ranges.h"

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
    is_normal_tok_.assign(id_to_token_.size(), 0);
    for (int32_t i = 0; i < (int32_t)id_to_token_.size(); ++i) {
        const auto& tok = id_to_token_[i];
        token_to_id_[tok] = i;
        int32_t ttype = (!data.token_types.empty() && i < (int32_t)data.token_types.size()) ? data.token_types[i] : 1;
        bool is_special = (ttype == 3);
        if (ttype == 1) {
            is_normal_tok_[i] = 1;
        }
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

static inline uint32_t peek_utf8_cp(std::string_view s, size_t pos, size_t& len) noexcept {
    const uint8_t c0 = (uint8_t)s[pos];
    if (c0 < 0x80u) {
        len = 1;
        return c0;
    }
    const size_t n = s.size();
    if ((c0 & 0xE0u) == 0xC0u && pos + 1 < n) {
        const uint8_t c1 = (uint8_t)s[pos + 1];
        if ((c1 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(c1 & 0x3Fu);
            if (cp >= 0x80u) { len = 2; return cp; }
        }
    } else if ((c0 & 0xF0u) == 0xE0u && pos + 2 < n) {
        const uint8_t c1 = (uint8_t)s[pos + 1];
        const uint8_t c2 = (uint8_t)s[pos + 2];
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(c0 & 0x0Fu) << 12) | ((uint32_t)(c1 & 0x3Fu) << 6) | (uint32_t)(c2 & 0x3Fu);
            if (cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu)) { len = 3; return cp; }
        }
    } else if ((c0 & 0xF8u) == 0xF0u && pos + 3 < n) {
        const uint8_t c1 = (uint8_t)s[pos + 1];
        const uint8_t c2 = (uint8_t)s[pos + 2];
        const uint8_t c3 = (uint8_t)s[pos + 3];
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(c0 & 0x07u) << 18) | ((uint32_t)(c1 & 0x3Fu) << 12)
                        | ((uint32_t)(c2 & 0x3Fu) << 6) | (uint32_t)(c3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) { len = 4; return cp; }
        }
    }
    len = 1;
    return 0xFFFDu; // Invalid byte -> treated as non-letter/non-number/non-ws, preserves exact raw byte!
}

static inline bool is_ascii_letter_byte(char ch) noexcept {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
}

static inline bool is_punct_cp(uint32_t cp) noexcept {
    return !unicode::is_whitespace(cp) && !unicode::is_letter_or_mark(cp) && !unicode::is_number(cp);
}

// Exact zero-copy Qwen4 / Qwen3.5 pre-tokenizer matching:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|\s*[\r\n]+|\s+(?!\S)|\s+
static size_t next_qwen4_piece_end(std::string_view raw, size_t pos) noexcept {
    const size_t n = raw.size();

    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (raw[pos] == '\'' && pos + 1 < n && is_ascii_letter_byte(raw[pos + 1])) {
        char c1 = (char)(raw[pos + 1] | 0x20);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            return pos + 2;
        }
        if (pos + 2 < n && is_ascii_letter_byte(raw[pos + 2])) {
            char c2 = (char)(raw[pos + 2] | 0x20);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                return pos + 3;
            }
        }
    }

    size_t len0 = 0;
    uint32_t cp0 = peek_utf8_cp(raw, pos, len0);

    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (unicode::is_letter_or_mark(cp0)) {
        size_t p = pos + len0;
        while (p < n) {
            size_t cl = 0;
            uint32_t cp = peek_utf8_cp(raw, p, cl);
            if (!unicode::is_letter_or_mark(cp)) break;
            p += cl;
        }
        return p;
    }
    if (cp0 != '\r' && cp0 != '\n' && !unicode::is_number(cp0) && pos + len0 < n) {
        size_t len1 = 0;
        uint32_t cp1 = peek_utf8_cp(raw, pos + len0, len1);
        if (unicode::is_letter_or_mark(cp1)) {
            size_t p = pos + len0 + len1;
            while (p < n) {
                size_t cl = 0;
                uint32_t cp = peek_utf8_cp(raw, p, cl);
                if (!unicode::is_letter_or_mark(cp)) break;
                p += cl;
            }
            return p;
        }
    }

    // 3. \p{N} (single digit / numeric codepoint)
    if (unicode::is_number(cp0)) {
        return pos + len0;
    }

    // 4.  ?[^\s\p{L}\p{M}\p{N}]+
    if (cp0 == ' ' && pos + 1 < n) {
        size_t len1 = 0;
        uint32_t cp1 = peek_utf8_cp(raw, pos + 1, len1);
        if (is_punct_cp(cp1)) {
            size_t p = pos + 1 + len1;
            while (p < n) {
                size_t cl = 0;
                uint32_t cp = peek_utf8_cp(raw, p, cl);
                if (!is_punct_cp(cp)) break;
                p += cl;
            }
            return p;
        }
    } else if (is_punct_cp(cp0)) {
        size_t p = pos + len0;
        while (p < n) {
            size_t cl = 0;
            uint32_t cp = peek_utf8_cp(raw, p, cl);
            if (!is_punct_cp(cp)) break;
            p += cl;
        }
        return p;
    }

    // 5-7. \s*[\r\n]+ | \s+(?!\S) | \s+
    size_t p = pos;
    size_t last_nl_end = 0;
    size_t prev_cp_start = pos;
    while (p < n) {
        size_t cl = 0;
        uint32_t cp = peek_utf8_cp(raw, p, cl);
        if (!unicode::is_whitespace(cp)) break;
        prev_cp_start = p;
        p += cl;
        if (cp == '\r' || cp == '\n') last_nl_end = p;
    }
    if (last_nl_end > 0) return last_nl_end;
    if (p < n && prev_cp_start > pos) return prev_cp_start;
    return (p > pos) ? p : (pos + len0);
}

void BpeTokenizer::bpe_encode_segment(std::string_view raw, std::vector<int32_t>& out) const {
    if (raw.empty()) return;
    out.reserve(out.size() + raw.size() / 3 + 8);

    std::lock_guard<std::mutex> cache_lk(piece_cache_mtx_);
    std::string mapped;
    mapped.reserve(128);
    std::string key;
    key.reserve(64);
    std::vector<std::string> syms;
    syms.reserve(64);
    std::vector<int32_t> piece_ids;
    piece_ids.reserve(32);

    // Stream exact Qwen4 pre-tokenizer pieces via zero-copy string_view!
    size_t pos = 0, n = raw.size();
    while (pos < n) {
        size_t end = next_qwen4_piece_end(raw, pos);
        std::string_view piece = raw.substr(pos, end - pos);
        pos = end;

        // Zero-copy O(1) piece cache lookup (transparent string_view hash!)
        if (piece.size() <= 96) {
            auto cit = piece_cache_.find(piece);
            if (cit != piece_cache_.end()) {
                out.insert(out.end(), cit->second.begin(), cit->second.end());
                continue;
            }
        }

        // Qwen4 uses ignore_merges=true: check exact whole-piece match in normal vocab first!
        mapped.clear();
        for (char ch : piece) mapped += byte_to_unicode_[(uint8_t)ch];
        if (auto direct_it = token_to_id_.find(mapped);
            direct_it != token_to_id_.end() && is_normal_tok_[direct_it->second]) {
            int32_t tid = direct_it->second;
            out.push_back(tid);
            if (piece.size() <= 96 && piece_cache_.size() < 131072) {
                piece_ids.assign(1, tid);
                piece_cache_.emplace(std::string(piece), piece_ids);
            }
            continue;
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

        if (piece.size() <= 96 && piece_cache_.size() < 131072) {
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
