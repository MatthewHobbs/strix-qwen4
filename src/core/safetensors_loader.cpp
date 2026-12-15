#include "core/safetensors_loader.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <fstream>
#include <sstream>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace strix {

// ============================================================================
// Minimal Clean-Room Recursive-Descent JSON Value Parser (zero external deps)
// ============================================================================
namespace {

struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool    bval = false;
    double  nval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != J_OBJ) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }
    int64_t as_i64(int64_t def = 0) const { return (type == J_NUM) ? (int64_t)nval : def; }
    double  as_f64(double  def = 0) const { return (type == J_NUM) ? nval : def; }
    bool    as_bool(bool   def = false) const { return (type == J_BOOL) ? bval : def; }
};

struct JsonParser {
    const char* s;
    size_t n;
    size_t pos = 0;

    void skip_ws() {
        while (pos < n && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) pos++;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= n || s[pos] != '"') return false;
        pos++;
        out.clear();
        while (pos < n) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\' && pos < n) {
                char e = s[pos++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u':  if (pos + 4 <= n) pos += 4; out.push_back('?'); break;
                    default:   out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(JsonVal& out) {
        skip_ws();
        if (pos >= n) return false;
        char c = s[pos];
        if (c == '"') {
            out.type = JsonVal::J_STR;
            return parse_string(out.sval);
        }
        if (c == '{') {
            pos++;
            out.type = JsonVal::J_OBJ;
            skip_ws();
            if (pos < n && s[pos] == '}') { pos++; return true; }
            while (pos < n) {
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos >= n || s[pos] != ':') return false;
                pos++;
                JsonVal v;
                if (!parse_value(v)) return false;
                out.obj[std::move(k)] = std::move(v);
                skip_ws();
                if (pos < n && s[pos] == ',') { pos++; continue; }
                if (pos < n && s[pos] == '}') { pos++; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            pos++;
            out.type = JsonVal::J_ARR;
            skip_ws();
            if (pos < n && s[pos] == ']') { pos++; return true; }
            while (pos < n) {
                JsonVal v;
                if (!parse_value(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos < n && s[pos] == ',') { pos++; continue; }
                if (pos < n && s[pos] == ']') { pos++; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && pos + 4 <= n && std::memcmp(s + pos, "true", 4) == 0) {
            pos += 4; out.type = JsonVal::J_BOOL; out.bval = true; return true;
        }
        if (c == 'f' && pos + 5 <= n && std::memcmp(s + pos, "false", 5) == 0) {
            pos += 5; out.type = JsonVal::J_BOOL; out.bval = false; return true;
        }
        if (c == 'n' && pos + 4 <= n && std::memcmp(s + pos, "null", 4) == 0) {
            pos += 4; out.type = JsonVal::J_NULL; return true;
        }
        if (c == '-' || std::isdigit((unsigned char)c)) {
            char* endp = nullptr;
            out.type = JsonVal::J_NUM;
            out.nval = std::strtod(s + pos, &endp);
            if (endp == s + pos) return false;
            pos = (size_t)(endp - s);
            return true;
        }
        return false;
    }
};

} // anonymous namespace

SafetensorsFile::~SafetensorsFile() {
    close();
}

void SafetensorsFile::close() {
    tensors_.clear();
    if (mmap_base_ && mmap_base_ != MAP_FAILED) {
        munmap(mmap_base_, file_size_);
    }
    mmap_base_ = nullptr;
    file_size_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool SafetensorsFile::open(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        fprintf(stderr, "[safetensors] Failed to open %s\n", path.c_str());
        return false;
    }
    struct stat st {};
    if (fstat(fd_, &st) != 0 || st.st_size < 16) {
        fprintf(stderr, "[safetensors] Invalid file size for %s\n", path.c_str());
        close();
        return false;
    }
    file_size_ = (size_t)st.st_size;
    void* p = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "[safetensors] mmap failed for %s\n", path.c_str());
        close();
        return false;
    }
    mmap_base_ = static_cast<uint8_t*>(p);

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, mmap_base_, 8);
    if (8 + hdr_len > file_size_) {
        fprintf(stderr, "[safetensors] Corrupted header length %llu in %s\n",
                (unsigned long long)hdr_len, path.c_str());
        close();
        return false;
    }

    JsonParser parser{reinterpret_cast<const char*>(mmap_base_ + 8), (size_t)hdr_len, 0};
    JsonVal root;
    if (!parser.parse_value(root) || root.type != JsonVal::J_OBJ) {
        fprintf(stderr, "[safetensors] Failed to parse JSON header in %s\n", path.c_str());
        close();
        return false;
    }

    const uint8_t* data_base = mmap_base_ + 8 + hdr_len;
    const size_t   data_max  = file_size_ - (8 + hdr_len);

    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") continue;
        const JsonVal& tv = kv.second;
        const JsonVal* dt = tv.get("dtype");
        const JsonVal* sh = tv.get("shape");
        const JsonVal* of = tv.get("data_offsets");
        if (!dt || !sh || !of || of->type != JsonVal::J_ARR || of->arr.size() != 2) continue;

        uint64_t lo = (uint64_t)of->arr[0].as_i64(0);
        uint64_t hi = (uint64_t)of->arr[1].as_i64(0);
        if (hi < lo || hi > data_max) {
            fprintf(stderr, "[safetensors] Tensor %s out of bounds [%llu, %llu]\n",
                    kv.first.c_str(), (unsigned long long)lo, (unsigned long long)hi);
            close();
            return false;
        }
        SafetensorInfo info;
        info.name   = kv.first;
        info.dtype  = dt->sval;
        info.data   = data_base + lo;
        info.nbytes = (size_t)(hi - lo);
        for (const auto& d : sh->arr) info.shape.push_back(d.as_i64(0));
        tensors_[info.name] = std::move(info);
    }
    return true;
}

const SafetensorInfo* SafetensorsFile::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it != tensors_.end()) ? &it->second : nullptr;
}

const SafetensorInfo& SafetensorsFile::require(const std::string& name) const {
    const SafetensorInfo* p = find(name);
    if (!p) {
        fprintf(stderr, "[safetensors] Missing required tensor: %s\n", name.c_str());
        std::abort();
    }
    return *p;
}

bool parse_dflash2_config_json(const std::string& json_path, DFlash2Config& out) {
    std::ifstream ifs(json_path);
    if (!ifs.is_open()) {
        fprintf(stderr, "[dflash2] Failed to open %s\n", json_path.c_str());
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string text = ss.str();

    JsonParser parser{text.data(), text.size(), 0};
    JsonVal root;
    if (!parser.parse_value(root) || root.type != JsonVal::J_OBJ) {
        fprintf(stderr, "[dflash2] Failed to parse JSON config %s\n", json_path.c_str());
        return false;
    }

    auto read_i = [](const JsonVal* obj, const char* k, int32_t def) -> int32_t {
        if (!obj) return def;
        const JsonVal* v = obj->get(k);
        return (v && v->type == JsonVal::J_NUM) ? (int32_t)v->as_i64(def) : def;
    };
    auto read_f = [](const JsonVal* obj, const char* k, float def) -> float {
        if (!obj) return def;
        const JsonVal* v = obj->get(k);
        return (v && v->type == JsonVal::J_NUM) ? (float)v->as_f64(def) : def;
    };
    auto read_b = [](const JsonVal* obj, const char* k, bool def) -> bool {
        if (!obj) return def;
        const JsonVal* v = obj->get(k);
        return (v && v->type == JsonVal::J_BOOL) ? v->as_bool(def) : def;
    };

    out.num_layers        = read_i(&root, "num_hidden_layers", 5);
    out.hidden_size       = read_i(&root, "hidden_size", 2048);
    out.intermediate_size = read_i(&root, "intermediate_size", 6144);
    out.vocab_size        = read_i(&root, "vocab_size", 248320);
    out.num_q_heads       = read_i(&root, "num_attention_heads", 16);
    out.num_kv_heads      = read_i(&root, "num_key_value_heads", 2);
    out.head_dim          = read_i(&root, "head_dim", out.hidden_size / std::max(1, out.num_q_heads));
    out.sliding_window    = read_i(&root, "sliding_window", 2048);
    out.block_size        = read_i(&root, "block_size", 8);
    out.is_causal         = read_b(&root, "is_causal", true);
    out.rope_theta        = read_f(&root, "rope_theta", 10000000.0f);
    out.rms_norm_eps      = read_f(&root, "rms_norm_eps", 1e-6f);

    const JsonVal* dc = root.get("dflash_config");
    if (!dc || dc->type != JsonVal::J_OBJ) {
        fprintf(stderr, "[dflash2] Missing dflash_config object in %s\n", json_path.c_str());
        return false;
    }
    out.block_size        = read_i(dc, "block_size", out.block_size);
    out.mask_token_id     = read_i(dc, "mask_token_id", 248077);
    out.conv_kernel_size  = read_i(dc, "conv_kernel_size", 2);
    out.conv_group_size   = read_i(dc, "conv_group_size", 16);
    out.selector_rank     = read_i(dc, "selector_rank", 256);
    out.selector_top_k    = read_i(dc, "selector_top_k", 16);
    out.output_multiplier = read_f(dc, "output_multiplier", 1.0f);

    out.target_layer_ids.clear();
    if (const JsonVal* tl = dc->get("target_layer_ids"); tl && tl->type == JsonVal::J_ARR) {
        for (const auto& v : tl->arr) out.target_layer_ids.push_back((int32_t)v.as_i64(0));
    }
    if (out.target_layer_ids.empty()) {
        fprintf(stderr, "[dflash2] Empty target_layer_ids in %s\n", json_path.c_str());
        return false;
    }
    return true;
}

} // namespace strix
