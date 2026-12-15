#include "core/gguf_loader.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace strix {

bool MmapFile::open_readonly(const std::string& path) {
    close_file();
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[gguf] Failed to open %s\n", path.c_str());
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        fd = -1;
        return false;
    }
    size = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "[gguf] mmap failed for %s (%zu bytes)\n", path.c_str(), size);
        ::close(fd);
        fd = -1;
        return false;
    }
    // Hint random access for sparse tables (Engram), sequential read happens via OpenMP anyway
    ::madvise(p, size, MADV_RANDOM);
    base = static_cast<uint8_t*>(p);
    return true;
}

void MmapFile::close_file() {
    if (base) {
        ::munmap(base, size);
        base = nullptr;
    }
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
    size = 0;
}

size_t ggml_type_row_bytes(GgmlType t, uint64_t ne0) {
    switch (t) {
        case GgmlType::F32:    return ne0 * 4;
        case GgmlType::F16:    return ne0 * 2;
        case GgmlType::BF16:   return ne0 * 2;
        case GgmlType::Q4_0:   return (ne0 / 32) * 18;
        case GgmlType::Q4_1:   return (ne0 / 32) * 20;
        case GgmlType::Q5_0:   return (ne0 / 32) * 22;
        case GgmlType::Q5_1:   return (ne0 / 32) * 24;
        case GgmlType::Q8_0:   return (ne0 / 32) * 34;
        case GgmlType::Q4_K:   return (ne0 / 256) * 144;
        case GgmlType::Q5_K:   return (ne0 / 256) * 176;
        case GgmlType::Q6_K:   return (ne0 / 256) * 210;
        case GgmlType::IQ4_NL: return (ne0 / 32) * 18;
        case GgmlType::IQ4_XS: return (ne0 / 256) * 136;
        case GgmlType::I8:     return ne0;
        case GgmlType::I16:    return ne0 * 2;
        case GgmlType::I32:    return ne0 * 4;
        case GgmlType::I64:    return ne0 * 8;
        default:
            fprintf(stderr, "[gguf] Unsupported ggml type %u\n", (uint32_t)t);
            std::abort();
    }
}

namespace {

enum class GgufValType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct Cursor {
    const uint8_t* ptr;
    const uint8_t* end;

    template <typename T>
    T read() {
        if (ptr + sizeof(T) > end) throw std::runtime_error("GGUF unexpected EOF");
        T v;
        std::memcpy(&v, ptr, sizeof(T));
        ptr += sizeof(T);
        return v;
    }

    std::string read_str() {
        uint64_t len = read<uint64_t>();
        if (ptr + len > end) throw std::runtime_error("GGUF string EOF");
        std::string s(reinterpret_cast<const char*>(ptr), len);
        ptr += len;
        return s;
    }

    void skip_scalar(GgufValType vt) {
        switch (vt) {
            case GgufValType::UINT8: case GgufValType::INT8: case GgufValType::BOOL: ptr += 1; break;
            case GgufValType::UINT16: case GgufValType::INT16: ptr += 2; break;
            case GgufValType::UINT32: case GgufValType::INT32: case GgufValType::FLOAT32: ptr += 4; break;
            case GgufValType::UINT64: case GgufValType::INT64: case GgufValType::FLOAT64: ptr += 8; break;
            case GgufValType::STRING: { uint64_t l = read<uint64_t>(); ptr += l; break; }
            case GgufValType::ARRAY: {
                auto et = static_cast<GgufValType>(read<uint32_t>());
                uint64_t cnt = read<uint64_t>();
                if (et != GgufValType::STRING && et != GgufValType::ARRAY) {
                    size_t esz = 0;
                    switch (et) {
                        case GgufValType::UINT8: case GgufValType::INT8: case GgufValType::BOOL: esz = 1; break;
                        case GgufValType::UINT16: case GgufValType::INT16: esz = 2; break;
                        case GgufValType::UINT32: case GgufValType::INT32: case GgufValType::FLOAT32: esz = 4; break;
                        case GgufValType::UINT64: case GgufValType::INT64: case GgufValType::FLOAT64: esz = 8; break;
                        default: break;
                    }
                    ptr += cnt * esz;
                } else {
                    for (uint64_t i = 0; i < cnt; ++i) skip_scalar(et);
                }
                break;
            }
            default: throw std::runtime_error("GGUF unknown value type");
        }
    }

    int64_t read_int(GgufValType vt) {
        switch (vt) {
            case GgufValType::UINT8:  return read<uint8_t>();
            case GgufValType::INT8:   return read<int8_t>();
            case GgufValType::UINT16: return read<uint16_t>();
            case GgufValType::INT16:  return read<int16_t>();
            case GgufValType::UINT32: return read<uint32_t>();
            case GgufValType::INT32:  return read<int32_t>();
            case GgufValType::UINT64: return static_cast<int64_t>(read<uint64_t>());
            case GgufValType::INT64:  return read<int64_t>();
            case GgufValType::BOOL:   return read<uint8_t>() ? 1 : 0;
            default: throw std::runtime_error("GGUF expected integer");
        }
    }

    double read_float(GgufValType vt) {
        if (vt == GgufValType::FLOAT32) return read<float>();
        if (vt == GgufValType::FLOAT64) return read<double>();
        return static_cast<double>(read_int(vt));
    }
};

} // namespace

bool GgufArchive::parse_file(const MmapFile& mf, bool parse_metadata) {
    Cursor cur{mf.base, mf.base + mf.size};
    char magic[4];
    std::memcpy(magic, cur.ptr, 4);
    cur.ptr += 4;
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "[gguf] Invalid magic bytes\n");
        return false;
    }
    uint32_t version = cur.read<uint32_t>();
    if (version < 2 || version > 3) {
        fprintf(stderr, "[gguf] Unsupported version %u\n", version);
        return false;
    }
    uint64_t n_tensors = cur.read<uint64_t>();
    uint64_t n_kv      = cur.read<uint64_t>();
    uint64_t alignment = 32;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = cur.read_str();
        auto vt = static_cast<GgufValType>(cur.read<uint32_t>());

        if (key == "general.alignment") {
            alignment = static_cast<uint64_t>(cur.read_int(vt));
            continue;
        }
        if (!parse_metadata) {
            cur.skip_scalar(vt);
            continue;
        }

        if (key == "qwen4exp.block_count") {
            int32_t total = (int32_t)cur.read_int(vt);
            cfg_.num_layers = total - cfg_.num_mtp_layers; // adjusted below once nextn_predict_layers is read
        } else if (key == "qwen4exp.nextn_predict_layers") {
            int32_t total_prev = cfg_.num_layers + cfg_.num_mtp_layers;
            cfg_.num_mtp_layers = (int32_t)cur.read_int(vt);
            if (total_prev > cfg_.num_mtp_layers) cfg_.num_layers = total_prev - cfg_.num_mtp_layers;
        } else if (key == "qwen4exp.embedding_length") {
            cfg_.hidden_size = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.attention.head_count") {
            cfg_.num_q_heads = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.attention.head_count_kv") {
            cfg_.num_kv_heads = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.attention.key_length") {
            cfg_.head_dim = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.rope.dimension_count") {
            cfg_.rope_dim = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.rope.freq_base") {
            cfg_.rope_theta = (float)cur.read_float(vt);
        } else if (key == "qwen4exp.attention.layer_norm_rms_epsilon") {
            cfg_.rms_norm_eps = (float)cur.read_float(vt);
        } else if (key == "qwen4exp.expert_count") {
            cfg_.num_experts = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.expert_used_count") {
            cfg_.num_experts_tok = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.expert_feed_forward_length") {
            if (vt == GgufValType::ARRAY) {
                auto et = static_cast<GgufValType>(cur.read<uint32_t>());
                uint64_t cnt = cur.read<uint64_t>();
                for (uint64_t j = 0; j < cnt; ++j) {
                    int32_t v = (int32_t)cur.read_int(et);
                    if (j == 0) cfg_.moe_inter_size = v;
                }
            } else {
                cfg_.moe_inter_size = (int32_t)cur.read_int(vt);
            }
        } else if (key == "qwen4exp.expert_shared_feed_forward_length") {
            cfg_.shexp_inter_size = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.ssm.conv_kernel") {
            cfg_.gdn_conv_kernel = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.ssm.state_size") {
            cfg_.gdn_head_dim = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.ssm.group_count") {
            cfg_.gdn_num_k_heads = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.ssm.time_step_rank") {
            cfg_.gdn_num_v_heads = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.hyper_connection.count") {
            cfg_.hc_count = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.hyper_connection.low_rank") {
            cfg_.hc_lowrank = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.attention.indexer.head_count") {
            cfg_.idx_n_heads = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.attention.indexer.key_length") {
            cfg_.idx_head_dim = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.attention.indexer.top_k") {
            cfg_.idx_budget = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.attention.recurrent_layers" && vt == GgufValType::ARRAY) {
            auto et = static_cast<GgufValType>(cur.read<uint32_t>());
            uint64_t cnt = cur.read<uint64_t>();
            cfg_.is_recurrent.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) cfg_.is_recurrent[j] = (uint8_t)cur.read_int(et);
        } else if (key == "qwen4exp.ple.layers" && vt == GgufValType::ARRAY) {
            auto et = static_cast<GgufValType>(cur.read<uint32_t>());
            uint64_t cnt = cur.read<uint64_t>();
            for (uint64_t j = 0; j < cnt; ++j) {
                int32_t v = (int32_t)cur.read_int(et);
                if (j == 0) cfg_.ple_layer_idx = v;
            }
        } else if (key == "qwen4exp.ple.ngram_size") {
            cfg_.ple_ngram_size = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.ple.heads_per_ngram") {
            cfg_.ple_heads_ngram = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.ple.conv_kernel") {
            cfg_.ple_conv_kernel = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.ple.eos_token_id") {
            cfg_.ple_eos_token_id = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.embedding_length_per_layer_input") {
            cfg_.ple_head_dim = (int32_t)cur.read_int(vt);
        } else if (key == "qwen4exp.ple.layer_multipliers" && vt == GgufValType::ARRAY) {
            auto et = static_cast<GgufValType>(cur.read<uint32_t>());
            uint64_t cnt = cur.read<uint64_t>();
            cfg_.ple_multipliers.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) cfg_.ple_multipliers[j] = (uint64_t)cur.read_int(et);
        } else if (key == "qwen4exp.ple.head_offsets" && vt == GgufValType::ARRAY) {
            auto et = static_cast<GgufValType>(cur.read<uint32_t>());
            uint64_t cnt = cur.read<uint64_t>();
            cfg_.ple_head_offsets.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) cfg_.ple_head_offsets[j] = cur.read_int(et);
        } else if (key == "qwen4exp.ple.head_vocab_sizes" && vt == GgufValType::ARRAY) {
            auto et = static_cast<GgufValType>(cur.read<uint32_t>());
            uint64_t cnt = cur.read<uint64_t>();
            cfg_.ple_head_vocab_sizes.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) cfg_.ple_head_vocab_sizes[j] = cur.read_int(et);
        } else if (key == "tokenizer.ggml.eos_token_id") {
            cfg_.eos_token_id = (int32_t)cur.read_int(vt);
            tok_.eos_token_id = cfg_.eos_token_id;
        } else if (key == "tokenizer.ggml.padding_token_id") {
            tok_.pad_token_id = (int32_t)cur.read_int(vt);
        } else if (key == "tokenizer.chat_template" && vt == GgufValType::STRING) {
            tok_.chat_template = cur.read_str();
        } else if (key == "tokenizer.ggml.tokens" && vt == GgufValType::ARRAY) {
            auto et = static_cast<GgufValType>(cur.read<uint32_t>());
            uint64_t cnt = cur.read<uint64_t>();
            if (et == GgufValType::STRING) {
                tok_.tokens.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) tok_.tokens[j] = cur.read_str();
                cfg_.vocab_size = (int32_t)cnt;
            } else {
                for (uint64_t j = 0; j < cnt; ++j) cur.skip_scalar(et);
            }
        } else if (key == "tokenizer.ggml.merges" && vt == GgufValType::ARRAY) {
            auto et = static_cast<GgufValType>(cur.read<uint32_t>());
            uint64_t cnt = cur.read<uint64_t>();
            if (et == GgufValType::STRING) {
                tok_.merges.resize(cnt);
                for (uint64_t j = 0; j < cnt; ++j) tok_.merges[j] = cur.read_str();
            } else {
                for (uint64_t j = 0; j < cnt; ++j) cur.skip_scalar(et);
            }
        } else if (key == "tokenizer.ggml.token_type" && vt == GgufValType::ARRAY) {
            auto et = static_cast<GgufValType>(cur.read<uint32_t>());
            uint64_t cnt = cur.read<uint64_t>();
            tok_.token_types.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) tok_.token_types[j] = (int32_t)cur.read_int(et);
        } else {
            cur.skip_scalar(vt);
        }
    }

    // Parse tensor descriptors
    std::vector<GgufTensorInfo> file_tensors;
    file_tensors.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo ti;
        ti.name = cur.read_str();
        ti.n_dims = cur.read<uint32_t>();
        for (uint32_t d = 0; d < ti.n_dims && d < 4; ++d) {
            ti.dims[d] = cur.read<uint64_t>();
        }
        for (uint32_t d = 4; d < ti.n_dims; ++d) (void)cur.read<uint64_t>();
        ti.type   = static_cast<GgmlType>(cur.read<uint32_t>());
        ti.offset = cur.read<uint64_t>();
        uint64_t rows = 1;
        for (uint32_t d = 1; d < ti.n_dims; ++d) rows *= ti.dims[d];
        ti.nbytes = ggml_type_row_bytes(ti.type, ti.dims[0]) * rows;
        file_tensors.push_back(std::move(ti));
    }

    size_t header_bytes = static_cast<size_t>(cur.ptr - mf.base);
    size_t data_base = (header_bytes + alignment - 1) & ~(alignment - 1);

    for (auto& ti : file_tensors) {
        if (data_base + ti.offset + ti.nbytes > mf.size) {
            fprintf(stderr, "[gguf] Tensor %s exceeds file bounds!\n", ti.name.c_str());
            return false;
        }
        ti.data = mf.base + data_base + ti.offset;
        tensors_[ti.name] = std::move(ti);
    }
    return true;
}

bool GgufArchive::load(const std::string& main_path, const std::string& engram_path) {
    auto mf1 = std::make_unique<MmapFile>();
    if (!mf1->open_readonly(main_path)) return false;
    if (!parse_file(*mf1, true)) return false;
    files_.push_back(std::move(mf1));

    // Auto-detect split 2 (00002-of-00002.gguf) if engram_path not provided
    std::string sp2 = engram_path;
    if (sp2.empty()) {
        auto pos = main_path.find("-00001-of-00002.gguf");
        if (pos != std::string::npos) {
            std::string candidate = main_path;
            candidate.replace(pos, 20, "-00002-of-00002.gguf");
            if (::access(candidate.c_str(), R_OK) == 0) {
                sp2 = candidate;
            }
        }
    }
    if (!sp2.empty()) {
        auto mf2 = std::make_unique<MmapFile>();
        if (mf2->open_readonly(sp2)) {
            if (!parse_file(*mf2, false)) return false;
            files_.push_back(std::move(mf2));
        }
    }

    // Fallback default recurrent pattern if absent
    if (cfg_.is_recurrent.empty()) {
        cfg_.is_recurrent.resize(cfg_.num_layers + cfg_.num_mtp_layers, 1);
        for (int i = 0; i < cfg_.num_layers; ++i) {
            cfg_.is_recurrent[i] = ((i + 1) % 4 != 0) ? 1 : 0;
        }
        for (int i = cfg_.num_layers; i < cfg_.num_layers + cfg_.num_mtp_layers; ++i) {
            cfg_.is_recurrent[i] = 0;
        }
    }
    return true;
}

const GgufTensorInfo* GgufArchive::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const GgufTensorInfo& GgufArchive::require_tensor(const std::string& name) const {
    const auto* t = find_tensor(name);
    if (!t) {
        fprintf(stderr, "[gguf] Required tensor missing: %s\n", name.c_str());
        std::abort();
    }
    return *t;
}

} // namespace strix
