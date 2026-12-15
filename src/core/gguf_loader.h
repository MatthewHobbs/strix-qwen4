#pragma once

#include "core/types.h"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix {

enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
};

struct GgufTensorInfo {
    std::string name;
    uint32_t    n_dims = 0;
    uint64_t    dims[4] = {1, 1, 1, 1}; // GGUF order: dims[0] is fastest-varying (K)
    GgmlType    type = GgmlType::F32;
    uint64_t    offset = 0;             // Relative to tensor data base
    const uint8_t* data = nullptr;      // Direct mmap pointer!
    size_t      nbytes = 0;
};

struct GgufTokenizerData {
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::vector<int32_t>     token_types;
    int32_t eos_token_id = 248046;
    int32_t pad_token_id = 248044;
    std::string chat_template;
};

struct MmapFile {
    int      fd   = -1;
    uint8_t* base = nullptr;
    size_t   size = 0;

    bool open_readonly(const std::string& path);
    void close_file();
    ~MmapFile() { close_file(); }
};

class GgufArchive {
public:
    GgufArchive() = default;
    ~GgufArchive() = default;

    GgufArchive(const GgufArchive&) = delete;
    GgufArchive& operator=(const GgufArchive&) = delete;

    // Load primary GGUF file (and optional split 2 Engram file) via zero-copy mmap
    bool load(const std::string& main_path, const std::string& engram_path = "");

    const Qwen4Config&       config()    const { return cfg_; }
    const GgufTokenizerData& tokenizer() const { return tok_; }

    const GgufTensorInfo* find_tensor(const std::string& name) const;
    const GgufTensorInfo& require_tensor(const std::string& name) const;
    const std::unordered_map<std::string, GgufTensorInfo>& tensors() const { return tensors_; }

private:
    bool parse_file(const MmapFile& mf, bool parse_metadata);

    std::vector<std::unique_ptr<MmapFile>> files_;
    Qwen4Config       cfg_;
    GgufTokenizerData tok_;
    std::unordered_map<std::string, GgufTensorInfo> tensors_;
};

size_t ggml_type_row_bytes(GgmlType t, uint64_t ne0);

} // namespace strix
