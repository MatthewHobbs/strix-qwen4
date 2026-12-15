#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix {

struct DFlash2Config {
    int32_t num_layers        = 5;
    int32_t hidden_size       = 2048;
    int32_t intermediate_size = 6144;
    int32_t vocab_size        = 248320;
    int32_t num_q_heads       = 16;
    int32_t num_kv_heads      = 2;
    int32_t head_dim          = 128;
    int32_t sliding_window    = 2048;
    int32_t block_size        = 8;
    int32_t mask_token_id     = 248077;
    int32_t conv_kernel_size  = 2;
    int32_t conv_group_size   = 16;
    int32_t selector_rank     = 256;
    int32_t selector_top_k    = 16;
    bool    is_causal         = true;
    float   rope_theta        = 10000000.0f;
    float   rms_norm_eps      = 1e-6f;
    float   output_multiplier = 1.0f;
    std::vector<int32_t> target_layer_ids; // e.g. [19, 23, 27, 31, 35]
};

struct SafetensorInfo {
    std::string          name;
    std::string          dtype;   // "BF16", "F16", "F32"
    std::vector<int64_t> shape;
    const uint8_t*       data   = nullptr;
    size_t               nbytes = 0;
};

class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile();
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    bool open(const std::string& path);
    void close();

    const SafetensorInfo* find(const std::string& name) const;
    const SafetensorInfo& require(const std::string& name) const;
    size_t num_tensors() const { return tensors_.size(); }

private:
    int      fd_        = -1;
    uint8_t* mmap_base_ = nullptr;
    size_t   file_size_ = 0;
    std::unordered_map<std::string, SafetensorInfo> tensors_;
};

// Parse config.json inside a HuggingFace DFlash2 draft model directory
bool parse_dflash2_config_json(const std::string& json_path, DFlash2Config& out);

} // namespace strix
