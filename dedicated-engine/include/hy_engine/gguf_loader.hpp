#pragma once

#include <cstdint>
#include <istream>
#include <string>
#include <vector>

namespace shadowbar::hy_engine {

/// Parsed metadata and architectural dimensions extracted from a Hunyuan-Dense GGUF file.
struct HyMt2ModelConfig {
    uint32_t gguf_version = 0;
    uint32_t alignment = 32;
    std::string architecture;
    std::string model_name;
    uint32_t block_count = 0;
    uint32_t context_length = 0;
    uint32_t embedding_length = 0;
    uint32_t feed_forward_length = 0;
    uint32_t head_count = 0;
    uint32_t head_count_kv = 0;
    uint32_t key_length = 0;
    uint32_t value_length = 0;
    float rope_freq_base = 0.0f;
    float rms_norm_eps = 0.0f;
    uint32_t bos_token_id = 0;
    uint32_t eos_token_id = 0;
};

/// Single tensor descriptor inside the GGUF tensor directory.
struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggml_type = 0;
    uint64_t offset = 0;
};

/// Parsed GGUF file summary (header, architecture metadata, and tensor offsets).
struct GgufFileSummary {
    HyMt2ModelConfig config;
    std::vector<GgufTensorInfo> tensors;
    uint64_t data_section_offset = 0;
};

/// Parses GGUF v2/v3 metadata and tensor table from any seekable `std::istream`.
bool parseGgufStream(std::istream &in, GgufFileSummary &out, std::string *error = nullptr);

/// Parses GGUF v2/v3 metadata and tensor table from an in-memory buffer.
bool parseGgufFromMemory(const void *data, size_t size, GgufFileSummary &out, std::string *error = nullptr);

/// Opens and parses a GGUF file from `path`.
bool loadGgufSummary(const std::string &path, GgufFileSummary &out, std::string *error = nullptr);

} // namespace shadowbar::hy_engine
