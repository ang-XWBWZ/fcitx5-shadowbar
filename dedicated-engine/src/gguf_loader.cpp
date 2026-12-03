#include "hy_engine/gguf_loader.hpp"

#include <fstream>
#include <limits>
#include <string_view>

namespace shadowbar::hy_engine {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF" little-endian
constexpr size_t kMaxStringBytes = 16u * 1024u * 1024u;
constexpr uint64_t kMaxArrayCount = 10u * 1024u * 1024u;

enum class GgufValType : uint32_t {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
};

template <typename T>
bool readPod(std::istream &in, T &val) {
    return static_cast<bool>(
        in.read(reinterpret_cast<char *>(&val), static_cast<std::streamsize>(sizeof(T))));
}

bool readString(std::istream &in, std::string &out) {
    uint64_t len = 0;
    if (!readPod(in, len) || len > kMaxStringBytes) {
        return false;
    }
    out.resize(static_cast<size_t>(len));
    if (len == 0) {
        return true;
    }
    return static_cast<bool>(in.read(out.data(), static_cast<std::streamsize>(len)));
}

bool skipString(std::istream &in) {
    uint64_t len = 0;
    if (!readPod(in, len) || len > kMaxStringBytes) {
        return false;
    }
    in.seekg(static_cast<std::streamoff>(len), std::ios::cur);
    return static_cast<bool>(in);
}

size_t scalarSize(uint32_t vtype) {
    switch (static_cast<GgufValType>(vtype)) {
    case GgufValType::Uint8:
    case GgufValType::Int8:
    case GgufValType::Bool:
        return 1;
    case GgufValType::Uint16:
    case GgufValType::Int16:
        return 2;
    case GgufValType::Uint32:
    case GgufValType::Int32:
    case GgufValType::Float32:
        return 4;
    case GgufValType::Uint64:
    case GgufValType::Int64:
    case GgufValType::Float64:
        return 8;
    default:
        return 0;
    }
}

bool skipValue(std::istream &in, uint32_t vtype) {
    if (const size_t sz = scalarSize(vtype); sz > 0) {
        in.seekg(static_cast<std::streamoff>(sz), std::ios::cur);
        return static_cast<bool>(in);
    }
    if (vtype == static_cast<uint32_t>(GgufValType::String)) {
        return skipString(in);
    }
    if (vtype == static_cast<uint32_t>(GgufValType::Array)) {
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!readPod(in, elem_type) || !readPod(in, count) || count > kMaxArrayCount) {
            return false;
        }
        if (const size_t elem_sz = scalarSize(elem_type); elem_sz > 0) {
            const uint64_t total = count * elem_sz;
            if (total > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
                return false;
            }
            in.seekg(static_cast<std::streamoff>(total), std::ios::cur);
            return static_cast<bool>(in);
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!skipValue(in, elem_type)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

bool readUintValue(std::istream &in, uint32_t vtype, uint32_t &out) {
    switch (static_cast<GgufValType>(vtype)) {
    case GgufValType::Uint32:
        return readPod(in, out);
    case GgufValType::Int32: {
        int32_t s = 0;
        if (!readPod(in, s) || s < 0) {
            return false;
        }
        out = static_cast<uint32_t>(s);
        return true;
    }
    case GgufValType::Uint64: {
        uint64_t u = 0;
        if (!readPod(in, u) || u > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        out = static_cast<uint32_t>(u);
        return true;
    }
    default:
        return false;
    }
}

bool readFloatValue(std::istream &in, uint32_t vtype, float &out) {
    if (vtype == static_cast<uint32_t>(GgufValType::Float32)) {
        return readPod(in, out);
    }
    if (vtype == static_cast<uint32_t>(GgufValType::Float64)) {
        double d = 0.0;
        if (!readPod(in, d)) {
            return false;
        }
        out = static_cast<float>(d);
        return true;
    }
    return false;
}

std::string_view suffixAfterDot(std::string_view key, std::string_view arch) {
    if (!arch.empty() && key.size() > arch.size() + 1 &&
        key.substr(0, arch.size()) == arch && key[arch.size()] == '.') {
        return key.substr(arch.size() + 1);
    }
    return {};
}

} // namespace

bool parseGgufStream(std::istream &in, GgufFileSummary &out, std::string *error) {
    out = GgufFileSummary{};

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!readPod(in, magic) || !readPod(in, version) ||
        !readPod(in, n_tensors) || !readPod(in, n_kv)) {
        if (error) {
            *error = "failed to read GGUF header";
        }
        return false;
    }
    if (magic != kGgufMagic || (version != 2 && version != 3)) {
        if (error) {
            *error = "invalid GGUF magic or unsupported version";
        }
        return false;
    }
    if (n_tensors > 100000 || n_kv > 100000) {
        if (error) {
            *error = "implausible GGUF entry count";
        }
        return false;
    }

    out.config.gguf_version = version;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!readString(in, key) || !readPod(in, vtype)) {
            if (error) {
                *error = "truncated GGUF KV entry";
            }
            return false;
        }

        bool consumed = false;
        if (key == "general.architecture" &&
            vtype == static_cast<uint32_t>(GgufValType::String)) {
            consumed = readString(in, out.config.architecture);
        } else if (key == "general.name" &&
                   vtype == static_cast<uint32_t>(GgufValType::String)) {
            consumed = readString(in, out.config.model_name);
        } else if (key == "general.alignment") {
            uint32_t align = 32;
            if (readUintValue(in, vtype, align)) {
                out.config.alignment = align > 0 ? align : 32;
                consumed = true;
            }
        } else if (key == "tokenizer.ggml.bos_token_id") {
            consumed = readUintValue(in, vtype, out.config.bos_token_id);
        } else if (key == "tokenizer.ggml.eos_token_id") {
            consumed = readUintValue(in, vtype, out.config.eos_token_id);
        } else {
            const std::string_view arch =
                out.config.architecture.empty() ? std::string_view("hunyuan-dense")
                                                : std::string_view(out.config.architecture);
            const std::string_view sub = suffixAfterDot(key, arch);
            if (sub == "block_count") {
                consumed = readUintValue(in, vtype, out.config.block_count);
            } else if (sub == "context_length") {
                consumed = readUintValue(in, vtype, out.config.context_length);
            } else if (sub == "embedding_length") {
                consumed = readUintValue(in, vtype, out.config.embedding_length);
            } else if (sub == "feed_forward_length") {
                consumed = readUintValue(in, vtype, out.config.feed_forward_length);
            } else if (sub == "attention.head_count") {
                consumed = readUintValue(in, vtype, out.config.head_count);
            } else if (sub == "attention.head_count_kv") {
                consumed = readUintValue(in, vtype, out.config.head_count_kv);
            } else if (sub == "attention.key_length") {
                consumed = readUintValue(in, vtype, out.config.key_length);
            } else if (sub == "attention.value_length") {
                consumed = readUintValue(in, vtype, out.config.value_length);
            } else if (sub == "rope.freq_base") {
                consumed = readFloatValue(in, vtype, out.config.rope_freq_base);
            } else if (sub == "attention.layer_norm_rms_epsilon") {
                consumed = readFloatValue(in, vtype, out.config.rms_norm_eps);
            } else {
                consumed = skipValue(in, vtype);
            }
        }

        if (!consumed) {
            if (error) {
                *error = "failed to decode GGUF KV key: " + key;
            }
            return false;
        }
    }

    out.tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo t;
        uint32_t ndims = 0;
        if (!readString(in, t.name) || !readPod(in, ndims) || ndims > 4) {
            if (error) {
                *error = "invalid GGUF tensor header";
            }
            return false;
        }
        t.dims.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            if (!readPod(in, t.dims[d])) {
                if (error) {
                    *error = "truncated GGUF tensor dimensions";
                }
                return false;
            }
        }
        if (!readPod(in, t.ggml_type) || !readPod(in, t.offset)) {
            if (error) {
                *error = "truncated GGUF tensor metadata";
            }
            return false;
        }
        out.tensors.push_back(std::move(t));
    }

    const std::streampos pos = in.tellg();
    if (pos < 0) {
        if (error) {
            *error = "failed to determine GGUF data offset";
        }
        return false;
    }
    const uint64_t raw_pos = static_cast<uint64_t>(pos);
    const uint64_t align = std::max<uint64_t>(1, out.config.alignment);
    out.data_section_offset = ((raw_pos + align - 1) / align) * align;
    return true;
}

bool parseGgufFromMemory(const void *data, size_t size, GgufFileSummary &out, std::string *error) {
    if (!data || size == 0) {
        if (error) {
            *error = "empty GGUF memory buffer";
        }
        return false;
    }
    struct MemBuf : std::streambuf {
        MemBuf(const char *beg, size_t len) {
            char *p = const_cast<char *>(beg);
            setg(p, p, p + len);
        }
        pos_type seekoff(off_type off,
                         std::ios_base::seekdir way,
                         std::ios_base::openmode which) override {
            if (!(which & std::ios_base::in)) return pos_type(off_type(-1));
            char *next = nullptr;
            if (way == std::ios_base::beg) next = eback() + off;
            else if (way == std::ios_base::cur) next = gptr() + off;
            else if (way == std::ios_base::end) next = egptr() + off;
            if (next < eback() || next > egptr()) return pos_type(off_type(-1));
            setg(eback(), next, egptr());
            return pos_type(next - eback());
        }
        pos_type seekpos(pos_type sp, std::ios_base::openmode which) override {
            return seekoff(off_type(sp), std::ios_base::beg, which);
        }
    };
    MemBuf buf(static_cast<const char *>(data), size);
    std::istream in(&buf);
    return parseGgufStream(in, out, error);
}

bool loadGgufSummary(const std::string &path, GgufFileSummary &out, std::string *error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error) {
            *error = "unable to open GGUF file: " + path;
        }
        return false;
    }
    return parseGgufStream(in, out, error);
}

} // namespace shadowbar::hy_engine
