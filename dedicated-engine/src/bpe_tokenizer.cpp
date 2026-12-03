#include "hy_engine/bpe_tokenizer.hpp"
#include "hy_engine/pal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <istream>
#include <limits>
#include <streambuf>

namespace shadowbar::hy_engine {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u;

template <typename T>
bool readPod(std::istream &in, T &val) {
    return static_cast<bool>(
        in.read(reinterpret_cast<char *>(&val), static_cast<std::streamsize>(sizeof(T))));
}

bool readStr(std::istream &in, std::string &out) {
    uint64_t len = 0;
    if (!readPod(in, len) || len > 16u * 1024u * 1024u) {
        return false;
    }
    out.resize(static_cast<size_t>(len));
    return len == 0 || static_cast<bool>(in.read(out.data(), static_cast<std::streamsize>(len)));
}

size_t scalarSize(uint32_t vt) {
    switch (vt) {
    case 0:
    case 1:
    case 7:
        return 1;
    case 2:
    case 3:
        return 2;
    case 4:
    case 5:
    case 6:
        return 4;
    case 10:
    case 11:
    case 12:
        return 8;
    default:
        return 0;
    }
}

bool skipVal(std::istream &in, uint32_t vt) {
    if (const size_t sz = scalarSize(vt); sz > 0) {
        in.seekg(static_cast<std::streamoff>(sz), std::ios::cur);
        return static_cast<bool>(in);
    }
    if (vt == 8) {
        std::string tmp;
        return readStr(in, tmp);
    }
    if (vt == 9) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!readPod(in, et) || !readPod(in, cnt)) {
            return false;
        }
        if (const size_t esz = scalarSize(et); esz > 0) {
            in.seekg(static_cast<std::streamoff>(cnt * esz), std::ios::cur);
            return static_cast<bool>(in);
        }
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skipVal(in, et)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

std::string encodeUtf8Cp(uint32_t cp) {
    std::string s;
    if (cp <= 0x7Fu) {
        s.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
}

uint32_t decodeUtf8At(std::string_view s, size_t pos, size_t &next) {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        next = pos + 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        next = pos + 2;
        return ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        next = pos + 3;
        return ((b0 & 0x0Fu) << 12) |
               ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
               (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        next = pos + 4;
        return ((b0 & 0x07u) << 18) |
               ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
               ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
               (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
    }
    next = pos + 1;
    return b0;
}

struct ByteUnicodeTables {
    std::array<std::string, 256> b2u;
    std::unordered_map<uint32_t, uint8_t> u2b;

    ByteUnicodeTables() {
        auto direct = [](uint32_t b) {
            return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        };
        uint32_t extra = 256;
        for (uint32_t b = 0; b < 256; ++b) {
            const uint32_t cp = direct(b) ? b : extra++;
            b2u[b] = encodeUtf8Cp(cp);
            u2b[cp] = static_cast<uint8_t>(b);
        }
    }
};

const ByteUnicodeTables &byteTables() {
    static const ByteUnicodeTables tables;
    return tables;
}

bool isDigitCp(uint32_t cp) {
    return cp >= '0' && cp <= '9';
}

bool isCjkKanaCp(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FFFu) ||
           (cp >= 0x3040u && cp <= 0x309Fu) ||
           (cp >= 0x30A0u && cp <= 0x30FFu);
}

bool isAsciiPunctOrSym(uint32_t cp) {
    return (cp >= 0x21u && cp <= 0x2Fu) ||
           (cp >= 0x3Au && cp <= 0x40u) ||
           (cp >= 0x5Bu && cp <= 0x60u) ||
           (cp >= 0x7Bu && cp <= 0x7Eu);
}

bool isUnicodePunctOrSym(uint32_t cp) {
    return isAsciiPunctOrSym(cp) ||
           (cp >= 0x2000u && cp <= 0x206Fu) ||
           (cp >= 0x3000u && cp <= 0x303Fu) ||
           (cp >= 0xFF01u && cp <= 0xFF65u);
}

bool isWhitespaceCp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v';
}

bool isAsciiLetterCp(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

bool isGeneralLetterCp(uint32_t cp) {
    if (isAsciiLetterCp(cp)) {
        return true;
    }
    if (cp >= 0xC0u && !isCjkKanaCp(cp) && !isUnicodePunctOrSym(cp) && !isWhitespaceCp(cp)) {
        return true;
    }
    return false;
}

// Pre-tokenizer approximating `LLAMA_VOCAB_PRE_TYPE_HUNYUAN_DENSE` chunks.
std::vector<std::string_view> preTokenizeHunyuan(std::string_view text) {
    std::vector<std::string_view> chunks;
    size_t i = 0;
    while (i < text.size()) {
        size_t n1 = i;
        const uint32_t cp = decodeUtf8At(text, i, n1);

        // 1. \p{N}{1,3}
        if (isDigitCp(cp)) {
            size_t end = n1;
            int cnt = 1;
            while (end < text.size() && cnt < 3) {
                size_t nxt = end;
                if (!isDigitCp(decodeUtf8At(text, end, nxt))) break;
                end = nxt;
                ++cnt;
            }
            chunks.push_back(text.substr(i, end - i));
            i = end;
            continue;
        }

        // 2. [一-龥぀-ゟ゠-ヿ]+
        if (isCjkKanaCp(cp)) {
            size_t end = n1;
            while (end < text.size()) {
                size_t nxt = end;
                if (!isCjkKanaCp(decodeUtf8At(text, end, nxt))) break;
                end = nxt;
            }
            chunks.push_back(text.substr(i, end - i));
            i = end;
            continue;
        }

        // 3a. [punct][A-Za-z]+
        if (isAsciiPunctOrSym(cp) && n1 < text.size()) {
            size_t n2 = n1;
            if (isAsciiLetterCp(decodeUtf8At(text, n1, n2))) {
                size_t end = n2;
                while (end < text.size()) {
                    size_t nxt = end;
                    if (!isAsciiLetterCp(decodeUtf8At(text, end, nxt))) break;
                    end = nxt;
                }
                chunks.push_back(text.substr(i, end - i));
                i = end;
                continue;
            }
        }

        // 3b. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}]+ (e.g. " world" or "world")
        if (isGeneralLetterCp(cp)) {
            size_t end = n1;
            while (end < text.size()) {
                size_t nxt = end;
                if (!isGeneralLetterCp(decodeUtf8At(text, end, nxt))) break;
                end = nxt;
            }
            chunks.push_back(text.substr(i, end - i));
            i = end;
            continue;
        }

        if (cp != '\r' && cp != '\n' && !isUnicodePunctOrSym(cp) && !isDigitCp(cp) &&
            n1 < text.size()) {
            size_t n2 = n1;
            const uint32_t cp2 = decodeUtf8At(text, n1, n2);
            if (isGeneralLetterCp(cp2)) {
                size_t end = n2;
                while (end < text.size()) {
                    size_t nxt = end;
                    if (!isGeneralLetterCp(decodeUtf8At(text, end, nxt))) break;
                    end = nxt;
                }
                chunks.push_back(text.substr(i, end - i));
                i = end;
                continue;
            }
        }

        // 3c. ?[\p{P}\p{S}]+[\r\n]*
        if (isUnicodePunctOrSym(cp) || (cp == ' ' && n1 < text.size())) {
            size_t p_start = (cp == ' ') ? n1 : i;
            size_t n2 = p_start;
            const uint32_t cp_p = decodeUtf8At(text, p_start, n2);
            if (isUnicodePunctOrSym(cp_p)) {
                size_t end = n2;
                while (end < text.size()) {
                    size_t nxt = end;
                    if (!isUnicodePunctOrSym(decodeUtf8At(text, end, nxt))) break;
                    end = nxt;
                }
                while (end < text.size() && (text[end] == '\r' || text[end] == '\n')) {
                    ++end;
                }
                chunks.push_back(text.substr(i, end - i));
                i = end;
                continue;
            }
        }

        // 3d. Whitespace / newlines
        if (isWhitespaceCp(cp)) {
            size_t end = n1;
            while (end < text.size() && isWhitespaceCp(static_cast<uint8_t>(text[end]))) {
                if (text[end] == '\n' || text[end] == '\r') {
                    ++end;
                    while (end < text.size() &&
                           (text[end] == '\n' || text[end] == '\r')) {
                        ++end;
                    }
                    break;
                }
                ++end;
            }
            chunks.push_back(text.substr(i, end - i));
            i = end;
            continue;
        }

        chunks.push_back(text.substr(i, n1 - i));
        i = n1;
    }
    return chunks;
}

} // namespace

bool GgufBpeTokenizer::loadFromGguf(const std::string &path, std::string *error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error) *error = "cannot open GGUF for tokenizer: " + path;
        return false;
    }
    return loadFromStream(in, error);
}

bool GgufBpeTokenizer::loadFromFd(int fd, std::string *error) {
    pal::MappedFile mf;
    if (!mf.openFromFd(fd, error)) {
        return false;
    }
    return loadFromMemory(mf.data(), mf.size(), error);
}

bool GgufBpeTokenizer::loadFromMemory(const void *data, size_t size, std::string *error) {
    if (!data || size == 0) {
        if (error) *error = "empty memory buffer for tokenizer";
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
    return loadFromStream(in, error);
}

bool GgufBpeTokenizer::loadFromStream(std::istream &in, std::string *error) {
    id_to_token_.clear();
    token_types_.clear();
    token_to_id_.clear();
    merge_ranks_.clear();
    special_tokens_desc_.clear();

    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!readPod(in, magic) || !readPod(in, version) ||
        !readPod(in, n_tensors) || !readPod(in, n_kv) || magic != kGgufMagic) {
        if (error) *error = "invalid GGUF header";
        return false;
    }

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!readStr(in, key) || !readPod(in, vt)) {
            if (error) *error = "truncated GGUF KV";
            return false;
        }

        if (key == "tokenizer.ggml.bos_token_id" && vt == 4) {
            uint32_t v = 0;
            if (!readPod(in, v)) return false;
            bos_id_ = static_cast<int32_t>(v);
        } else if (key == "tokenizer.ggml.eos_token_id" && vt == 4) {
            uint32_t v = 0;
            if (!readPod(in, v)) return false;
            eos_id_ = static_cast<int32_t>(v);
        } else if (key == "tokenizer.ggml.padding_token_id" && vt == 4) {
            uint32_t v = 0;
            if (!readPod(in, v)) return false;
            pad_id_ = static_cast<int32_t>(v);
        } else if (key == "tokenizer.ggml.tokens" && vt == 9) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!readPod(in, et) || !readPod(in, cnt) || et != 8) return false;
            id_to_token_.resize(static_cast<size_t>(cnt));
            token_to_id_.reserve(static_cast<size_t>(cnt));
            for (uint64_t k = 0; k < cnt; ++k) {
                if (!readStr(in, id_to_token_[k])) return false;
                token_to_id_.emplace(id_to_token_[k], static_cast<int32_t>(k));
            }
        } else if (key == "tokenizer.ggml.token_type" && vt == 9) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!readPod(in, et) || !readPod(in, cnt) || et != 5) return false;
            token_types_.resize(static_cast<size_t>(cnt));
            for (uint64_t k = 0; k < cnt; ++k) {
                int32_t tt = 1;
                if (!readPod(in, tt)) return false;
                token_types_[k] = static_cast<uint8_t>(tt & 0xFF);
            }
        } else if (key == "tokenizer.ggml.merges" && vt == 9) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!readPod(in, et) || !readPod(in, cnt) || et != 8) return false;
            merge_ranks_.reserve(static_cast<size_t>(cnt));
            for (uint64_t k = 0; k < cnt; ++k) {
                std::string m;
                if (!readStr(in, m)) return false;
                merge_ranks_.emplace(std::move(m), static_cast<uint32_t>(k));
            }
        } else {
            if (!skipVal(in, vt)) return false;
        }
    }

    if (id_to_token_.empty()) {
        if (error) *error = "tokenizer.ggml.tokens missing from GGUF";
        return false;
    }

    for (size_t id = 0; id < id_to_token_.size(); ++id) {
        const bool is_ctrl =
            (id < token_types_.size() && token_types_[id] == 3) ||
            (id_to_token_[id].rfind("<｜hy_", 0) == 0);
        if (is_ctrl && !id_to_token_[id].empty()) {
            special_tokens_desc_.emplace_back(id_to_token_[id], static_cast<int32_t>(id));
        }
    }
    std::sort(special_tokens_desc_.begin(), special_tokens_desc_.end(),
              [](const auto &a, const auto &b) {
                  return a.first.size() > b.first.size();
              });
    return true;
}

std::vector<std::string> GgufBpeTokenizer::bpeSplitWord(std::string_view piece) const {
    const auto &bt = byteTables();
    std::vector<std::string> symbols;
    symbols.reserve(piece.size());
    for (unsigned char c : piece) {
        symbols.push_back(bt.b2u[c]);
    }
    if (symbols.size() <= 1) {
        return symbols;
    }

    while (symbols.size() > 1) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t best_idx = symbols.size();
        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            std::string key;
            key.reserve(symbols[i].size() + 1 + symbols[i + 1].size());
            key.append(symbols[i]);
            key.push_back(' ');
            key.append(symbols[i + 1]);
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == symbols.size()) {
            break;
        }
        symbols[best_idx] += symbols[best_idx + 1];
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }
    return symbols;
}

std::vector<int32_t> GgufBpeTokenizer::encode(std::string_view text,
                                              bool parse_special) const {
    std::vector<int32_t> out;
    auto encode_plain = [&](std::string_view sub) {
        for (std::string_view chunk : preTokenizeHunyuan(sub)) {
            for (const std::string &tok_str : bpeSplitWord(chunk)) {
                auto it = token_to_id_.find(tok_str);
                if (it != token_to_id_.end()) {
                    out.push_back(it->second);
                } else {
                    // Byte fallback one byte at a time
                    const auto &bt = byteTables();
                    for (unsigned char c : chunk) {
                        auto bi = token_to_id_.find(bt.b2u[c]);
                        if (bi != token_to_id_.end()) {
                            out.push_back(bi->second);
                        }
                    }
                    break;
                }
            }
        }
    };

    if (!parse_special || special_tokens_desc_.empty()) {
        encode_plain(text);
        return out;
    }

    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        int32_t matched_id = -1;
        size_t matched_len = 0;
        if (text[pos] == '<') {
            for (const auto &[sp, sid] : special_tokens_desc_) {
                if (pos + sp.size() <= text.size() &&
                    text.substr(pos, sp.size()) == sp) {
                    matched_id = sid;
                    matched_len = sp.size();
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            if (pos > plain_start) {
                encode_plain(text.substr(plain_start, pos - plain_start));
            }
            out.push_back(matched_id);
            pos += matched_len;
            plain_start = pos;
        } else {
            ++pos;
        }
    }
    if (plain_start < text.size()) {
        encode_plain(text.substr(plain_start));
    }
    return out;
}

std::vector<int32_t> GgufBpeTokenizer::encodeChatPrompt(
    const std::vector<std::pair<std::string, std::string>> &messages,
    bool add_generation_prompt) const {
    std::string rendered;
    size_t start_idx = 0;
    if (!messages.empty() && messages[0].first == "system") {
        rendered += "<｜hy_begin▁of▁sentence｜>";
        rendered += messages[0].second;
        rendered += "<｜hy_place▁holder▁no▁3｜>";
        start_idx = 1;
    } else {
        rendered += "<｜hy_begin▁of▁sentence｜>";
    }
    for (size_t i = start_idx; i < messages.size(); ++i) {
        if (messages[i].first == "user") {
            rendered += "<｜hy_User｜>";
            rendered += messages[i].second;
        } else if (messages[i].first == "assistant") {
            rendered += "<｜hy_Assistant｜>";
            rendered += messages[i].second;
            rendered += "<｜hy_place▁holder▁no▁2｜>";
        }
    }
    rendered += add_generation_prompt ? "<｜hy_Assistant｜>" : "<｜hy_place▁holder▁no▁8｜>";
    return encode(rendered, true);
}

std::string GgufBpeTokenizer::decodePiece(int32_t token_id, bool skip_special) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= id_to_token_.size()) {
        return {};
    }
    const size_t idx = static_cast<size_t>(token_id);
    const bool is_ctrl =
        (idx < token_types_.size() && token_types_[idx] == 3) ||
        (id_to_token_[idx].rfind("<｜hy_", 0) == 0);
    if (skip_special && is_ctrl) {
        return {};
    }
    const std::string &tok = id_to_token_[idx];
    if (is_ctrl) {
        return tok;
    }

    const auto &u2b = byteTables().u2b;
    std::string bytes_out;
    bytes_out.reserve(tok.size());
    size_t p = 0;
    while (p < tok.size()) {
        size_t nxt = p;
        const uint32_t cp = decodeUtf8At(tok, p, nxt);
        auto it = u2b.find(cp);
        if (it != u2b.end()) {
            bytes_out.push_back(static_cast<char>(it->second));
        } else {
            bytes_out.append(tok.substr(p, nxt - p));
        }
        p = nxt;
    }
    return bytes_out;
}

std::string GgufBpeTokenizer::decode(const std::vector<int32_t> &tokens,
                                     bool skip_special) const {
    std::string out;
    for (int32_t id : tokens) {
        out += decodePiece(id, skip_special);
    }
    return out;
}

} // namespace shadowbar::hy_engine
