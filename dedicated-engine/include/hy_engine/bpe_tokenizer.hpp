#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace shadowbar::hy_engine {

/// Self-contained GPT-2 byte-level BPE tokenizer loaded directly from a GGUF file,
/// supporting `hunyuan-dense` pre-tokenization and `<｜hy_*｜>` control tokens.
class GgufBpeTokenizer {
public:
    bool loadFromGguf(const std::string &path, std::string *error = nullptr);
    bool loadFromFd(int fd, std::string *error = nullptr);
    bool loadFromMemory(const void *data, size_t size, std::string *error = nullptr);

    bool isLoaded() const { return !id_to_token_.empty(); }
    size_t vocabSize() const { return id_to_token_.size(); }

    int32_t bosId() const { return bos_id_; }
    int32_t eosId() const { return eos_id_; }
    int32_t padId() const { return pad_id_; }

    /// Encodes text (recognizing special tokens when `parse_special` is true).
    std::vector<int32_t> encode(std::string_view text, bool parse_special = true) const;

    /// Formats OpenAI-style chat messages using Hunyuan-Dense's chat template and encodes.
    std::vector<int32_t> encodeChatPrompt(
        const std::vector<std::pair<std::string, std::string>> &messages,
        bool add_generation_prompt = true) const;

    /// Decodes a token sequence back to UTF-8 (skipping control tokens by default).
    std::string decode(const std::vector<int32_t> &tokens, bool skip_special = true) const;

    /// Decodes a single token piece to UTF-8 (returns empty for control tokens if `skip_special`).
    std::string decodePiece(int32_t token_id, bool skip_special = true) const;

private:
    bool loadFromStream(std::istream &in, std::string *error);
    std::vector<std::string> bpeSplitWord(std::string_view piece) const;

    int32_t bos_id_ = 120000;
    int32_t eos_id_ = 120020;
    int32_t pad_id_ = 120002;

    std::vector<std::string> id_to_token_;
    std::vector<uint8_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, uint32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_desc_;
};

} // namespace shadowbar::hy_engine
