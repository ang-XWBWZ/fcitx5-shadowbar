#pragma once

#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace shadowbar::hy_engine {

struct TranslationCacheStats {
    size_t entries = 0;
    unsigned long long hits = 0;
    unsigned long long misses = 0;
    unsigned long long stores = 0;
    unsigned long long evictions = 0;
};

struct CachedTranslation {
    std::string output;
    int prompt_tokens = 0;
    int completion_tokens = 0;
};

/// Stable, low-overhead dedup key over chat messages (role+content). FNV-1a 64 -> 16 hex chars.
std::string makeTranslationCacheKey(const std::vector<std::pair<std::string, std::string>> &messages);

/// In-memory LRU + TTL translation result cache with optional JSONL persistence.
/// Keyed by a hash of the normalized request; identical concurrent requests are deduped
/// by the caller (single-flight), and repeated stores of a live key are collapsed.
class TranslationCache {
public:
    void configure(bool enabled, long ttl_sec, size_t max_entries, bool persist, const std::string &dir);
    bool enabled() const { return enabled_; }
    bool lookup(const std::string &key, CachedTranslation &out);
    void store(const std::string &key, const std::string &src_preview, const CachedTranslation &v);
    TranslationCacheStats stats() const;
    void clear();

private:
    struct Entry {
        CachedTranslation v;
        long long created_ms = 0;
    };
    using List = std::list<std::pair<std::string, Entry>>;

    void loadFromDiskLocked();
    void appendToDiskLocked(const std::string &key, const std::string &src_preview, const Entry &e);
    void evictLocked();

    bool enabled_ = false;
    long ttl_sec_ = 3600;
    size_t max_entries_ = 100000;
    bool persist_ = false;
    std::string dir_;
    std::string file_;

    mutable std::mutex mu_;
    List lru_;
    std::unordered_map<std::string, List::iterator> map_;
    TranslationCacheStats st_;
};

} // namespace shadowbar::hy_engine
