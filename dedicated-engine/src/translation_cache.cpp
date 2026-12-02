#include "hy_engine/translation_cache.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace shadowbar::hy_engine {

namespace {

long long nowMs() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

std::string preview(const std::string &s, size_t n = 160) {
    std::string r = s;
    if (r.size() > n) r.resize(n);
    for (char &c : r) { if (c == '\n' || c == '\r' || c == '\t') c = ' '; }
    return r;
}

} // namespace

std::string makeTranslationCacheKey(const std::vector<std::pair<std::string, std::string>> &messages) {
    std::string canon = "hymt-tc/v1";
    for (const auto &m : messages) {
        canon.push_back('\x1f');
        canon += m.first;
        canon.push_back('\x1e');
        canon += m.second;
    }
    uint64_t h = 1469598103934665603ULL; // FNV-1a offset basis
    for (unsigned char c : canon) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << h;
    return oss.str();
}

void TranslationCache::configure(bool enabled, long ttl_sec, size_t max_entries, bool persist,
                                 const std::string &dir) {
    std::lock_guard<std::mutex> lk(mu_);
    enabled_ = enabled;
    ttl_sec_ = ttl_sec > 0 ? ttl_sec : 3600;
    max_entries_ = max_entries > 0 ? max_entries : 1;
    persist_ = persist;
    dir_ = dir;
    file_ = dir.empty() ? std::string() : (dir + "/translations.jsonl");
    lru_.clear();
    map_.clear();
    st_ = TranslationCacheStats{};
    if (enabled_ && persist_ && !file_.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        loadFromDiskLocked();
    }
    st_.entries = map_.size();
}

void TranslationCache::loadFromDiskLocked() {
    std::ifstream in(file_);
    if (!in) return;
    std::string line;
    const long long now = nowMs();
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        try {
            auto j = nlohmann::json::parse(line);
            const std::string k = j.value("k", std::string());
            if (k.empty()) continue;
            Entry e;
            e.v.output = j.value("o", std::string());
            e.v.prompt_tokens = j.value("p", 0);
            e.v.completion_tokens = j.value("c", 0);
            e.created_ms = j.value("t", 0LL);
            long ttl = j.value("ttl", ttl_sec_);
            if (ttl <= 0) ttl = ttl_sec_;
            if (now - e.created_ms > ttl * 1000) continue; // expired
            if (map_.count(k)) continue;
            lru_.push_front({k, e});
            map_[k] = lru_.begin();
        } catch (...) {
            // ignore corrupt line
        }
    }
    while (map_.size() > max_entries_) {
        auto &back = lru_.back();
        map_.erase(back.first);
        lru_.pop_back();
    }
}

void TranslationCache::evictLocked() {
    while (map_.size() > max_entries_ && !lru_.empty()) {
        map_.erase(lru_.back().first);
        lru_.pop_back();
        ++st_.evictions;
    }
}

bool TranslationCache::lookup(const std::string &key, CachedTranslation &out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_) return false;
    auto it = map_.find(key);
    if (it == map_.end()) { ++st_.misses; return false; }
    Entry &e = it->second->second;
    if (nowMs() - e.created_ms > ttl_sec_ * 1000) {
        map_.erase(it);
        lru_.erase(it->second);
        ++st_.misses;
        return false;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    out = e.v;
    ++st_.hits;
    return true;
}

void TranslationCache::store(const std::string &key, const std::string &src_preview, const CachedTranslation &v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_) return;
    auto it = map_.find(key);
    if (it != map_.end()) {
        Entry &e = it->second->second;
        if (nowMs() - e.created_ms <= ttl_sec_ * 1000) {
            // Dedup: live entry already exists; refresh value without another disk append.
            e.v = v;
            lru_.splice(lru_.begin(), lru_, it->second);
            return;
        }
        map_.erase(it);
        lru_.erase(it->second);
    }
    Entry e;
    e.v = v;
    e.created_ms = nowMs();
    lru_.push_front({key, e});
    map_[key] = lru_.begin();
    ++st_.stores;
    evictLocked();
    if (persist_) appendToDiskLocked(key, src_preview, e);
}

void TranslationCache::appendToDiskLocked(const std::string &key, const std::string &src_preview, const Entry &e) {
    if (file_.empty() || !persist_) return;
    nlohmann::json j;
    j["k"] = key;
    j["src"] = preview(src_preview);
    j["o"] = e.v.output;
    j["p"] = e.v.prompt_tokens;
    j["c"] = e.v.completion_tokens;
    j["t"] = e.created_ms;
    j["ttl"] = ttl_sec_;
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    std::ofstream out(file_, std::ios::app);
    if (!out) return;
    out << j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << "\n";
}

TranslationCacheStats TranslationCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    TranslationCacheStats s = st_;
    s.entries = map_.size();
    return s;
}

void TranslationCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    lru_.clear();
    map_.clear();
    st_.entries = 0;
}

} // namespace shadowbar::hy_engine
