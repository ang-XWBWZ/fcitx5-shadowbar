#pragma once

#include "hy_engine/cpu_caps.hpp"

#include <cstddef>
#include <string>

namespace shadowbar::hy_engine {

enum class Backend { Auto, Cpu, Npu, Vulkan };

/// Runtime configuration for the dedicated engine (from config file + CLI).
struct HyEngineConfig {
    std::string model;

    std::string host = "127.0.0.1";
    int port = 18099;
    size_t threads = 10;
    size_t ctx = 2048;
    size_t slots = 16;

    Backend backend = Backend::Auto;
    IsaLevel isa = IsaLevel::Auto;

    // NPU + CPU heterogeneous prefill/batch configuration (`Backend::Auto` / `Backend::Npu`).
    std::string npu_pdi;
    std::string npu_insts;
    std::string npu_device = "/dev/accel/accel0";
    size_t npu_mlp_slices = 4;
    size_t npu_down_chunks = 2;
    bool npu_attn = true;

    /// 0 = keep model resident forever; >0 = unload after N idle seconds, auto-reload on next request.
    long idle_resident_sec = 0;

    bool cache_enabled = true;
    long cache_ttl_sec = 3600;         // default TTL (seconds)
    size_t cache_max_entries = 100000;
    bool cache_persist = true;         // append results to disk for later analytics
    std::string cache_dir;             // default ~/.cache/shadowbar/hy-engine-cache
};

/// Fills default derived fields (cache dir etc.).
void initDefaultConfig(HyEngineConfig &cfg);

/// Default config file path: ~/.config/shadowbar/hy-engine.conf
std::string defaultConfigPath();

/// Searches standard model dirs for a usable .gguf (prefers Hy-MT2-1.8B-2Bit).
std::string findDefaultModel();

/// Searches standard NPU firmware dirs for prebuilt `kernel.pdi` and `insts.bin`.
bool findDefaultNpuArtifacts(std::string &pdi_out,
                             std::string &insts_out,
                             const char *argv0 = nullptr);

/// If the default config file does not exist, writes one from cfg. Returns true if written.
bool writeDefaultConfigIfMissing(const HyEngineConfig &cfg, std::string *writtenPath = nullptr);

/// Parses a key=value config file (comments with '#'). Returns false on hard error.
/// A missing file at the default path is not an error (returns true, cfg unchanged).
bool loadConfigFile(const std::string &path, bool required, HyEngineConfig &cfg, std::string *error);

/// Tries to consume one config/CLI flag at argv[i]. If matched, advances i (for
/// flags that take a value) and returns true.
bool applyConfigFlag(int argc, char **argv, int &i, HyEngineConfig &cfg);

const char *backendName(Backend b);
const char *isaName(IsaLevel l);

/// Full help text (-h / --h / --help).
std::string engineHelp(const char *argv0);

} // namespace shadowbar::hy_engine
