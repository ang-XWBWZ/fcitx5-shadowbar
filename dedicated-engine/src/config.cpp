#include "hy_engine/config.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace shadowbar::hy_engine {

namespace {

std::string homeDir() {
    const char *h = std::getenv("HOME");
    return h ? std::string(h) : std::string(".");
}

std::string trim(const std::string &s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

bool parseBool(const std::string &v, bool &out) {
    std::string s = trim(v);
    for (auto &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "1" || s == "true" || s == "on" || s == "yes" || s == "enable" || s == "enabled") { out = true; return true; }
    if (s == "0" || s == "false" || s == "off" || s == "no" || s == "disable" || s == "disabled") { out = false; return true; }
    return false;
}

bool parseIsa(const std::string &v, IsaLevel &out) {
    std::string s = trim(v);
    for (auto &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "auto" || s == "default") { out = IsaLevel::Auto; return true; }
    if (s == "vnni" || s == "avx512vnni" || s == "avx512_vnni") { out = IsaLevel::Vnni; return true; }
    if (s == "bw" || s == "avx512bw" || s == "avx512") { out = IsaLevel::Bw; return true; }
    if (s == "scalar" || s == "ref" || s == "fp32") { out = IsaLevel::Scalar; return true; }
    return false;
}

bool parseBackend(const std::string &v, Backend &out) {
    std::string s = trim(v);
    for (auto &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "cpu") { out = Backend::Cpu; return true; }
    if (s == "vulkan" || s == "gpu") { out = Backend::Vulkan; return true; }
    return false;
}

} // namespace

void initDefaultConfig(HyEngineConfig &cfg) {
    cfg.cache_dir = homeDir() + "/.cache/shadowbar/hy-engine-cache";
}

std::string defaultConfigPath() { return homeDir() + "/.config/shadowbar/hy-engine.conf"; }

const char *backendName(Backend b) { return b == Backend::Vulkan ? "vulkan" : "cpu"; }
const char *isaName(IsaLevel l) {
    switch (l) {
        case IsaLevel::Vnni: return "vnni";
        case IsaLevel::Bw: return "bw";
        case IsaLevel::Scalar: return "scalar";
        default: return "auto";
    }
}

bool loadConfigFile(const std::string &path, bool required, HyEngineConfig &cfg, std::string *error) {
    std::ifstream in(path);
    if (!in) {
        if (required) { if (error) *error = "failed to open config file: " + path; return false; }
        return true;
    }
    std::string line;
    while (std::getline(in, line)) {
        std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;
        size_t eq = t.find('=');
        if (eq == std::string::npos) continue;
        std::string key = trim(t.substr(0, eq));
        std::string val = trim(t.substr(eq + 1));
        if (key.empty()) continue;
        if (key == "model") cfg.model = val;
        else if (key == "host" || key == "bind") cfg.host = val;
        else if (key == "port") cfg.port = std::atoi(val.c_str());
        else if (key == "threads") cfg.threads = static_cast<size_t>(std::max(1, std::atoi(val.c_str())));
        else if (key == "ctx") cfg.ctx = static_cast<size_t>(std::max(256, std::atoi(val.c_str())));
        else if (key == "slots") cfg.slots = static_cast<size_t>(std::max(1, std::atoi(val.c_str())));
        else if (key == "backend") parseBackend(val, cfg.backend);
        else if (key == "isa") parseIsa(val, cfg.isa);
        else if (key == "idle_resident_sec" || key == "resident_sec") cfg.idle_resident_sec = std::atol(val.c_str());
        else if (key == "cache" || key == "cache_enabled") parseBool(val, cfg.cache_enabled);
        else if (key == "cache_ttl_sec" || key == "cache_ttl") cfg.cache_ttl_sec = std::atol(val.c_str());
        else if (key == "cache_max_entries" || key == "cache_max") cfg.cache_max_entries = static_cast<size_t>(std::strtoull(val.c_str(), nullptr, 10));
        else if (key == "cache_persist") parseBool(val, cfg.cache_persist);
        else if (key == "cache_dir") cfg.cache_dir = val;
    }
    return true;
}

bool applyConfigFlag(int argc, char **argv, int &i, HyEngineConfig &cfg) {
    auto next = [&](std::string &out) -> bool {
        if (i + 1 >= argc) return false;
        out = argv[++i];
        return true;
    };
    const std::string a = argv[i];
    std::string v;
    if (a == "--model" || a == "-m") { if (next(v)) cfg.model = v; return true; }
    if (a == "--host" || a == "--bind") { if (next(v)) cfg.host = v; return true; }
    if (a == "--port" || a == "-p") { if (next(v)) cfg.port = std::atoi(v.c_str()); return true; }
    if (a == "--threads" || a == "-t") { if (next(v)) cfg.threads = static_cast<size_t>(std::max(1, std::atoi(v.c_str()))); return true; }
    if (a == "--ctx") { if (next(v)) cfg.ctx = static_cast<size_t>(std::max(256, std::atoi(v.c_str()))); return true; }
    if (a == "--slots") { if (next(v)) cfg.slots = static_cast<size_t>(std::max(1, std::atoi(v.c_str()))); return true; }
    if (a == "--backend") { if (next(v)) parseBackend(v, cfg.backend); return true; }
    if (a == "--cpu") { cfg.backend = Backend::Cpu; return true; }
    if (a == "--vulkan" || a == "--gpu") { cfg.backend = Backend::Vulkan; return true; }
    if (a == "--isa") { if (next(v)) parseIsa(v, cfg.isa); return true; }
    if (a == "--idle-resident-sec" || a == "--resident-sec" || a == "--idle") { if (next(v)) cfg.idle_resident_sec = std::atol(v.c_str()); return true; }
    if (a == "--cache") { if (next(v)) parseBool(v, cfg.cache_enabled); return true; }
    if (a == "--no-cache") { cfg.cache_enabled = false; return true; }
    if (a == "--cache-ttl" || a == "--cache-ttl-sec") { if (next(v)) cfg.cache_ttl_sec = std::atol(v.c_str()); return true; }
    if (a == "--cache-max" || a == "--cache-max-entries") { if (next(v)) cfg.cache_max_entries = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10)); return true; }
    if (a == "--cache-persist") { if (next(v)) parseBool(v, cfg.cache_persist); return true; }
    if (a == "--cache-dir") { if (next(v)) cfg.cache_dir = v; return true; }
    return false;
}

std::string engineHelp(const char *argv0) {
    std::ostringstream o;
    o << "Usage: " << (argv0 ? argv0 : "shadowbar-hy-engine") << " <mode> [options]\n\n"
      << "Modes:\n"
      << "  --serve [model]             HTTP 服务 (OpenAI 兼容 /v1/chat/completions)\n"
      << "  --translate <model> <text> [max_tokens] [threads]   单条翻译\n"
      << "  --eval <model> <tokens_csv> [gen_steps] [threads]   评测\n"
      << "  --bench-concurrent <model> [conc] [max_tokens] [threads]\n"
      << "  --bench [threads]           算子微基准\n"
      << "  --inspect <model>           打印 GGUF 结构\n"
      << "  --caps | --version          打印 CPU 指令集 / 版本\n"
      << "  --npu-hetero <pdi> <insts> ... / --npu-prefill <pdi> <insts>\n\n"
      << "Options (CLI overrides config file):\n"
      << "  -h --h --help               显示本帮助\n"
      << "  --config <path>             指定配置文件 (默认 " << defaultConfigPath() << ")\n"
      << "  --model <path>              模型 .gguf\n"
      << "  --host <addr>               监听地址 (默认 127.0.0.1; 0.0.0.0=所有网卡)\n"
      << "  --port <n>                  端口 (默认 18099)\n"
      << "  --threads <n>               线程数 (默认 10)\n"
      << "  --ctx <n>                   单槽上下文 (默认 2048)\n"
      << "  --slots <n>                 并发槽位 (默认 16)\n"
      << "  --cpu | --vulkan            后端选择 (本二进制为 CPU-only; --vulkan 会提示改用 llama-server)\n"
      << "  --isa <auto|vnni|bw|scalar> 显式指定 CPU 指令集路径 (默认 auto)\n"
      << "  --idle-resident-sec <n>     空闲 n 秒后卸载模型, 下次自动重载 (0=常驻, 默认 0)\n"
      << "  --cache <on|off> | --no-cache          翻译结果缓存开关 (默认 on)\n"
      << "  --cache-ttl <sec>           缓存 TTL 秒 (默认 3600)\n"
      << "  --cache-max <n>             缓存最大条目 (默认 100000)\n"
      << "  --cache-persist <on|off>    是否落盘 (默认 on)\n"
      << "  --cache-dir <path>          落盘目录 (默认 " << (homeDir() + "/.cache/shadowbar/hy-engine-cache") << ")\n\n"
      << "Config file keys: model,host,port,threads,ctx,slots,backend,isa,idle_resident_sec,\n"
      << "                  cache,cache_ttl_sec,cache_max_entries,cache_persist,cache_dir\n";
    return o.str();
}


std::string findDefaultModel() {
    std::vector<std::string> dirs = {
        homeDir() + "/.local/share/shadowbar/models",
        "/usr/share/shadowbar/models",
        "/usr/local/share/shadowbar/models",
        homeDir() + "/models",
        homeDir(),
        "./models",
        "."
    };
    const std::vector<std::string> prefer = {
        "Hy-MT2-1.8B-2Bit.gguf", "Hy-MT2-1.8B-2bit.gguf",
        "Hy-MT2-1.8B-1.25Bit.gguf", "Hy-MT2-1.8B-1.25bit.gguf"
    };
    namespace fs = std::filesystem;
    for (const auto &d : dirs) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        for (const auto &name : prefer) {
            std::string full = d + "/" + name;
            if (fs::exists(full, ec)) return full;
        }
        std::string best;
        for (auto it = fs::directory_iterator(d, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
            if (!it->is_regular_file()) continue;
            std::string f = it->path().filename().string();
            if (f.size() < 5 || f.substr(f.size() - 5) != ".gguf") continue;
            if (f.find("Hy-MT2") != std::string::npos) return it->path().string();
            if (best.empty() && f.find("Hy-MT") != std::string::npos) best = it->path().string();
        }
        if (!best.empty()) return best;
    }
    return "";
}

bool writeDefaultConfigIfMissing(const HyEngineConfig &cfg, std::string *writtenPath) {
    const std::string path = defaultConfigPath();
    std::error_code ec;
    if (std::filesystem::exists(path, ec)) return false;
    std::filesystem::path pp(path);
    if (pp.has_parent_path()) std::filesystem::create_directories(pp.parent_path(), ec);
    std::ofstream out(path);
    if (!out) return false;
    out << "# shadowbar-hy-engine auto-generated default config" << std::endl;
    out << "model = " << cfg.model << std::endl;
    out << "host = " << cfg.host << std::endl;
    out << "port = " << cfg.port << std::endl;
    out << "threads = " << cfg.threads << std::endl;
    out << "ctx = " << cfg.ctx << std::endl;
    out << "slots = " << cfg.slots << std::endl;
    out << "backend = " << backendName(cfg.backend) << std::endl;
    out << "isa = " << isaName(cfg.isa) << std::endl;
    out << "idle_resident_sec = " << cfg.idle_resident_sec << std::endl;
    out << "cache = " << (cfg.cache_enabled ? "true" : "false") << std::endl;
    out << "cache_ttl_sec = " << cfg.cache_ttl_sec << std::endl;
    out << "cache_max_entries = " << cfg.cache_max_entries << std::endl;
    out << "cache_persist = " << (cfg.cache_persist ? "true" : "false") << std::endl;
    out << "cache_dir = " << cfg.cache_dir << std::endl;
    if (writtenPath) *writtenPath = path;
    return true;
}

} // namespace shadowbar::hy_engine
