// g2m_server.cpp: Thin multi-architecture OpenAI inference server launcher.
// Dispatches to concrete model backends (DSV4.1 in apps/g2m_server_dsv41.cpp; Mistral5 in Stage M1).
#include "g2m_server_internal.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

namespace g2m {
int run_mistral5_server(ServerArgs& args);
}  // namespace g2m

namespace {

bool is_g2w_mistral5_file(const std::filesystem::path& p) noexcept {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec)) return false;
    std::ifstream f(p, std::ios::binary);
    char magic[8]{};
    if (!f.read(magic, sizeof(magic))) return false;
    return std::memcmp(magic, "G2EW0001", 8) == 0;
}

}  // namespace

int main(int argc, char** argv) {
    g2m::ServerArgs args;
    int parse_rc = 0;
    if (!g2m::parse_server_args(argc, argv, args, parse_rc)) {
        return parse_rc;
    }
    std::string arch = args.arch;
    if (arch == "auto") {
        namespace fs = std::filesystem;
        std::error_code ec;
        bool is_m5 = false;
        if (!args.ckpt_dir.empty() && fs::exists(fs::path(args.ckpt_dir) / "tekken.json", ec) &&
            (fs::exists(fs::path(args.ckpt_dir) / "params.json", ec) ||
             !fs::exists(fs::path(args.ckpt_dir) / "tokenizer.json", ec))) {
            is_m5 = true;
        }
        if (!is_m5 && !args.weight_dir.empty()) {
            const fs::path wp(args.weight_dir);
            if (is_g2w_mistral5_file(wp) ||
                is_g2w_mistral5_file(wp / "mistral5_nano_mxfp4.g2w")) {
                is_m5 = true;
            } else if (wp.extension() == ".g2w" &&
                       fs::exists(wp.parent_path() / "tekken.json", ec)) {
                is_m5 = true;
            } else if (fs::is_directory(wp, ec) &&
                       fs::exists(wp / "tekken.json", ec) &&
                       !fs::exists(wp / "tokenizer.json", ec)) {
                is_m5 = true;
            }
        }
        arch = is_m5 ? "mistral5" : "dsv41";
        std::printf("[g2m_server] --arch auto resolved to '%s'\n", arch.c_str());
    }
    if (arch == "dsv41") {
        return g2m::srv_detail::run_dsv41_server(args);
    }
    if (arch == "mistral5") {
        return g2m::run_mistral5_server(args);
    }
    std::fprintf(stderr, "FATAL: unknown --arch '%s'\n", arch.c_str());
    return 2;
}
