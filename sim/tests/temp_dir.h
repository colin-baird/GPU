#pragma once

// Shared test helper: a uniquely named scratch directory under the system
// temp directory, removed with its contents on destruction
// (test_hbm_dram_engine.cpp, test_launch_state.cpp).

#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>
#include <unistd.h>

namespace gpu_sim {

class TempDir {
public:
    explicit TempDir(const std::string& tag) {
        static uint32_t serial = 0;
        path_ = std::filesystem::temp_directory_path() /
                ("gpu_sim_" + tag + "_" + std::to_string(static_cast<long>(::getpid())) + "_" +
                 std::to_string(serial++));
        std::filesystem::remove_all(path_);
        std::filesystem::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    const std::filesystem::path& path() const { return path_; }
    std::string str() const { return path_.string(); }

private:
    std::filesystem::path path_;
};

} // namespace gpu_sim
