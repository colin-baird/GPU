#pragma once

// Shared test helper: write a configuration body into a uniquely named
// temporary file and return its path (test_config.cpp, test_mem_port_link.cpp).
// The caller removes the file.

#include "catch.hpp"

#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>

namespace gpu_sim {

inline std::string write_temp_json(const std::string& body) {
    char tmpl[] = "/tmp/gpu_sim_test_config_XXXXXX";
    const int fd = mkstemp(tmpl);
    REQUIRE(fd >= 0);
    std::string path(tmpl);
    std::ofstream out(path);
    out << body;
    out.close();
    ::close(fd);
    return path;
}

} // namespace gpu_sim
