// Fault-contract coverage: end-to-end runner exit-code taxonomy +
// timing-path PANIC diagnostic line (spec §4.8.4 point 7). Written
// ADVERSARIALLY against the spec text and the shared constants in
// runner/include/runner/exit_codes.h.
//
// The contract text under test (§4.8.4 point 7): "Distinct runner exit codes —
// 0 = DONE (clean), 2 = panic, 3 = timeout/hang, 4 = load/config error ...
// Both backends emit the same `PANIC: warp= pc=0x… cause=0x…` diagnostic line
// to stderr via one shared helper ..."
//
// This spawns the ACTUAL runner binary (gpu_sim, passed in as RUNNER_BIN via a
// CMake $<TARGET_FILE:...> generator expression) against tiny raw-binary
// kernels this harness generates at run time — the raw-binary loader takes a
// flat sequence of 32-bit LE instruction words (elf_loader.cpp is_elf()
// dispatch), so no RISC-V cross-compiler is needed. It checks the process exit
// code AND, for the panic cases, the `PANIC:` line on stderr in BOTH the
// timing (default) and --functional-only backends.
//
// The harness returns 0 iff every assertion holds; its own nonzero code is not
// part of the runner taxonomy it verifies.

#include "runner/exit_codes.h"
#include "gpu_sim/isa.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

using namespace gpu_sim;

namespace {

// ---- instruction encoders (mirror the sim/tests encoders) ------------------
uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t f3, uint32_t rd, uint32_t op) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) |
           (rd << 7) | op;
}
uint32_t j_type(int32_t imm, uint32_t rd, uint32_t op) {
    uint32_t b20 = (imm >> 20) & 1, b10_1 = (imm >> 1) & 0x3FF;
    uint32_t b11 = (imm >> 11) & 1, b19_12 = (imm >> 12) & 0xFF;
    return (b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | (rd << 7) | op;
}
uint32_t ADDI(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I);
}
uint32_t ECALL() { return i_type(0, 0, 0, 0, isa::OP_SYSTEM); }
uint32_t EBREAK() { return i_type(1, 0, 0, 0, isa::OP_SYSTEM); }
uint32_t JAL(uint32_t rd, int32_t off) { return j_type(off, rd, isa::OP_JAL); }

// Diagnostic codes for THIS harness (not the runner taxonomy).
constexpr int kPass = 0;
constexpr int kFail = 1;

int g_failures = 0;

std::string temp_path(const std::string& stem) {
    std::string dir = "/tmp";
    if (const char* t = std::getenv("TMPDIR")) dir = t;
    return dir + "/exit_code_taxonomy_" + std::to_string(::getpid()) + "_" + stem;
}

void write_raw_binary(const std::string& path, const std::vector<uint32_t>& words) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    for (uint32_t w : words) {
        // little-endian 32-bit word
        char b[4] = {static_cast<char>(w & 0xFF), static_cast<char>((w >> 8) & 0xFF),
                     static_cast<char>((w >> 16) & 0xFF), static_cast<char>((w >> 24) & 0xFF)};
        f.write(b, 4);
    }
}

struct RunResult {
    int exit_code = -1;
    std::string stderr_text;
};

// Spawn RUNNER_BIN with `args`, redirecting stdout to /dev/null and stderr to a
// temp file; return the exit code and captured stderr.
RunResult run_runner(const std::string& args, const std::string& tag) {
    const std::string err_path = temp_path(tag + ".stderr");
    const std::string cmd =
        std::string(RUNNER_BIN) + " " + args + " >/dev/null 2>" + err_path;
    const int raw = std::system(cmd.c_str());
    RunResult r;
    if (raw != -1 && WIFEXITED(raw)) {
        r.exit_code = WEXITSTATUS(raw);
    } else {
        r.exit_code = -1;
    }
    std::ifstream ef(err_path);
    r.stderr_text.assign((std::istreambuf_iterator<char>(ef)),
                         std::istreambuf_iterator<char>());
    std::remove(err_path.c_str());
    return r;
}

void expect_code(const std::string& what, int got, int want) {
    if (got != want) {
        std::cerr << "FAIL [" << what << "]: exit code " << got << " != expected "
                  << want << "\n";
        ++g_failures;
    } else {
        std::cout << "  ok [" << what << "]: exit code " << got << "\n";
    }
}

void expect_contains(const std::string& what, const std::string& haystack,
                     const std::string& needle) {
    if (haystack.find(needle) == std::string::npos) {
        std::cerr << "FAIL [" << what << "]: stderr does not contain \"" << needle
                  << "\"\n---stderr---\n" << haystack << "\n------------\n";
        ++g_failures;
    } else {
        std::cout << "  ok [" << what << "]: stderr contains \"" << needle << "\"\n";
    }
}

}  // namespace

int main() {
    // (a) Clean exit: a single ECALL retires the warp -> STATUS.DONE -> code 0.
    {
        const std::string bin = temp_path("clean.bin");
        write_raw_binary(bin, {ECALL()});
        RunResult r = run_runner(bin + " --num-warps=1", "clean");
        expect_code("clean/timing", r.exit_code, runner_exit::CLEAN);  // 0
        std::remove(bin.c_str());
    }

    // (b) Panic: ADDI x31,0xAB ; EBREAK -> code 2 AND the PANIC diagnostic line
    // with cause=0xab, in BOTH backends.
    {
        const std::string bin = temp_path("panic.bin");
        write_raw_binary(bin, {ADDI(31, 0, 0xAB), EBREAK()});

        RunResult timing = run_runner(bin + " --num-warps=1", "panic_timing");
        expect_code("panic/timing", timing.exit_code, runner_exit::PANIC);  // 2
        expect_contains("panic/timing PANIC line", timing.stderr_text, "PANIC: warp=0");
        expect_contains("panic/timing cause", timing.stderr_text, "cause=0xab");

        RunResult func =
            run_runner(bin + " --num-warps=1 --functional-only", "panic_func");
        expect_code("panic/functional", func.exit_code, runner_exit::PANIC);  // 2
        expect_contains("panic/functional PANIC line", func.stderr_text, "PANIC: warp=0");
        expect_contains("panic/functional cause", func.stderr_text, "cause=0xab");

        std::remove(bin.c_str());
    }

    // (c) Timeout/hang: JAL x0,0 is an infinite self-loop; --max-cycles caps it
    // with the warp still active -> code 3.
    {
        const std::string bin = temp_path("hang.bin");
        write_raw_binary(bin, {JAL(0, 0)});
        RunResult r = run_runner(bin + " --num-warps=1 --max-cycles=50", "hang");
        expect_code("timeout/timing", r.exit_code, runner_exit::TIMEOUT);  // 3
        std::remove(bin.c_str());
    }

    // (d) Load/config error: a nonexistent program file -> code 4.
    {
        const std::string missing = temp_path("does_not_exist.bin");
        std::remove(missing.c_str());  // ensure absent
        RunResult r = run_runner(missing, "missing");
        expect_code("load-error/missing-file", r.exit_code, runner_exit::LOAD_CONFIG);  // 4
    }

    // (e) A malformed number exits 4 whether a config field or a runner flag carries it.
    {
        const std::string bin = temp_path("numeric.bin");
        const std::string data = temp_path("numeric.dat");
        write_raw_binary(bin, {ECALL()});
        write_raw_binary(data, {0});
        const std::pair<const char*, std::string> cases[] = {
            {"config/num-warps", "--num-warps=4x"},
            {"flag/max-cycles-suffix", "--max-cycles=5x"},
            {"flag/max-cycles-negative", "--max-cycles=-1"},
            {"flag/max-cycles-space", "'--max-cycles= 5'"},
            {"flag/data-address", "--data=" + data + "@0x10zz"},
            {"flag/data-address-overflow", "--data=" + data + "@0x100000000"},
        };
        for (const auto& [what, flag] : cases) {
            RunResult r = run_runner(bin + " --num-warps=1 " + flag, "numeric");
            expect_code(std::string("malformed-number/") + what, r.exit_code,
                        runner_exit::LOAD_CONFIG);
        }
        RunResult ok = run_runner(bin + " --num-warps=1 --max-cycles=0x100 --data=" + data +
                                      "@0x2000", "numeric_ok");
        expect_code("well-formed-number/hex", ok.exit_code, runner_exit::CLEAN);
        std::remove(bin.c_str());
        std::remove(data.c_str());
    }

    if (g_failures == 0) {
        std::cout << "exit_code_taxonomy: all checks passed\n";
        return kPass;
    }
    std::cerr << "exit_code_taxonomy: " << g_failures << " check(s) failed\n";
    return kFail;
}
