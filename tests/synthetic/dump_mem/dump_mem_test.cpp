// End-to-end coverage of the runner's `--dump-mem=<file>@<addr>:<len>` memory
// dump flag: the host-side capture face the RTL end-to-end differential
// harness (tests/rtl_e2e/) compares backends through. Written adversarially
// against the flag's contract.
//
// The contract under test:
//   * `<len>` raw bytes of external memory from `<addr>` are written to
//     `<file>` — no header, no padding, no alignment requirement on either
//     field. The flag is repeatable and regions are written in flag order.
//   * Addresses and lengths accept decimal and `0x` hex, and the WHOLE field
//     must parse — a value like `0xnotanaddr` is an error, never a silent 0.
//   * A dump is written ONLY on a CLEAN run. A panic or a timeout leaves no
//     file, so a dump can never be mistaken for the result of a run that did
//     not finish. This holds on the timing path and under --functional-only.
//   * Every spec is parsed before the run starts; a malformed spec, a zero
//     length, or a range leaving external memory exits LOAD_CONFIG and writes
//     nothing — never a truncated file.
//
// This spawns the ACTUAL runner binary (gpu_sim, passed in as RUNNER_BIN via a
// CMake $<TARGET_FILE:...> generator expression) against tiny raw-binary
// kernels generated here at run time — the raw-binary loader takes a flat
// sequence of 32-bit LE instruction words (elf_loader.cpp is_elf() dispatch),
// so no RISC-V cross-compiler is needed.
//
// Self-checking harness: returns 0 iff every assertion holds. The local
// diagnostic codes below are NOT the runner taxonomy — the runner taxonomy is
// asserted through the shared runner_exit constants.

#include "runner/exit_codes.h"
#include "gpu_sim/isa.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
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
uint32_t s_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t op) {
    const uint32_t u = static_cast<uint32_t>(imm);
    return (((u >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
           ((u & 0x1F) << 7) | op;
}
uint32_t u_type(uint32_t imm20, uint32_t rd, uint32_t op) {
    return ((imm20 & 0xFFFFF) << 12) | (rd << 7) | op;
}
uint32_t j_type(int32_t imm, uint32_t rd, uint32_t op) {
    uint32_t b20 = (imm >> 20) & 1, b10_1 = (imm >> 1) & 0x3FF;
    uint32_t b11 = (imm >> 11) & 1, b19_12 = (imm >> 12) & 0xFF;
    return (b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | (rd << 7) | op;
}
uint32_t ADDI(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I);
}
uint32_t LUI(uint32_t rd, uint32_t imm20) { return u_type(imm20, rd, isa::OP_LUI); }
uint32_t SW(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SW, isa::OP_STORE);
}
uint32_t ECALL() { return i_type(0, 0, 0, 0, isa::OP_SYSTEM); }
uint32_t EBREAK() { return i_type(1, 0, 0, 0, isa::OP_SYSTEM); }
uint32_t JAL(uint32_t rd, int32_t off) { return j_type(off, rd, isa::OP_JAL); }

// ---- the two result regions this harness's kernels publish -----------------
// Both sit above the 32 KB instruction BRAM window, so a store cannot land on
// the program image. The values are ADDI-immediate sized (12-bit signed) so
// each word is one ADDI + one SW with no upper-immediate math.
constexpr uint32_t kRegionA = 0x20000;  // LUI immediate 0x20
constexpr uint32_t kRegionB = 0x30000;  // LUI immediate 0x30
const int32_t kWordsA[4] = {0x111, 0x222, 0x333, 0x444};
const int32_t kWordsB[4] = {0x555, 0x666, 0x777, -1};

// Diagnostic codes for THIS harness (not the runner taxonomy).
constexpr int kPass = 0;
constexpr int kFail = 1;

int g_failures = 0;

std::string temp_path(const std::string& stem) {
    std::string dir = "/tmp";
    if (const char* t = std::getenv("TMPDIR")) dir = t;
    return dir + "/dump_mem_" + std::to_string(::getpid()) + "_" + stem;
}

void write_raw_binary(const std::string& path, const std::vector<uint32_t>& words) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    for (uint32_t w : words) {
        char b[4] = {static_cast<char>(w & 0xFF), static_cast<char>((w >> 8) & 0xFF),
                     static_cast<char>((w >> 16) & 0xFF),
                     static_cast<char>((w >> 24) & 0xFF)};
        f.write(b, 4);
    }
}

// The store body both kernels share: four words into region A, four into
// region B. `x5` is the value register, `x6`/`x7` the region bases.
std::vector<uint32_t> store_body() {
    std::vector<uint32_t> w;
    w.push_back(LUI(6, kRegionA >> 12));
    for (int k = 0; k < 4; ++k) {
        w.push_back(ADDI(5, 0, kWordsA[k]));
        w.push_back(SW(5, 6, 4 * k));
    }
    w.push_back(LUI(7, kRegionB >> 12));
    for (int k = 0; k < 4; ++k) {
        w.push_back(ADDI(5, 0, kWordsB[k]));
        w.push_back(SW(5, 7, 4 * k));
    }
    return w;
}

// Little-endian byte image of a 4-word region, as the dump file must hold it.
std::vector<uint8_t> region_bytes(const int32_t words[4]) {
    std::vector<uint8_t> bytes;
    for (int k = 0; k < 4; ++k) {
        const uint32_t v = static_cast<uint32_t>(words[k]);
        for (int b = 0; b < 4; ++b) {
            bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xFF));
        }
    }
    return bytes;
}

// Spawn RUNNER_BIN with `args`, discarding stdout/stderr; return the exit code.
int run_runner(const std::string& args) {
    const std::string cmd = std::string(RUNNER_BIN) + " " + args + " >/dev/null 2>&1";
    const int raw = std::system(cmd.c_str());
    if (raw != -1 && WIFEXITED(raw)) return WEXITSTATUS(raw);
    return -1;
}

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return true;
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

void expect_bytes(const std::string& what, const std::string& path,
                  const std::vector<uint8_t>& want) {
    std::vector<uint8_t> got;
    if (!read_file(path, got)) {
        std::cerr << "FAIL [" << what << "]: dump file " << path << " missing\n";
        ++g_failures;
        return;
    }
    if (got.size() != want.size()) {
        std::cerr << "FAIL [" << what << "]: dump length " << got.size()
                  << " != expected " << want.size() << "\n";
        ++g_failures;
        return;
    }
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (got[i] != want[i]) {
            std::cerr << "FAIL [" << what << "]: byte " << i << " = 0x" << std::hex
                      << static_cast<int>(got[i]) << " != expected 0x"
                      << static_cast<int>(want[i]) << std::dec << "\n";
            ++g_failures;
            return;
        }
    }
    std::cout << "  ok [" << what << "]: " << want.size() << " bytes match\n";
}

void expect_no_file(const std::string& what, const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (f) {
        std::cerr << "FAIL [" << what << "]: dump file " << path
                  << " exists but the run was not CLEAN\n";
        ++g_failures;
        std::remove(path.c_str());
        return;
    }
    std::cout << "  ok [" << what << "]: no dump file written\n";
}

}  // namespace

int main() {
    const std::vector<uint8_t> bytes_a = region_bytes(kWordsA);
    const std::vector<uint8_t> bytes_b = region_bytes(kWordsB);

    // The clean kernel: stores, then ECALL retires the warp.
    const std::string clean_bin = temp_path("clean.bin");
    {
        std::vector<uint32_t> w = store_body();
        w.push_back(ECALL());
        write_raw_binary(clean_bin, w);
    }

    // A SEPARATE panic kernel, so the panic case is not a runtime branch in
    // the clean one: the same stores, then a cause-0xAB EBREAK.
    const std::string panic_bin = temp_path("panic.bin");
    {
        std::vector<uint32_t> w = store_body();
        w.push_back(ADDI(31, 0, 0xAB));
        w.push_back(EBREAK());
        write_raw_binary(panic_bin, w);
    }

    // A hang kernel: the same stores, then a self-looping JAL.
    const std::string hang_bin = temp_path("hang.bin");
    {
        std::vector<uint32_t> w = store_body();
        w.push_back(JAL(0, 0));
        write_raw_binary(hang_bin, w);
    }

    // (a) Two regions in one clean timing run, each byte-exact, written in
    // flag order.
    {
        const std::string fa = temp_path("a.bin");
        const std::string fb = temp_path("b.bin");
        const int code = run_runner(clean_bin + " --num-warps=1 --dump-mem=" + fa +
                                    "@0x20000:16 --dump-mem=" + fb + "@0x30000:16");
        expect_code("two-regions/timing", code, runner_exit::CLEAN);
        expect_bytes("two-regions/region-a", fa, bytes_a);
        expect_bytes("two-regions/region-b", fb, bytes_b);
        std::remove(fa.c_str());
        std::remove(fb.c_str());
    }

    // (b) Hex and decimal fields name the same region.
    {
        const std::string fh = temp_path("hex.bin");
        const std::string fd = temp_path("dec.bin");
        const int code = run_runner(clean_bin + " --num-warps=1 --dump-mem=" + fh +
                                    "@0x20000:0x10 --dump-mem=" + fd + "@131072:16");
        expect_code("hex-vs-decimal", code, runner_exit::CLEAN);
        expect_bytes("hex-field", fh, bytes_a);
        expect_bytes("decimal-field", fd, bytes_a);
        std::remove(fh.c_str());
        std::remove(fd.c_str());
    }

    // (c) An unaligned partial range: neither base nor length is a multiple of
    // 4, so the dump is a raw byte window, not a word dump.
    {
        const std::string fp = temp_path("partial.bin");
        const int code = run_runner(clean_bin + " --num-warps=1 --dump-mem=" + fp +
                                    "@0x20005:7");
        expect_code("unaligned-partial", code, runner_exit::CLEAN);
        const std::vector<uint8_t> want(bytes_a.begin() + 5, bytes_a.begin() + 12);
        expect_bytes("unaligned-partial/bytes", fp, want);
        std::remove(fp.c_str());
    }

    // (d) --functional-only produces the identical bytes.
    {
        const std::string ff = temp_path("func.bin");
        const int code = run_runner(clean_bin + " --num-warps=1 --functional-only"
                                    " --dump-mem=" + ff + "@0x20000:16");
        expect_code("functional-only", code, runner_exit::CLEAN);
        expect_bytes("functional-only/bytes", ff, bytes_a);
        std::remove(ff.c_str());
    }

    // (e) A panic writes no dump, on either backend path — even though the
    // stores committed before the EBREAK.
    {
        const std::string fp = temp_path("panic_dump.bin");
        std::remove(fp.c_str());
        expect_code("panic/timing", run_runner(panic_bin + " --num-warps=1 --dump-mem=" +
                                               fp + "@0x20000:16"),
                    runner_exit::PANIC);
        expect_no_file("panic/timing", fp);

        expect_code("panic/functional",
                    run_runner(panic_bin + " --num-warps=1 --functional-only --dump-mem=" +
                               fp + "@0x20000:16"),
                    runner_exit::PANIC);
        expect_no_file("panic/functional", fp);
    }

    // (f) A timeout writes no dump.
    {
        const std::string ft = temp_path("timeout_dump.bin");
        std::remove(ft.c_str());
        expect_code("timeout",
                    run_runner(hang_bin + " --num-warps=1 --max-cycles=50 --dump-mem=" +
                               ft + "@0x20000:16"),
                    runner_exit::TIMEOUT);
        expect_no_file("timeout", ft);
    }

    // (g) Malformed specs are config errors, caught before the run, leaving no
    // file behind.
    {
        const std::string fm = temp_path("malformed.bin");
        struct Case {
            const char* what;
            std::string spec;
        };
        const std::string base = fm;
        const Case cases[] = {
            {"missing-length", base + "@0x20000"},
            {"missing-address", base + ":16"},
            {"zero-length", base + "@0x20000:0"},
            {"non-numeric-address", base + "@0xnotanaddr:16"},
            {"non-numeric-length", base + "@0x20000:sixteen"},
            // 64 MB external memory: this range ends one byte past the top.
            {"out-of-range", base + "@0x3FFFFF9:8"},
        };
        for (const Case& c : cases) {
            std::remove(fm.c_str());
            expect_code(std::string("malformed/") + c.what,
                        run_runner(clean_bin + " --num-warps=1 --dump-mem=" + c.spec),
                        runner_exit::LOAD_CONFIG);
            expect_no_file(std::string("malformed/") + c.what, fm);
        }
    }

    // (h) A malformed spec REJECTS THE WHOLE RUN: a well-formed spec listed
    // alongside it writes nothing either, so a partial capture cannot be
    // mistaken for a complete one.
    {
        const std::string fg = temp_path("good_with_bad.bin");
        std::remove(fg.c_str());
        expect_code("mixed-specs",
                    run_runner(clean_bin + " --num-warps=1 --dump-mem=" + fg +
                               "@0x20000:16 --dump-mem=" + temp_path("bad.bin") +
                               "@0x20000:0"),
                    runner_exit::LOAD_CONFIG);
        expect_no_file("mixed-specs", fg);
    }

    std::remove(clean_bin.c_str());
    std::remove(panic_bin.c_str());
    std::remove(hang_bin.c_str());

    if (g_failures == 0) {
        std::cout << "dump_mem: all checks passed\n";
        return kPass;
    }
    std::cerr << "dump_mem: " << g_failures << " check(s) failed\n";
    return kFail;
}
