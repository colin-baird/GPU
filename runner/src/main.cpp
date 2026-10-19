#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "runner/backend.h"
#include "runner/exit_codes.h"
#include <iostream>
#include <string>

using namespace gpu_sim;

static void print_usage(const char* progname) {
    std::cerr << "Usage: " << progname << " <program.bin|program.elf> [options]\n\n"
              << "Options:\n"
              << "  --backend=<name>            Execution backend (default: perf_sim;\n"
              << "                               rtl = Verilated SM, rtl_soc = Verilated multi-SM,\n"
              << "                               rtl_cl = Verilated F2 CL core, 1 or 2 SMs)\n"
              << "  --config=<file.json>        Load configuration from JSON\n"
              << "  --lookup-table=<file.bin>    Load lookup table from binary\n"
              << "  --data=<file.bin>@<addr>     Load data into memory at address\n"
              << "  --dump-mem=<file>@<addr>:<len>  After a CLEAN run, write <len> raw bytes\n"
              << "                               of external memory from <addr> to <file>\n"
              << "                               (repeatable; nothing written on panic/timeout)\n"
              << "  --functional-only            Run functional model only (no timing)\n"
              << "  --trace                      Enable per-cycle text pipeline trace\n"
              << "  --trace-text                 Alias for --trace\n"
              << "  --trace-file=<path>          Write structured Chrome trace JSON\n"
              << "  --tensor-boundary-trace=<path>  Write the TENSOR boundary-capture record file\n"
              << "  --memory-boundary-trace=<path>  Write the MEMORY boundary-capture record file\n"
              << "  --copy-boundary-trace=<path>    Write the COPY boundary-capture record file\n"
              << "  --json                       Output stats in JSON format\n"
              << "  --num-warps=<N>              Set number of warps (1-8)\n"
              << "  --rr-launch-phase=<N>        Round-robin pointer value on the first cycle\n"
              << "                               after launch, mod 8 (perf_sim; the RTL's\n"
              << "                               pointers free-run from reset)\n"
              << "  --num-sms=<N>                Multi-SM count (spec 6.8): perf_sim runs N SMs\n"
              << "                               in lockstep (sequential per-SM epoch slices with\n"
              << "                               --functional-only); rtl_soc and rtl_cl run the\n"
              << "                               Verilated machine elaborated at that count (any\n"
              << "                               other is refused, naming the counts this build\n"
              << "                               holds)\n"
              << "  --arg0=<N> ... --arg5=<N>    Set kernel arguments\n"
              << "  --start-pc=<N>               Override start PC\n"
              << "  --max-cycles=<N>             Limit simulation cycles (0=unlimited)\n"
              << "  --help                       Show this help\n";
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage(argv[0]);
        return runner_exit::LOAD_CONFIG;
    }

    // Parse top-level options
    std::string program_path;
    std::string config_path;
    std::string backend_name = "perf_sim";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help") {
            print_usage(argv[0]);
            return runner_exit::CLEAN;
        } else if (arg.substr(0, 10) == "--backend=") {
            backend_name = arg.substr(10);
        } else if (arg.substr(0, 9) == "--config=") {
            config_path = arg.substr(9);
        } else if (arg.substr(0, 2) != "--" && program_path.empty()) {
            program_path = arg;
        }
    }

    if (program_path.empty()) {
        std::cerr << "Error: no program file specified\n";
        print_usage(argv[0]);
        return runner_exit::LOAD_CONFIG;
    }

    // Load config. from_json / apply_cli_overrides throw on unreadable
    // files and malformed values, so they sit inside the same try block as
    // validate() — a bad config exits with a clean message, not an
    // uncaught-exception terminate.
    SimConfig config;
    try {
        if (!config_path.empty()) {
            config = SimConfig::from_json(config_path);
        }
        config.apply_cli_overrides(argc, argv);
        config.validate();
    } catch (const std::exception& e) {
        std::cerr << "Config error: " << e.what() << "\n";
        return runner_exit::LOAD_CONFIG;
    }

    // Load program image
    ProgramImage image;
    try {
        image = load_program_image(program_path);
    } catch (const std::exception& e) {
        std::cerr << "Error loading program: " << e.what() << "\n";
        return runner_exit::LOAD_CONFIG;
    }

    // Create and run backend
    auto backend = create_backend(backend_name);
    if (!backend) {
        std::cerr << "Error: unknown backend '" << backend_name << "'\n";
        return runner_exit::LOAD_CONFIG;
    }

    return backend->run(image, config, argc, argv);
}
