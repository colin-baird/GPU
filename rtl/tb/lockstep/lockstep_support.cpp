#include "lockstep_support.h"

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace rtl_lockstep {

std::string SignalValue::text() const {
    if (!care_) return "(dont-care)";
    std::ostringstream out;
    out << std::hex;
    if (count_ == 1) {
        out << "0x" << words_[0];
        return out.str();
    }
    out << "[";
    for (size_t i = 0; i < count_; ++i) {
        out << (i == 0 ? "" : ",") << "0x" << words_[i];
    }
    out << "]";
    return out.str();
}

namespace {

uint64_t parse_u64_arg(const std::string& name, const std::string& value) {
    try {
        return std::stoull(value, nullptr, 0);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid value for " + name + ": " + value);
    }
}

Mutation parse_mutation(const std::string& value) {
    if (value == "none") return Mutation::NONE;
    if (value == "ref-shift") return Mutation::REF_SHIFT;
    if (value == "ref-value") return Mutation::REF_VALUE;
    if (value == "dut-input-drop") return Mutation::DUT_INPUT_DROP;
    if (value == "freeze-skew") return Mutation::FREEZE_SKEW;
    throw std::invalid_argument(
        "unknown --mutate id '" + value +
        "' (want none, ref-shift, ref-value, dut-input-drop, or freeze-skew)");
}

} // namespace

const char* mutation_name(Mutation mutation) {
    switch (mutation) {
    case Mutation::NONE: return "none";
    case Mutation::REF_SHIFT: return "ref-shift";
    case Mutation::REF_VALUE: return "ref-value";
    case Mutation::DUT_INPUT_DROP: return "dut-input-drop";
    case Mutation::FREEZE_SKEW: return "freeze-skew";
    }
    return "unknown";
}

LockstepOptions parse_lockstep_options(int argc, char** argv,
                                       const char* program_description) {
    LockstepOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cerr << program_description << "\n"
                      << "Usage: " << argv[0] << " [--seed=<n>]"
                      << " [--iterations=<n>]"
                      << " [--mutate=<none|ref-shift|ref-value|dut-input-drop|"
                         "freeze-skew>]\n";
            std::exit(0);
        } else if (arg.rfind("--seed=", 0) == 0) {
            options.seed =
                static_cast<uint32_t>(parse_u64_arg("--seed", arg.substr(7)));
        } else if (arg.rfind("--iterations=", 0) == 0) {
            options.iterations = parse_u64_arg("--iterations", arg.substr(13));
        } else if (arg.rfind("--mutate=", 0) == 0) {
            options.mutation = parse_mutation(arg.substr(9));
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    return options;
}

} // namespace rtl_lockstep
