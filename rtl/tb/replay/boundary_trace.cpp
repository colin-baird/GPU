#include "boundary_trace.h"

#include <fstream>
#include <sstream>

namespace rtl_replay {

namespace {

// One line split into whitespace-separated fields, with the source line
// number kept so every diagnostic can point at the offending line.
struct Line {
    uint64_t number = 0;
    std::vector<std::string> fields;
};

[[noreturn]] void fail(const std::string& path, const Line& line,
                       const std::string& what) {
    std::ostringstream msg;
    msg << path << ":" << line.number << ": " << what;
    throw TraceParseError(msg.str());
}

void expect_fields(const std::string& path, const Line& line, size_t count) {
    if (line.fields.size() != count) {
        std::ostringstream msg;
        msg << line.fields[0] << " expects " << count << " fields, got "
            << line.fields.size();
        fail(path, line, msg.str());
    }
}

uint64_t parse_u64(const std::string& path, const Line& line,
                   const std::string& text) {
    if (text.empty()) {
        fail(path, line, "empty numeric field");
    }
    uint64_t value = 0;
    for (const char c : text) {
        if (c < '0' || c > '9') {
            fail(path, line, "non-decimal numeric field '" + text + "'");
        }
        value = value * 10 + static_cast<uint64_t>(c - '0');
    }
    return value;
}

uint32_t parse_u32(const std::string& path, const Line& line,
                   const std::string& text) {
    const uint64_t value = parse_u64(path, line, text);
    if (value > 0xFFFFFFFFull) {
        fail(path, line, "field '" + text + "' exceeds 32 bits");
    }
    return static_cast<uint32_t>(value);
}

bool parse_bool(const std::string& path, const Line& line,
                const std::string& text) {
    if (text == "0") return false;
    if (text == "1") return true;
    fail(path, line, "boolean field must be 0 or 1, got '" + text + "'");
}

TraceOpType parse_op_type(const std::string& path, const Line& line,
                          const std::string& text) {
    if (text == "TMMA") return TraceOpType::TMMA;
    if (text == "TMEMLD") return TraceOpType::TMEMLD;
    if (text == "TMEMZ") return TraceOpType::TMEMZ;
    fail(path, line, "unknown op type '" + text + "'");
}

SmemEventKind parse_smem_kind(const std::string& path, const Line& line,
                              const std::string& text) {
    if (text == "grant_request") return SmemEventKind::GRANT_REQUEST;
    if (text == "acquire") return SmemEventKind::ACQUIRE;
    if (text == "release") return SmemEventKind::RELEASE;
    if (text == "read") return SmemEventKind::READ;
    fail(path, line, "unknown SMEM_EVENT kind '" + text + "'");
}

// `key=value` field of the CONFIG line. The key is checked so a reordered or
// renamed CONFIG (a schema bump) is a hard error rather than a silent zero.
uint32_t parse_keyed(const std::string& path, const Line& line,
                     const std::string& field, const char* key) {
    const size_t eq = field.find('=');
    if (eq == std::string::npos) {
        fail(path, line, "CONFIG field '" + field + "' is not key=value");
    }
    if (field.compare(0, eq, key) != 0) {
        fail(path, line,
             "CONFIG field '" + field + "' should be '" + key + "=<n>'");
    }
    return parse_u32(path, line, field.substr(eq + 1));
}

// The schema pins each stream's own cycle field as nondecreasing over the
// file; a violation means the capture is not replayable as written.
void require_nondecreasing(const std::string& path, const Line& line,
                           uint64_t cycle, uint64_t& previous) {
    if (cycle < previous) {
        std::ostringstream msg;
        msg << line.fields[0] << " cycle " << cycle
            << " goes backwards (previous " << previous << ")";
        fail(path, line, msg.str());
    }
    previous = cycle;
}

} // namespace

const char* op_type_name(TraceOpType type) {
    switch (type) {
        case TraceOpType::TMMA:   return "TMMA";
        case TraceOpType::TMEMLD: return "TMEMLD";
        case TraceOpType::TMEMZ:  return "TMEMZ";
    }
    return "INVALID";
}

BoundaryTrace parse_boundary_trace(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open boundary trace '" + path + "'");
    }

    BoundaryTrace trace;
    bool saw_version = false;
    bool saw_config = false;
    bool saw_anchor = false;

    uint64_t prev_op_accept = 0;
    uint64_t prev_smem = 0;
    uint64_t prev_write = 0;
    uint64_t prev_ovw = 0;
    uint64_t prev_completion = 0;
    uint64_t prev_stall = 0;

    Line line;
    std::string text;
    while (std::getline(in, text)) {
        ++line.number;
        line.fields.clear();
        std::istringstream fields(text);
        std::string field;
        while (fields >> field) {
            line.fields.push_back(field);
        }
        if (line.fields.empty()) {
            continue;
        }

        const std::string& tag = line.fields[0];
        if (tag == "#") {
            if (saw_version) {
                fail(path, line, "duplicate version banner");
            }
            expect_fields(path, line, 3);
            if (line.fields[1] != "tensor-boundary-trace" ||
                line.fields[2] != "v1") {
                fail(path, line,
                     "unsupported trace banner '" + text + "' (want "
                     "'# tensor-boundary-trace v1')");
            }
            saw_version = true;
            continue;
        }
        if (!saw_version) {
            fail(path, line, "records precede the version banner");
        }

        if (tag == "CONFIG") {
            if (saw_config) {
                fail(path, line, "duplicate CONFIG line");
            }
            // Seven fields, plus an OPTIONAL eighth naming the array's
            // beat-bus input register. A capture that omits it is read at the
            // schema's pinned kTensorArrayInStage; anything else in that
            // position is a schema bump and a hard error, as a wrong key
            // anywhere on this line is.
            if (line.fields.size() != 8) {
                expect_fields(path, line, 7);
            }
            trace.config.array_dim =
                parse_keyed(path, line, line.fields[1], "array_dim");
            trace.config.mac_pipeline_depth =
                parse_keyed(path, line, line.fields[2], "mac_pipeline_depth");
            trace.config.rmw_pipeline_depth =
                parse_keyed(path, line, line.fields[3], "rmw_pipeline_depth");
            trace.config.tensor_fifo_depth =
                parse_keyed(path, line, line.fields[4], "tensor_fifo_depth");
            trace.config.shared_mem_banks =
                parse_keyed(path, line, line.fields[5], "shared_mem_banks");
            trace.config.num_warps =
                parse_keyed(path, line, line.fields[6], "num_warps");
            if (line.fields.size() == 8) {
                trace.config.array_in_stage =
                    parse_keyed(path, line, line.fields[7], "array_in_stage");
            }
            if (trace.config.array_dim == 0 ||
                trace.config.shared_mem_banks == 0) {
                fail(path, line, "CONFIG geometry must be non-zero");
            }
            saw_config = true;
            continue;
        }
        if (tag == "ANCHOR") {
            if (!saw_config) {
                fail(path, line, "ANCHOR precedes CONFIG");
            }
            if (saw_anchor) {
                fail(path, line, "duplicate ANCHOR line");
            }
            expect_fields(path, line, 3);
            trace.anchor_real =
                parse_keyed(path, line, line.fields[1], "real");
            trace.anchor_logical =
                parse_keyed(path, line, line.fields[2], "logical");
            saw_anchor = true;
            continue;
        }
        if (!saw_anchor) {
            fail(path, line, "records precede the CONFIG/ANCHOR header");
        }

        if (tag == "OP_ACCEPT") {
            expect_fields(path, line, 8);
            OpAcceptRecord rec;
            rec.cycle = parse_u64(path, line, line.fields[1]);
            require_nondecreasing(path, line, rec.cycle, prev_op_accept);
            rec.type = parse_op_type(path, line, line.fields[2]);
            rec.warp = parse_u32(path, line, line.fields[3]);
            rec.effective_row = parse_u32(path, line, line.fields[4]);
            rec.tmma_hi = parse_bool(path, line, line.fields[5]);
            rec.a_base = parse_u32(path, line, line.fields[6]);
            rec.b_base = parse_u32(path, line, line.fields[7]);
            trace.op_accepts.push_back(rec);
        } else if (tag == "SMEM_EVENT") {
            expect_fields(path, line, 6);
            SmemEventRecord rec;
            rec.cycle = parse_u64(path, line, line.fields[1]);
            require_nondecreasing(path, line, rec.cycle, prev_smem);
            rec.kind = parse_smem_kind(path, line, line.fields[2]);
            rec.fill_read = parse_bool(path, line, line.fields[3]);
            rec.tmemld_burst = parse_bool(path, line, line.fields[4]);
            rec.base = parse_u32(path, line, line.fields[5]);
            if (rec.kind == SmemEventKind::READ) {
                if (rec.fill_read == rec.tmemld_burst) {
                    fail(path, line,
                         "a read event sets exactly one of "
                         "fill_read/tmemld_burst");
                }
            } else if (rec.fill_read || rec.tmemld_burst || rec.base != 0) {
                fail(path, line,
                     "only a read event carries fill_read/tmemld_burst/base");
            }
            trace.smem_events.push_back(rec);
        } else if (tag == "TMEM_WRITE") {
            expect_fields(path, line, 5);
            TmemWriteRecord rec;
            rec.cycle = parse_u64(path, line, line.fields[1]);
            require_nondecreasing(path, line, rec.cycle, prev_write);
            rec.row = parse_u32(path, line, line.fields[2]);
            rec.half = parse_bool(path, line, line.fields[3]);
            rec.last = parse_bool(path, line, line.fields[4]);
            trace.tmem_writes.push_back(rec);
        } else if (tag == "TMEM_OVW") {
            expect_fields(path, line, 3);
            TmemOvwRecord rec;
            rec.cycle = parse_u64(path, line, line.fields[1]);
            require_nondecreasing(path, line, rec.cycle, prev_ovw);
            rec.row = parse_u32(path, line, line.fields[2]);
            trace.tmem_ovws.push_back(rec);
        } else if (tag == "COMPLETION") {
            expect_fields(path, line, 4);
            CompletionRecord rec;
            rec.cycle = parse_u64(path, line, line.fields[1]);
            require_nondecreasing(path, line, rec.cycle, prev_completion);
            rec.warp = parse_u32(path, line, line.fields[2]);
            rec.type = parse_op_type(path, line, line.fields[3]);
            trace.completions.push_back(rec);
        } else if (tag == "STALL") {
            expect_fields(path, line, 2);
            const uint64_t real_cycle = parse_u64(path, line, line.fields[1]);
            if (!trace.stalls.empty() && real_cycle <= prev_stall) {
                fail(path, line, "STALL real cycles must strictly increase");
            }
            prev_stall = real_cycle;
            trace.stalls.push_back(real_cycle);
        } else {
            fail(path, line, "unknown record type '" + tag + "'");
        }
    }

    if (!saw_version || !saw_config || !saw_anchor) {
        Line eof;
        eof.number = line.number;
        eof.fields.push_back("<eof>");
        fail(path, eof, "trace is missing its banner/CONFIG/ANCHOR header");
    }
    return trace;
}

} // namespace rtl_replay
