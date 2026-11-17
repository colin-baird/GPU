#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/alu.h"
#include "gpu_sim/functional/sfu_eval.h"
#include "gpu_sim/isa.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace gpu_sim {

// The converged active mask: every lane of the warp active.
static constexpr uint32_t FULL_ACTIVE_MASK =
    (WARP_SIZE >= 32) ? 0xFFFFFFFFu : ((1u << WARP_SIZE) - 1u);

FunctionalModel::FunctionalModel(const SimConfig& config)
    : FunctionalModel(config,
                      std::make_shared<FlatMemory>(
                          config.external_memory_size_bytes)) {}

FunctionalModel::FunctionalModel(const SimConfig& config,
                                 std::shared_ptr<FlatMemory> memory)
    : config_(config),
      tmem_(config.tmem_rows),
      memory_(std::move(memory)),
      instr_mem_(config.instruction_mem_size_bytes),
      lookup_table_(config.lookup_table_entries),
      shared_mem_(config.shared_mem_size_words) {
    if (memory_ == nullptr) {
        throw std::invalid_argument(
            "FunctionalModel: shared external memory must not be null");
    }
    init_kernel(config);
}

void FunctionalModel::init_kernel(const SimConfig& config) {
    config_ = config;
    panicked_ = false;
    panic_warp_ = 0;
    panic_cause_ = 0;
    panic_pc_ = 0;
    sequence_counter_ = 0;
    div_stack_peak_ = 0;

    // TMEM and the scratchpad keep the previous launch's contents (spec sec 6.6).

    for (uint32_t w = 0; w < MAX_WARPS; ++w) {
        // Every warp starts converged: all lanes active, no armed rpc, empty stack.
        active_mask_[w] = FULL_ACTIVE_MASK;
        armed_rpc_[w] = ArmedRpc{};
        div_stack_[w].clear();
        tmem_base_[w] = 0;
        copy_shape_[w] = CopyShape{};
        if (w < config.num_warps) {
            warp_active_[w] = true;
            reg_file_.init_warp(w, config.kernel_args);
        } else {
            warp_active_[w] = false;
        }
    }
}

void FunctionalModel::reset() {
    reg_file_.reset();
    tmem_.reset();
    shared_mem_.poison();
    panicked_ = false;
    panic_warp_ = 0;
    panic_cause_ = 0;
    panic_pc_ = 0;
    sequence_counter_ = 0;
    div_stack_peak_ = 0;
    for (uint32_t w = 0; w < MAX_WARPS; ++w) {
        warp_active_[w] = false;
        active_mask_[w] = FULL_ACTIVE_MASK;
        armed_rpc_[w] = ArmedRpc{};
        div_stack_[w].clear();
        tmem_base_[w] = 0;
        copy_shape_[w] = CopyShape{};
    }
}

bool FunctionalModel::push_div_stack(WarpId warp, uint32_t rpc, uint32_t other_pc,
                                     uint32_t other_mask, uint32_t restore_mask) {
    if (div_stack_[warp].size() >= config_.divergence_stack_depth) return false;
    div_stack_[warp].push_back({rpc, other_pc, other_mask, restore_mask});
    div_stack_peak_ = std::max(div_stack_peak_,
                               static_cast<uint32_t>(div_stack_[warp].size()));
    return true;
}

void FunctionalModel::latch_panic(WarpId warp, uint32_t pc, uint32_t cause) {
    // First fault wins (spec §4.8.4): a later fault never overwrites the latched
    // cause, warp or PC.
    if (panicked_) return;
    panicked_ = true;
    panic_warp_ = warp;
    panic_cause_ = cause;
    panic_pc_ = pc;
}

uint32_t FunctionalModel::execute_load(MemOp op, uint32_t addr) {
    switch (op) {
        case MemOp::LB: {
            int8_t val = static_cast<int8_t>(memory_->read8(addr));
            return static_cast<uint32_t>(static_cast<int32_t>(val));
        }
        case MemOp::LH: {
            int16_t val = static_cast<int16_t>(memory_->read16(addr));
            return static_cast<uint32_t>(static_cast<int32_t>(val));
        }
        case MemOp::LW:
            return memory_->read32(addr);
        case MemOp::LBU:
            return static_cast<uint32_t>(memory_->read8(addr));
        case MemOp::LHU:
            return static_cast<uint32_t>(memory_->read16(addr));
        default:
            return 0;
    }
}

void FunctionalModel::execute_store(MemOp op, uint32_t addr, uint32_t data) {
    switch (op) {
        case MemOp::SB: memory_->write8(addr, static_cast<uint8_t>(data)); break;
        case MemOp::SH: memory_->write16(addr, static_cast<uint16_t>(data)); break;
        case MemOp::SW: memory_->write32(addr, data); break;
        default: break;
    }
}

void FunctionalModel::check_store_byte_collisions(WarpId warp_id, uint32_t pc,
                                                  const DecodedInstruction& d,
                                                  uint32_t mask) const {
    // One record per byte an active lane names. A warp store names at most
    // WARP_SIZE * 4 bytes (SW), so the working set is bounded and stack-local.
    struct ByteWrite {
        uint32_t addr = 0;
        uint8_t value = 0;
        LaneId lane = 0;
    };
    std::array<ByteWrite, WARP_SIZE * 4> writes{};
    size_t count = 0;

    const uint8_t size = mem_access_size(d.mem_op);
    for (LaneId lane = 0; lane < WARP_SIZE; ++lane) {
        // Inactive lanes write nothing, so collide with nothing (spec sec 2.6).
        if (!((mask >> lane) & 1u)) continue;
        const uint32_t addr = reg_file_.read(warp_id, lane, d.rs1) +
                              static_cast<uint32_t>(d.imm);
        const uint32_t data = reg_file_.read(warp_id, lane, d.rs2);
        for (uint8_t b = 0; b < size; ++b) {
            writes[count++] = {addr + b, static_cast<uint8_t>(data >> (8u * b)),
                               lane};
        }
    }

    // Group the records by byte address; ties keep ascending lane order so the
    // reported pair is deterministic (lowest lane vs. the first lane that
    // disagrees with it).
    std::sort(writes.begin(), writes.begin() + static_cast<std::ptrdiff_t>(count),
              [](const ByteWrite& a, const ByteWrite& b) {
                  if (a.addr != b.addr) return a.addr < b.addr;
                  return a.lane < b.lane;
              });

    for (size_t i = 0; i < count;) {
        size_t j = i + 1;
        while (j < count && writes[j].addr == writes[i].addr) {
            if (writes[j].value != writes[i].value) {
                // A thrown programming error, not a panic cause: the rule is
                // undefined behavior on hardware, not a fault, and has no RTL check
                // (resources/cpp_coding_standard.md § Error Handling).
                std::ostringstream msg;
                msg << "Same-byte store collision: warp " << warp_id << " pc=0x"
                    << std::hex << pc << " lanes " << std::dec
                    << static_cast<uint32_t>(writes[i].lane) << " and "
                    << static_cast<uint32_t>(writes[j].lane)
                    << " of one store both write byte 0x" << std::hex
                    << writes[i].addr << " with differing values (0x"
                    << static_cast<uint32_t>(writes[i].value) << " vs 0x"
                    << static_cast<uint32_t>(writes[j].value) << ")" << std::dec
                    << " -- the stored byte is UNDEFINED on hardware and need "
                       "not equal either value (spec sec 5.2). Two active lanes "
                       "of one store may name the same byte only if every "
                       "colliding lane writes the same value for it.";
                throw std::runtime_error(msg.str());
            }
            ++j;
        }
        i = j;
    }
}

uint8_t FunctionalModel::mem_access_size(MemOp op) const {
    switch (op) {
        case MemOp::LB: case MemOp::LBU: case MemOp::SB: return 1;
        case MemOp::LH: case MemOp::LHU: case MemOp::SH: return 2;
        case MemOp::LW: case MemOp::SW: return 4;
        default: return 0;
    }
}

TraceEvent FunctionalModel::execute(WarpId warp_id, uint32_t pc) {
    TraceEvent evt;
    evt.warp_id = warp_id;
    evt.pc = pc;

    // No instruction executes after a latched fault, so state at PANIC_PC reflects only
    // the instructions issued before it (spec §4.8.4). The timing model's issue inhibit
    // already ensures this; the guard covers every other caller. It returns a default
    // event without advancing the sequence counter.
    if (panicked_) return evt;

    evt.sequence_number = sequence_counter_++;

    // Runaway PC (spec §4.8.4): a committed-path fetch past the end of instruction
    // memory latches cause 0x8 with no architectural effect.
    if (!instr_mem_.in_bounds(pc)) {
        latch_panic(warp_id, pc, isa::PANIC_FETCH_OOB);
        return evt;
    }

    uint32_t instr_word = instr_mem_.read(pc);
    evt.decoded = Decoder::decode(instr_word);
    const auto& d = evt.decoded;

    const uint32_t mask = active_mask_[warp_id];
    evt.active_mask = mask;

    // The reconvergence PC armed by the preceding SETRPC (spec sec 2.6), consumed by a
    // divergent branch. The end of execute() re-arms or clears the slot for the next
    // instruction; the divergence pass places SETRPC immediately before its branch.
    const ArmedRpc armed = armed_rpc_[warp_id];

    // Full-mask-required ops (spec sec 2.6) panic under a partial mask. TMEMRD is not
    // one: it is per-lane, and masked lanes do not read.
    if (mask != FULL_ACTIVE_MASK) {
        switch (d.type) {
        case InstructionType::TMMA:
        case InstructionType::TMEM_LOAD:
        case InstructionType::TMEM_ZERO:
        case InstructionType::TMEMBASE:
        case InstructionType::TWAIT:
        case InstructionType::COPY_ASYNC:
        case InstructionType::COPY_SHAPE:
        case InstructionType::COPY_WAIT:
        case InstructionType::BARRIER:
        case InstructionType::GBARRIER:
        case InstructionType::ECALL:
        case InstructionType::EBREAK:
            latch_panic(warp_id, pc, isa::PANIC_PARTIAL_MASK_OP);
            return evt;
        default:
            break;
        }
    }

    // Illegal instruction (spec §4.8.3, cause 0x2). The fault belongs to the
    // instruction's issue on the committed path, not to any lane: it is
    // registered here, ahead of the lane sweep, so it latches under every
    // active mask. A registration made from inside the sweep would be skipped
    // for a warp whose reporting lane is masked off in a divergent region.
    if (d.type == InstructionType::INVALID) {
        latch_panic(warp_id, pc, isa::PANIC_ILLEGAL_INSTR);
        return evt;
    }

    // Alignment and bounds pre-check (spec §4.8.4 point 8): every active lane is checked,
    // in lane order and alignment (0x9) before bounds (0x7), before any lane commits, so
    // a fault leaves no architectural effect. Natural alignment also keeps each access in
    // one line (spec §5.1). SHLD/SHST have no fault path (spec §5.7). The same pass screens
    // for the same-byte store rule (spec §5.2): lanes whose byte ranges ascend without
    // overlap cannot collide, so the checker runs only otherwise.
    bool store_ranges_disjoint = true;
    if (d.type == InstructionType::LOAD || d.type == InstructionType::STORE) {
        const uint8_t size = mem_access_size(d.mem_op);
        const uint32_t align_mask = static_cast<uint32_t>(size) - 1u;  // size is a power of two
        uint64_t prev_end = 0;
        bool have_prev = false;
        for (LaneId lane = 0; lane < WARP_SIZE; ++lane) {
            if (!((mask >> lane) & 1u)) continue;
            uint32_t rs1_val = reg_file_.read(warp_id, lane, d.rs1);
            uint32_t addr = rs1_val + static_cast<uint32_t>(d.imm);
            if (addr & align_mask) {
                latch_panic(warp_id, pc, isa::PANIC_MISALIGNED);
                return evt;
            }
            if (!memory_->in_bounds(addr, size)) {
                latch_panic(warp_id, pc, isa::PANIC_MEM_OOB);
                return evt;
            }
            if (have_prev && addr < prev_end) store_ranges_disjoint = false;
            prev_end = static_cast<uint64_t>(addr) + size;
            have_prev = true;
        }
    }

    // Same-byte store-collision check (spec §5.2), ahead of the lane sweep so it sees the
    // whole warp store and no byte has committed when it throws.
    if (d.type == InstructionType::STORE && !store_ranges_disjoint) {
        check_store_byte_collisions(warp_id, pc, d, mask);
    }

    // Jump-target faults are checked before the lane sweep so a fault suppresses the
    // link write (spec §4.8.4 point 3b). JALR: active lanes must agree on the target
    // (else 0x4), then the target must be 4-byte aligned (else 0x9); JALR clears only
    // bit 0, so a target of 2 mod 4 is reachable.
    if (d.type == InstructionType::JALR) {
        bool target_set = false;
        uint32_t target = 0;
        for (LaneId lane = 0; lane < WARP_SIZE; ++lane) {
            if (!((mask >> lane) & 1u)) continue;
            uint32_t rs1_val = reg_file_.read(warp_id, lane, d.rs1);
            uint32_t lane_target = (rs1_val + static_cast<uint32_t>(d.imm)) & ~1u;
            if (!target_set) {
                target = lane_target;
                target_set = true;
            } else if (lane_target != target) {
                latch_panic(warp_id, pc, isa::PANIC_NONUNIFORM_JUMP);
                return evt;
            }
        }
        if (target_set && (target & 0x3u)) {
            latch_panic(warp_id, pc, isa::PANIC_MISALIGNED);
            return evt;
        }
    }

    // JAL: the J-immediate is a multiple of 2, so a target of 2 mod 4 is reachable and
    // faults 0x9.
    if (d.type == InstructionType::JAL) {
        uint32_t target = pc + static_cast<uint32_t>(d.imm);
        if (target & 0x3u) {
            latch_panic(warp_id, pc, isa::PANIC_MISALIGNED);
            return evt;
        }
    }

    // Per-lane control accumulators, resolved after the lane sweep: BRANCH's taken-mask
    // over the active lanes, and JALR's target (uniform, checked above).
    uint32_t taken_mask = 0;
    bool jalr_target_set = false;
    uint32_t jalr_target = 0;

    for (LaneId lane = 0; lane < WARP_SIZE; ++lane) {
        // Inactive lanes have no architectural effect, and their TraceEvent slots are zero.
        if (!((mask >> lane) & 1u)) {
            evt.results[lane] = 0;
            evt.mem_addresses[lane] = 0;
            evt.store_data[lane] = 0;
            evt.mem_size[lane] = 0;
            evt.div_dividend[lane] = 0;
            evt.tlookup_indices[lane] = 0;
            continue;
        }

        uint32_t rs1_val = reg_file_.read(warp_id, lane, d.rs1);
        uint32_t rs2_val = reg_file_.read(warp_id, lane, d.rs2);
        uint32_t result = 0;

        switch (d.type) {
        case InstructionType::ALU_R:
            result = execute_alu(d.alu_op, rs1_val, rs2_val);
            break;

        case InstructionType::ALU_I:
            result = execute_alu(d.alu_op, rs1_val, static_cast<uint32_t>(d.imm));
            break;

        case InstructionType::LUI:
            result = static_cast<uint32_t>(d.imm);
            break;

        case InstructionType::AUIPC:
            result = pc + static_cast<uint32_t>(d.imm);
            break;

        case InstructionType::JAL:
            result = pc + 4;  // Return address (control resolved after the sweep)
            break;

        case InstructionType::JALR: {
            result = pc + 4;  // Return address (link written under has_rd below)
            // The target is uniform (checked above); record the first active lane's.
            uint32_t lane_target = (rs1_val + static_cast<uint32_t>(d.imm)) & ~1u;
            if (!jalr_target_set) {
                jalr_target = lane_target;
                jalr_target_set = true;
            }
            break;
        }

        case InstructionType::BRANCH:
            // Per-lane comparison (spec sec 2.6); uniform vs divergent is decided after
            // the sweep from taken_mask.
            if (evaluate_branch(d.branch_op, rs1_val, rs2_val)) {
                taken_mask |= (1u << lane);
            }
            break;

        case InstructionType::LOAD: {
            uint32_t addr = rs1_val + static_cast<uint32_t>(d.imm);
            evt.mem_addresses[lane] = addr;
            evt.mem_size[lane] = mem_access_size(d.mem_op);
            evt.is_load = true;
            result = execute_load(d.mem_op, addr);
            break;
        }

        case InstructionType::STORE: {
            uint32_t addr = rs1_val + static_cast<uint32_t>(d.imm);
            evt.mem_addresses[lane] = addr;
            evt.store_data[lane] = rs2_val;
            evt.mem_size[lane] = mem_access_size(d.mem_op);
            evt.is_store = true;
            execute_store(d.mem_op, addr, rs2_val);
            break;
        }

        case InstructionType::MUL:
            result = execute_mul(d.muldiv_op, rs1_val, rs2_val);
            break;

        case InstructionType::DIV:
            // The dividend sets the timing model's divide iteration count (DivideUnit);
            // the divisor does not affect it.
            evt.div_dividend[lane] = rs1_val;
            result = execute_div(d.muldiv_op, rs1_val, rs2_val);
            break;

        case InstructionType::TMMA: {
            // TMMA.LO/HI (spec sec 2.2). Tensor ops are warp-uniform and run once, under
            // lane 0, from lane 0's a_base (rs1) and b_base (the rd field, which the
            // decoder routes to rs2; spec sec 4.4).
            if (lane == 0) {
                uint32_t a_base = rs1_val;
                uint32_t b_base = rs2_val;
                // Operand bases for the timing model's SMEM streamer (spec sec 4.6.1).
                evt.tensor_a_base = a_base;
                evt.tensor_b_base = b_base;
                // The operand alignment rule (spec sec 4.6.1), checked before the tile is
                // consumed.
                if (!tensor_operand_aligned(a_base) ||
                    !tensor_operand_aligned(b_base)) {
                    latch_panic(warp_id, pc, isa::PANIC_TENSOR_OPERAND_ALIGN);
                    break;
                }
                // Tile rows are stored under the XOR row swizzle (spec sec 2.2) that
                // isa::tensor_tile_row_addr() encodes; bytes are linear within a row.
                std::array<std::array<int8_t, TENSOR_ARRAY_DIM>, TENSOR_ARRAY_DIM> a_tile{};
                std::array<std::array<int8_t, TENSOR_ARRAY_DIM>, TENSOR_ARRAY_DIM> b_tile{};
                for (uint32_t i = 0; i < TENSOR_ARRAY_DIM; ++i) {
                    const uint32_t a_row = isa::tensor_tile_row_addr(a_base, i);
                    for (uint32_t k = 0; k < TENSOR_ARRAY_DIM; ++k) {
                        a_tile[i][k] =
                            static_cast<int8_t>(shared_mem_.read_byte(a_row + k));
                    }
                }
                for (uint32_t k = 0; k < TENSOR_ARRAY_DIM; ++k) {
                    const uint32_t b_row = isa::tensor_tile_row_addr(b_base, k);
                    for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j) {
                        b_tile[k][j] =
                            static_cast<int8_t>(shared_mem_.read_byte(b_row + j));
                    }
                }
                auto tile = execute_tmma_tile(a_tile, b_tile);
                // Wrap (base + imm) once (spec sec 2.2); the accumulate rows are
                // effective_row + i with no re-wrap, so rows past the last are dropped
                // (spec sec 7.1).
                const uint32_t effective_row =
                    (tmem_base_[warp_id] + d.tmem_row) & 0xFFFu;
                // The resolved row rides the timing model's orchestrator FIFO entry
                // (spec sec 4.6.1).
                evt.tensor_row = effective_row;
                for (uint32_t i = 0; i < TENSOR_ARRAY_DIM; ++i) {
                    tmem_.accumulate_half(effective_row + i, d.tmma_hi, tile[i].data());
                }
            }
            break;
        }

        case InstructionType::TMEM_LOAD: {
            // TMEMLD: tmem[row] <- 32 consecutive SMEM words at gpr[rs1] (the
            // immediate is NOT added to the address; imm12 is entirely the
            // TMEM row, spec sec 2.2.1). Warp-uniform: addr is lane 0's rs1.
            if (lane == 0) {
                uint32_t addr = rs1_val;
                // Burst base for the streamer bank model (spec sec 4.6.1);
                // TMEMLD has no second operand, so tensor_b_base stays 0.
                evt.tensor_a_base = addr;
                // The burst is aligned bank-row reads (spec sec 2.2.1), so the operand
                // alignment rule applies.
                if (!tensor_operand_aligned(addr)) {
                    latch_panic(warp_id, pc, isa::PANIC_TENSOR_OPERAND_ALIGN);
                    break;
                }
                std::array<uint32_t, TMEM_BANKS> words{};
                for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
                    words[c] = shared_mem_.read32(addr + 4 * c);
                }
                // Base-relative row, wrapped once (spec sec 2.2).
                const uint32_t effective_row =
                    (tmem_base_[warp_id] + d.tmem_row) & 0xFFFu;
                evt.tensor_row = effective_row;
                tmem_.load_row(effective_row, words);
            }
            break;
        }

        case InstructionType::TMEM_READ:
            // TMEMRD: gpr_lane_c[rd] <- tmem[row][c] for every lane. Naturally
            // per-lane (unlike the other tensor ops): each lane's result is a
            // different TMEM column, written to the GPRF below via has_rd.
            // Base-relative row, wrapped once (spec sec 2.2); an out-of-range
            // row reads back zero (sec 7.1 clamp).
        {
            const uint32_t effective_row =
                (tmem_base_[warp_id] + d.tmem_row) & 0xFFFu;
            // Warp-uniform (every lane resolves the same row); the repeated
            // assignment across lanes writes the same value.
            evt.tensor_row = effective_row;
            result = tmem_.read(effective_row, lane);
            break;
        }

        case InstructionType::TMEM_ZERO:
            // TMEMZ: tmem[row][*] <- 0. Warp-uniform, no operands.
            // Base-relative row, wrapped once (spec sec 2.2).
            if (lane == 0) {
                const uint32_t effective_row =
                    (tmem_base_[warp_id] + d.tmem_row) & 0xFFFu;
                evt.tensor_row = effective_row;
                tmem_.zero_row(effective_row);
            }
            break;

        case InstructionType::TMEMBASE:
            // TMEMBASE (spec sec 2.2): latch the warp's TMEM base (carried in
            // d.tmem_row) for its later TMEM row references. Executing at issue makes
            // it visible to exactly those, so it needs no issue gate (spec sec 2.5).
            if (lane == 0) {
                tmem_base_[warp_id] = static_cast<uint16_t>(d.tmem_row & 0xFFFu);
            }
            break;

        case InstructionType::TWAIT:
            // Issue-stage gate only (like BARRIER): functionally a no-op. The
            // outstanding-tensor-counter wait is enforced entirely by the
            // warp scheduler (spec sec 2.5), not by any state change here.
            break;

        case InstructionType::COPY_SHAPE:
            // CPSHAPE (spec sec 2.7): latch the warp's copy shape. Nothing is validated
            // here; legality belongs to the whole descriptor and is checked at the
            // consuming CPASYNC.
            if (lane == 0) {
                const isa::CopyShapeFields fields = isa::unpack_copy_shape(rs2_val);
                CopyShape shape;
                shape.stride = rs1_val;
                shape.row_bytes = fields.row_bytes;
                shape.rows = fields.rows;
                shape.mode = fields.mode;
                copy_shape_[warp_id] = shape;
            }
            break;

        case InstructionType::COPY_ASYNC: {
            // CPASYNC (spec sec 2.7): one 2D global->SMEM copy from lane 0's source G
            // (rs1) and destination D (rs2). The whole copy happens here, at issue; the
            // timing model's copy engine models only its cycles.
            if (lane == 0) {
                const uint32_t src_base = rs1_val;
                const uint32_t dest_base = rs2_val;
                const CopyShape shape = copy_shape_[warp_id];
                // The resolved descriptor for the timing model, captured before the
                // legality gate so a faulting descriptor is still traced.
                evt.copy_src_base = src_base;
                evt.copy_dest_base = dest_base;
                evt.copy_row_stride = shape.stride;
                evt.copy_shape_packed = isa::pack_copy_shape(
                    shape.rows, shape.row_bytes, shape.mode);
                // Descriptor legality (spec sec 2.7), checked before any byte moves.
                const bool mode_ok = shape.mode == isa::COPY_MODE_LINEAR ||
                                     shape.mode == isa::COPY_MODE_TILE;
                bool legal = mode_ok && shape.rows >= 1 &&
                             shape.row_bytes >= 4 &&
                             (shape.row_bytes % 4u) == 0 &&
                             (shape.stride % 4u) == 0 && (src_base % 4u) == 0;
                if (legal && shape.mode == isa::COPY_MODE_LINEAR) {
                    legal = (dest_base % 4u) == 0;
                }
                if (legal && shape.mode == isa::COPY_MODE_TILE) {
                    legal = (shape.row_bytes % 16u) == 0 &&
                            (dest_base % 256u) == 0;
                }
                // A row's covering-line count may not exceed copy_engine_max_inflight:
                // the engine holds all of a row's line buffers until the row is written,
                // so a longer row would wedge it (spec sec 2.7.2, 4.6.2). The worst row
                // need not be row 0; the line offset of row r is periodic in r with
                // period line / gcd(S mod line, line), so probing min(R, period) rows is
                // exact (spec sec 2.7.2).
                if (legal && config_.cache_line_size_bytes != 0) {
                    const uint32_t line = config_.cache_line_size_bytes;
                    const uint32_t period =
                        line / std::gcd(shape.stride % line, line);
                    const uint32_t probes = std::min(shape.rows, period);
                    uint32_t worst_lines = 0;
                    for (uint32_t r = 0; r < probes; ++r) {
                        // The same 32-bit row-base wrap and isa::copy_row_lines() the
                        // engine's walker uses.
                        worst_lines = std::max(
                            worst_lines,
                            isa::copy_row_lines(src_base + r * shape.stride,
                                                shape.row_bytes, line));
                    }
                    legal = worst_lines <= config_.copy_engine_max_inflight;
                }
                if (!legal) {
                    latch_panic(warp_id, pc, isa::PANIC_COPY_DESC);
                    break;
                }
                // Source bounds (cause 0x7): every row is checked first, so a partly
                // out-of-bounds descriptor writes nothing. 64-bit arithmetic keeps a
                // wrapping G + r*S from aliasing back into range.
                bool src_in_bounds = true;
                for (uint32_t r = 0; r < shape.rows && src_in_bounds; ++r) {
                    const uint64_t row_addr = static_cast<uint64_t>(src_base) +
                                              static_cast<uint64_t>(r) * shape.stride;
                    src_in_bounds =
                        row_addr + shape.row_bytes <= 0xFFFFFFFFull &&
                        memory_->in_bounds(static_cast<uint32_t>(row_addr),
                                          shape.row_bytes);
                }
                if (!src_in_bounds) {
                    latch_panic(warp_id, pc, isa::PANIC_MEM_OOB);
                    break;
                }
                // LINEAR packs rows contiguously; TILE scatters through
                // isa::copy_tile_dest_addr(). An out-of-range destination byte is
                // dropped, as for SHST (spec sec 5.7).
                for (uint32_t r = 0; r < shape.rows; ++r) {
                    const uint32_t row_src = src_base + r * shape.stride;
                    for (uint32_t j = 0; j < shape.row_bytes; ++j) {
                        const uint32_t dest =
                            shape.mode == isa::COPY_MODE_TILE
                                ? isa::copy_tile_dest_addr(dest_base,
                                                           shape.row_bytes, r, j)
                                : dest_base + r * shape.row_bytes + j;
                        shared_mem_.write_byte(dest, memory_->read8(row_src + j));
                    }
                }
            }
            break;
        }

        case InstructionType::COPY_WAIT:
            // Issue-stage gate only, like TWAIT: functionally a no-op; the warp
            // scheduler enforces the outstanding-copy wait (spec sec 2.5).
            break;

        case InstructionType::SETRPC:
        case InstructionType::JOIN:
            // No per-lane effect: the mask/stack mutation and redirect outcome
            // are resolved once after the lane sweep (spec sec 2.6).
            break;

        case InstructionType::TLOOKUP: {
            uint32_t index = rs1_val + static_cast<uint32_t>(d.imm);
            evt.tlookup_indices[lane] = index;
            evt.is_tlookup = true;
            result = lookup_table_.read(index);
            break;
        }

        case InstructionType::SFU: {
            // Unified PWL special function (spec sec 2.3). The bit-exact
            // evaluator reads the descriptor selected by sfu_func_id and the
            // segment table, both host-loaded into the lookup-table BRAM.
            evt.is_sfu = true;
            evt.sfu_func_id = d.sfu_func_id;
            result = sfu_evaluate(lookup_table_, d.sfu_func_id, rs1_val);
            break;
        }

        case InstructionType::SHARED_LOAD: {
            // SHLD (spec sec 2.4): a word load; SharedMemory::read32() ignores the low
            // two address bits. is_shared_load, not is_load, routes it to the
            // shared-memory unit, so the global coalescer never sees it.
            uint32_t addr = rs1_val + static_cast<uint32_t>(d.imm);
            evt.mem_addresses[lane] = addr;
            evt.mem_size[lane] = 4;
            evt.is_shared_load = true;
            result = shared_mem_.read32(addr);
            break;
        }

        case InstructionType::SHARED_STORE: {
            // SHST: as SHLD; is_shared_store routes it to the shared-memory unit.
            uint32_t addr = rs1_val + static_cast<uint32_t>(d.imm);
            evt.mem_addresses[lane] = addr;
            evt.store_data[lane] = rs2_val;
            evt.mem_size[lane] = 4;
            evt.is_shared_store = true;
            shared_mem_.write32(addr, rs2_val);
            break;
        }

        case InstructionType::CSR: {
            evt.is_csr = true;
            evt.csr_addr = d.csr_addr;
            switch (d.csr_addr) {
                case isa::CSR_WARP_ID:   result = warp_id;           break;
                case isa::CSR_LANE_ID:   result = lane;              break;
                case isa::CSR_NUM_WARPS: result = config_.num_warps; break;
                case isa::CSR_SM_ID:     result = config_.sm_id;     break;
                case isa::CSR_NUM_SMS:   result = config_.num_sms;   break;
                default:                 result = 0;                  break;
            }
            break;
        }

        case InstructionType::ECALL:
            if (lane == 0) {
                evt.is_ecall = true;
                warp_active_[warp_id] = false;
            }
            break;

        case InstructionType::EBREAK:
            if (lane == 0) {
                evt.is_ebreak = true;
                evt.panic_cause = reg_file_.read(warp_id, 0, 31);  // r31 lane 0
                latch_panic(warp_id, pc, evt.panic_cause);
            }
            break;

        case InstructionType::FENCE:
            break;

        // All-warp barrier: functionally a no-op, since the warp scheduler's issue gate
        // enforces the ordering and issue order is execution order (spec sec 2.5).
        case InstructionType::BARRIER:
            break;

        // Grid-wide barrier: a no-op for the same reason, with the issue-stage park and
        // the machine-level release enforcing the order (spec sec 2.5).
        case InstructionType::GBARRIER:
            break;

        // Unreachable: an INVALID faults before the sweep (above).
        case InstructionType::INVALID:
            break;
        }

        evt.results[lane] = result;

        // GPRF write. TMEM writers have has_rd = false and write TMEM in their cases.
        if (d.has_rd && d.rd != 0 && d.type != InstructionType::ECALL &&
            d.type != InstructionType::EBREAK && d.type != InstructionType::BRANCH &&
            d.type != InstructionType::STORE && d.type != InstructionType::FENCE &&
            d.type != InstructionType::INVALID) {
            reg_file_.write(warp_id, lane, d.rd, result);
        }
    }

    // Control-flow resolution (spec sec 2.6), once per instruction after the lane sweep.
    // JAL/JALR never diverge; a conditional branch is uniform or pushes the armed rpc;
    // JOIN drains matching stack entries. SETRPC only arms, after this switch.
    switch (d.type) {
    case InstructionType::JAL:
        evt.is_branch = true;
        evt.branch_taken = true;
        evt.branch_target = pc + static_cast<uint32_t>(d.imm);
        break;

    case InstructionType::JALR:
        // Uniform: a non-uniform target faulted 0x4 before the sweep.
        evt.is_branch = true;
        evt.branch_taken = true;
        evt.branch_target = jalr_target;
        break;

    case InstructionType::BRANCH:
        evt.is_branch = true;
        evt.branch_target = pc + static_cast<uint32_t>(d.imm);
        // A branch taken by any lane to a target that is not 4-byte aligned faults 0x9
        // before the divergence resolution, so it never pushes the stack. A branch no
        // lane takes never faults (RISC-V semantics).
        if (taken_mask != 0 && (evt.branch_target & 0x3u)) {
            latch_panic(warp_id, pc, isa::PANIC_MISALIGNED);
            break;
        }
        if (taken_mask == 0 || taken_mask == mask) {
            // Uniform: the scalar branch_taken/branch_target fields drive the redirect.
            evt.branch_taken = (taken_mask == mask);
            evt.div_outcome = DivergenceOutcome::UNIFORM_BRANCH;
        } else if (!armed.valid) {
            // Divergent with no armed SETRPC: the pass failed to instrument this
            // branch (or hand-asm forgot SETRPC) — there is no reconvergence PC.
            latch_panic(warp_id, pc, isa::PANIC_DIVERGENT_NO_RPC);
        } else {
            // Divergent: park the taken lanes and continue at the fall-through
            // with the not-taken lanes. The entry drains at the armed rpc's JOIN.
            if (!push_div_stack(warp_id, armed.addr, evt.branch_target,
                                taken_mask, mask)) {
                latch_panic(warp_id, pc, isa::PANIC_DIV_STACK_OVERFLOW);
                break;
            }
            active_mask_[warp_id] = mask & ~taken_mask;
            evt.branch_taken = false;  // not-taken side runs first
            evt.div_outcome = DivergenceOutcome::DIVERGE_PUSH;
            evt.div_next_pc = pc + 4;
        }
        break;

    case InstructionType::JOIN: {
        // Drain every top-of-stack entry whose rpc matches this JOIN's address.
        // A spent entry (other_mask == 0) merges (restore its mask, pop, keep
        // draining — several same-rpc entries from a divergent loop can merge in
        // one JOIN). A live entry switches execution to its parked group (and is
        // marked spent, staying on the stack until the group returns to merge).
        bool did_switch = false;
        bool did_merge = false;
        uint32_t merged_entries = 0;  // pops on the MERGE path (spec sec 2.6)
        while (!div_stack_[warp_id].empty() &&
               div_stack_[warp_id].back().rpc == pc) {
            DivStackEntry& top = div_stack_[warp_id].back();
            if (top.other_mask != 0) {
                active_mask_[warp_id] = top.other_mask;
                evt.div_next_pc = top.other_pc;
                top.other_mask = 0;  // spent; entry stays for the later merge
                did_switch = true;
                break;
            }
            active_mask_[warp_id] = top.restore_mask;
            div_stack_[warp_id].pop_back();
            did_merge = true;
            ++merged_entries;
        }
        if (did_switch) {
            evt.div_outcome = DivergenceOutcome::JOIN_SWITCH;
            // Entries merged before the switch: a timing hint for the stack's pop
            // cost (spec sec 2.6). The drain above is atomic.
            evt.join_entries_drained = merged_entries;
        } else if (did_merge) {
            evt.div_outcome = DivergenceOutcome::JOIN_MERGE;
            evt.div_next_pc = pc + 4;  // reconverged; fall through
            // Entries drained: a timing hint for the stack's pop cost (spec sec 2.6).
            evt.join_entries_drained = merged_entries;
        } else {
            // Top-of-stack rpc did not match (a skipped-SETRPC path legitimately
            // reaches another region's JOIN) or the stack is empty: no-op.
            evt.div_outcome = DivergenceOutcome::JOIN_NOP;
        }
        break;
    }

    default:
        break;
    }

    // Re-derive the armed reconvergence slot for the NEXT instruction: SETRPC
    // arms {rpc = pc + sext(B-imm)}; every other instruction (including a branch
    // that just consumed the arm) clears it (spec sec 2.6).
    if (d.type == InstructionType::SETRPC) {
        armed_rpc_[warp_id] = ArmedRpc{true, pc + static_cast<uint32_t>(d.imm)};
    } else {
        armed_rpc_[warp_id] = ArmedRpc{};
    }

    return evt;
}

} // namespace gpu_sim
