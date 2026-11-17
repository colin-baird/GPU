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

// The fully-converged active mask: every lane in the warp active. A warp with
// no divergence carries this mask on every instruction, which is what makes a
// uniform binary bit-identical to the pre-divergence model.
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

    // TMEM and the scratchpad are NOT touched: TMEM is zeroed by CTRL.RESET
    // only and persists across launches, and the scratchpad is cleared by
    // neither (spec sec 6.6). Both carry the previous launch's contents into
    // this one, exactly as the hardware's block RAMs do.

    for (uint32_t w = 0; w < MAX_WARPS; ++w) {
        // Every warp starts fully converged: all 32 lanes active, no armed rpc,
        // empty stack.
        active_mask_[w] = FULL_ACTIVE_MASK;
        armed_rpc_[w] = ArmedRpc{};
        div_stack_[w].clear();
        // Per-warp TMEM base resets to 0 on every kernel launch (spec sec 2.2,
        // 6.6), so a binary that never issues TMEMBASE addresses rows exactly
        // as the literal imm12 even after a launch that moved its base.
        tmem_base_[w] = 0;
        // Per-warp copy shape resets to the all-zero (illegal) descriptor on
        // every kernel launch, so a CPASYNC before the launch's first CPSHAPE
        // faults instead of inheriting a previous launch's shape.
        copy_shape_[w] = CopyShape{};
        if (w < config.num_warps) {
            warp_active_[w] = true;
            reg_file_.init_warp(w, config.kernel_args);
        } else {
            warp_active_[w] = false;
        }
    }
}

// CTRL.RESET (spec sec 6.6). TMEM is zeroed; the scratchpad's contents are
// undefined after a reset, which the model makes visible by poisoning it.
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
    // First-latch-wins (contract §4). Once a fault is latched, a later fault
    // never overwrites its cause/warp/pc. This enforces the priority rule: an
    // execute-registered fault (older in program order, provably on the
    // committed path) beats any later trigger. With EBREAK unified into the
    // functional execute() path (issue-registered, spec §4.8), single-issue
    // already serializes fault sources, but the guard stays as the invariant.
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
        // Inactive lanes write nothing and therefore collide with nothing
        // (spec sec 2.6) -- the same exclusion the coalescer's residual mask
        // applies on the store side.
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
                // Fatal: a plain std::runtime_error, the codebase's
                // "programming error, abandon the run" mechanism
                // (cpp_coding_standard.md sec Error Handling), matching the
                // TMEMRD same-warp hazard checker. Deliberately NOT an
                // architectural panic cause -- the rule is undefined behavior,
                // not a hardware fault, and the checker has no RTL analog.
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

    // Belt-and-braces (contract §3): once any fault is latched, no further
    // instruction functionally executes — register/memory state at PANIC_PC
    // reflects exactly the instructions issued before the fault. The timing
    // backend already guarantees this (single-issue + the top-of-tick
    // issue-inhibit never re-enters execute() after a fault); this guard makes
    // it structural for every caller (notably the functional-only backend) and
    // is side-effect-free — it returns a default event and does not advance the
    // sequence counter.
    if (panicked_) return evt;

    evt.sequence_number = sequence_counter_++;

    // Runaway-PC fault (spec §4.8.4 point 8): a committed-path fetch past the
    // end of instruction memory latches cause 0x8 with no architectural effect,
    // rather than throwing. The speculative timing fetch tolerates the same OOB
    // benignly via InstructionMemory::read_relaxed(); only this issue-path fetch
    // registers the fault.
    if (!instr_mem_.in_bounds(pc)) {
        latch_panic(warp_id, pc, isa::PANIC_FETCH_OOB);
        return evt;
    }

    uint32_t instr_word = instr_mem_.read(pc);
    evt.decoded = Decoder::decode(instr_word);
    const auto& d = evt.decoded;

    const uint32_t mask = active_mask_[warp_id];
    evt.active_mask = mask;

    // The reconvergence PC armed by a preceding SETRPC (spec sec 2.6). A
    // divergent branch consumes it; every instruction re-derives the armed slot
    // for the NEXT instruction at the end of execute() (SETRPC arms, everything
    // else clears — the pass guarantees SETRPC is adjacent to its branch).
    const ArmedRpc armed = armed_rpc_[warp_id];

    // Uniform-only contract (spec sec 2.6): tensor ops, the copy-engine ops,
    // BARRIER, GBARRIER, and the whole-warp control ops (ECALL/EBREAK) require a full
    // active mask. A partial mask means a warp-uniform op was placed inside a
    // divergent region — a fatal error. TMEMRD is deliberately absent: it is
    // genuinely per-lane, and masked lanes simply do not read.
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

    // Memory alignment + out-of-bounds pre-check (spec §2.1, §4.8.4 point 8,
    // causes 0x9/0x7). Validate every active lane's effective address BEFORE the
    // main sweep commits any lane's read or write, so a fault suppresses ALL of
    // the instruction's architectural effects (no partial-lane store, no rd
    // write) — the faulting instruction's own writes are suppressed. For each
    // active lane in lane order, ALIGNMENT is checked first, then bounds; the
    // first violating lane determines the latched cause (0x9 misaligned before
    // 0x7 OOB within a lane). Natural alignment (LW/SW 4-byte, LH/LHU/SH 2-byte,
    // byte access always aligned) also guarantees no 128-byte line crossing
    // (§5.2), so that pipeline assumption is enforced here rather than assumed.
    // Address-only and cheap. Shared-memory (SHLD/SHST) is intentionally
    // excluded: the scratchpad is word-masked and clamp-tolerant (§5.7) with no
    // fault path.
    //
    // The same pass carries the cheap screen for the store path's same-byte
    // collision rule (spec §5.2): active lanes whose byte ranges run strictly
    // ascending and non-overlapping cannot name a common byte, which is the
    // shape of every coalesced store, so the O(n log n) checker below runs only
    // on the accesses that shape does not cover.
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

    // Same-byte store-collision check (spec §5.2). Hoisted above the lane sweep
    // so it observes the whole warp store — a collision spans the store, not a
    // beat — and so no byte has committed when it faults.
    if (d.type == InstructionType::STORE && !store_ranges_disjoint) {
        check_store_byte_collisions(warp_id, pc, d, mask);
    }

    // Control-flow target own-write suppression (spec §4.8.4 point 3b, causes
    // 0x4/0x9). An indirect/unconditional jump whose OWN link-register write
    // (pc+4 to rd) would otherwise commit in the lane sweep is checked here,
    // BEFORE the sweep, so a fault latches with zero architectural mutation.
    //
    // JALR: active lanes must agree on the computed target (non-uniform ⇒ 0x4),
    // and the shared target must be 4-byte aligned. JALR masks only bit 0
    // (RV32I), so a target ≡ 2 (mod 4) is reachable and is an
    // instruction-address-misaligned fault (0x9). Uniformity is checked first —
    // a non-uniform jump has no single target to align-check.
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

    // JAL: unconditional taken jump to pc + sext(J-imm). The J-immediate is a
    // multiple of 2, so a target ≡ 2 (mod 4) is reachable and faults 0x9. Hoist
    // above the lane sweep so the link write (pc+4 to rd) is suppressed.
    if (d.type == InstructionType::JAL) {
        uint32_t target = pc + static_cast<uint32_t>(d.imm);
        if (target & 0x3u) {
            latch_panic(warp_id, pc, isa::PANIC_MISALIGNED);
            return evt;
        }
    }

    // Per-lane control accumulators, resolved after the lane sweep. BRANCH
    // builds a taken-mask over the active lanes; JALR uniformity was already
    // proven in the pre-pass above, so the sweep just records the shared target.
    uint32_t taken_mask = 0;
    bool jalr_target_set = false;
    uint32_t jalr_target = 0;

    for (LaneId lane = 0; lane < WARP_SIZE; ++lane) {
        // Inactive lanes have NO architectural effect: no register write, no
        // memory access, no TLOOKUP/TMEM read. Their per-lane TraceEvent arrays
        // are zeroed deterministically so a masked lane can never leak a stale
        // value into the timing model.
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
            // Uniformity was proven in the pre-pass, so record the shared target
            // (from the first active lane) for the post-sweep redirect.
            uint32_t lane_target = (rs1_val + static_cast<uint32_t>(d.imm)) & ~1u;
            if (!jalr_target_set) {
                jalr_target = lane_target;
                jalr_target_set = true;
            }
            break;
        }

        case InstructionType::BRANCH:
            // Per-lane comparison (spec sec 2.6): active lanes that take the
            // branch join the taken-mask. The uniform-vs-divergent decision is
            // made after the sweep from taken_mask.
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
            // Capture the raw per-lane dividend for the timing model's radix-2
            // leading-zero-skip early-out (mirrors the mem_addresses /
            // tlookup_indices per-lane capture pattern). The iteration-count
            // policy lives in DivideUnit::accept(); the functional model only
            // forwards the value. The divisor is not captured — a standard FSM
            // divider's iteration count is divisor-independent.
            evt.div_dividend[lane] = rs1_val;
            result = execute_div(d.muldiv_op, rs1_val, rs2_val);
            break;

        case InstructionType::TMMA: {
            // TMMA.LO/HI: 16x16x16 weight-stationary tile matmul (spec sec
            // 2.2). Every tensor instruction is warp-uniform: a_base/b_base
            // are read from lane 0 only, so the actual work happens once per
            // instruction (guarded by lane==0) rather than once per lane.
            // rs1_val/rs2_val above already carry a_base/b_base AT LANE 0 when
            // lane==0 (rs2 was set to the rd-field mux value by the decoder,
            // spec sec 4.4).
            if (lane == 0) {
                uint32_t a_base = rs1_val;
                uint32_t b_base = rs2_val;
                // Capture the raw operand bases for the timing model's SMEM
                // streamer bank model (spec sec 4.6.1). Pure observation --
                // the architectural effect below is unchanged.
                evt.tensor_a_base = a_base;
                evt.tensor_b_base = b_base;
                // Operand bank-row alignment (spec sec 4.6.1). The staging
                // buffer fills with ALIGNED bank-row reads, so an aligned base
                // makes a tile a fixed 2-read fill; an unaligned one straddles
                // and needs 3, which would force a variable-length fill
                // sequencer into the orchestrator. Enforced rather than
                // absorbed so that control stays fixed-length -- the cost to
                // software is nil (every kernel already stages 256-B-aligned
                // tiles). Checked before the tile is consumed so a violating
                // kernel faults instead of silently costing an extra fetch.
                if (!tensor_operand_aligned(a_base) ||
                    !tensor_operand_aligned(b_base)) {
                    latch_panic(warp_id, pc, isa::PANIC_TENSOR_OPERAND_ALIGN);
                    break;
                }
                // Tile rows are stored under the intra-tile XOR row swizzle
                // (spec sec 2.2): logical row r lives at the 16-B chunk
                // isa::tensor_tile_row_addr(base, r) derives from the operand
                // base's bits 10:8 -- one 3-bit extract in hardware, no
                // side-band state. Row bytes stay linear within a chunk.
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
                // Resolve the TMEM base once (spec sec 2.2): wrap (base + imm)
                // to 12 bits, then sweep the 16 accumulate rows as
                // effective_row + i with NO re-wrap — rows past the last hit
                // the sec 7.1 clamp (out-of-range write dropped).
                const uint32_t effective_row =
                    (tmem_base_[warp_id] + d.tmem_row) & 0xFFFu;
                // Publish the resolved row for the timing model (spec sec
                // 4.6.1): the orchestrator FIFO entry carries it, and the TMEM
                // accumulate-read schedule the TMEMRD parity issue gate
                // projects is derived from it.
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
                // TMEMLD's burst is specified as a SINGLE full-bandwidth
                // bank-row read (spec sec 2.2.1). An unaligned base would span
                // two rows and break exactly that claim, so the same alignment
                // contract applies.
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
            // TMEMBASE imm12: latch the issuing warp's per-warp TMEM base
            // register (spec sec 2.2). Warp-uniform, no per-lane effect; the
            // 12-bit base (carried in d.tmem_row) is applied to every LATER
            // TMEM row reference. Because the functional model executes at
            // issue in program order, this base is visible to every subsequent
            // TMEM op and to no earlier one — hence no hazard, no scoreboard
            // bit, no issue gate (spec sec 2.5).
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
            // CPSHAPE rs1, rs2: latch the issuing warp's copy shape (spec sec
            // 2.7). Warp-uniform, no per-lane effect and no GPRF write; the
            // stride comes from rs1 and the {row_bytes, rows, mode} triple is
            // unpacked from rs2. NOTHING is validated here: legality is a
            // property of the whole descriptor (shape + bases), so it is
            // checked once at the consuming CPASYNC. Because the functional
            // model executes at issue in program order, this shape is visible
            // to every LATER CPASYNC of this warp and to no earlier one.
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
            // CPASYNC rs1, rs2: enqueue one 2D global->SMEM copy descriptor
            // (spec sec 2.7). Warp-uniform: G/D are read from lane 0 only.
            // Architecturally the whole copy happens HERE, at issue, in program
            // order -- exactly like TMMA's tile matmul. The timing-model copy
            // engine models only the cycles.
            if (lane == 0) {
                const uint32_t src_base = rs1_val;
                const uint32_t dest_base = rs2_val;
                const CopyShape shape = copy_shape_[warp_id];
                // Publish the fully resolved descriptor for the timing model
                // (the tensor_a_base precedent). Pure observation -- captured
                // before the legality gate so a faulting descriptor is still
                // visible to a trace consumer.
                evt.copy_src_base = src_base;
                evt.copy_dest_base = dest_base;
                evt.copy_row_stride = shape.stride;
                evt.copy_shape_packed = isa::pack_copy_shape(
                    shape.rows, shape.row_bytes, shape.mode);
                // Descriptor legality (spec sec 2.7). The engine's address
                // generator is fixed-function: it walks whole 32-bit words out
                // of aligned global lines into whole SMEM words, and in TILE
                // mode it needs 16-B chunks landing in 256-B tile slots for the
                // self-keyed XOR to stay a per-tile row permutation. Everything
                // below is that contract, checked BEFORE any byte moves so a
                // violating kernel faults with zero architectural effect.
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
                // A row must FIT THE LINE-BUFFER FILE (spec sec 2.7.2): its
                // covering-line count may not exceed copy_engine_max_inflight.
                // The engine holds every one of a row's line buffers until the
                // whole row has landed and been written (spec sec 4.6.2), so a
                // longer row could never assemble -- it would wedge the walker
                // rather than run slowly, which is why this is a legality rule
                // and not a throughput property.
                //
                // THE WORST ROW IS NOT ALWAYS ROW 0. The count depends on r
                // only through the intra-line offset (G + r*S) mod line, so a
                // word-aligned G with a small S walks the offset up as r grows
                // (S = 4 puts row 31 at offset 124 where row 0 sits at 0). That
                // sequence is periodic in r with period line / gcd(S mod line,
                // line) -- gcd(0, line) is line, so a stride of whole lines
                // falls out of the same expression as period 1 -- and the
                // alignment rules above already force S % 4 == 0, so the period
                // is at most line/4 (32 at the default geometry) and probing
                // min(R, period) rows is exact.
                if (legal && config_.cache_line_size_bytes != 0) {
                    const uint32_t line = config_.cache_line_size_bytes;
                    const uint32_t period =
                        line / std::gcd(shape.stride % line, line);
                    const uint32_t probes = std::min(shape.rows, period);
                    uint32_t worst_lines = 0;
                    for (uint32_t r = 0; r < probes; ++r) {
                        // The row base wraps at 32 bits exactly as the engine's
                        // address generator computes it, and the covering-line
                        // count is the timing model's own closed form (isa.h),
                        // so the bound cannot measure a row differently from
                        // the walker that has to hold it.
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
                // Global out-of-bounds follows the ordinary data-path
                // convention (cause 0x7): validate every source row's extent
                // first, so a partially-in-bounds descriptor writes nothing.
                // 64-bit arithmetic keeps a wrapping G + r*S from aliasing back
                // into range.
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
                // The copy itself. Destination addressing is the one thing that
                // differs between the modes: LINEAR packs rows contiguously,
                // TILE scatters through the shared closed form in isa.h (the
                // SAME function the engine's RTL address generator and the
                // tests use). SMEM writes go through the masked, clamp-tolerant
                // byte API -- an out-of-range destination is silently dropped,
                // exactly like SHST (spec sec 5.7); there is no SMEM fault path.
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
            // Issue-stage gate only, exactly like TWAIT: functionally a no-op.
            // The outstanding-copy-counter wait is enforced by the warp
            // scheduler (spec sec 2.5), not by any state change here.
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
            // SHLD: byte-addressed scratchpad load. Effective address is
            // rs1 + imm_i; SharedMemory::read32() masks the low two bits, so a
            // misaligned address silently maps to its containing word — the
            // ISA requires 4-byte alignment. The byte address is recorded in
            // mem_addresses[] for the SharedMemoryUnit's bank-conflict
            // analysis (bank = (addr >> 2) & (banks-1)); mem_size is 4. The
            // is_shared_load flag (not is_load) is what the AGU routes on, so
            // the global coalescer never sees this op.
            uint32_t addr = rs1_val + static_cast<uint32_t>(d.imm);
            evt.mem_addresses[lane] = addr;
            evt.mem_size[lane] = 4;
            evt.is_shared_load = true;
            result = shared_mem_.read32(addr);
            break;
        }

        case InstructionType::SHARED_STORE: {
            // SHST: byte-addressed scratchpad store. Effective address is
            // rs1 + imm_s; SharedMemory::write32() masks the low two bits.
            // Out-of-bounds writes are silently dropped. The is_shared_store
            // flag routes the AGU push to the shared-memory FIFO.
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

        // All-warp synchronization. Functionally a no-op: the cross-warp
        // ordering it guarantees is enforced entirely by the warp scheduler's
        // issue gate (issue order == functional execution order), so no
        // architectural state changes here. PC advance happens via the normal
        // issue-time execute() return.
        case InstructionType::BARRIER:
            break;

        // Grid-wide synchronization across every SM of the launch. Functionally
        // a no-op for the same reason BARRIER is: the ordering it guarantees is
        // enforced by the issue-stage park and the machine-level release, which
        // together make issue order the execution order across the join. The
        // epoch's memory visibility is a property of the release, not of this
        // instruction's architectural effect.
        case InstructionType::GBARRIER:
            break;

        // Unreachable: an INVALID faults before the sweep (above).
        case InstructionType::INVALID:
            break;
        }

        evt.results[lane] = result;

        // Route the write to the GPRF under the has_rd guard. TMEM writes
        // (TMMA/TMEMLD/TMEMZ) are NOT routed here -- they write
        // FunctionalTensorMemory directly in their case bodies above and
        // always have has_rd=false, so they never reach this path.
        if (d.has_rd && d.rd != 0 && d.type != InstructionType::ECALL &&
            d.type != InstructionType::EBREAK && d.type != InstructionType::BRANCH &&
            d.type != InstructionType::STORE && d.type != InstructionType::FENCE &&
            d.type != InstructionType::INVALID) {
            reg_file_.write(warp_id, lane, d.rd, result);
        }
    }

    // Control-flow resolution (spec sec 2.6, armed-rpc scheme). Runs once after
    // the lane sweep so it sees the full taken-mask / JALR uniformity and
    // updates the warp's active mask and reconvergence stack in program order.
    // JAL/JALR keep the scalar branch fields (unconditional, no divergence); a
    // conditional branch is uniform (scalar fields) or divergent (push using the
    // armed rpc); JOIN drains matching stack entries. SETRPC only arms — handled
    // in the armed-slot update after this switch.
    switch (d.type) {
    case InstructionType::JAL:
        evt.is_branch = true;
        evt.branch_taken = true;
        evt.branch_target = pc + static_cast<uint32_t>(d.imm);
        break;

    case InstructionType::JALR:
        // Uniformity guaranteed by the pre-sweep pass (a non-uniform target
        // would have latched cause 0x4 and returned before any link write).
        evt.is_branch = true;
        evt.branch_taken = true;
        evt.branch_target = jalr_target;
        break;

    case InstructionType::BRANCH:
        evt.is_branch = true;
        evt.branch_target = pc + static_cast<uint32_t>(d.imm);
        // Instruction-address-misaligned (cause 0x9). A TAKEN branch to a target
        // PC that is not 4-byte aligned faults at the branch's issue with the
        // redirect suppressed; a conditional branch has no register write, so
        // nothing else to suppress. A NOT-taken branch (taken_mask == 0) never
        // faults even if its encoded target is misaligned (RISC-V semantics). The
        // check precedes the divergence resolution below, so a divergent branch
        // to a bad target latches 0x9 rather than pushing the reconvergence stack.
        if (taken_mask != 0 && (evt.branch_target & 0x3u)) {
            latch_panic(warp_id, pc, isa::PANIC_MISALIGNED);
            break;
        }
        if (taken_mask == 0 || taken_mask == mask) {
            // Uniform: every active lane agrees. Exactly today's behavior — the
            // scalar branch_taken/branch_target fields drive the redirect.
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
            // The spent run popped BEFORE the switch (0 for a switch into
            // the top). The timing model charges the RAM-backed stack's
            // one-cycle-per-pop cost for a run of two or more and defers the
            // switch's redirect behind the walk (spec sec 2.6); a run of one
            // resolves in the same cycle as a plain switch. Functional
            // semantics are UNCHANGED -- the drain above is still atomic;
            // this is a timing hint only.
            evt.join_entries_drained = merged_entries;
        } else if (did_merge) {
            evt.div_outcome = DivergenceOutcome::JOIN_MERGE;
            evt.div_next_pc = pc + 4;  // reconverged; fall through
            // Stamp how many entries this merge drained so the timing model can
            // charge the RAM-backed stack's one-cycle-per-pop cost (spec sec
            // 2.6). Functional semantics are UNCHANGED -- the drain above is
            // still atomic; this is a timing hint only.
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
