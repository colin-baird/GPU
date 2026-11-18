#pragma once

#include "gpu_sim/config.h"
#include "gpu_sim/trace_event.h"
#include "gpu_sim/functional/register_file.h"
#include "gpu_sim/functional/tensor_memory.h"
#include "gpu_sim/functional/memory.h"
#include <array>
#include <memory>
#include <vector>

namespace gpu_sim {

// The pending reconvergence PC armed by SETRPC (spec sec 2.6). SETRPC does not
// push; it arms this slot, which the immediately-following conditional branch
// consumes (or any other instruction clears). Architectural state per warp.
struct ArmedRpc {
    bool valid = false;
    uint32_t addr = 0;
};

// A reconvergence-stack entry (spec sec 2.6, armed-rpc scheme). Pushed by a
// divergent conditional branch: the not-taken lanes stay active and run the
// fall-through, while the taken lanes are parked in {other_pc, other_mask}. A
// JOIN whose address equals rpc switches active execution to the parked group
// (clearing other_mask so the entry is now spent), and later restores
// restore_mask (all lanes that were active at the branch) as reconvergence.
struct DivStackEntry {
    uint32_t rpc = 0;           // reconvergence PC (the JOIN address that drains this entry)
    uint32_t other_pc = 0;      // parked group's resume PC (the branch target)
    uint32_t other_mask = 0;    // parked lanes; set to 0 once switched-to (spent)
    uint32_t restore_mask = 0;  // full active mask at the branch, restored on merge
};

// The per-warp copy shape written by CPSHAPE and snapshotted by every later CPASYNC
// (spec sec 2.7). `stride` is the global row stride in bytes (CPSHAPE's rs1); the other
// fields are its rs2 word unpacked by isa::unpack_copy_shape(). The all-zero default is
// an illegal descriptor, so a CPASYNC before any CPSHAPE panics with PANIC_COPY_DESC.
struct CopyShape {
    uint32_t stride = 0;
    uint32_t rows = 0;
    uint32_t row_bytes = 0;
    uint32_t mode = 0;
};

// The architectural state of one SM and the executor for one warp instruction. Callers
// run execute() once per instruction at issue, in program order, and every architectural
// effect (register, TMEM, scratchpad and memory writes, mask and stack updates, panics)
// is applied there; the returned TraceEvent carries what the timing model needs to
// schedule it.
class FunctionalModel {
public:
    // Owning form: the model allocates its own external memory image, sized by
    // config.external_memory_size_bytes.
    explicit FunctionalModel(const SimConfig& config);

    // Shared form: the model executes over an external memory image it shares
    // with peer models. Every other piece of architectural state — register
    // file, TMEM, SMEM, instruction memory, lookup table, warp masks — stays
    // private, so a grid of SMs is a grid of these over one global address
    // space (spec sec 5.4, 6.8). `memory` must be non-null.
    FunctionalModel(const SimConfig& config, std::shared_ptr<FlatMemory> memory);

    TraceEvent execute(WarpId warp_id, uint32_t pc);

    FunctionalRegisterFile& register_file() { return reg_file_; }
    const FunctionalRegisterFile& register_file() const { return reg_file_; }
    FunctionalTensorMemory& tensor_memory() { return tmem_; }
    const FunctionalTensorMemory& tensor_memory() const { return tmem_; }
    FlatMemory& memory() { return *memory_; }
    const FlatMemory& memory() const { return *memory_; }
    // The external memory image as a shared handle, for building peer SMs over
    // the same global address space (the shared form of the constructor).
    std::shared_ptr<FlatMemory> memory_handle() const { return memory_; }
    InstructionMemory& instruction_memory() { return instr_mem_; }
    const InstructionMemory& instruction_memory() const { return instr_mem_; }
    LookupTable& lookup_table() { return lookup_table_; }
    const LookupTable& lookup_table() const { return lookup_table_; }
    SharedMemory& shared_memory() { return shared_mem_; }
    const SharedMemory& shared_memory() const { return shared_mem_; }

    bool is_warp_active(WarpId warp) const { return warp_active_[warp]; }
    void set_warp_active(WarpId warp, bool active) { warp_active_[warp] = active; }
    bool is_panicked() const { return panicked_; }
    uint32_t panic_warp() const { return panic_warp_; }
    uint32_t panic_cause() const { return panic_cause_; }
    uint32_t panic_pc() const { return panic_pc_; }
    void latch_panic(WarpId warp, uint32_t pc, uint32_t cause);

    // The tensor operand rule (spec sec 4.6.1): a TMMA/TMEMLD operand base is a multiple
    // of shared_mem_banks * 4 bytes, else PANIC_TENSOR_OPERAND_ALIGN.
    bool tensor_operand_aligned(uint32_t base) const {
        const uint32_t row_bytes = config_.shared_mem_banks * 4u;
        return row_bytes == 0 || (base % row_bytes) == 0;
    }

    // Per-warp TMEM base register written by TMEMBASE (spec sec 2.2): every TMEM row
    // reference of the warp resolves to (tmem_base(warp) + imm12) & 0xFFF, once, at issue.
    // The timing model's TMEM hazard checker reads it rather than keeping its own copy.
    uint16_t tmem_base(WarpId warp) const { return tmem_base_[warp]; }

    // Kernel launch (spec sec 6.2): seeds the register file, marks the
    // launched warps active, and clears the per-launch architectural state
    // (divergence state, TMEM base, copy shape, panic latch). TMEM and the
    // scratchpad persist from the previous launch (spec sec 6.6).
    void init_kernel(const SimConfig& config);

    // CTRL.RESET (spec sec 6.6): every warp inactive, TMEM zeroed, the
    // per-warp registers cleared, and the scratchpad poisoned (its contents
    // are undefined after a reset; SharedMemory::kPoisonWord).
    void reset();

    // The mask under which the warp's next instruction executes (spec sec 2.6); all ones
    // when the warp is converged.
    uint32_t active_mask(WarpId warp) const { return active_mask_[warp]; }

    // Deepest reconvergence stack seen on any warp since the last init_kernel()/reset()
    // (spec sec 2.6); observability only, mirrored into Stats::divergence_stack_peak.
    uint32_t divergence_stack_peak() const { return div_stack_peak_; }

private:
    // The steps of execute(), in order.
    bool passes_prechecks(const TraceEvent& evt, uint32_t& jalr_target);
    void execute_warp_uniform(TraceEvent& evt);
    void execute_tmma(TraceEvent& evt, uint32_t a_base, uint32_t b_base);
    bool copy_descriptor_legal(const CopyShape& shape, uint32_t src_base,
                               uint32_t dest_base) const;
    void execute_copy_async(TraceEvent& evt, uint32_t src_base, uint32_t dest_base);
    uint32_t execute_lane(TraceEvent& evt, LaneId lane, uint32_t& taken_mask);
    void resolve_control(TraceEvent& evt, uint32_t taken_mask, uint32_t jalr_target);

    // The TMEM row an imm12 names for the warp, wrapped once (spec sec 2.2).
    uint32_t effective_tmem_row(WarpId warp, uint16_t imm12) const;

    uint32_t execute_load(MemOp op, uint32_t addr);
    void execute_store(MemOp op, uint32_t addr, uint32_t data);
    uint8_t mem_access_size(MemOp op) const;

    // Same-byte store-collision checker (spec sec 5.2): two active lanes of one store
    // writing differing values to the same byte leave it undefined on hardware, so this
    // throws std::runtime_error; equal values are allowed. Read-only, and called before
    // any byte commits.
    void check_store_byte_collisions(WarpId warp_id, uint32_t pc,
                                     const DecodedInstruction& d,
                                     uint32_t mask) const;

    // Push a parked-group entry for the warp; returns false (overflow) when the
    // stack is already at config_.divergence_stack_depth.
    bool push_div_stack(WarpId warp, uint32_t rpc, uint32_t other_pc,
                        uint32_t other_mask, uint32_t restore_mask);

    SimConfig config_;
    FunctionalRegisterFile reg_file_;
    FunctionalTensorMemory tmem_;
    // The external memory image, possibly shared with peer models. Copying a model shares
    // the image rather than duplicating it.
    std::shared_ptr<FlatMemory> memory_;
    InstructionMemory instr_mem_;
    LookupTable lookup_table_;
    SharedMemory shared_mem_;

    std::array<bool, MAX_WARPS> warp_active_{};

    // Warp-divergence state (spec sec 2.6): the active mask (reset all ones), the
    // SETRPC-armed reconvergence PC, and the parked-group stack (bounded by
    // config_.divergence_stack_depth).
    std::array<uint32_t, MAX_WARPS> active_mask_{};
    std::array<ArmedRpc, MAX_WARPS> armed_rpc_{};
    std::array<std::vector<DivStackEntry>, MAX_WARPS> div_stack_{};

    // Backs tmem_base(); a 12-bit value, zeroed on reset() and every launch (spec sec 6.6).
    std::array<uint16_t, MAX_WARPS> tmem_base_{};

    // Per-warp CPSHAPE register; reset to the illegal all-zero shape on reset() and
    // every launch.
    std::array<CopyShape, MAX_WARPS> copy_shape_{};
    // Backs divergence_stack_peak().
    uint32_t div_stack_peak_ = 0;

    bool panicked_ = false;
    uint32_t panic_warp_ = 0;
    uint32_t panic_cause_ = 0;
    uint32_t panic_pc_ = 0;

    uint64_t sequence_counter_ = 0;
};

} // namespace gpu_sim
