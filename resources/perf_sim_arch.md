# GPU Simulator -- File Reference

This document describes every file in the simulator, what it does, and where to find the interfaces it exposes. For the full architectural specification, see [`/resources/gpu_architectural_spec.md`](/resources/gpu_architectural_spec.md). For the operator-facing reference on trace generation (`--trace`, `--trace-file`) and performance counters (`Stats`, `--json`), see [`/resources/trace_and_perf_counters.md`](/resources/trace_and_perf_counters.md) — this file describes the types and wiring; that file documents user-visible formats, the Perfetto track schema, and the full counter catalog.

---

## Build System

| File | Purpose |
|------|---------|
| `/CMakeLists.txt` | Top-level build. Includes `sim/` and `runner/` as subdirectories. C++17. When tests are enabled, registers Python-based tooling checks: `timing_naming_lint` and `signal_diagram_ast_snapshot` (the latter passes the active build's `compile_commands.json` through `GPU_SIGNAL_COMPILE_DB`). |
| `.devcontainer/Dockerfile` | Ubuntu 24.04 development image. Installs build tools, the RISC-V cross compiler, Graphviz (`dot` for signal-diagram SVG generation), and a version-matched clang/libclang/Python binding stack for AST extraction. Exports `LIBCLANG_LIBRARY_PATH` and `CLANG_RESOURCE_DIR` so libclang can find its library and builtin compiler headers. |
| `.devcontainer/devcontainer.json` / `.devcontainer/post-create.sh` | VS Code/Codex container wiring, Claude state mounts, and post-create build bootstrap (`cmake -B build && cmake --build build -j"$(nproc)"`). |
| `sim/CMakeLists.txt` | Builds `gpu_sim_lib` (static library) and optionally test targets. Can also be built standalone. Vendors DRAMSim3 via `FetchContent` (option `GPU_SIM_USE_DRAMSIM3`, default ON) and links it `PUBLIC` into `gpu_sim_lib`. |
| `runner/CMakeLists.txt` | Builds `runner_lib` (backend abstraction) and `gpu_sim` executable. Links against `gpu_sim_lib`. |
| `sim/tests/CMakeLists.txt` | Defines an `add_gpu_test` helper that registers each listed `test_*.cpp` as a Catch2 test executable linked against `gpu_sim_lib` (explicit per-file registration, not a glob). |

| Runtime config | Purpose |
|----------------|---------|
| `sim/configs/dram/DDR3_4Gb_x16_800.ini` | DRAMSim3 timing/structure/system parameters for the DE-10 Nano DDR3-800 target. Loaded by the `dramsim3` memory backend at startup; ignored by the default `fixed` backend. |

Build: `cmake -B build && cmake --build build -j8`

---

## Core / Foundation

### `include/gpu_sim/types.h`

Central type definitions used everywhere. No implementation file.

- **Type aliases**: `WarpId`, `LaneId`, `RegIndex`, `Address`, `Word` (all `uint32_t`); `WarpData` (`std::array<Word, 32>`)
- **Enums**: `ExecUnit` (ALU, MULTIPLY, DIVIDE, LDST, SFU, SYSTEM, TENSOR, NONE), `InstructionType` (including `TMMA`, `TLOOKUP`/`SFU`, `TMEM_LOAD`, `TMEM_READ`, `TMEM_ZERO`, `TWAIT`, `TMEMBASE` (per-warp TMEM base register write, custom-2 funct3=0x1), the warp-divergence control ops `SETRPC`/`JOIN`, `BARRIER`, and `INVALID`), `DivergenceOutcome` (`UNIFORM_BRANCH`/`DIVERGE_PUSH`/`JOIN_SWITCH`/`JOIN_MERGE`/`JOIN_NOP`/`NONE` — the control-flow outcome stamped on each `TraceEvent`, spec §2.6), `AluOp`, `MulDivOp`, `MemOp`, `BranchOp`
- **Constants**: `WARP_SIZE = 32`, `MAX_WARPS = 8` (compile-time-overridable via `-DGPU_MAX_WARPS=…`), `NUM_REGS = 32`, `TMEM_BANKS = 32` (Tensor Memory column count; column `c` maps 1:1 to GPRF/SMEM lane `c`), `TENSOR_ARRAY_DIM = 16` (weight-stationary systolic array dimension; `K = M = N` in v1)

### `include/gpu_sim/config.h` -- `src/config.cpp`

Simulator configuration. All parameterizable values live in `SimConfig`.

- **Struct `SimConfig`**: `num_warps`, `instruction_mem_size_bytes`, `instruction_buffer_depth`, `multiply_pipeline_stages`, `num_multiply_lanes` (physical multiply lane count, default 4; a warp drains through in `ceil(WARP_SIZE/lanes)` groups, spec §4.4), `num_sfu_lanes` (physical SFU lane count, default 2, must divide `WARP_SIZE`; the warp drains through in `ceil(WARP_SIZE/lanes)` issue cycles + a 5-stage drain, spec §2.3), `divergence_stack_depth` (per-warp parked-group stack depth, default 32, spec §2.6), `num_ldst_units`, `addr_gen_fifo_depth`, `l1_cache_size_bytes`, `cache_line_size_bytes`, `num_mshrs`, `write_buffer_depth`, `max_outstanding_writes`, `lookup_table_entries`, `tensor_array_dim` (weight-stationary array dimension, default 16, fixed in v1), `tmem_rows` (Tensor Memory row count, default 128), `tensor_fifo_depth` (tensor orchestrator FIFO depth, default 16 = `2 * MAX_WARPS`), `shared_mem_size_words` (scratchpad size, default 4096 words = 16 KB), `shared_mem_fifo_depth` (the second AGU FIFO, default 4), `shared_mem_banks` (default 32, power-of-two ≤ `WARP_SIZE`), `shared_mem_bram_latency_cycles` (default 1), `shared_mem_dual_port` (default `true`: simple-dual-port 1R1W banks — the tensor streamer's grant covers only the read ports so `SHST` drains concurrently with a stream; `false` = single shared port, the original exclusive arbitration, spec §5.7), `external_memory_latency_cycles`, `external_memory_size_bytes`, `memory_backend` (`"fixed"` | `"dramsim3"`), `dramsim3_config_path`, `dramsim3_output_dir`, `fpga_clock_mhz`, `dram_clock_mhz`, `dramsim3_request_fifo_depth`, `dramsim3_bytes_per_burst`, `dramsim3_write_commit_latency_tck`, `kernel_args` (a `std::array<uint32_t, 6>` loaded into x1..x6 of every lane at launch), `start_pc`, `trace_enabled`, `functional_only`
- **`validate()`**: Checks every member's bounds (see `config.cpp` for the full enumeration). High-value invariants: `num_warps` in `[1, MAX_WARPS]`, `cache_line_size_bytes == 128` (hard exact-value check, not just "multiple of dramsim3_bytes_per_burst"), `l1_cache_size_bytes` power-of-two and `>= cache_line_size_bytes`, `max_outstanding_writes >= max(1, write_buffer_depth)`, `tensor_array_dim == 16` (v1 fixed), `tmem_rows` in `[1, 4096]` (4096 is the range spanned by the 12-bit `imm12` TMEM row index), `tensor_fifo_depth` in `[1, 255]` (the FIFO-occupancy gate is the only bound on a warp's outstanding-tensor count and the scoreboard counter is 8-bit), `memory_backend` in `{"fixed","dramsim3"}`, every clock and depth `>= 1`, and — when `memory_backend == "dramsim3"` — `dramsim3_request_fifo_depth >= (num_mshrs + write_buffer_depth) * (cache_line_size_bytes / dramsim3_bytes_per_burst)`. The minimum is also the recommended value: it sizes the FIFO to exactly the cache's worst-case in-flight chunk count, with `num_mshrs * chunks_per_line` slots reserved for reads and `write_buffer_depth * chunks_per_line` slots for writes. Sizing larger is wasteful; sizing smaller is rejected. Throws on failure.
- **`from_json(path)`**: Minimal hand-rolled JSON parser (key-value pairs). Supports string, bool, integer, and double fields.
- **`apply_cli_overrides(argc, argv)`**: Parses `--key=value` CLI arguments plus boolean aliases such as `--trace-text` for the human-readable stderr trace.

### `include/gpu_sim/isa.h`

RISC-V ISA constants and instruction field extraction. Header-only, no `.cpp`.

- **Opcode constants**: `OP_LUI`, `OP_AUIPC`, `OP_JAL`, `OP_JALR`, `OP_BRANCH`, `OP_LOAD`, `OP_STORE`, `OP_ALU_I`, `OP_ALU_R`, `OP_FENCE`, `OP_SYSTEM`, `OP_TENSOR` (custom-0, weight-stationary tensor core), `OP_TLOOKUP`
- **funct3/funct7 constants**: For all ALU, M-extension, load, store, branch, and system operations. Tensor core (`OP_TENSOR`, custom-0): `FUNCT3_TMMA_LO` (0x0), `FUNCT3_TMMA_HI` (0x1), `FUNCT3_TMEMRD` (0x2), `FUNCT3_TMEMZ` (0x3), `FUNCT3_TWAIT` (0x4), `FUNCT3_SETRPC` (0x5), `FUNCT3_JOIN` (0x6) — the last two are the warp-divergence control ops (§2.6, control-flow instructions occupying free custom-0 slots). `FUNCT3_TMEMLD` (0x3, custom-2 -- the slot freed by deleting `SHLDA`). `FUNCT3_BARRIER` (0x0) and `FUNCT3_TMEMBASE` (0x1) are the other custom-2 (`OP_SHLD`) sub-ops.
- **Panic cause constants**: `PANIC_ILLEGAL_INSTR` (0x2), plus the warp-divergence contract causes `PANIC_PARTIAL_MASK_OP` (0x3), `PANIC_NONUNIFORM_JUMP` (0x4), `PANIC_DIV_STACK_OVERFLOW` (0x5), `PANIC_DIVERGENT_NO_RPC` (0x6 — divergent branch with no armed `SETRPC`) — latched by the functional model, spec §4.8.3.
- **CSR addresses**: `CSR_WARP_ID` (0xC00), `CSR_LANE_ID` (0xC01), `CSR_NUM_WARPS` (0xC02)
- **Inline field extractors**: `opcode()`, `rd()`, `funct3()`, `rs1()`, `rs2()`, `funct7()`
- **Inline immediate decoders** (sign-extended): `imm_i()`, `imm_s()`, `imm_b()`, `imm_u()`, `imm_j()`

### `include/gpu_sim/trace_event.h`

The interface contract between the functional and timing models. Header-only.

- **Struct `DecodedInstruction`**: `type`, `alu_op`, `muldiv_op`, `mem_op`, `branch_op`, `target_unit`, `rd`, `rs1`, `rs2`, `imm`, `has_rd`, `num_src_regs` (GPRF source count for the scoreboard), tensor-core fields (`tmem_row` — the zero-extended `imm12` TMEM row index used by `TMMA`/`TMEMLD`/`TMEMRD`/`TMEMZ`, and reused by `TMEMBASE` to carry its 12-bit base immediate; `tmma_hi` — `TMMA.LO` (false, columns 0-15) vs `TMMA.HI` (true, columns 16-31)), `csr_addr`, `raw`
- **Struct `TraceEvent`**: `warp_id`, `pc`, `decoded`, memory-op classification (`is_load`, `is_store`), per-lane arrays (`results[32]`, `mem_addresses[32]`, `store_data[32]`, `mem_size[32]`), branch info (`is_branch`, `branch_taken`, `branch_target`), warp-divergence fields (`active_mask` — the 32-bit lane mask this instruction executed under, default all-ones; `div_outcome` — the `DivergenceOutcome` for control ops; `div_next_pc` — resulting next-PC for `SETRPC`/`JOIN`; `join_entries_drained` — number of parked-group stack entries a `JOIN_MERGE` drained this execution, a timing-only hint the ALU uses to charge one cycle per pop, 0 for every other outcome; spec §2.6), control flow flags (`is_ecall`, `is_ebreak`, `panic_cause`), TLOOKUP/SFU (`is_tlookup`, `tlookup_indices[32]`, `is_sfu`, `sfu_func_id`), CSR (`is_csr`, `csr_addr`), `sequence_number`

### `include/gpu_sim/decoder.h` -- `src/decoder.cpp`

Instruction decoder shared by functional and timing models.

- **`Decoder::decode(uint32_t instruction)`** (static): Returns `DecodedInstruction`. Large switch on opcode bits [6:0], sub-switched on funct3/funct7. Sets `target_unit`, `num_src_regs`, `has_rd`, and (for the tensor-core ops) `tmem_row`/`tmma_hi`. The `custom-0` opcode (`OP_TENSOR`, all five variants I-type) splits on funct3: `0x0`/`0x1` → `TMMA` (`TMMA.LO`/`TMMA.HI`; `num_src_regs=2`, `has_rd=false`, target `TENSOR`) — `rs1` names the activation SMEM base as usual, but the **`rd` field is read as a source** (the weight SMEM base) via decode's field mux: `d.rs2 = d.rd`, routing the rd field's bits onto the operand collector's standard rs2 gather path instead of a GPRF destination (spec §4.4, "a field mux, not a port"); `tmem_row` is the zero-extended `imm12`, `tmma_hi` is `true` for `0x1`; `0x2` → `TMEM_READ` / `TMEMRD` (`num_src_regs=0`, `has_rd=true`, real GPRF `rd`, target `ALU`); `0x3` → `TMEM_ZERO` / `TMEMZ` (`num_src_regs=0`, `has_rd=false`, target `TENSOR`); `0x4` → `TWAIT` (`num_src_regs=0`, `has_rd=false`, target `SYSTEM`; `imm` must be 0 or decode returns `INVALID` — v1 has no partial `wait_group(N)`); `0x5` → `SETRPC` (warp divergence, §2.6; **B-type** — `imm = imm_b(instruction)`, the signed byte offset to the reconvergence PC — `num_src_regs=0`, `has_rd=false`, target `ALU`); `0x6` → `JOIN` (warp divergence, §2.6; I-type, no operands, `num_src_regs=0`, `has_rd=false`, target `ALU`); `0x7` → `INVALID` (reserved). The `custom-2` opcode (`OP_SHLD`) splits on funct3: `0x2` (`FUNCT3_SHW`) → `SHARED_LOAD` (target LDST); `0x3` (`FUNCT3_TMEMLD`, the slot freed by deleting `SHLDA`) → `TMEM_LOAD` / `TMEMLD` (`num_src_regs=1` — `rs1` is the SMEM byte base; the immediate is NOT added to the address, it is entirely the TMEM row; `has_rd=false`, target `TENSOR`, never touches the AGU/LDST path); `0x0` (`FUNCT3_BARRIER`) → `BARRIER` (`num_src_regs=0`, `has_rd=false`, target `SYSTEM`) — the all-warp synchronization no-op consumed at the issue stage (§4.9 of the spec); `0x1` (`FUNCT3_TMEMBASE`) → `TMEMBASE` (`num_src_regs=0`, `has_rd=false`, target `SYSTEM`; `tmem_row` carries the zero-extended `imm12` base value) — the per-warp TMEM base register write, consumed at issue like `BARRIER` (spec §2.5); `0x4`–`0x7` and all other funct3 → `INVALID`. The `custom-3` opcode (`OP_SHST`) splits on funct3: `0x2` (`FUNCT3_SHW`) → `SHARED_STORE` (`num_src_regs=2`, target LDST); all other funct3 (including `0x3`, the deleted `SHSTA` slot — there is no TMEM→SMEM store path) → `INVALID`. Only `CSRRS rd, csr, x0` is accepted for the identity CSRs (RV32IM + Zicsr-subset for warp/lane/num-warps); `FENCE` decodes to `InstructionType::FENCE` (target `ExecUnit::ALU`, no `rd`, no sources) — a NOP per the RV32I single-hart spec. Unrecognized encodings decode to `InstructionType::INVALID`.

### `include/gpu_sim/elf_loader.h` -- `src/elf_loader.cpp`

Binary loading utilities. Provides both model-independent parsing and convenience wrappers that load directly into a `FunctionalModel`.

- **Struct `ProgramSegment`**: `vaddr`, `data` (byte vector). One loadable segment from an ELF or raw binary.
- **Struct `ProgramImage`**: `entry_pc`, `segments`. Model-independent representation of a parsed program binary, consumed by backends.
- **`load_program_image(path)`** -> `ProgramImage`. Parses ELF32 or raw binary without loading into any model. ELF loader reads `PT_LOAD` segments; raw binary produces a single segment at address 0.
- **`load_image_into_model(FunctionalModel&, image)`**: Copies `ProgramImage` segments into the model's memories. Segments with `vaddr` below `instruction_mem_size` go to instruction memory (vaddr must be word-aligned; a trailing partial word is zero-padded), others to data memory. A segment that does not fit its target memory — including one straddling the instruction-memory boundary — throws `std::runtime_error`; segments are never silently clipped or dropped.
- **`load_program(FunctionalModel&, path)`** -> `uint32_t` entry PC. Convenience wrapper: calls `load_program_image()` then `load_image_into_model()`.
- **`load_lookup_table(FunctionalModel&, path)`**: Loads an SFU image (spec §2.3.3) into `LookupTable`. Words `[0, kTableWords)` populate the segment table, words `[kTableWords, kImageWords)` the 16 descriptors; a plain (≤ table-size) load leaves descriptors zero (= RAW). Throws if the file exceeds `kImageWords`, or if a table-only image exceeds `lookup_table_entries`. Delegates its file-reading/decode to `load_lookup_table_image()`, then additionally checks the file against the model's configured `lookup_table_entries`.
- **`load_lookup_table_image(path)`** -> `LookupTable`. Model-independent counterpart: parses the same SFU image format into a standalone `LookupTable(kTableWords)` without touching any model. Throws if the file exceeds `kImageWords`. Shared by `load_lookup_table()` and by benches/tests that need a host-side `LookupTable` to compute a bit-exact SFU reference via `sfu_evaluate()`.
- **`load_data(FunctionalModel&, path, base_addr)`**: Reads raw data into `FlatMemory`. Throws if the file does not fit at `base_addr`.

### `include/gpu_sim/stats.h` -- `src/stats.cpp`

Statistics collection and reporting.

- **Struct `Stats`**: All counters default to 0. Grouped into Global, Per-warp, Pipeline, Warp divergence (§2.6: `setrpc_issued`, `divergent_branches`, `join_switches`, `join_merges`, `join_nops`, `divergence_stack_peak`), Per-unit (`UnitStats`), Memory system, Shared memory, Tensor core, and Writeback sections.
- **`report(ostream, num_warps)`**: Human-readable text summary.
- **`report_json(ostream, num_warps)`**: Machine-parseable JSON.
- For the full field catalog, report formats, and the relationship between Stats counters and structured-trace counter tracks, see [`/resources/trace_and_perf_counters.md`](/resources/trace_and_perf_counters.md) §5.

### `include/gpu_sim/timing/branch_predictor.h` -- `src/timing/branch_predictor.cpp`

Branch metadata interface used by speculative fetch steering and timing diagnostics.

- **Struct `BranchPrediction`**: `is_control_flow`, `predicted_taken`, `predicted_target`
- **Class `BranchPredictor`** (abstract): `predict(pc, raw_instruction)` -> `BranchPrediction`, `update(pc, decoded, prediction, actual_taken, actual_target)`
- **Class `StaticDirectionalBranchPredictor`**: Predicts backward conditional branches taken, forward conditional branches not taken, direct `JAL` taken, and `JALR` not taken because the target is not available at fetch time.
- **Important:** fetch uses this prediction to choose the warp's speculative next PC. Execute-stage resolution validates the prediction and triggers frontend recovery only on a mismatch.

### `include/gpu_sim/timing/timing_trace.h` -- `src/timing/timing_trace.cpp`

Structured timing-trace types and Chrome trace writer.

- **Struct `TimingTraceOptions`**: Structured trace configuration (`output_path`). This is separate from `SimConfig` so trace-file emission remains a backend/CLI concern.
- **Enums `WarpTraceState` / `WarpRestReason`**: Canonical per-cycle warp classification for structured traces and tests.
- **Structs `WarpTraceSnapshot` / `CycleTraceSnapshot`**: Post-commit per-cycle summaries used for trace emission and test assertions. `WarpTraceSnapshot` carries warp-divergence observability fields (§2.6, Phase 5): `has_active_mask` (true only at the pipeline states with direct access to a `TraceEvent`/`WritebackEntry` active mask), `active_mask`, and `div_outcome` -- populated in `TimingModel::build_cycle_snapshot()` and rendered as the `active_lane_count`/`div_outcome` slice args (see `/resources/trace_and_perf_counters.md` §3.4).
- **`to_string(DivergenceOutcome)`**: Renders a `DivergenceOutcome` (spec §2.6) as the lower-snake-case string used in trace args (`uniform_branch`, `diverge_push`, `join_switch`, `join_merge`, `join_nop`, `none`), alongside the existing `to_string(WarpTraceState)` / `to_string(WarpRestReason)` overloads.
- **Class `ChromeTraceWriter`**: Dependency-free Chrome trace JSON emitter supporting metadata, complete events, instant events, and counters.
- Full semantics of every state, rest reason, slice, instant event, and counter are documented in [`/resources/trace_and_perf_counters.md`](/resources/trace_and_perf_counters.md) §3.

---

## Runner (lives in `/runner/`, separate from `sim/`)

### `runner/include/runner/backend.h` -- `runner/src/backend.cpp`

Backend routing system. Decouples program loading from execution so multiple backends can consume the same `ProgramImage`.

- **Scope:** This backend interface lives only under `runner/include/runner/` (the abstract `Backend` in `backend.h`, with concrete backends declared in the `backends/` subdirectory); the simulator library does not expose duplicate backend declarations under `sim/include/gpu_sim/`.

- **Class `Backend`** (abstract): `run(image, config, argc, argv)` -> exit code, `name()` -> string.
- **`create_backend(name)`** -> `unique_ptr<Backend>`. Factory function; returns `nullptr` for unknown names. Currently supports `"perf_sim"`.

### `runner/include/runner/backends/perf_sim_backend.h` -- `runner/src/backends/perf_sim_backend.cpp`

Performance simulator backend. Wraps `FunctionalModel` and `TimingModel`.

- **Class `PerfSimBackend`**: Implements `Backend`. Loads `ProgramImage` into a `FunctionalModel`. Parses `--lookup-table=`, `--data=<file>@<addr>`, `--json`, `--max-cycles=`, and `--trace-file=<path>` directly inside the backend; honors `SimConfig.trace_enabled` (set by `--trace` / `--trace-text` in `SimConfig::apply_cli_overrides`) and `SimConfig.functional_only` (set by `--functional-only`). Runs functional-only or timing simulation, reports stats and register state, and can emit structured Chrome trace JSON for Perfetto. `run_functional_only()` advances each warp's PC honoring the `TraceEvent` divergence outcome (spec §2.6): a `JOIN_SWITCH` redirects to `div_next_pc` (the parked path), otherwise the scalar `branch_taken`/`branch_target` fields or fall-through apply — so a diverged warp serially runs its not-taken side, switches at the `JOIN`, then reconverges.

### `runner/src/main.cpp`

Entry point. Parses `--help` (prints usage), `--backend=<name>` (default: `perf_sim`), and `--config=<file.json>` (loads `SimConfig::from_json`). After loading config it calls `SimConfig::apply_cli_overrides(argc, argv)` to absorb `--key=value` and boolean-alias flags, then calls `load_program_image()` and runs the selected backend. `--trace` / `--trace-text` enable the legacy text trace; `--trace-file=<path>` enables structured timing traces. See `--help` for usage.

---

## Functional Model

### `include/gpu_sim/functional/register_file.h`

Per-warp, per-lane, per-register storage. Header-only.

- **Class `FunctionalRegisterFile`**: Flat array `regs[MAX_WARPS][WARP_SIZE][NUM_REGS]`.
- **`read(warp, lane, reg)`**: Returns 0 for r0.
- **`write(warp, lane, reg, value)`**: Silently ignores writes to r0.
- **`init_warp(warp, const std::array<uint32_t, 6>& kernel_args)`**: Sets r1-r6 from kernel arguments, zeroes rest.
- **`reset()`**: Zeroes everything.

### `include/gpu_sim/functional/tensor_memory.h`

SM-global Tensor Memory (TMEM) backing the weight-stationary tensor core (spec §2.2, §7.1), replacing the old per-warp `accumulator_file.h`. Header-only.

- **Class `FunctionalTensorMemory`**: `std::vector<std::array<int32_t, TMEM_BANKS>>` sized at construction from `tmem_rows` (`TMEM_BANKS = 32`). One flat address space shared by every resident warp — distinct from the per-lane GPRF and from the old per-warp accumulator file.
- **`zero_row(row)`**: `TMEMZ` — full-row overwrite to 0.
- **`load_row(row, const std::array<uint32_t, TMEM_BANKS>&)`**: `TMEMLD` — full-row overwrite from 32 words.
- **`accumulate(row, col, delta)`**: `TMMA` element accumulate, wrapping INT32 (`+=` via `uint32_t` arithmetic).
- **`accumulate_half(row, half, const int32_t vals[16])`**: `TMMA` convenience — accumulates a full 16-column output half (`half=false` -> columns 0-15 / `TMMA.LO`, `half=true` -> columns 16-31 / `TMMA.HI`).
- **`read(row, col)` / `read_row(row)`**: `TMEMRD` — single element or full 32-column row.
- **`reset()`**: Zeroes every row. **`num_rows()`**: row count.
- **Clamp behavior (spec §7.1)**: out-of-range row writes (`zero_row`/`load_row`/`accumulate`/`accumulate_half`) are silently dropped; out-of-range reads (`read`/`read_row`) return 0.

### `include/gpu_sim/functional/memory.h`

Three memory classes, all header-only.

- **Class `FlatMemory`**: Byte-addressable external memory. `read8/16/32()`, `write8/16/32()`. Little-endian. Bounds-checked.
- **Class `InstructionMemory`**: Word-indexed instruction store. `read(pc)` (indexes by pc/4), `write(index, instruction)`. Bounds-checked.
- **Class `LookupTable`**: The SFU segment-table BRAM **plus** the 16 function descriptors (spec §2.3.3). `read(index)`/`write(index, value)` address the table (returns 0 / drops on OOB); `write` also routes image words in `[kTableWords, kImageWords)` (i.e. `[1024, 1040)`) to descriptor state regardless of the configured table size. `descriptor(func_id)` / `set_descriptor(func_id, value)` access the fixed 16-word descriptor array (out-of-range IDs read as 0 = RAW).
- **Class `SharedMemory`**: Per-SM scratchpad backing store for `SHLD`/`SHST` (§2.4 of the spec). Word-indexed internally; the public API is byte-addressed (`read32`/`write32`) for parity with `FlatMemory`. Word-only, 4-byte aligned -- the low two bits of the byte address are masked. Out-of-bounds reads return 0 and out-of-bounds writes are silently dropped (clamp-tolerant; no fault path defined in Phase 1). `read_byte(addr)` / `write_byte(addr, value)` give sub-word access (extracts/read-modify-writes one byte of the containing word); `TMMA` uses `read_byte` to stream packed-INT8 activation/weight tiles (spec §2.2) -- there is no architectural sub-word `SHLD`/`SHST`, so `write_byte` exists only as a test/staging convenience. `reset()` zeroes the backing store; `num_words()` returns size, `data()` gives bulk access for tests.

### `include/gpu_sim/sfu_descriptor.h`

Header-only: the single C++ source of truth for the SFU image + descriptor format (spec §2.3), mirroring the AUTHORITATIVE layout in `tools/sfu_tablegen.py`. Image-layout constants (`kTableWords` = 1024, `kNumDescriptors` = 16, `kImageWords` = 1040), `SFU_PIPE_DEPTH` = 5, mode enums (`PreMode`, `SymMode`, `PostMode`), the descriptor bit-field shifts/masks, the COMPL complement constant (`kComplOneQ15`) and the CLZ-family fraction width (`kClzFracWidth` = 12). `SfuDescriptor` (decoded view) + `decode_descriptor(word)`; `decode_base(entry, base_unsigned)` / `decode_slope(entry)` unpack a segment-table entry. Every SFU format constant lives here and nowhere else.

### `include/gpu_sim/functional/sfu_eval.h` -- `src/functional/sfu_eval.cpp`

The bit-exact PWL evaluator (spec §2.3), a line-for-line integer transliteration of the golden model (`tools/sfu_tablegen.py`). `sfu_evaluate(const LookupTable& table, uint8_t func_id, uint32_t rs1_val)` reads the descriptor for `func_id`, dispatches on its PRE mode (RAW / EXP_SPLIT / CLZ_NORM / CLZ_NORM_EVEN / CLAMP / WRAP), performs the range reduction, the fixed-shift `((base<<16)+slope·f16+2^15)>>16` interpolation, and the POST denormalize (SHR_I/SHR_E/SHR_E_HALF/ADD_E/NORM_PACK) with the symmetry fixups, returning the 32-bit `rd` word. All intermediates are `int64_t`; validated bit-for-bit against the golden model over all 11 functions.

### `include/gpu_sim/functional/alu.h` -- `src/functional/alu.cpp`

Pure compute functions, no state.

- **`execute_alu(AluOp, a, b)`**: ADD, SUB, XOR, OR, AND, SLL, SRL, SRA, SLT, SLTU.
- **`execute_mul(MulDivOp, a, b)`**: MUL, MULH, MULHSU, MULHU. Uses `int64_t` intermediate for high-half products.
- **`execute_div(MulDivOp, a, b)`**: DIV, DIVU, REM, REMU. Handles div-by-zero (returns -1 or dividend) and `INT32_MIN / -1` overflow.
- **`execute_tmma_tile(a, b)`**: The `TMMA` reference math (spec §2.2) -- given two `TENSOR_ARRAY_DIM x TENSOR_ARRAY_DIM` (16x16) row-major INT8 tiles (`a[i][k]`, `b[k][j]`), returns the raw 16x16 INT32 product tile (`out[i][j] = sum_k a[i][k]*b[k][j]`, wrapping on overflow via `uint32_t` arithmetic). Does NOT touch TMEM -- the caller (`FunctionalModel`) accumulates each output row into TMEM via `FunctionalTensorMemory::accumulate_half()`.
- **`evaluate_branch(BranchOp, a, b)`**: BEQ, BNE, BLT, BGE, BLTU, BGEU.

### `include/gpu_sim/functional/functional_model.h` -- `src/functional/functional_model.cpp`

Top-level functional execution engine.

- **`FunctionalModel(const SimConfig&)`**: Allocates memory regions (including `FunctionalTensorMemory` sized from `config.tmem_rows`), calls `init_kernel()`.
- **`execute(warp_id, pc)`** -> `TraceEvent`: Fetches instruction, decodes, executes across the warp's **active lanes** (the per-warp `active_mask_`, spec §2.6). Reads source registers (GPRF for `rs1`/`rs2`), computes results, and writes the GPRF under the existing `has_rd` guard. **Inactive lanes have no architectural effect** — they skip the register write, memory/SFU/TMEM access, and get their per-lane `TraceEvent` arrays zeroed. Every event is stamped with `active_mask` and, for control ops, a `DivergenceOutcome` + `div_next_pc` (armed-rpc scheme, spec §2.6). **Per-lane branch resolution:** a conditional branch is evaluated for every active lane into a `taken_mask`; a uniform branch (all active lanes agree) drives the scalar `branch_taken`/`branch_target` fields exactly as before, while a divergent branch pushes a parked-group entry `{rpc = armed_rpc.addr, other_pc = branch_target, other_mask = taken_mask, restore_mask = active_mask}` (overflow → panic `0x5`; no armed `SETRPC` → panic `0x6`), narrows `active_mask_`, and continues at the fall-through. `JALR` computes its target for every active lane and panics (cause `0x4`) if they differ. **`SETRPC`** only arms `armed_rpc_ = {valid, pc + sext(B-imm)}` (no push, no redirect); every other instruction clears `armed_rpc_` for the next instruction (the branch consumes it). **`JOIN` at address A** runs a drain loop over top-of-stack entries whose `rpc == A`: a live entry (`other_mask != 0`) switches execution to the parked group and marks the entry spent (`JOIN_SWITCH`, redirect to `div_next_pc`), a spent entry restores `restore_mask` and pops and keeps draining (`JOIN_MERGE`, several merges possible in one `JOIN`), and a non-matching / empty stack is a no-op (`JOIN_NOP`). `JOIN` is never an error. Uniform-only ops (`TMMA`/`TMEMLD`/`TMEMZ`/`TMEMBASE`/`TWAIT`/`BARRIER`/`ECALL`/`EBREAK`) executed under a partial mask panic (cause `0x3`); `TMEMRD` is exempt (genuinely per-lane). The mask / armed-rpc / stack are architectural state owned by the functional model (`active_mask()` accessor, `push_div_stack()` helper), reset to all-ones / unarmed / empty in `init_kernel()` and `reset()`. Tensor ops are warp-uniform (spec §2.2): `TMMA`/`TMEM_LOAD`/`TMEM_ZERO` read their SMEM base(s) from lane 0 only and do their real work once per instruction inside a `lane == 0` guard (rather than once per lane) -- `TMMA` reads two `TENSOR_ARRAY_DIM x TENSOR_ARRAY_DIM` INT8 tiles out of `SharedMemory` via `read_byte()`, calls `execute_tmma_tile()`, and accumulates each output row into `tmem_` via `accumulate_half()`; `TMEM_LOAD` reads 32 SMEM words and overwrites a TMEM row via `load_row()`; `TMEM_ZERO` calls `zero_row()`. `TMEM_READ` (`TMEMRD`) is the one tensor op that IS naturally per-lane: `result = tmem_.read(row, lane)` for every lane, routed to the GPRF like any ordinary `has_rd` op. **Per-warp TMEM base register (`tmem_base_[MAX_WARPS]`, spec §2.2/§3):** `TMEMBASE` latches `tmem_base_[warp] = d.tmem_row & 0xFFF` (in a `lane == 0` guard, no per-lane or GPRF effect), and each of the four TMEM-touching sites resolves its row through it: `effective_row = (tmem_base_[warp] + d.tmem_row) & 0xFFF` computed once, then `TMMA`'s 16-row sweep indexes `effective_row + i` with NO re-wrap (rows past the last hit the `FunctionalTensorMemory` clamp). The base is cleared to 0 at construction, in `reset()`, and in `init_kernel()` (per-launch), so a binary that never issues `TMEMBASE` is bit-identical to the pre-`TMEMBASE` model. `TWAIT` is a functional no-op (issue-stage gate only, like `BARRIER`). `TLOOKUP` reads `lookup_table_.read(rs1 + imm)` verbatim; `SFU` calls `sfu_evaluate(lookup_table_, sfu_func_id, rs1)` (the bit-exact PWL evaluator, spec §2.3) and stamps `is_sfu`/`sfu_func_id`. `SHARED_LOAD` / `SHARED_STORE` access the `SharedMemory` scratchpad and populate `evt.is_shared_load`/`is_shared_store` (distinct from `is_load`/`is_store`) plus per-lane `mem_addresses`/`store_data` so the AGU and the SharedMemoryUnit can replay them. Performs memory operations; handles ECALL (marks warp inactive), EBREAK (sets panic state), CSR reads (warp_id, lane_id, num_warps). FENCE is a NOP. INVALID instructions latch a panic with cause `0x2` (illegal instruction) — like EBREAK, the panic latch fires only on lane 0. Returns fully populated `TraceEvent`.
- **`tensor_memory()`**: accessor for the `FunctionalTensorMemory`, alongside `register_file()`. TMEM is cleared in both `reset()` and `init_kernel()` (spec §6.6).
- **`shared_memory()`**: accessor for the per-SM `SharedMemory` scratchpad (§5.7 of the spec). Cleared in both `reset()` and `init_kernel()`.
- **`latch_panic(warp_id, pc, cause)`**: Lets the timing model publish host-visible panic diagnostics when decode intercepts EBREAK before functional execution.
- **`init_kernel(config)`**: Marks warps active per `num_warps`, calls `register_file().init_warp()` for each, and resets every warp's `active_mask_` to all-ones and its reconvergence stack to empty (§2.6).
- **`reset()`**: Zeroes the register file and TMEM, clears panic state and `sequence_counter_`, marks every warp inactive, and resets the active mask / divergence stack.
- **Warp-divergence state (§2.6, armed-rpc scheme)**: `struct ArmedRpc {valid, addr}` and `struct DivStackEntry {rpc, other_pc, other_mask, restore_mask}` (declared in `functional_model.h`); per-warp `active_mask_`, `armed_rpc_`, and `div_stack_` are architectural state, `push_div_stack()` enforces `config.divergence_stack_depth` (overflow → panic). Only a divergent branch pushes; `SETRPC` arms and `JOIN` drains. `push_div_stack()` also updates `div_stack_peak_`, a running high-water mark across every warp's stack depth (reset to 0 in `init_kernel()`/`reset()`), exposed via the `divergence_stack_peak()` accessor -- the sole functional-model touch added for Phase 5 observability (`Stats::divergence_stack_peak`, [`/resources/trace_and_perf_counters.md`](/resources/trace_and_perf_counters.md) §5.3, is a timing-side mirror of this value, copied once per instruction issue in `WarpScheduler::evaluate()`).
- **Accessors**: `register_file()`, `tensor_memory()`, `memory()`, `instruction_memory()`, `lookup_table()`, `shared_memory()`, `is_warp_active()`, `set_warp_active()`, `active_mask(warp)` (the per-warp active lane mask, §2.6), `divergence_stack_peak()` (the run's reconvergence-stack high-water mark, §2.6), `is_panicked()`, `panic_warp()`, `panic_cause()`, `panic_pc()`.

---

## Timing Model

### `include/gpu_sim/timing/reg.h`

State primitives for the timing model. Header-only. Make the
double-buffer / combinational discipline structural so a same-cycle-visible
mutation cannot be written by accident.

- **`Reg<T>`**: a clock-edge register. `current()` committed read;
  `set_next()` / `next_mut()` stage the new value; `commit()` latches
  `next -> current`; `seed()` re-establishes `next_ = current_`.
  `initialize(value)` writes BOTH slots — for constructor / reset paths
  that need to size a `Reg<std::vector<...>>` or seed a non-default
  value before any evaluate runs. **`current_mut()` does not exist** on
  this type and will not be added: a register's Q does not change
  between clock edges, so a mid-cycle write to the committed slot has
  no synthesis analog. See `resources/timing_discipline.md` § State
  primitives for the five replacement patterns.
- **`PulseReg<T>`**: a memoryless one-cycle pulse / command slot.
  `current()` last cycle's latched pulse (T{} when no driver);
  `set_next()` / `next_mut()` stage; `commit()` latches **and resets
  `next_` to T{}**; `seed()` defaults `next_` to T{} too. Producer
  must drive every cycle it wants a value to latch — silence
  re-defaults the slot to T{}. Production uses: cache `load_cmd_` /
  `store_cmd_` (boundary-input cmd slots), memory backend
  `read_request_` / `write_request_`, gather `claim_request_`.
- **`RegFifo<T>`**: a commit-disciplined FIFO. `stage_push()` /
  `stage_pop()` stage intents (multi-pop and multi-push permitted;
  `pops_staged()` / `pushes_staged()` expose the staged counts for
  cross-clock-domain consumers); `commit()` applies all staged pops
  then all staged pushes; `seed()` is a no-op; optional
  single-enqueue-port claim via `claim_port()` / `port_claimed()`.
- **`Wire<T>`**: a combinational backward signal. `drive()` asserts,
  `value()` reads, `reset()` restores the constructor-supplied default
  (or `T{}`). No committed twin, no `commit()`. The parameterized
  default is used at e.g. `L1Cache::fill_installed_set_{-1}` where
  `reset()` restores `-1` rather than `0`.
- **`RegBase`**: non-template base so heterogeneous registers share a list.
- **`RegisteredStage`**: mixin holding the register list; `register_state()`
  (called once in the owner's constructor body) enrolls each primitive;
  `seed_all()` / `commit_all()` / `reset_all()` drive them uniformly.

See `resources/timing_discipline.md` § State primitives.

### `include/gpu_sim/timing/pipeline_stage.h`

Abstract base for pipeline stages. Header-only.

- **`evaluate()`**: Reads current state, computes next state.
- **`commit()`**: Flips double-buffered state (next -> current).
- **`reset()`**: Returns to initial state.

Concrete stages with multi-cycle carry-forward state expose a `seed_next()` member by convention — `TimingModel::tick()` calls it by name at the top of the tick to copy each carry-forward field `current_* -> next_*`. The `PipelineStage` base intentionally does NOT declare `seed_next()`: stages with no carry-forward (e.g. `FetchStage`) omit it, and the per-class signature varies. Stages that expose a back-pressure signal add either a `current_*()` accessor (REGISTERED — reads only the stage's own committed state) or a `next_*()` accessor (COMBINATIONAL — a transient asserted this cycle and read backward by the upstream stage). See `resources/timing_discipline.md`.

### `include/gpu_sim/timing/execution_unit.h`

Abstract base for execution units plus the writeback data structures. Header-only.

- **Struct `WritebackEntry`**: `valid`, `warp_id`, `dest_reg`, `values[WARP_SIZE]`, `source_unit`, `pc`, `raw_instruction`, `issue_cycle`, `active_mask`. There are no accumulator-bypass fields — the `TENSOR` orchestrator writes TMEM directly (off-arbiter), so no execution unit ever produces a non-GPRF `WritebackEntry`. `TMEMRD` retires as an ordinary GPRF entry on the ALU path. `active_mask` (default `0xFFFFFFFF`) carries the per-lane active mask the op executed under (spec §2.6/§4.7): it is **timing/observability-only** — the functional model already applied the masked GPRF write at execute, so the timing writeback path carries no architectural register data. Each producing unit (`ALUUnit`, `MultiplyUnit`, `SfuUnit`) copies the op's `TraceEvent.active_mask` onto the entry; the full-mask default keeps a divergence-free binary bit-identical.
- **Struct `RedirectRequest`**: `valid`, `warp_id`, `target_pc`. The combinational-backward branch-redirect signal — produced by `ALUUnit`, consumed by `FetchStage` / `DecodeStage`. The **same** struct (unchanged payload — no `kind`, no `mask`) also carries the two divergence redirects (a divergent branch's flush to the fall-through, and a `JOIN_SWITCH`'s redirect to the parked group): both are mechanically "flush + set PC," so no extended payload is needed and the active mask stays functional-owned. `targets(w)` is the canonical consumer mask: `bool targets(uint32_t w) const { return valid && warp_id == w; }` — the synthesis-faithful "consumer ANDs its read of Q with !redirect_for_this_warp" mask, used by fetch's eligibility scan / hold gate and decode's pull of `fetch.current_output()`.
- **Issue-scoreboard constants/helpers**: `kUnitIterationLatency[]` (per-unit structural-hazard latency: all real units 0 — `MULTIPLY`'s spacing is the runtime drain-group count and `SFU`'s is the runtime occupancy, both armed scheduler-side, not from this table), `kNumMultiplyLanes` (default 4) with `compute_multiply_drain_groups(lanes)` (= `ceil(WARP_SIZE/lanes)`), `kNumSfuLanes` (default 2) with `compute_sfu_drain_groups(lanes)` and `compute_sfu_occupancy(lanes)` (= `ceil(WARP_SIZE/lanes) + SFU_PIPE_DEPTH`, the SFU busy occupancy / issue spacing, = 21 @ 2 lanes; the writeback offset is this + 2 = 23), the default-offset table `kIssueToWritebackOffset[]`, and `compute_issue_to_writeback_offset(unit, multiply_pipeline_stages, num_multiply_lanes, num_sfu_lanes = kNumSfuLanes)` (the `TENSOR` unit reserves NO GPRF slot, offset 0 — off-arbiter, §4.6.1; `TMEMRD` uses the `ALU` offset 3) / `compute_writeback_bitmap_len(multiply_pipeline_stages, num_multiply_lanes, num_sfu_lanes = kNumSfuLanes)`. `DIVIDE` has a data-dependent **compute** latency, so its `kUnitIterationLatency` slot is 0 (the scheduler enforces its compute hazard via a backward busy-wire gate plus a travel-window countdown). But it **does** reserve a worst-case **writeback** slot at `kIssueToWritebackOffset[DIVIDE] = kDivideLatency + 2` (= 34), the largest offset — so DIVIDE is included in `compute_writeback_bitmap_len`'s `max()` and sets the circular bitmap length (1 + 34 = 35). `LDST` and `TENSOR` reserve no GPRF slot (and `TENSOR` is NOT in `compute_writeback_bitmap_len`'s `max()`). Single-source-of-truth latency constants: `kDivideLatency = 32` is the radix-2 early-out clamp upper bound (the divide MAX iteration count; it doubles as the reserved-slot offset's `(latency-1)+3` term), `SFU_PIPE_DEPTH = 5` (in `sfu_descriptor.h`), `kMulPipelineStages = 3` (default multiply depth), `kExecUnitCount = 7`, `exec_unit_index(ExecUnit)`. `WarpScheduler` uses the runtime helper so the binding writeback bitmap tracks `SimConfig::multiply_pipeline_stages`/`num_multiply_lanes`/`num_sfu_lanes`; the shorter-arg helpers and `kWritebackBitmapLen` are default-config conveniences.
- **Class `ExecutionUnit`**: A separate hierarchy from `PipelineStage` (units have a different lifecycle — they produce results consumed by `WritebackArbiter` rather than participating in the unified evaluate/commit fan-in), but it shares the same convention: pure-virtual `seed_next()` (`current_* -> next_*` for carry-forward state; an empty body for the 1-cycle ALU), `evaluate()`, `commit()`, `reset()`, plus the unit-specific `current_busy()`, `current_has_result()`, `consume_result()`, `get_type()`, the default-`false` virtual `current_writeback_due()` (only `DivideUnit` overrides it — true when its completion-FIFO front has reached its reserved writeback slot), (there is no `current_result_writes_accum()` — the accumulator port is deleted; the `TENSOR` orchestrator writes TMEM directly and is not an arbiter source at all). Discipline: `WarpScheduler` does not poll `current_busy()` for issue gating (it predicts availability scheduler-side); `current_busy()` survives for the panic-drain query (`pipeline_drained` / `execution_units_drained`) and unit tests. `current_has_result()` is the REGISTERED unit→arbiter edge (the arbiter reads committed result-buffer / FIFO state); `consume_result()` is a pure read for the fixed-latency units, but the `LoadGatherBufferFile` (`→ next_release_`) and the `DivideUnit` (`→ next_drain_`, the completion-FIFO pop) additionally drive a same-cycle backward wire from it so the consumed entry is released at the source's own `commit()` without a same-cycle in-place mutation.
- **Class `QueuedWritebackSource : public ExecutionUnit, public RegisteredStage`**: a small FIFO-backed `ExecutionUnit` retained for tests and generic writeback-source scenarios. The queue is `Reg<std::deque<WritebackEntry>>`, enrolled via `register_state(&queue_)`. `enqueue()` and `consume_result()` each stage their mutation on `next_mut()` and `commit()` the Reg inline — the test-fixture analog of `Reg::initialize(value)` — so the arbiter's same-cycle `current_has_result()` observes the change with no separately-invoked commit. `seed_next()` / `evaluate()` / `commit()` are empty bodies; `reset()` delegates to `reset_all()`.

### `include/gpu_sim/timing/warp_state.h`

Per-warp timing state. Header-only.

- **Struct `WarpState`**: `pc_` (`Reg<uint32_t>`), `active_` (`Reg<bool>`), `instr_buffer` (InstructionBuffer). `reset(start_pc)` initializes both Regs to (`start_pc`, `true`) and clears the buffer. `seed_next()` / `commit()` helpers drive both per-warp Regs; `TimingModel::tick()` calls them for every warp on every tick (both panic and non-panic branches). `pc_` is written exclusively by `FetchStage` (the pick path and `apply_redirect`); `active_` is staged false by the ECALL-retirement block in `TimingModel::tick()` and by `PanicController::evaluate()` step 3. The ECALL→fetch same-cycle visibility is mediated by `TimingModel::deactivation_request_` (a `Wire<std::array<bool, MAX_WARPS>>`, reset top-of-tick, driven by the ECALL block) — fetch's eligibility scan masks `active_.current() && !deactivation_request_[w]`. WarpState intentionally does not derive `RegisteredStage`; the per-warp Regs are enrolled via the TimingModel-driven seed/commit helpers (mirroring the Scoreboard/BranchShadowTracker lifecycle without forcing non-movable storage on `WarpState`, which is held in a `std::vector<WarpState>` and passed by `WarpState*` to every stage). The branch-shadow bit lives in the REGISTERED `BranchShadowTracker` (see below) rather than on `WarpState`.

### `include/gpu_sim/timing/branch_shadow_tracker.h`

Per-warp branch-shadow ("branch_in_flight") bit, double-buffered in the
exact `Scoreboard` shape. Header-only.

- **Class `BranchShadowTracker`**: Derives `RegisteredStage`; holds the
  whole per-warp bit array as a single `Reg<std::array<bool, MAX_WARPS>>`
  member (`shadow_`), registered via `register_state()` in the
  constructor body. `seed_next()` / `commit()` / `reset()` delegate to the
  `RegisteredStage` `seed_all()` / `commit_all()` / `reset_all()` loops.
- **`current_in_flight(warp)`**: Reads `shadow_.current()`. Used by
  `WarpScheduler::evaluate()` to gate issue of further instructions for a
  warp whose branch is still in flight.
- **Event-shaped writers** (all mutate `shadow_.next_mut()`):
  `note_branch_issued(w)` — called by `WarpScheduler::evaluate()` when
  it issues a BRANCH/JAL/JALR **or a JOIN** (JOIN enters the shadow like
  a branch — it may redirect on `JOIN_SWITCH`, §2.6/§4.2; `SETRPC` does
  not). `note_resolved_correctly(w)` — called by
  `ALUUnit::evaluate()` (branch/JOIN resolution lives in the ALU) when the
  branch resolves with prediction == actual, or a `JOIN_MERGE`/`JOIN_NOP`
  resolves; clears immediately because no flush is needed.
  `note_redirect_applied(w)` — called by `FetchStage::apply_redirect()`
  when a mispredict-redirect lands at the top of fetch's `evaluate()`;
  the deferred clear means the scheduler keeps observing
  `current()=true` through the cycle the redirect propagates from
  opcoll to fetch.
- **`seed_next()`**: Seeds the staged array from the committed one at top
  of cycle.
- **`commit()`**: Latches the staged array into the committed one at end
  of cycle.
- **Tick-order**: `branch_tracker_.seed_next()` runs alongside
  `scoreboard_.seed_next()` near the top of `TimingModel::tick()`;
  `branch_tracker_.commit()` runs after `scoreboard_.commit()` near the
  end.

### `include/gpu_sim/timing/instruction_buffer.h`

Per-warp instruction FIFO. Header-only.

- **Struct `BufferEntry`**: `decoded` (DecodedInstruction), `warp_id`, `pc`, `prediction`.
- **Class `InstructionBuffer`**: `RegFifo<BufferEntry>`-backed FIFO with fixed `max_depth` on full RegFifo discipline: production callers `stage_push` (from `DecodeStage::evaluate`) and `stage_pop` (from `WarpScheduler::evaluate`) intents; the per-warp `commit(bool flush_request)` driven from `TimingModel::tick()`'s commit phase applies pop-then-push atomically, or clears the buffer when `flush_request` is true. The flush request is a per-warp `Wire<std::array<bool, MAX_WARPS>>` owned by `TimingModel` and driven by `FetchStage::apply_redirect()` — the literal hardware-faithful encoding of a mispredict-resolve flush (staged at evaluate, applied at the cycle boundary). Committed-state reads: `is_full()`, `is_empty()`, `size()`, `capacity()`, `front()`. Test-only convenience immediate-apply helpers `push()` / `pop()` / `flush()` are preserved for bypass-tick() fixture setup; production does not use them. `InstructionBuffer` intentionally does not derive `RegisteredStage` (it is a member of `WarpState`, which is held by value in `std::vector<WarpState>` and so must remain movable); the parameterized `commit(bool)` is its lifecycle entry point.

### `include/gpu_sim/timing/scoreboard.h`

Double-buffered register dependency tracking. Header-only.

- **Struct `ScoreboardBits`**: POD wrapping the GPRF `pending[MAX_WARPS][NUM_REGS]`
  `bool` array plus the per-warp `outstanding_tensor[MAX_WARPS]` counter array
  (each an unsigned count of a warp's in-flight TMEM-writing ops, bounded by
  `tensor_fifo_depth`) — both ride one register.
- **Class `Scoreboard`**: Derives `RegisteredStage`; holds the whole struct
  as a single `Reg<ScoreboardBits>` member (`bits_`), registered via
  `register_state()` in the constructor body. `seed_next()` / `commit()` /
  `reset()` delegate to the `RegisteredStage` `seed_all()` / `commit_all()`
  / `reset_all()` loops.
- **`current_pending(warp, reg)`**: Reads `bits_.current()`. r0 always
  returns false.
- **`set_pending(warp, reg)`** / **`clear_pending(warp, reg)`**: Mutate
  `bits_.next_mut()` (GPRF array). Called at issue / writeback.
- **`current_outstanding_tensor(warp)`** / **`increment_outstanding_tensor(warp)`** /
  **`decrement_outstanding_tensor(warp)`**: the per-warp outstanding-tensor
  counter trio. `current_*` reads `bits_.current()`; `increment_*` / `decrement_*`
  mutate `bits_.next_mut()`. Incremented at `TMMA`/`TMEMLD`/`TMEMZ` issue by
  `WarpScheduler`; decremented by `TensorUnit::commit()`'s backward completion
  wire (spec §4.6.1/§8). Read back by the scheduler for the `TMEM_READ`
  auto-interlock (in `is_scoreboard_clear`) and the `TWAIT` issue gate. A
  warp's TMEM *writes* need no per-register ordering — the single orchestrator
  FIFO retires them in program order by construction.
- **`seed_next()`**: Seeds the staged struct from the committed one at start of cycle.
- **`commit()`**: Latches the staged struct into the committed one at end of cycle.

### `include/gpu_sim/timing/fetch_stage.h` -- `src/timing/fetch_stage.cpp`

Instruction fetch with round-robin warp selection.

- **`FetchStage(num_warps, warps_ptr, imem_ref, predictor_ref, stats_ref)`**: derives `PipelineStage` and `RegisteredStage`; `register_state(&rr_pointer_, &output_)` in the constructor body.
- **Registered state** (`reg.h`): `rr_pointer_` is a `Reg<uint32_t>` round-robin warp pointer; `output_` is a `Reg<std::optional<FetchOutput>>` fetch→decode output slot. `FetchStage` has **no** `seed_next()` and is not seeded by `TimingModel::tick()` — faithful because `evaluate()` stages both registers on every code path each cycle.
- **`evaluate()`**: First applies any combinational-backward redirect: reads `alu_->next_redirect()` (or the test override) at the top of `evaluate()` and, if valid, calls private `apply_redirect(warp_id, target_pc)` — stages the warp PC via `warps_[w].pc_.set_next(target_pc)`, drives the per-warp bit in `instr_buffer_flush_request_` (the per-warp `instr_buffer.commit()` at the end of this tick honors the wire and clears the buffer; the same-cycle wire is the hardware-faithful encoding of an immediate-flush), invalidates any in-flight fetch for that warp (clearing the matching staged `output_` slot — the committed slot is masked combinationally at consumer reads via the same redirect signal), clears `branch_tracker_` for the warp via `note_redirect_applied()`, and marks the warp to be skipped this cycle. Then scans forward from `rr_pointer_.current()` through all warps to find the first eligible warp. The eligibility predicate reads `warps_[w].active_.current() && !deactivation_request_[w]` (the second arm is the ECALL→fetch same-cycle Wire on `TimingModel`) and `warps_[w].pc_.current()` for the picked warp's instruction-memory address; the picked warp's next PC is staged via `pc_.set_next(...)`. Stalls (produces no output) when `decode->current_busy()` is true and the previous output is still held — backpressure carries the held output forward into the staged `output_` slot so `commit()` retains it; increments `fetch_skip_backpressure` and `fetch_skip_count`. Reads instruction from `InstructionMemory`, records branch-prediction metadata, advances the warp PC. The RR pointer is staged to `(rr_pointer_.current() + 1) % num_warps`.
- **`set_decode(decode_ptr)`**: Wires fetch to the decode stage so `evaluate()` can query `decode->current_busy()` and `decode->current_pending_warp()` directly. Called once during `TimingModel` construction.
- **`set_alu(alu_ptr)`** / **`set_branch_tracker(tracker_ptr)`**: wiring. Called once during `TimingModel` construction so `evaluate()` can read the ALU's combinational-backward `next_redirect()` and clear the branch tracker when applying it.
- **`set_deactivation_request(req_ptr)`**: wiring. Called once during `TimingModel` construction with a pointer to `TimingModel::deactivation_request_` so the fetch eligibility scan masks the warp the ECALL-retirement block is deactivating this same tick. Null-tolerant (test fixtures that exercise `FetchStage` in isolation observe no deactivation request).
- **`set_instr_buffer_flush_request(req_ptr)`**: wiring. Called once during `TimingModel` construction with a pointer to `TimingModel::instr_buffer_flush_request_` so `apply_redirect()` drives the per-warp bit for the warp it is flushing; the per-warp `instr_buffer.commit()` at the end of this tick honors the wire. Null-tolerant per the uniform setter convention: tests that exercise `FetchStage` in isolation see the wire unwired and `apply_redirect()`'s flush becomes a no-op. Fixtures that exercise redirect-flush behavior wire the Wire explicitly and drive the per-warp `instr_buffer.commit(flush_bit)` themselves.
- **`commit()`**: delegates to `RegisteredStage::commit_all()`, latching the `rr_pointer_` and `output_` registers. The redirect-apply runs in `evaluate()`, not here.
- **`reset()`**: delegates to `RegisteredStage::reset_all()` (clears both slots of each register), then clears the test-only override fields.
- **Test-only hooks**: `set_decode_pending_warp_override(...)`, `set_decode_ready_override(...)`, `set_redirect_request_override(...)` / `clear_redirect_request_override()` — for unit tests driving `FetchStage` in isolation.
- **Outputs**: `output()` (staged slot, `output_.next_mut()`), `current_output()` (committed slot, `output_.current()`). Struct `FetchOutput`: `raw_instruction`, `warp_id`, `pc`, `prediction`.

### `include/gpu_sim/timing/decode_stage.h` -- `src/timing/decode_stage.cpp`

Instruction decode with EBREAK detection.

- **`DecodeStage(warps_ptr, fetch_ref)`**: derives `PipelineStage` and `RegisteredStage`; `register_state(&ebreak_request_, &pending_)` in the constructor body.
- **Registered state** (`reg.h`): `pending_` is a `Reg<PendingDecode>` (the carry-forward pending decode result); `ebreak_request_` is a `Reg<EBreakRequest>` (the REGISTERED ebreak side-channel). Both are seeded.
- **`seed_next()`**: delegates to `RegisteredStage::seed_all()`, seeding `pending_` (the carry-forward staged slot from the committed slot) at the top of the tick, making `current_busy()` genuinely committed state and the back-to-front sweep safe. `seed_all()` also seeds `ebreak_request_`; byte-identical because `evaluate()` unconditionally restages it before any conditional write.
- **`current_busy()`**: `const` accessor reading `pending_.current().valid` (committed state). Consumed by `FetchStage::evaluate()` as the REGISTERED back-pressure gate.
- **`evaluate()`**: Restages `ebreak_request_` to an empty `EBreakRequest{}`. Then applies any combinational-backward redirect — reads `alu_->next_redirect()` (or the test override) and, if valid and the staged `pending_` warp matches, drops the staged entry (targets the staged slot, since the committed slot would be overwritten by `commit()`). Then, if no prior decode is still pending (`pending_.next().valid` is false — an intra-stage read of the seeded carry-forward slot), reads `fetch_.current_output()` and decodes via `Decoder::decode()`. If EBREAK, stages `ebreak_request_` with `{valid=true, warp_id, pc}` (REGISTERED side-channel). Otherwise stages one decoded instruction in the `pending_` staged slot.
- **`commit()`**: delegates to `RegisteredStage::commit_all()`, latching `ebreak_request_` and `pending_`. The pending->buffer push is staged in `evaluate()` via `instr_buffer.stage_push()`; the per-warp `instr_buffer.commit()` driven from `TimingModel::tick()` applies it pop-then-push at the cycle boundary. If the buffer is full at evaluate-time, `pending_` stays valid in the staged slot and decode retries next cycle (`seed_next()` carries it forward).
- **`reset()`**: delegates to `RegisteredStage::reset_all()` (clears both slots of each register), then clears the test-only override field.
- **`set_alu(alu_ptr)`**: wiring. Called once during `TimingModel` construction so `evaluate()` can read the ALU's combinational-backward `next_redirect()`.
- **`set_redirect_request_override(...)`** / **`clear_redirect_request_override()`**: test-only hooks.
- **Snapshot helpers**: `current_pending_warp()`, `pending_entry()`.
- **`current_ebreak_request()`**: REGISTERED EBREAK side-channel. Returns `EBreakRequest{valid, warp_id, pc}`. `TimingModel::tick()` observes this at the top of the *next* tick (one cycle after `decode.commit()` latches it) to call `panic_->trigger`.
The staged `BufferEntry` also carries the fetch-time `BranchPrediction`.

### `include/gpu_sim/timing/warp_scheduler.h` -- `src/timing/warp_scheduler.cpp`

Issue stage with loose round-robin scheduling and a scheduler-side issue scoreboard. Derives `RegisteredStage` and holds every cross-cycle register as a `Reg<T>` (`rr_pointer_`, `unit_busy_`, `writeback_bitmap_`, `bitmap_head_`, `output_`, `diagnostics_`, `ldst_issued_total_`, `tensor_issued_total_`, `barrier_arrived_`), enrolled via `register_state(...)` in the constructor body. It also owns the all-warp **barrier** gate (§4.9 of the spec): `barrier_arrived_` (`Reg<std::array<bool, MAX_WARPS>>`) is the per-warp arrived bitmask. `seed_next()` delegates to `seed_all()`; `commit()` delegates to `commit_all()` under the writeback-stall self-gate; `reset()` calls `reset_all()` and re-sizes/re-fills the `writeback_bitmap_` vector to the configured length. There is **no** accumulator writeback bitmap. The tensor ops (`TMMA`/`TMEMLD`/`TMEMZ`, target `TENSOR`) are off-arbiter and reserve no GPRF slot; their backpressure is the **tensor-FIFO occupancy gate** (a clone of the LDST gate, using `tensor_issued_total_` minus the orchestrator's committed FIFO pushes) and their ordering is the single orchestrator FIFO (retires a warp's TMEM writes in program order for free). Additional registered state: `tensor_issued_total_` (`Reg<uint64_t>`, the in-flight accounting for that gate). `ldst_issued_total_` is `Reg<uint32_t>` — it gates LDST-issue decisions inside `evaluate()`, so it is architectural issue-scoreboard state, not observability. Both the in-flight gate read and the issue-time increment are intra-stage staged self-reads (`.next()` / `set_next(next() + 1)`), enrolled in the same `register_state(...)` list; the panic-flush `reset()` does not need a manual zero-assignment because `reset_all()` clears it. `ldst_iteration_latency_` stays plain (annotated `// config`: set once in `set_dependencies`).

- **Enum `SchedulerIssueOutcome`**: `INACTIVE`, `BUFFER_EMPTY`, `BRANCH_SHADOW`, `SCOREBOARD`, `UNIT_BUSY_ALU`, `UNIT_BUSY_MULTIPLY`, `UNIT_BUSY_DIVIDE`, `UNIT_BUSY_SFU`, `UNIT_BUSY_LDST`, `UNIT_BUSY_TENSOR`, `AT_BARRIER`, `AT_TWAIT`, `READY_NOT_SELECTED`, `ISSUED`.
- **`WarpScheduler(num_warps, warps_ptr, func_model_ref, stats_ref, multiply_pipeline_stages, num_multiply_lanes)`**: constructor body computes `multiply_iteration_latency_` (= `compute_multiply_drain_groups(num_multiply_lanes)`, the consecutive-MULTIPLY issue spacing, armed into `unit_busy_[MULTIPLY]` at issue exactly like LDST's addr-gen spacing) and sizes both slots of `writeback_bitmap_` to `compute_writeback_bitmap_len(multiply_pipeline_stages, num_multiply_lanes)` and calls `register_state(&rr_pointer_, &unit_busy_, &writeback_bitmap_, &bitmap_head_, &output_, &diagnostics_, &ldst_issued_total_, &barrier_arrived_)`.
- **Barrier gate (`barrier_arrived_`)**: `BARRIER` (decoded to `target_unit == SYSTEM`) is consumed scheduler-side, never dispatched. At the top of `evaluate()` (after the writeback-stall guard) a **release** check counts resident warps (`warps_[w].active_.current()`) and arrived warps (`barrier_arrived_.current()[w]`); when every resident warp has arrived it clears all arrived bits via `barrier_arrived_.next_mut().fill(false)` (one atomic broadcast → correct loop re-arm) and bumps `stats_.barrier_releases`. In the warp scan, a warp whose arrived bit is set is **skipped** (outcome `AT_BARRIER`, `stats_.warp_stall_barrier[w]++`). In the dispatch block, a selected `BARRIER` takes the arrival path: `func_model_.execute()` (PC advance), `instr_buffer.stage_pop()`, set `barrier_arrived_.next_mut()[w]`, `stats_.barrier_arrivals++`, and **no** `output_` is produced (no opcoll/unit dispatch, no writeback or scoreboard reservation). A retired warp drops out of the resident count, so the barrier never waits for an exited warp; a never-arriving resident warp deadlocks by design (program contract, `--max-cycles` backstop).
- **Issue scoreboard**: the scheduler predicts unit and writeback-port availability from its own *issue history* rather than polling downstream `current_busy()` signals. Fields (all `Reg<T>` — `evaluate()` mutates the staged slot via `next_mut()` and reads it back via `next()`):
  - **`unit_busy_`** (`Reg<std::array<uint32_t, kExecUnitCount>>`) — per-unit structural-hazard countdowns. Armed at issue, decremented once per non-frozen cycle at the top of `evaluate()`; issue to that unit is blocked while `> 0`. Non-zero for: `SFU` (runtime occupancy `sfu_iteration_latency_ = compute_sfu_occupancy(num_sfu_lanes)`, not a compile-time table value); `LDST` (runtime addr-gen latency `ldst_iteration_latency_`, captured from the wired `LdStUnit` in `set_dependencies`, guarding the single addr-gen slot `LdStUnit::accept()` clobbers); and `DIVIDE` (the small `kDivideTravelWindow` issue→accept travel window — `DIVIDE` has a data-dependent compute latency, so its **compute** gate is **not** armed from `kUnitIterationLatency`; once the window elapses the DIV compute gate hands off to the divide unit's backward `current_busy()` signal, which is now compute-only). The divide's **writeback** hazard is the bitmap reservation below, not this countdown.
  - **`writeback_bitmap_` (`Reg<std::vector<std::optional<ExecUnit>>>`) + `bitmap_head_` (`Reg<uint32_t>`)** — the binding reserved-slot **GPRF** writeback schedule. A circular vector sized by `compute_writeback_bitmap_len(multiply_pipeline_stages, num_multiply_lanes)`; an op that writes back to the GPRF via a reserved slot — a fixed-latency unit **or a DIVIDE** (which reserves its worst-case slot at `bitmap_head_ + 34`) — reserves the slot at `bitmap_head_ + issue_to_writeback_offset(...)`; the issue gate refuses a colliding reservation. `bitmap_head_` advances one slot per non-frozen cycle. Reserved-slot reservations for ALU/MULTIPLY/SFU/DIVIDE; only `LDST` reserves no slot. The arbiter does not consult the bitmap directly (it reads each source's `current_has_result()` / `current_writeback_due()`).
  - **Tensor ops are off-arbiter.** `TMMA`/`TMEMLD`/`TMEMZ` (target `TENSOR`) reserve no GPRF slot (`issue_to_writeback_offset` 0; `TENSOR` not in `compute_writeback_bitmap_len`'s `max()`). Issue increments the per-warp outstanding-tensor counter (`scoreboard_->increment_outstanding_tensor`) and advances `tensor_issued_total_`; backpressure is the FIFO-occupancy gate (new `UNIT_BUSY_TENSOR` / `WAIT_TENSOR_FIFO_FULL` outcome). `TWAIT` is consumed at issue like `BARRIER` (never dispatched) gating on the warp's own counter; `TMEMRD` auto-interlocks in `is_scoreboard_clear` while the counter is nonzero.
  - **`ldst_issued_total_`** (`Reg<uint32_t>`) — monotonic count of LDST issues; the event-driven FIFO-occupancy gate computes in-transit population as `ldst_issued_total_.next() - ldst_->current_fifo_total_pushes()` plus the committed FIFO depth. Both the gate read and the issue-time increment live inside `evaluate()` (the scheduler is the sole producer), so the staged-slot `.next()` read picks up any earlier same-tick increment — an issue this cycle counts against the cap on the very next candidate's gate check.
- **`seed_next()`**: delegates to `seed_all()`. Called from `TimingModel::tick()`'s seed phase alongside `opcoll_->seed_next()` / the execution units' `seed_next()`. On a non-stalled cycle the prior tick's `commit_all()` already left `next == current` for every register, so re-seeding is a no-op; on a writeback-stall cycle `evaluate()` early-returns (no mutation) and `commit_all()` is gated (no flip), so the next tick's `seed_all()` simply repeats the same re-establishment.
- **`evaluate()`**: First checks `wb_arbiter_->next_writeback_stall()` — on a stall cycle it **early-returns**, issuing nothing, advancing no issue bookkeeping (the bitmap head, the writeback bitmap, countdowns, LDST counters all freeze), and HOLDING the op already in `output_.current()` (so the then-frozen operand collector consumes it once the stall clears). The arbiter raises this stall only for a GPRF-port load-vs-due-writeback preemption (§4.7) — the only remaining writeback-stall source now that the accumulator port is deleted. Otherwise it runs the top-of-evaluate bookkeeping on the staged slots (clear the elapsed entry in `writeback_bitmap_.next_mut()`, advance `bitmap_head_.next_mut()` by 1, decrement non-zero `unit_busy_.next_mut()` entries), then scans warps from `rr_pointer_.next()`: for each, checks (1) buffer not empty, (2) no branch in flight via `branch_tracker_->current_in_flight(w)`, (3) scoreboard clear (GPRF pending, plus the `TMEM_READ` auto-interlock on the warp's outstanding-tensor counter), (4) the `TWAIT` gate (held while the warp's counter exceeds the threshold), (5) the combined issue gate (`unit_busy_.next()` countdown, the `writeback_bitmap_.next()` GPRF conflict, the LDST FIFO-occupancy gate reading `ldst_issued_total_.next()` with the `issue_is_shared` predicate covering `SHARED_LOAD`/`SHARED_STORE`, and the **tensor**-FIFO occupancy gate reading the orchestrator's committed size/pushes with `tensor_issued_total_.next()`). `INVALID` (target `NONE`) is retired silently scheduler-side (counted as issued, never dispatched to the collector, never functionally executed — §4.8.3). `BARRIER`, `TWAIT`, and `TMEMBASE` are likewise consumed scheduler-side (each `func_model_.execute()` + `stage_pop()` + counted as issued, no unit dispatch, no writeback slot). `TMEMBASE` (spec §2.5) mirrors `TWAIT`'s dispatch path but has NO scan-time gate and, unlike `BARRIER`, does not park the warp — it just latches the base and issue continues next cycle (outcome `ISSUED`). The operand collector imposes **no** cooldown (uniform single-cycle gather). First eligible warp wins. Calls `func_model_.execute()` (immediately mirroring `func_model_.divergence_stack_peak()` into `stats_.divergence_stack_peak`, §2.6/Phase 5 -- the source is a monotonic non-decreasing running high-water mark, so a plain copy after every issue is always correct); counts `stats_.setrpc_issued` here too (keyed on `d.type == InstructionType::SETRPC`) since `SETRPC` never reaches the ALU's divergence-outcome resolve code. Stages a pop of the warp's instruction buffer via `instr_buffer.stage_pop()` (the per-warp `instr_buffer.commit()` driven from `TimingModel::tick()` at end-of-cycle applies the pop atomically with any same-cycle decode-side stage_push), performs issue-side bookkeeping (arms countdowns via `unit_busy_.next_mut()`, reserves a GPRF bitmap slot via `writeback_bitmap_.next_mut()` for fixed-latency GPRF writers, stages an LDST-issue via `ldst_issued_total_.set_next(ldst_issued_total_.next() + 1)`), sets the GPRF scoreboard pending bit (`set_pending`) and/or increments the per-warp outstanding-tensor counter (`increment_outstanding_tensor` for `TMMA`/`TMEMLD`/`TMEMZ`), and writes `branch_tracker_->note_branch_issued(w)` on a BRANCH/JAL/JALR **or a JOIN** (JOIN enters the branch shadow — it may redirect on `JOIN_SWITCH`, §2.6/§4.2; `SETRPC` does not). Stall counters: `warp_stall_branch_shadow`, `warp_stall_scoreboard`, and `warp_stall_unit_busy` (the latter incremented for every issue-gate stall — a roll-up; the finer per-reason counters `scheduler_unit_busy_stall_cycles[]` / `scheduler_writeback_contention_stall_cycles[]` / `scheduler_ldst_fifo_full_stall_cycles` break it down). Records one committed `SchedulerIssueOutcome` per warp via `diagnostics_.next_mut()`.
- **`commit()`**: gated on `next_writeback_stall()` — on a stalled cycle it holds (keeps the already-issued `output_.current()`). Otherwise calls `commit_all()`, flipping every registered Reg.
- **`set_dependencies(scoreboard, branch_tracker, ldst)`**: wires the scoreboard and branch tracker (issue hazards) and the `LdStUnit` (read only via its REGISTERED FIFO-occupancy accessors for the LDST gate). Fixed-latency unit availability is scheduler-side bookkeeping — the only other execution-unit pointer is the `DivideUnit` (wired separately via `set_divide_unit`).
- **`set_writeback_arbiter(arbiter)`**: wires the `WritebackArbiter` so `evaluate()` can read `next_writeback_stall()`.
- **`set_divide_unit(divide)`**: wires the `DivideUnit` so the DIV **compute** issue gate can read its backward `current_busy()` signal (compute-only; the divide's compute latency is data-dependent, so it cannot be predicted by a compile-time countdown; the scheduler arms a `kDivideTravelWindow` travel window in `unit_busy_[DIVIDE]` and then polls the busy wire). The DIV **writeback** gate is the bitmap reservation at `issue + 34`. The constant `kDivideTravelWindow` is documented in `warp_scheduler.h`.
- **`test_set_unit_busy(...)` / `test_reserve_writeback_slot(...)`**: test hooks that drive the issue scoreboard's staged slot directly (`next_mut()` only — `current_mut()` does not exist). The required setup order is `seed_next() -> hook -> evaluate()`; calling `seed_next()` after a hook would clobber the armed value because `seed()` copies committed -> staged.
- **`flush()`**: panic-flush hook called from `TimingModel::tick()` at the commit-phase boundary; delegates to `reset()`.
- **`current_diagnostics()`**: committed per-warp `SchedulerIssueOutcome` array (`diagnostics_.current()`).
- **Outputs**: `current_output()` (committed REGISTERED slot, pulled by `OperandCollector::evaluate()`; returns `output_.current()`). Struct `IssueOutput`: `decoded`, `trace`, `warp_id`, `pc`, `prediction`.

### `include/gpu_sim/timing/operand_collector.h` -- `src/timing/operand_collector.cpp`

Models operand read timing (no actual data movement -- values are in TraceEvent). Derives `RegisteredStage` and holds every cross-cycle field as a `Reg<T>` (`busy_`, `instr_`, `output_`), enrolled via `register_state(...)` in the constructor body. The gather is a uniform **single cycle** for every op — `TMMA` reads its weight base through the rd-field source mux on the existing two read ports, not a third GPRF port (spec §4.4) — so an accepted op produces its output the same `evaluate()` and `busy_` never carries committed-true across a tick; `output_` is the REGISTERED opcoll→opcoll slot. `busy_this_cycle_` is `Wire<bool>` (evaluate() drives, commit() reads via `.value()` to gate the `operand_collector_busy_cycles` increment so a stalled re-evaluated cycle does not double-count). The opcoll honors the global writeback stall like every other issue/execute stage (its `commit()` gates on `wb_arbiter_->next_writeback_stall()`, a load preempting a due fixed/divide writeback — the only stall source, §4.7). Branch resolution and redirect machinery live in `ALUUnit`, not here.

- **`OperandCollector(stats_ref)`**: constructor body calls `register_state(&busy_, &instr_, &output_)`.
- **`seed_next()`**: delegates to `seed_all()`. `evaluate()` unconditionally re-stages `output_` at its top (`output_.set_next(std::nullopt);`) before any conditional read, so seeding `output_` is byte-identical to seeding only the carry-forward fields.
- **`current_busy()`**: `const` accessor reading `busy_.current()`. The `WarpScheduler` does not read this for issue gating (the single slot is free every cycle with a uniform 1-cycle gather); retained for the panic-drain query and post-commit observers.
- **`accept(IssueOutput)`**: Writes only the staged slots via `set_next()` (`busy_` true, `instr_`).
- **`evaluate()`**: Pull model — pulls `scheduler_->current_output()` (the REGISTERED scheduler→opcoll edge) and, if present, latches it via its own `accept()`. With a single-cycle gather it then produces a `DispatchInput` into `output_.set_next(...)` and clears `busy_.set_next(false)` the same cycle.
- **`commit()`**: gated on `wb_arbiter_->next_writeback_stall()`; on a stalled cycle it holds (skips the flip), so `output_.current()` is preserved for the (re-runnable) downstream units to pull idempotently. Otherwise applies the `operand_collector_busy_cycles` `Stats` increment (counted in `commit()` so a re-evaluated stalled cycle is not double-counted) and calls `commit_all()` to flip every registered Reg.
- **`set_scheduler(scheduler)`** / **`set_writeback_arbiter(arbiter)`**: back-pointers. The opcoll pulls the scheduler's committed output in `evaluate()` and reads the arbiter's writeback stall in `commit()`. Null in isolated unit tests.
- **`flush()`**: panic-flush hook called from `TimingModel::tick()` at the commit-phase boundary; delegates to `reset()`.
- **`current_output()`**: the committed REGISTERED opcoll→unit slot (`output_.current()`), pulled by each execution unit's `evaluate()`.
- **Snapshot helpers**: `busy()`, `resident_warp()`, `current_instruction()` -- all read committed (`*.current()`) state, consumed by `build_cycle_snapshot()` after the tick's full commit phase.
- **Outputs**: Struct `DispatchInput`: `decoded`, `trace`, `warp_id`, `pc`, `prediction`.

### `include/gpu_sim/timing/alu_unit.h` -- `src/timing/alu_unit.cpp`

1-cycle ALU execution unit (GPRF-only), and the owner of branch resolution. `TMEMRD` (TMEM row → GPR, spec §4.6) also runs here as an ordinary fixed-latency GPRF writeback (`has_rd`), the MOV_A2G-on-ALU precedent — the functional model already read the TMEM row at issue. Derives `RegisteredStage` and holds its execution slot as `Reg<WritebackEntry> result_buffer_`, `Reg<bool> has_pending_`, `Reg<DispatchInput> pending_input_`, enrolled via `register_state(...)` in the constructor. The ALU has 1-cycle latency, so its execution slot spans no cycle boundary — it is category-1 boundary I/O recomputed each tick, so `seed_next()` is an **empty body** (the registered `Reg`s are committed and reset but never seeded; `evaluate()` re-stages them every cycle, so skipping the seed is byte-identical). `accept()` and `evaluate()` write only the staged slot via `set_next()` / `next_mut()`; `commit()` calls `commit_all()` at the cycle boundary, gated on the writeback stall. `current_has_result()` reads `result_buffer_.current()` for the writeback arbiter; `consume_result()` is a pure read. The once-per-branch dedup of side-effects reads `wb_arbiter_->current_was_stalled_last_cycle()` — a REGISTERED backward edge from the arbiter that captures the previous cycle's stall state. This cleanly identifies repeat-evaluations of opcoll-held branches without an ungated producer-side bit (see per-boundary inventory row 17). `next_redirect_` is `Wire<RedirectRequest>` — the COMBINATIONAL-backward redirect signal; `reset()` at the top of `evaluate()` de-asserts it (default empty), the test-only override (if set) `drive()`s the override, and a real mispredict `drive()`s the resolved redirect. The public `next_redirect()` accessor is a one-line forwarder to `wire_.value()`. `pending_cycle_` is `Wire<uint64_t>` (accept() drives, evaluate() reads same tick); `processed_this_cycle_` is `Wire<bool>` (evaluate() drives, commit() reads same tick — the `alu_stats` increments are gated on it so a stalled re-evaluated cycle does not double-count).

- **`ALUUnit(stats_ref)`**: constructor body calls `register_state(&result_buffer_, &has_pending_, &pending_input_)`.
- **`seed_next()`**: empty body (no multi-cycle carry-forward state — see above; deliberately does **not** call `seed_all()`). The ALU is 1-cycle and the enrolled `Reg`s are category-1 boundary I/O recomputed every cycle.
- **`current_busy()`**: `const` accessor returning `result_buffer_.current().valid || has_pending_.current()`. Retained for the panic-drain query and unit tests (the scheduler does not poll it).
- **`accept(input, cycle)`**: the public dispatch entry point — `void accept(const DispatchInput&, uint64_t cycle)`. `evaluate()` calls it on its own self-selected pull; unit tests call it directly to inject a dispatched op. All four single-result execution units (the fixed-latency `ALUUnit`, `MultiplyUnit`, `SfuUnit` and the variable-latency `DivideUnit`) expose the same `accept(input, cycle)` signature; it writes only the staged slot via `set_next()` / `next_mut()`.
- **`evaluate()`**: Pull model — reads `opcoll_->current_output()`, self-selects if `target_unit == ALU`, and latches via its own `accept()`. Produces a result into `result_buffer_.next_mut()` in 1 cycle — `valid` is set for GPRF writeback ops (`has_rd && rd != 0`, which includes `TMEMRD`); a non-writeback ALU op (a conditional branch, `SETRPC`, `JOIN`, an x0-target op) reserves no writeback slot and must occupy no writeback port. The entry carries `active_mask = trace.active_mask` (observability). Resets the COMBINATIONAL-backward `Wire<RedirectRequest> next_redirect_` at its top via `next_redirect_.reset()` (and `drive()`s the test-only override if set). Runs **branch and divergence resolution** (spec §2.6/§4.2): for a real branch (`is_branch`) it scores the prediction (`branch_predictions++`, including divergent branches) and, **for a uniform branch only**, updates the predictor, and drives the resolved redirect on a misprediction — **or unconditionally on a divergent branch** (`DIVERGE_PUSH`, redirecting to the fall-through `div_next_pc` regardless of static prediction, since the mask narrowed), crediting `branch_flushes`. A `DIVERGE_PUSH` **never** bumps `branch_mispredictions` (a mask-driven flush is not a direction misprediction) and **never** trains the predictor (its forced fall-through direction is a fabrication — today's predictor is stateless, but the guard future-proofs a stateful one). A **`JOIN`** (identified by `div_outcome`, `is_branch == false`) resolves separately: `JOIN_SWITCH` drives a redirect to the parked group's `div_next_pc` (crediting `branch_flushes`), while `JOIN_MERGE`/`JOIN_NOP` clear the branch tracker like a correct prediction — `JOIN` never touches the branch predictor. **Iterative multi-merge drain (spec §2.6/§4.2):** a `JOIN_MERGE` draining N≥2 entries (`trace.join_entries_drained`) models the RAM-backed stack's N sequential pops by holding the ALU N−1 extra cycles — it counts `join_merges` once on the first resolve but DEFERS the shadow-clear via the `join_drain_remaining_`/`join_drain_warp_` countdown (advance gated on `!next_writeback_stall()`, committed unconditionally so a stall coinciding with the first resolve cannot drop the arm) to the final pop; N≤1 clears the shadow immediately, bit-identical to the pre-drain single-cycle merge. `SETRPC` (`div_outcome == NONE`, non-branch) flows through as a plain 1-cycle ALU op with no shadow, redirect, or predictor effect — its `Stats` counter (`setrpc_issued`) is counted at scheduler issue instead (`WarpScheduler::evaluate()`), since it never reaches this resolve code. This same resolve point increments the Phase-5 divergence `Stats` counters (`/resources/trace_and_perf_counters.md` §5.3): `divergent_branches` on `DIVERGE_PUSH`, and `join_switches`/`join_merges`/`join_nops` partitioning every `JOIN` resolution by outcome. All side-effects are gated by `!wb_arbiter_->current_was_stalled_last_cycle()` so they fire exactly once even across a multi-cycle writeback stall — the REGISTERED dedup signal lives on the arbiter, not on the producer.
- **`commit()`**: gated on `wb_arbiter_->next_writeback_stall()`; on a stalled cycle holds. Otherwise applies the `alu_stats` `Stats` increments and calls `commit_all()` which latches every enrolled `Reg`.
- **`next_redirect()`**: the COMBINATIONAL-backward branch-redirect transient — one-line forwarder to `next_redirect_.value()` on the Wire. Read by `FetchStage`/`DecodeStage` the same cycle.
- **`set_operand_collector(...)`** / **`set_writeback_arbiter(...)`** / **`set_sim_cycle(...)`** / **`set_branch_tracker(...)`** / **`set_branch_predictor(...)`**: post-construction wiring, nullptr-tolerant for isolated unit tests.
- **`branch_mispredicted(input)`**: public static — shared misprediction check, reused by the `branch_redirect` trace site.
- **Snapshot helpers**: `busy()`, `active_warp()`, `pending_input()`, `result_entry()`.

### `include/gpu_sim/timing/multiply_unit.h` -- `src/timing/multiply_unit.cpp`

Pipelined scalar multiply unit (GPRF-`MUL`/`MULH*`-only — `VDOT8` was removed in the tensor-core pivot) with configurable depth and lane count. The unit is `num_lanes` wide (constructor param, default `kNumMultiplyLanes` = 4): a warp drains through the front end in `drain_groups_` = `ceil(WARP_SIZE/lanes)` groups, so each op's `cycles_remaining` is `pipeline_stages + (drain_groups_ - 1)` and the scheduler spaces consecutive MULTIPLY issues by the group count (spec §4.3/§4.4). `accept()` remains unconditional, LDST-addr-gen style — the scheduler's countdown is the structural gate. Derives `RegisteredStage` and holds the pipeline and result buffer as `Reg<std::deque<PipelineEntry>> pipeline_` and `Reg<WritebackEntry> result_buffer_`, enrolled via `register_state(...)`. `seed_next()` delegates to `seed_all()`, which seeds both Regs from their committed values — for `pipeline_` this is genuine multi-cycle carry-forward; for `result_buffer_` the seed is overwritten unconditionally at the top of `evaluate()` (`result_buffer_.set_next(WritebackEntry{});`), so seeding it is byte-identical. `busy_this_cycle_` (`Wire<bool>`) and `accepted_this_cycle_` (`Wire<bool>`) gate the `mul_stats.busy_cycles` / `.instructions` increments at `commit()` so a stalled re-evaluated cycle does not double-count. `commit()` delegates to `commit_all()`, gated on the writeback stall.

- **`MultiplyUnit(pipeline_stages, stats_ref)`**: constructor body calls `register_state(&pipeline_, &result_buffer_)`.
- **`seed_next()`**: delegates to `seed_all()`.
- **`current_busy()`**: `const` accessor reading committed state (`pipeline_.current().empty()` / `result_buffer_.current().valid`).
- **`accept(input, cycle)`**: builds the pipeline entry for a GPRF `MUL`. `wb.valid` is `has_rd && rd != 0` (an x0-target MUL presents no result, mirroring the ALU x0 guard); `dest_reg` is the architectural `rd`.
- **`evaluate()`**: Pull model — reads `opcoll_->current_output()`, self-selects if `target_unit == MULTIPLY`, latches via `accept()`. Decrements pipeline entries toward completion. Re-stages `result_buffer_` fresh every cycle; if the head is ready it is popped into the staged result buffer. (A load-preempted prior result is held by the stalled (gated) commit, not by a hold-branch.)

### `include/gpu_sim/timing/tensor_unit.h` -- `src/timing/tensor_unit.cpp`

The **`TensorUnit`** (`get_type() == ExecUnit::TENSOR`) — the tensor orchestrator (spec §4.6.1), replacing the deleted `AccumUnit`. It is a single FIFO of queued TMEM-writing ops (`TMMA.LO`/`TMMA.HI`/`TMEMLD`/`TMEMZ`, from every resident warp, in arrival order) driving an **occupancy-modelled** 16×16 weight-stationary systolic array and its SMEM streamer — no per-PE state is simulated (the functional model already computed each tile at issue). It is **off-arbiter**: it presents nothing at the `WritebackArbiter` (`current_has_result()` is always `false`; `consume_result()` asserts-false), because the orchestrator is the sole TMEM writer and writes TMEM directly. `TENSOR` is a canonical frozen unit — `commit()` early-returns on `wb_arbiter_->next_writeback_stall()`, freezing its FIFOs, logical clock, and SMEM grant in lockstep.

- **`TensorUnit(array_dim, fifo_depth, stats_ref)`**: constructor calls `register_state(&fifo_, &scheduled_, &fifo_pushes_total_, &logical_cycle_, &smem_owned_)`. `array_dim_` = `config.tensor_array_dim` (16), `fifo_depth_` = `config.tensor_fifo_depth` (default `2 × MAX_WARPS` = 16).
- **State**: `RegFifo<TensorOp> fifo_` (the orchestrator queue, unit-owned so it freezes with the unit); `RegFifo<ScheduledEntry> scheduled_` (parallel schedule for the started prefix of `fifo_`, popped in lockstep on completion); `Reg<uint64_t> fifo_pushes_total_` (monotonic committed push count for the scheduler gate); `Reg<uint64_t> logical_cycle_` (advances once per non-frozen `evaluate()`, mirroring `DivideUnit`); `Reg<bool> smem_owned_` (the SMEM-streamer ownership grant). Per-cycle `Wire`s: `accepted_this_cycle_`, `tile_active_this_cycle_`, `next_completion_` (the backward completion-decrement request, mirroring `DivideUnit::next_drain_`).
- **`accept(input, cycle)`**: stages a `TensorOp` push onto `fifo_` (the scheduler's tensor-FIFO occupancy gate guarantees room). Copies type / warp / `tmem_row` / `tmma_hi` from the decoded op.
- **`evaluate()`**: advances `logical_cycle_`; pull-model accept of `opcoll_->current_output()` when `target_unit == TENSOR`; computes the SMEM-ownership request (`compute_needs_smem_request()`) and asserts/releases `smem_owned_` (acquire only once `shared_mem_unit_->current_stream_port_busy()` is false — under dual-port banks a read-port occupant, i.e. an in-flight `SHLD`, must drain first, while an in-flight `SHST` does not delay the grant; under single-port banks any in-flight access must drain, spec §5.7); schedules the next not-yet-started FIFO entry when `now >= compute_pipeline_earliest(...)` and SMEM is granted; and fires **at most one** completion per cycle through the FIFO head (`next_completion_`). Timing constants (spec §4.6.1): `compute_completion(TMMA, S) = S + 2·array_dim + 1` (= S+33 for dim 16), consecutive TMMAs 16 apart (bubble-free double-buffered weights); `TMEMLD`/`TMEMZ` complete at `S + 1` and are **strictly ordered** (start only after every prior op completes; the next op starts the cycle after their execute).
- **`commit()`**: early-returns on the writeback stall; otherwise applies `next_completion_` (pops `fifo_` **and** `scheduled_` in lockstep and calls `scoreboard_->decrement_outstanding_tensor(warp)` — the backward counter-decrement), then the `tensor_mma_count` / `tensor_tile_cycles` / `tensor_stream_smem_blocked_cycles` / `fifo_pushes_total_` updates gated on this-cycle scratch flags, then `commit_all()`.
- **`current_busy()`**: `!fifo_.current_empty()` — any queued/in-flight op (used by `pipeline_drained()` alongside the per-warp outstanding-tensor counters).
- **Scheduler-gate accessors (REGISTERED)**: `current_fifo_size()`, `current_fifo_pushes()`, `current_fifo_capacity()` — read by `WarpScheduler`'s FIFO-occupancy gate (LDST-gate clone). **Handshake accessors (REGISTERED)**: `current_smem_owned()` — read by `SharedMemoryUnit::evaluate()` before it pops a new `SHLD` (single-port banks: any entry) from `shared_mem_fifo_`.
- **Wiring**: `set_operand_collector(...)`, `set_writeback_arbiter(...)`, `set_sim_cycle(...)`, `set_scoreboard(...)` (backward completion wire), `set_shared_memory_unit(...)` (committed stream-port-busy read). **Not** registered as a writeback source. Nullptr-tolerant for isolated unit tests.

### `include/gpu_sim/timing/divide_unit.h` -- `src/timing/divide_unit.cpp`

**Decoupled compute/writeback** iterative divide unit (radix-2 with early-out). Compute frees early (throughput), but the result reserves a worst-case writeback slot at `issue + 34` and drains opportunistically — it never preempts a fixed unit. Derives `RegisteredStage` and holds its carry-forward state as `Reg<bool> busy_`, `Reg<uint32_t> cycles_remaining_`, `Reg<WritebackEntry> pending_result_`, `Reg<uint64_t> pending_deadline_`, `RegFifo<CompletedDivide> completion_fifo_`, and `Reg<uint64_t> logical_cycle_`, enrolled via `register_state(...)`. `CompletedDivide` is `{WritebackEntry result; uint64_t deadline;}` — one early-finished divide awaiting its reserved writeback slot, with `deadline` the absolute logical-clock value at-or-after which it is *due*. `seed_next()` delegates to `seed_all()`. `busy_this_cycle_` / `accepted_this_cycle_` (`Wire<bool>`) gate the `div_stats.busy_cycles` / `.instructions` increments at `commit()`. `next_drain_` (`Wire<DivideDrainRequest>`) is driven by `consume_result()` (the FIFO pop) and applied at `commit()` (mirrors `LoadGatherBufferFile::next_release_`). `commit()` delegates to `commit_all()`, gated on the writeback stall — there is **no winner-exemption**: the divide is never consumed while a stall is asserted (it wins only in the no-loser due/opportunistic arbiter tiers and is the held loser when a load preempts a due divide). After `commit_all()` it updates `stats_.divide_completion_fifo_max_occupancy`.

- **`logical_cycle_`** is incremented by 1 at the top of every `evaluate()`; because `commit()` holds on the writeback stall it advances only on non-frozen (logical) cycles — the same gating as the scheduler bitmap, so deadlines never drift. Reserved-slot deadlines are expressed against it.
- **`DivideUnit(stats_ref)`**. `kMaxDivideIterations = kDivideLatency = 32` is the early-out clamp upper bound. `kCompletionFifoDepth = kDivideLatency + 2` (= 34) is the load-proof FIFO bound (≤ 31 entries; a defensive `assert(!full())` on push documents it). `kDeadlineOffset = kDivideLatency - 1` (= 31) is the accept→reserved-slot logical-clock offset (derived cycle-by-cycle; for the worst-case 32-iteration divide the result is due exactly at its reserved slot `issue + 34`, matching the original fixed-latency design). Constructor body calls `register_state(&busy_, &cycles_remaining_, &pending_result_, &pending_deadline_, &completion_fifo_, &logical_cycle_)`.
- **`compute_iterations(input)`** (static, private): the radix-2 leading-zero-skip early-out POLICY, computed timing-side. Iterates the 32 lanes but **skips any lane not set in `input.trace.active_mask`** (§2.6) — an inactive lane's captured dividend is stale and must not lengthen the operation; reads the raw dividend from `input.trace.div_dividend` and selects signed/unsigned magnitude via `input.decoded.muldiv_op` for each active lane; lane count is `msb(|dividend|) + 1` (divisor-independent), with dividend==0 → 1; the per-warp count is `clamp(max over ACTIVE lanes, 1, 32)` (a fully-converged warp reduces over all 32, unchanged from the pre-divergence behavior). INT_MIN magnitude uses 64-bit arithmetic. Div-by-zero is not special-cased.
- **`accept(input, cycle)`**: arms `cycles_remaining_` from `compute_iterations(input)`, and computes `pending_deadline_ = logical_cycle_.next() + kDeadlineOffset` NOW (at accept) so the reserved slot is independent of the compute count k.
- **`seed_next()` / `current_busy()`**: `seed_all()` delegation; the committed-state busy accessor reads `busy_.current()` ONLY (compute occupancy — the FIFO does **not** make the unit busy), read by the scheduler's DIV compute gate via the wired back-pointer.
- **`evaluate()`**: increments `logical_cycle_`; pull-model `accept()` (self-selects `target_unit == DIVIDE`); advances the compute countdown via `cycles_remaining_.next_mut()--`, and when it hits 0 stages a `completion_fifo_.stage_push({pending_result_, pending_deadline_})` and clears `busy_`.
- **`current_has_result()`**: FIFO non-empty (a result is available for an opportunistic or due drain). **`current_writeback_due()`** (overrides the `ExecutionUnit` default): FIFO non-empty AND `logical_cycle_.current() >= front.deadline` (the front's reserved slot has arrived). **`consume_result()`**: pure read of the committed FIFO front; drives `next_drain_` to stage the pop applied at `commit()`.
- **Snapshot helpers**: `busy()`, `current_cycles_remaining()`, `pending_entry()`, `result_entry()` (the FIFO front's result, or nullptr), `current_completion_fifo_size()`, `active_warp()`.

### `include/gpu_sim/timing/sfu_unit.h` -- `src/timing/sfu_unit.cpp`

The **Special Function Unit** timing model (spec §2.3), handling both raw `TLOOKUP` (funct3=0) and PWL `SFU` (funct3=1) ops — the functional model owns the bit-exact result, this unit models only latency. Structurally identical to the pre-rework `TLookupUnit` (a single busy slot, single-entry writeback buffer, writeback-stall self-gate, x0 guard), but the busy occupancy is **runtime**: `compute_sfu_occupancy(num_sfu_lanes) = ceil(WARP_SIZE/num_sfu_lanes) + SFU_PIPE_DEPTH` (= 21 at the default 2 lanes), armed like MULTIPLY's runtime drain spacing. Derives `RegisteredStage`; the same four `Reg<T>` fields (`busy_`, `cycles_remaining_`, `pending_result_`, `result_buffer_`) are enrolled via `register_state(...)`; `busy_this_cycle_` / `accepted_this_cycle_` / `accepted_func_id_` (`Wire<T>`) gate the `sfu_stats.busy_cycles` / `.instructions` / per-function `.func_instructions[fid]` increments at `commit()` (raw TLOOKUP counts as fn 0); `commit()` delegates to `commit_all()`, gated on the writeback stall.

- **`SfuUnit(stats_ref, num_sfu_lanes = kNumSfuLanes)`**. Stores `occupancy_ = compute_sfu_occupancy(num_sfu_lanes)` (loaded into the busy countdown at `accept()`). Constructor body calls `register_state(&busy_, &cycles_remaining_, &pending_result_, &result_buffer_)`.
- Same interface pattern as DivideUnit (pull-model `evaluate()`, writeback-stall-gated `commit()`, `seed_next()`), plus snapshot helpers `busy()`, `current_cycles_remaining()`, `pending_entry()`, `result_entry()`, `active_warp()`.

### `include/gpu_sim/timing/ldst_unit.h` -- `src/timing/ldst_unit.cpp`

Address generation unit with output FIFO. Derives `RegisteredStage` and holds its iterative carry-forward state as `Reg<bool> busy_`, `Reg<uint32_t> cycles_remaining_`, `Reg<AddrGenFIFOEntry> pending_entry_`, enrolled via `register_state(...)`. `seed_next()` / `commit()` / `reset()` delegate to `seed_all()` / `commit_all()` / `reset_all()`; `commit_all()` is gated on the writeback stall.

The address-generation FIFO is a `RegFifo<AddrGenFIFOEntry>` declared as a direct member of `TimingModel` (a peer of `LdStUnit` and `CoalescingUnit`, not a member of either stage). `LdStUnit` holds a `RegFifo<AddrGenFIFOEntry>* addr_gen_fifo_` back-pointer wired via `set_addr_gen_fifo(...)` at construction. The cross-stage FIFO is committed in `TimingModel::commit_cross_stage_fifos()` — a dedicated **ungated** commit pass distinct from any per-stage `commit_all()`. The FIFO clock-enable discipline: `LdStUnit::evaluate()` conditions `stage_push()` on `!wb_arbiter_->next_writeback_stall() && fifo_size < fifo_depth_` (the literal simulator translation of the RTL `wr_en && !stall` AND-gate); `CoalescingUnit::evaluate()` calls `stage_pop()` unconditionally on its existing pop decision. On a stalled cycle: the producer's pipeline registers (`busy_`, `cycles_remaining_`, `pending_entry_`) freeze because `LdStUnit::commit_all()` is gated and early-returns; the cross-stage commit pass still runs and applies any staged pop; the held push lands on the resumed cycle.

`fifo_total_pushes_` is `Reg<uint32_t>` — it is read cross-stage by the `WarpScheduler` (upstream of LDST) via `current_fifo_total_pushes()` for the LDST FIFO-occupancy issue gate, so it is registered architectural state, not observability. The increment is staged inside `commit()` (gated on the writeback stall) via `set_next(next() + 1)` when the per-cycle `Wire<bool> push_staged_this_cycle_` was driven this evaluate, and is then latched by `commit_all()` along with the other enrolled Regs (`busy_`, `cycles_remaining_`, `pending_entry_`). The reset is delegated to `reset_all()` so both halves clear in the panic-flush cascade, lockstep with `WarpScheduler::reset()`'s `ldst_issued_total_` clear. The scheduler reads the just-committed value on the next tick. The push intent itself lives directly on the cross-stage `RegFifo` (no separate `next_push_` wire).

- **Struct `AddrGenFIFOEntry`**: `valid`, `warp_id`, `dest_reg`, `is_load`, `is_store`, `trace`, `issue_cycle`. (The former SHLDA `writes_accum` / `accum_index` carriers are deleted — there is no TMEM path through the AGU; TMEMLD routes to `TENSOR`, never the AGU.)
- **`LdStUnit(num_ldst_units, fifo_depth, shared_fifo_depth, stats_ref)`**: constructor body calls `register_state(&busy_, &cycles_remaining_, &pending_entry_, &fifo_total_pushes_)`; the cross-stage `addr_gen_fifo_` and `shared_mem_fifo_` back-pointers are wired post-construction via `set_addr_gen_fifo(...)` / `set_shared_mem_fifo(...)`. A legacy 3-arg constructor `LdStUnit(num_ldst_units, fifo_depth, stats_ref)` forwards `shared_fifo_depth = fifo_depth` so unit-test constructions that do not exercise the shared-memory path keep compiling.
- **Second cross-stage AGU FIFO (`shared_mem_fifo_`)**: peer of `LdStUnit` (producer; routed by `is_shared_load`/`is_shared_store` trace flag at the end of address generation) and `SharedMemoryUnit` (consumer). Same ownership and commit discipline as `addr_gen_fifo_`: declared on `TimingModel`, committed in `commit_cross_stage_fifos()` (dedicated ungated pass). The AGU's single in-flight `pending_entry_` guarantees a global and a shared op are never mid-address-generation simultaneously, so `unit_busy_[LDST]` spacing covers both push paths. `current_shared_fifo_empty()` / `current_shared_fifo_front()` / `current_shared_fifo_size()` / `current_shared_fifo_capacity()` are the REGISTERED accessors for downstream consumers; `fifo_total_pushes_` counts pushes onto EITHER FIFO (the scheduler's LDST FIFO-occupancy gate uses combined-pushes accounting, conservative for both FIFOs).
- **`set_addr_gen_fifo(fifo_ptr)`**: wiring — `TimingModel` wires a pointer to its `RegFifo<AddrGenFIFOEntry> addr_gen_fifo_` here. Nullptr-tolerant for unit tests that exercise the stage in isolation (those tests provide a local `RegFifo` and commit it explicitly).
- **`seed_next()`**: delegates to `seed_all()`.
- **`current_busy()`**: `const` accessor returning `busy_.current()`.
- **`evaluate()`**: Pull model — reads `opcoll_->current_output()`, self-selects if `target_unit == LDST`, and latches via `accept()` (begins address generation, latency `ceil(32 / num_ldst_units)` cycles). When address gen completes, stages the entry via `addr_gen_fifo_->stage_push(pending_entry_.next())` gated on `!wb_arbiter_->next_writeback_stall() && fifo_size < fifo_depth_` and drives `push_staged_this_cycle_` for the matching `commit()` counter increment. If the FIFO is full or the writeback stalls, the entry stays held (busy_, cycles_remaining_=0) and re-stages on the next non-stalled cycle. The eligibility check uses the start-of-cycle (committed) FIFO size and does not account for the consumer's same-cycle staged pop — a one-cycle bubble in the FIFO-full case, parity with `fetch_stage.cpp`'s `will_be_full` check.
- **`commit()`**: gated on the writeback stall; applies the `ldst_stats` increments, stages the `fifo_total_pushes_` increment via `set_next(next() + 1)` when `push_staged_this_cycle_` was driven (intra-stage staged self-read — commit is the sole producer; the staged value is latched by `commit_all()` below, in lockstep with the cross-stage FIFO commit pass that runs after this stage's commit and applies the push), resets the per-cycle Wires, then calls `commit_all()` to latch every `Reg`. The cross-stage FIFO itself is committed by `TimingModel::commit_cross_stage_fifos()`.
- **`current_fifo_empty()`**, **`current_fifo_front()`**, **`current_fifo_size()`**, **`current_fifo_total_pushes()`**, **`current_fifo_capacity()`**, **`current_addr_gen_latency()`**, **`current_fifo_entries()`**: accessors over the committed `addr_gen_fifo_` cross-stage `RegFifo` (delegating reads through the back-pointer) or the static config. The push-count / capacity / addr-gen-latency accessors feed the `WarpScheduler`'s LDST issue gate.
- **`current_has_result()`**: Always false — LD/ST results flow through the cache/MSHR fill path and the gather buffer, not through the execution-unit result buffer.
- **Snapshot helpers**: `busy()`, `current_cycles_remaining()`, `pending_entry()`, `current_fifo_entries()`, `active_warp()`.

### `include/gpu_sim/timing/writeback_arbiter.h` -- `src/timing/writeback_arbiter.cpp`

A **single** GPRF writeback port each cycle — the single-winner priority lattice over the execution units and the load gather buffers: **Load > {reserved fixed writeback, due divide} > opportunistic divide drain**. The divide no longer preempts a fixed unit — it buffers in its completion FIFO and drains opportunistically (or at its reserved slot). **There is no accumulator port** — the `TENSOR` orchestrator is the sole TMEM writer and writes TMEM directly (off-arbiter); `TMMA`/`TMEMLD`/`TMEMZ` present nothing here, and `TMEMRD` retires as an ordinary ALU-path GPRF source.

- **`WritebackArbiter(scoreboard_ref, stats_ref)`**
- **`add_source(ExecutionUnit*)`**: Registers ALU, MUL, DIV, SFU, the `LoadGatherBufferFile`, and the `SharedMemoryUnit`. Sources are classified at `evaluate()` time by `get_type()`: TWO sources report `ExecUnit::LDST` (variable latency) -- the gather buffer (global loads) and the SharedMemoryUnit (scratchpad loads). When both present a result on the same cycle, a deterministic single-winner pick takes the first by registration order (the gather buffer wins); the loser holds (its `consume_result()` is a pure read, so re-presenting next cycle is sound) and retires the next cycle. ALU/MUL/SFU **and** the divide are reserved-slot sources. `count_fixed_with_result()` / `first_fixed_with_result()` scan ALU/MUL/SFU excluding LDST/DIVIDE, so the at-most-one-GPRF-fixed bitmap invariant still holds. `TENSOR` is **not** registered as a source.
- **`evaluate()`**: Sequenced **first** in the evaluate sweep. Reads each source's committed `current_has_result()` / `current_writeback_due()`. **GPRF priority lattice**: the two LDST-typed sources (gather buffer, `SharedMemoryUnit`) are picked by first-registered-wins (gather buffer wins; the loser holds). (1) a load present wins, and if a *due* GPRF writeback (a ready fixed unit OR a `current_writeback_due()` divide) also wanted the port, `next_writeback_stall()` is asserted and `fixed_writeback_preempted_cycles` increments; (2) else the ready fixed unit wins **iff `!writeback_stall_.value()`** (retained for shape symmetry — moot now that a load preempt is the only stall source); (3) else a *due* divide wins (`divide_reserved_drain_count++`); (4) else a buffered, not-due divide front drains opportunistically into the idle port (`divide_opportunistic_drain_count++`). The winner's result is consumed via `consume_result()` and its GPRF pending bit cleared. Two asserts are the live check that the scheduler's GPRF offsets are exact: `assert(count_fixed_with_result() <= 1)` (no fixed-vs-fixed) and `assert(!(fixed && div_due))` (no fixed-vs-due-divide).
- **`next_writeback_stall()`**: the COMBINATIONAL-backward writeback stall. Backed by `Wire<bool> writeback_stall_`; the public accessor is a one-line forwarder to `writeback_stall_.value()`. Reset at the top of every `evaluate()` via `writeback_stall_.reset()`; `drive(true)` when a load preempts a due GPRF reserved-slot writeback — the only remaining stall source now that the accumulator port is deleted. Read same-cycle by the six canonical execution units (`ALU`/`MULTIPLY`/`TENSOR`/`DIVIDE`/`SFU`/`LDST`) and `OperandCollector` (in their `commit()`) and by `WarpScheduler` (in `evaluate()`) — they self-gate. The `TENSOR` orchestrator honors this stall exactly like the fixed units (its `commit()` early-returns on `next_writeback_stall()`, pausing its FIFO / logical clock / SMEM grant) even though it never presents here.
- **`commit()`**: delegates to `commit_all()`, which flips `entry_` (a `Reg<std::optional<WritebackEntry>>`) and `was_stalled_last_cycle_` (a `Reg<bool>`) next → current.
- **`current_committed_entry()`**: the writeback that happened this cycle (for trace/stats).
- **`current_was_stalled_last_cycle()`**: REGISTERED accessor over `Reg<bool> was_stalled_last_cycle_`. At end-of-evaluate the arbiter `set_next()`s the Reg to `writeback_stall_.value()` (the COMBINATIONAL stall driven this cycle); the ungated `commit_all()` flips it next → current so the next tick's consumers see "did the previous cycle stall." The only production consumer is `ALUUnit::evaluate()`, which uses it to dedup repeat-evaluations of opcoll-held branches (once-per-instruction side effects — predictor update, tracker note, redirect drive, branch stats — fire iff the prior cycle was not stalled). The Reg is enrolled alongside `entry_` via `register_state(&entry_, &was_stalled_last_cycle_)` in the constructor body.
- **Snapshot helpers**: `next_busy()` (the body ORs a `Wire<bool> busy_` term driven this cycle when a winner is picked with a post-commit-state scan of each source's `current_has_result()` — the two terms together cover "arbiter picked a winner this cycle" and "a source has a committed result pending"; the composition is freshness-correct because wb_arbiter is sweep-position #1 and every consumer is downstream), `ready_source_count()`.
- **`flush()`**: panic-flush hook called from `TimingModel::tick()` at the commit-phase boundary; delegates to `reset()`.

`include/gpu_sim/timing/execution_unit.h` also defines **`QueuedWritebackSource`**, a tiny FIFO-backed `ExecutionUnit` implementation retained for tests and generic writeback-source scenarios. The LD/ST writeback source in production wiring is the `LoadGatherBufferFile` (see below).

### `include/gpu_sim/timing/cache.h` -- `src/timing/cache.cpp`

Direct-mapped L1 data cache with MSHRs and write buffer.

This timing model intentionally tracks cache residency, misses, backpressure, and writeback-source timing without storing full cache-line payloads. Load values are replayed from the functional-model trace; the cache exists here to model performance behavior, not data correctness.

- **Enum `CacheStallReason`**: `NONE`, `MSHR_FULL`, `WRITE_BUFFER_FULL`, `LINE_PINNED`.
- **`L1Cache(cache_size, line_size, num_mshrs, write_buffer_depth, max_outstanding_writes, mem_if_ref, gather_file_ref, stats_ref)`** — `max_outstanding_writes` is the global cap on enqueued-but-unacked write-throughs (asserted `>= 1`).
- **`process_load(addr, warp_id, lane_mask, results, issue_cycle, pc, raw_instruction)`**: Direct synchronous API for tests. Returns false immediately (fill-conflict retry) when a fill installed into the same set this cycle (`fill_installed_set_`). Hit -> calls `gather_file_.try_write()` for the lanes selected by `lane_mask`. Arbitration is owned by `LoadGatherBufferFile` (single `Wire<bool>` port-claim flag); `try_write()` returns false when the port was already claimed earlier in the same tick by an in-cycle FILL or secondary drain — caller must retry next cycle. Miss -> allocates an MSHR recording `lane_mask`, submits the read, and records a miss-allocation trace event. Returns false if MSHR full (stall). Does not produce a writeback directly. Production coalescing path does not call this directly — see `set_next_load_cmd` and the cmd-stall machinery below.
- **`process_store(line_addr, warp_id, issue_cycle, pc, raw_instruction)`**: Direct synchronous API for tests. Returns false immediately (fill-conflict retry) when a fill installed into the same set this cycle. Hit -> updates cache, pushes to write buffer. Miss -> allocates MSHR (write-allocate) with trace metadata. Returns false if MSHR or write buffer full. Production coalescing uses `set_next_store_cmd` instead.
- **Registered tag array & fill-conflict retry**: `tags_` is `Reg<std::vector<CacheTag>>` (the whole tag vector is one register). Lookups (`process_load`/`process_store` hit and pin checks, `any_pinned_tag`, `pinned_line_count`, `is_pinned`) read `tags_.current()`; `complete_fill` installs into `tags_.next_mut()`; `drain_secondary_chain_head` reads `tags_.current()` (like every other tag reader) and pin-clears `tags_.next_mut()` (the write side only — a secondary of the just-filled line is gated out of the fill cycle by the registered MSHR head-detection scan regardless). `complete_fill` records a successful install's set in the COMBINATIONAL same-tick scratch `fill_installed_set_` (`Wire<int32_t>` with default value `-1`; `drive()` on a successful fill, `reset()` at the top of `evaluate()` AND at `commit()` to bound its lifetime to one tick); a load or store command to that set the same cycle is rejected (fill-conflict retry, `fill_conflict_retry_cycles` bumped) and re-staged by coalescing's valid/ready handshake. The retry covers loads **and** stores — a load miss is not side-effect-free (it allocates/chains an MSHR). Fills always win and are never blocked by a command.
- **Valid/ready command handshake**: `set_next_load_cmd(addr, warp_id, lane_mask, results, issue_cycle, pc, raw_instruction)` and `set_next_store_cmd(line_addr, warp_id, issue_cycle, pc, raw_instruction)` stage a cmd in `load_cmd_.next_mut()` / `store_cmd_.next_mut()` (both `PulseReg<LoadCommand>` / `PulseReg<StoreCommand>`). `commit()` flips next → current AND resets `next_` to `T{}` (the `PulseReg::commit()` contract); `evaluate()` consumes the committed slot after handle_responses (FILL) and drain_secondary_chain_head (secondary). The cache is a **memoryless cmd consumer** — the `PulseReg<T>` type itself encodes the memoryless contract: a cycle on which coalescing does not stage a fresh cmd latches `T{}` into `current_` at the next commit, so no manual mid-cycle invalidation or commit-time re-clear is needed. The consumer-side ready signal `next_cmd_ready()` is the COMBINATIONAL-backward handshake (`Wire<bool> next_cmd_ready_`; accessor forwards to `wire_.value()`; `reset()` mid-evaluate just before the HIT slot processes the cmd, `drive(true)` when a cmd was processed): it is asserted iff this cycle's `evaluate()` actually processed a cmd from the slot. Coalescing reads `next_cmd_ready()` same-cycle (cache.evaluate runs first) to decide whether to advance or re-stage; producer-side retry lives entirely in the coalescing unit's `(current_entry_, serial_index_, processing_, cmd_in_flight_)` state. An assert in `cache.evaluate` enforces the throughput invariant (at most one cmd processed per cycle). `next_cmd_stall_reason()` returns the structural resource-exhaustion reason (MSHR_FULL / WRITE_BUFFER_FULL / LINE_PINNED) for trace classification.
- **Write-ack line pinning**: a queued write-through pins its cache set until the external write ack returns. `is_pinned(set)` = chain pin (`tags_.current()[set].pinned`) OR write-ack pin (`outstanding_writes_.current()[set] > 0`); both are REGISTERED (`Reg<std::vector<CacheTag>>` and `Reg<std::vector<uint32_t>>` plus a `Reg<uint32_t>` total). `queue_write_through(line_addr)` is the single, **fallible** write-buffer enqueue wrapper — the write buffer has one enqueue port per cycle. The first caller claims the port (`write_buffer_.claim_port()`), stages the push (`write_buffer_.stage_push(line_addr)`, applied at commit), bumps `outstanding_writes_.next_mut()[set]` and `outstanding_writes_total_.next_mut()`, and returns true; a later caller this cycle finds `write_buffer_.port_claimed()` true and returns false without staging anything. The three enqueue sites (store-miss fill, store-secondary drain, store hit — FILL > secondary > HIT by tick order) call it after confirming admission (write-buffer depth AND `outstanding_writes_at_cap()`), and perform any tag install / MSHR free / pin clear only on a true return; a port-busy false routes into the existing backpressure path (`complete_fill` defers, `drain_secondary_chain_head` leaves the secondary, `process_store` retries — no `stalled_`/`stall_reason_`, quantified by `write_buffer_port_conflict_cycles`). A cap refusal routes into the same write-buffer-full backpressure path (stall reason `WRITE_BUFFER_FULL`, attributed to `write_throttle_stall_cycles`). The three pin-enforcement sites (`process_load`/`process_store` miss pin-check, `complete_fill` deferred-fill guard) use `is_pinned`; a stall is attributed to `line_pin_stall_cycles` when the chain pin is the cause, else `write_ack_pin_stall_cycles` (precedence chain > write-ack).
- **`handle_responses()`**: First, unconditionally consumes at most one **write ack** from `mem_if_`'s separate write-ack channel — reading `mem_if_.current_write_ack_front()` and staging the pop via `mem_if_.stage_write_ack_pop()` (both apply at the cross-stage commit pass on the FixedLatencyMemory path) — decrementing `outstanding_writes_.next_mut()[set]` and `outstanding_writes_total_.next_mut()` — *before* the deferred-fill early return, so a fill deferred on a write-ack pin always makes progress (the deadlock fix). Then processes at most one read fill per cycle (single-read-port semantics): for load fills, deposits lane values into the owning warp's gather buffer via `gather_file_.try_write(... FILL)`; for store fills, queues a write-through. The fill is read via `mem_if_.current_response_front()` and the pop is staged via `mem_if_.stage_response_pop()`. Read fills are buffered internally (`pending_fill_`, `Reg<PendingCacheFill>`) if a store fill is blocked by the write buffer or a conflicting fill is deferred by a pin.
- **Registered write-buffer FIFO**: `write_buffer_` is `RegFifo<uint32_t>` — a single-enqueue-port FIFO mutated **only** by `commit()`. Evaluate-phase reads (`write_buffer_size()` -> `current_size()`, `current_empty()`, `current_front()`, depth checks) read the committed deque. `commit()` (driven by `RegFifo<T>::commit()` invoked from `commit_all()`) applies the staged ops — pop first, then push — and clears the staging slots plus the port-claim flag. It is therefore not fall-through: a line enqueued at cycle T is submittable no earlier than T+1.
- **`drain_write_buffer()`**: Reads the committed front of the write buffer, stages it to memory via `mem_if_.set_next_write_request(...)` (gated on `!mem_if_.next_request_stall()`), and **stages** the pop (`write_buffer_.stage_pop()`) instead of popping directly — the entry leaves `write_buffer_` at `commit()`. The COMBINATIONAL backward stall is the architectural backpressure path: `DRAMSim3Memory` raises `next_request_stall()` when its write-region FIFO is at capacity, and the entry stays at the buffer's head until the stall clears (`FixedLatencyMemory::next_request_stall()` is hardwired false — unbounded queue). Silently popping while stalled would lose the write (the timing-only model has no recovery).
- **`evaluate()`**: Resets the COMBINATIONAL Wire signals at the top — `stalled_`, `stall_reason_`, and `fill_installed_set_` (defaults `false` / `CacheStallReason::NONE` / `-1`) — then **in-place seeds** every registered field from its committed state (`tags_.set_next(tags_.current())`, `outstanding_writes_.set_next(outstanding_writes_.current())`, `outstanding_writes_total_.set_next(outstanding_writes_total_.current())`, `pending_fill_.set_next(pending_fill_.current())`, the four `last_*_event_` slots — full struct seed plus an explicit `.valid = false` clear), and seeds the registered MSHR file via `mshrs_.seed_next()`. The cache is intentionally NOT enrolled in `TimingModel::tick()`'s seed phase and has no `seed_next()` method: an unconditional auto-seed of `load_cmd_` / `store_cmd_` (PulseRegs) would re-latch a consumed cmd on the cycle after `evaluate()` consumed it, breaking the memoryless-consumer contract; in-place seeding of the carry-forward Regs preserves the behavior. After seeding, `handle_responses()` (FILL) and `drain_secondary_chain_head()` (secondary) run, then `next_cmd_ready_.reset()` runs (deferred from the top so its post-reset value is not visible to the prior-cycle write back-pressure), then the HIT slot processes `load_cmd_.current()` / `store_cmd_.current()` — the `PulseReg` self-clear at the next `commit()` is what makes the cmd path memoryless; no manual mid-cycle invalidation is performed. FILL > secondary > HIT priority is encoded by tick ordering — `cache_->evaluate()` runs at the top of the non-panic tick (FILL then secondary), and `coalescing_->evaluate()` runs later in the tick (HIT via the cmd path). The shared port itself is arbitrated by `LoadGatherBufferFile::try_write` reading its `next_port_claimed_` flag (`Wire<bool>`; reset at `LoadGatherBufferFile::commit()` so the claim persists across the whole tick before clearing at the cycle boundary).
- **`commit()`**: `commit_all()` (mixed in from `RegisteredStage`) flips every enrolled register's next → current (`tags_`, `pending_fill_`, `outstanding_writes_`, `outstanding_writes_total_`, the four `last_*_event_` slots, `load_cmd_` / `store_cmd_` as PulseRegs that auto-reset `next_` to `T{}` after the flip) and applies the `write_buffer_` `RegFifo` (pop-then-push plus staging/port-claim clear) in a single sweep — so post-commit observers read consistent committed values via the `current_*` accessors. The MSHR file is committed separately (`mshrs_.commit()`). The PulseReg auto-reset eliminates the need for a manual `set_next(LoadCommand{})` / `set_next(StoreCommand{})` re-clear: a commit cycle with no intervening `set_next_*_cmd` latches `T{}` into `current_` automatically. The COMBINATIONAL same-tick `Wire`s (`stalled_`, `stall_reason_`, `fill_installed_set_`, `next_cmd_ready_`) carry no pipeline state and are not flipped here; `fill_installed_set_.reset()` is additionally called here to bound its lifetime to one tick. See inventory rows 9, 10 in `resources/timing_discipline.md`.
- **Same-line MSHR merging**: Each `MSHREntry` carries `next_in_chain` and `is_secondary`. On a miss, the cache scans MSHRs for a same-line entry; if found, the new MSHR is linked as a secondary and does not submit an external read. A primary fill installs the line, sets the tag's `pinned` bit when a chain follows, and subsequent cycles drain the chain head one per cycle via `drain_secondary_chain_head()` (loads extract into the owning warp's gather buffer; stores push to the write buffer). The pin clears when the last secondary retires. Pin conflicts (different-tag miss into a pinned set) stall with `LINE_PINNED`.
- **`is_idle()`**: True only when there are no live MSHRs, no queued write-through entries, no pending fill, no in-flight command (checks `load_cmd_.current().valid` AND `load_cmd_.next().valid` — the staged-slot intra-class self-read catches a cmd submitted by coalescing this cycle but not yet committed), and `outstanding_writes_total_.current() == 0` (a write that left the write buffer but is not yet acked keeps the cache non-idle).
- **Snapshot helpers**: `next_stalled()` and `next_stall_reason()` are COMBINATIONAL same-tick reads (`Wire<bool>` / `Wire<CacheStallReason>`; accessors are one-line forwarders to `wire_.value()`) **retained for trace classification only** — they are *not* the coalescing handshake. Coalescing's same-cycle admission read is `next_cmd_ready()` (see the `evaluate()` entry above and the note in `timing_model.cpp`); `next_cmd_stall_reason()` is the sibling same-tick stall-classification Wire the trace path reads alongside `next_stall_reason()`. `current_pending_fill()`, `current_last_miss_event()`, `current_last_fill_event()`, `current_last_drain_event()`, `current_last_pin_stall_event()` are REGISTERED reads of each Reg's `current()` slot (post-commit). `active_mshr_count()`, `active_mshr_warps()`, `write_buffer_size()` (delegates to `write_buffer_.current_size()`), `mshrs()`, `pinned_line_count()`, `secondary_mshr_count()` read internal helper state.
- **Indexing**: `set = (addr / line_size) % num_sets`, `tag = addr / line_size / num_sets`.

### `include/gpu_sim/timing/load_gather_buffer.h` -- `src/timing/load_gather_buffer.cpp`

Per-resident-warp load gather buffers — the sole assembly point for load data before writeback. See §5.2.1 of the architectural spec.

- **Struct `LoadGatherBuffer`**: One per resident warp. Fields: `busy`, `dest_reg`, `values[32]`, `slot_valid[32]`, `filled_count`, `pc`, `issue_cycle`, `raw_instruction`, `expected_mask` (the load's active mask, §2.6, latched at claim time via `GatherClaimRequest::active_mask`; defaults to `0xFFFFFFFFu`). Completion is `filled_count == popcount(expected_mask)`, not a hardcoded `filled_count == WARP_SIZE` — a divergent load's inactive lanes are never claimed a slot and so cannot block retirement.
- **Class `LoadGatherBufferFile : public ExecutionUnit, public RegisteredStage`**: Allocates `num_warps` buffers indexed by `warp_id` and registers with the writeback arbiter. The fill presentation is genuinely **double-buffered** — the committed buffers are the state read by `consume_result()` / `buffer()` / `current_busy()`; the staged buffers accumulate this cycle's `try_write()` fills and the staged claim/release. This makes the cache → gather → writeback-arbiter forward edge a REGISTERED edge whose result is independent of the arbiter's sweep position. The gather buffer is NOT frozen by the writeback stall — it `seed_next()`s and `commit()`s every cycle. The file derives `RegisteredStage` and holds its registered fields as: `buffers_` (`Reg<std::vector<LoadGatherBuffer>>`), `has_result_` (`Reg<bool>`), `rr_pointer_` (`Reg<uint32_t>`); plus `claim_request_` as `PulseReg<GatherClaimRequest>` (memoryless command slot — a cycle with no `claim()` re-defaults the staged slot to `T{}` at the next commit). Three intra-class `Wire<T>` slots provide same-tick combinational forwarding: `next_port_claimed_` (`Wire<bool>`: combinational intra-tick port arbitration; `drive()` from `try_write()`, `reset()` at the OWNER's `commit()` so the claim persists across the whole tick and only clears at the cycle boundary); `just_claimed_` (`Wire<std::array<bool, MAX_WARPS>>`: per-warp bit driven by `evaluate()` when a deferred claim is applied — the OR-term inside `current_busy(warp)` that makes a fresh claim immediately visible to coalescing same-cycle); `next_release_` (`Wire<GatherReleaseRequest>`: `consume_result()` `drive()`s the wire when it picks a buffer to retire, and `commit()` reads `.value()`, applies the release, then `reset()`s the wire at the cycle boundary).
  - **`seed_next()`**: seeds `buffers_`, `rr_pointer_`, and `has_result_` (the carry-forward Regs) so per-cycle accumulating `try_write()` calls extend committed state. `claim_request_` is a `PulseReg` and follows its own seed convention (defaults `next_` to `T{}`), so a missing same-tick `claim()` does not leave a stale request — same memoryless-consumer rationale as L1Cache's `load_cmd_` / `store_cmd_`.
  - **`current_busy(warp_id)`**: per-warp REG+Wire hybrid query used by the coalescing unit to gate claiming a load — returns `buffers_.current()[warp_id].busy || just_claimed_.value()[warp_id]`. The Wire OR-term makes a deferred claim applied earlier this tick visible to coalescing same-cycle (gather runs at sweep-position #2, coalescing at #6). The committed term alone would force a one-cycle bubble. (The base-class `current_busy()` override is a constant `false` — the file is never a scheduler dispatch target.)
  - **`claim(warp_id, dest_reg, pc, issue_cycle, raw_instruction, active_mask = 0xFFFFFFFFu)`**: stages a `GatherClaimRequest` (now carrying `active_mask`, §2.6) in `claim_request_.next_mut()`; `commit()` flips next → current AND defaults `next_` to `T{}` (`PulseReg` contract); `evaluate()` (sweep-position #2, before `cache.evaluate`) consumes `claim_request_.current()` and applies metadata, including latching `buf.expected_mask = req.active_mask`. Single-slot — production guarantees at most one claim per cycle, asserted in `claim()` (`assert(!req.valid && "claim() with a pending claim slot")`). `active_mask` defaults to all-ones so existing 5-argument call sites (tests) are unaffected.
  - **`evaluate()`**: applies any pending claim from `claim_request_.current()`. The claim metadata is written into the staged buffer (`buffers_.next_mut()` only — there is no `current_mut()` write); same-cycle visibility to coalescing's `current_busy(warp)` gate is delivered via the per-warp `just_claimed_.drive(bits)` Wire bit. The `PulseReg` auto-reset at next `commit()` clears `claim_request_` without manual intervention. The deferred-claim path asserts `!buffers_.current()[warp].busy` — claims only land on idle buffers.
  - **`try_write(warp_id, lane_mask, values, source)`** where `source` is `HIT` or `FILL`: arbitrates the single gather-extract write port via the shared `Wire<bool> next_port_claimed_` flag (first writer in the tick wins by reading `next_port_claimed_.value()` and `drive(true)`ing on success; encodes FILL > secondary > HIT priority by tick order). The write lands in `buffers_.next_mut()` and becomes visible after the next `commit()`.
  - **`current_has_result()`**: returns `has_result_.current()`, recomputed at `commit()` from the about-to-be-committed buffer state (`buffers_.next()`) via `has_result_.set_next(any_full)` and flipped by `commit_all()`. The REGISTERED unit→arbiter edge.
  - **`consume_result()`**: a **pure read** of `buffers_.current()` — scans for a buffer where `busy && filled_count == popcount(expected_mask)` (§2.6; `expected_mask` defaults to all-ones, so a uniform load is bit-identical to the pre-divergence `filled_count == WARP_SIZE` check) and `drive()`s a `GatherReleaseRequest` into the `Wire<GatherReleaseRequest> next_release_`, mutating no committed state; `commit()` reads `next_release_.value()`, applies the release (mutates `buffers_.next_mut()` to clear `busy`/`slot_valid`/`filled_count`, advances `rr_pointer_` via `set_next`), then `reset()`s the wire. The arbiter does not synchronously mutate the gather buffer's committed state through `consume_result()`. `TimingModel::build_cycle_snapshot()` mirrors the same `filled_count == popcount(expected_mask)` predicate for its `WRITEBACK_WAIT` trace snapshot.
  - **`commit()`**: resets the three intra-class Wires (`next_port_claimed_`, `just_claimed_`, `next_release_` — all are reset at commit, not at evaluate top, so claims and the same-tick `just_claimed_` bit persist across the whole tick); reads `next_release_.value()` (before reset) and applies the staged release into `buffers_.next_mut()` and `rr_pointer_.next_mut()`; recomputes the staged `has_result_` by scanning `buffers_.next()` for any buffer where `busy && filled_count == popcount(expected_mask)` — **except** a completed buffer whose `dest_reg` is `x0`, which is **dropped in place** (its slot freed in `buffers_.next_mut()`, `Stats::loads_dropped_x0` incremented) without raising `has_result_` and **without** advancing `rr_pointer_`, since writing `x0` is a nop and the load must occupy no writeback-port cycle (the load still executed in full; only the dead register write is elided); calls `commit_all()` to flip every enrolled register in one sweep (`buffers_`, `rr_pointer_`, `has_result_`, plus `claim_request_` as a `PulseReg` that auto-resets `next_` to `T{}` after the flip).
  - **`flush()`**: panic-flush hook called from `TimingModel::tick()` at the commit-phase cascade; delegates to `reset()`.
  - **`reset()`**: `reset_all()` value-initializes every Reg; the `buffers_` inner vector is then re-sized back to `num_warps_` via `Reg::initialize()`; the three intra-class `Wire`s (`next_port_claimed_`, `just_claimed_`, `next_release_`) are de-asserted via `wire_.reset()`.

### `include/gpu_sim/timing/shared_memory_unit.h` -- `src/timing/shared_memory_unit.cpp`

Per-SM scratchpad backend (§5.7 of the spec). Pops the second cross-stage AGU FIFO (`shared_mem_fifo_`, peer of `LdStUnit` and this unit, owned by `TimingModel`) and serializes a warp's 32 word accesses by bank conflict; for a load (`SHLD`) holds a 32-lane GPRF writeback packet for the writeback arbiter, for a store (`SHST`) simply occupies the cycles. Mirrors the `LoadGatherBufferFile` shape on the writeback arbiter side: registered as a SECOND `ExecUnit::LDST` source. There is **no** accumulator path — the SHLDA machinery is deleted, nothing retargeted. **Tensor-streamer arbitration (spec §5.7):** while the `TensorUnit`'s SMEM streamer owns the scratchpad read ports, this unit's load-pop path is blocked — `evaluate()` reads `tensor_unit_->current_smem_owned()` (committed, ORed with the `next_smem_acquire()` wire) before popping a new `SHLD` from `shared_mem_fifo_`; under the default dual-port (1R1W) banks (`shared_mem_dual_port`) a `SHST` at the FIFO head pops and drains on the independent write ports regardless of the grant (counted by `shared_mem_stores_during_stream`), while single-port mode blocks the whole pop path (an already-popped in-flight access drains regardless in both modes). Wired via `set_tensor_unit(...)`, nullptr-tolerant. The streamer's side of the handshake reads `current_stream_port_busy()` (a load in flight under dual-port banks; any in-flight access under single-port).

- **Free function `bank_conflict_degree(addresses, num_banks, active_mask = 0xFFFFFFFFu)`**: the single source of truth for the residual-mask leader-election drain (analog of `unique_line_count()` in `coalescing_unit.h`). The residual mask seeds from `active_mask` (§2.6), not a hardcoded all-lanes value, so an inactive lane's stale address contributes no word to any bank and cannot inflate the degree; `active_mask` defaults to all-ones so a uniform caller is bit-identical to the pre-divergence behavior, and the function asserts `active_mask != 0` (the functional model guarantees this for any executing instruction). Iteratively serves one distinct word per bank plus broadcast-merged same-word lanes; returns the number of cycles (= max distinct words per bank, broadcast-aware). Conflict-free / fully-broadcast = 1; all-active-lanes-same-bank-distinct-words = `popcount(active_mask)`. `num_banks` must be a power of two and ≤ `WARP_SIZE` (asserted). `SharedMemoryUnit::evaluate()` calls it with `front.trace.active_mask` and bounds-asserts `degree <= popcount(active_mask)` (not a fixed `WARP_SIZE`) when recording `stats_.shared_mem_bank_conflicts` / `stats_.shared_mem_conflict_histogram`.
- **Class `SharedMemoryUnit : public ExecutionUnit, public RegisteredStage`**: holds carry-forward iterative state as `Reg<bool> busy_`, `Reg<uint32_t> cycles_remaining_`, `Reg<AddrGenFIFOEntry> pending_entry_`, `Reg<WritebackEntry> result_buffer_` (all enrolled via `register_state(...)`). One intra-class `Wire`: `next_release_`, driven by the arbiter's `consume_result()` and read at `commit()` to apply the buffer release (same shape as `LoadGatherBufferFile::next_release_` / `DivideUnit::next_drain_`).
- **`SharedMemoryUnit(num_banks, bram_latency_cycles, stats_ref, dual_port = true)`** — `dual_port` mirrors `config.shared_mem_dual_port` (defaulted so unit tests model the default dual-port hardware).
- **Back-pointer setters** (nullptr-tolerant): `set_shared_mem_fifo(fifo_ptr)` wires the second cross-stage AGU FIFO; `set_ldst_unit(ldst_ptr)` wires the producer LdStUnit so `evaluate()` reads the FIFO front through `LdStUnit::current_shared_fifo_empty()` / `current_shared_fifo_front()` (REGISTERED accessors; mirrors `CoalescingUnit`'s read of LdStUnit's global FIFO accessors and makes the cross-stage edge `LdStUnit -> SharedMemoryUnit` visible to the AST signal-diagram extractor). There is **no** `set_writeback_arbiter` — the unit is exempt from the writeback-stall freeze (§4.7 / §5.7), so `commit()` never reads `next_writeback_stall()`. The unit is still registered as an arbiter *source* (`TimingModel::add_source`), which the arbiter polls via `current_has_result()`.
- **`seed_next()`**: delegates to `seed_all()`.
- **`evaluate()`**: if `busy_` and there is a held load result not yet consumed (`result_buffer_.next().valid`) the unit holds; otherwise decrements `cycles_remaining_`. When it reaches 0, for a load populates `result_buffer_` with the functional model's pre-computed per-lane result — a `SHLD` to a non-x0 GPRF `rd` builds a GPRF entry, and a `SHLD` to x0 is dropped via the same `loads_dropped_x0` accounting as the gather buffer file. For a store (`SHST`) releases `busy_`. When idle and the shared-memory FIFO is non-empty, pops one entry (stages a `stage_pop()` on the cross-stage `RegFifo`), arms `cycles_remaining_ = bram_latency + bank_conflict_degree(addresses, num_banks_, front.trace.active_mask)` (§2.6 -- inactive lanes excluded from the conflict computation), and records the per-op stats (`shared_mem_loads`/`stores`, `shared_mem_stores_during_stream` for a store popped while the streamer holds its grant, `shared_mem_bank_conflicts += degree - 1`, `shared_mem_conflict_histogram[degree - 1]`).
- **`commit()`**: **structurally exempt from the writeback-stall freeze** (§4.7 / §5.7, timing_discipline.md rows 16+20) — it does NOT gate on `next_writeback_stall()`, so the bank-conflict drain countdown, idle FIFO pops, and x0-drop accounting advance every cycle (the BRAM read pipeline is independent of the GPRF write port). Applies the staged release driven by `next_release_` (clears `result_buffer_` and frees `busy_`) when the arbiter consumed the held result this cycle, then `commit_all()`. The only hold mechanism is the **loser-holds mechanic** against the gather buffer: on a cycle the arbiter does not call `consume_result()`, `next_release_` stays de-asserted, the release block is skipped, and `result_buffer_` re-presents next cycle. Because `commit_all()` always runs, the idle-pop's staged `set_next()` updates can never be lost to the ungated cross-stage FIFO commit pass.
- **`current_has_result()`**: returns `result_buffer_.current().valid` -- the REGISTERED unit→arbiter edge.
- **`consume_result()`**: pure read of the committed `result_buffer_`; drives `next_release_` so the release lands at the owner's `commit()`.
- **`get_type()`**: returns `ExecUnit::LDST` -- the SECOND `ExecUnit::LDST` writeback source alongside `LoadGatherBufferFile`. The arbiter's deterministic single-winner pick across LDST sources retires one GPRF load per cycle (the loser holds and retires the next).

### `include/gpu_sim/timing/mshr.h` -- `src/timing/mshr.cpp`

Miss Status Holding Registers.

- **Struct `MSHREntry`**: `valid`, `cache_line_addr`, `is_store`, `warp_id`, `dest_reg`, `pc`, `raw_instruction`, `issue_cycle`, per-lane arrays (`mem_addresses`, `store_data`, `mem_size`, `results`), `lane_mask` (for load misses: lanes of the owning warp waiting on this fill; the cache deposits these lanes into the warp's gather buffer on fill), plus same-line merging fields `next_in_chain` (index or `INVALID_MSHR`) and `is_secondary`.
- **Class `MSHRFile : public RegisteredStage`**: REGISTERED (double-buffered) MSHR file. The entire `std::vector<MSHREntry>` is wrapped as one `Reg<std::vector<MSHREntry>> entries_` (whole-vector wrapping, identical to L1Cache's `Reg<std::vector<CacheTag>> tags_`); `MSHRFile` derives `RegisteredStage` for the `seed_all()` / `commit_all()` / `reset_all()` mixin only — it is an internal helper buffer (lint's `INTERNAL_HELPER_CLASSES`), NOT a pipeline stage, and is not enrolled in `TimingModel::tick()`'s seed phase. `allocate(entry)` scans `entries_.current()` for a free slot and writes the entry into `entries_.next_mut()`, returning the index (or -1). `free(index)` clears `entries_.next_mut()[index].valid`. Readers `has_free()`, `has_active()`, `find_chain_tail(line_addr)` scan `entries_.current()`. `current_at(index)` (committed read) returns `entries_.current()[index]`; `next_at(index)` (mutable next-state write handle, e.g. a chain-link write) returns `entries_.next_mut()[index]`. `seed_next()` delegates to `seed_all()` (copies current→next); `commit()` delegates to `commit_all()` (flips next→current); both driven by `L1Cache` (`seed_next()` from `evaluate()`'s in-place seeding block, `commit()` from `L1Cache::commit()`). `reset()` delegates to `reset_all()` and re-sizes `entries_` back to `num_entries_` (Reg's default value-initialization leaves the inner vector empty, same pattern as cache `tags_` / `outstanding_writes_`). Consequence: a slot freed this cycle is not reusable until next cycle, and a chain tail freed this cycle stays visible to a same-cycle `find_chain_tail`. The lint treats `MSHRFile` as an internal helper buffer (out of scope for the cross-stage accessor convention; its `next_at` is an intra-module registered-pair write handle).

### `include/gpu_sim/timing/coalescing_unit.h` -- `src/timing/coalescing_unit.cpp`

Minimum-line-request (leader-election) address coalescing.

- **`CoalescingUnit(ldst_ref, cache_ref, gather_file_ref, line_size, stats_ref)`**
- **`set_addr_gen_fifo(fifo_ptr)`**: wiring — `TimingModel` wires a pointer to its `RegFifo<AddrGenFIFOEntry> addr_gen_fifo_` here so `evaluate()` can call `stage_pop()` directly on the cross-stage FIFO. Nullptr-tolerant for unit tests that exercise the stage in isolation.
- **`evaluate()`**: Reads `ldst_.current_fifo_front()` (REGISTERED — delegates through `LdStUnit`'s accessor to the TimingModel-owned `addr_gen_fifo_`). For loads, stalls (without popping) if the target warp's gather buffer is busy (`gather_file_.current_busy(warp)`, a REG+Wire hybrid that captures a same-tick deferred claim), incrementing `stats_.gather_buffer_stall_cycles`; once free, claims it (passing `entry.trace.active_mask` so the buffer latches its `expected_mask`, §2.6). On pull it initializes the residual lane mask (`residual_mask_`) to the entry's `trace.active_mask` — not a hardcoded all-lanes value — so an inactive lane (a stale address from a divergent instruction) generates no line request or MSHR allocation; a fully-converged warp seeds all 32 lanes, unchanged from the pre-divergence behavior. `unique_line_count(addresses, line_size, active_mask)` is likewise seeded from the same mask when recording `stats_.unique_lines_histogram` / `stats_.total_line_requests` at pull. Each processing cycle it elects the leader (lowest residual lane), forms the match mask of residual lanes aliasing the leader's line (a 1-to-N broadcast equality compare), and stages one line request carrying that mask. Commands are submitted to the cache via the `set_next_load_cmd` / `set_next_store_cmd` PulseReg path and the COMBINATIONAL valid/ready handshake: coalescing reads `cache_.next_cmd_ready()` (driven at the end of `cache.evaluate()` when a cmd was processed) to decide advance vs. hold. On accept it clears the matched lanes from `residual_mask_`; the warp is done when the mask is empty. If not ready, `processing_` / `residual_mask_` / `current_entry_` / `cmd_in_flight_` (`Reg<bool>` enrolled alongside the other handshake state) are untouched and the cmd is re-staged next cycle. `next_cmd_stall_reason()` is consumed only by `TimingModel::build_cycle_snapshot()` for trace classification, not by coalescing's handshake. The FIFO pop is staged via `addr_gen_fifo_->stage_pop()` directly on the cross-stage `RegFifo`. The pop applies at `TimingModel::commit_cross_stage_fifos()` — a dedicated ungated commit pass — so it drains the FIFO even on a writeback-stall cycle when `LdStUnit::commit_all()` is gated. Never produces a writeback — the gather buffer emits it once `filled_count` reaches `popcount(expected_mask)` (§5.2.1). The store command path (`set_next_store_cmd`) shares the same `residual_mask_`/`match` derivation, so a divergent store's inactive lanes are excluded automatically — no separate store-side mask plumbing.
- **`is_idle()`**: Reports whether the unit is currently holding a warp entry mid-coalescing.
- **Snapshot helpers**: `active_warp()`, `current_entry()`, `residual_mask()`.

### `include/gpu_sim/timing/memory_interface.h` -- `src/timing/memory_interface.cpp`

External memory abstraction. The cache talks to the abstract
`ExternalMemoryInterface` and is agnostic to the underlying timing model.

Two concrete backends derive from this interface: `FixedLatencyMemory`
(below) and `DRAMSim3Memory` (`dramsim3_memory.{h,cpp}`).

- **Struct `MemoryRequest`**: `line_addr`, `mshr_id`, `is_write`, `cycles_remaining`.
- **Struct `MemoryResponse`**: `line_addr`, `mshr_id`, `is_write`.
- **Abstract `ExternalMemoryInterface`**: Pure-virtual surface
  (`evaluate_fabric`, `evaluate_dram`, `commit`, `reset`,
  `set_response_queues`, `set_next_read_request`, `set_next_write_request`,
  `next_request_stall`, `submit_read`, `submit_write`,
  `current_has_response`, `current_response_front`, `stage_response_pop`,
  `current_has_write_ack`, `current_write_ack_front`,
  `stage_write_ack_pop`, `write_ack_count`, `is_idle`, `in_flight_count`,
  `response_count`). The evaluation is split into a fabric-clock half
  (`evaluate_fabric()`) and a DRAM-clock half (`evaluate_dram()`) so the
  DRAMSim3 backend can sequence them at independent positions in
  `TimingModel::tick()`'s sweep, surfacing the one-fabric-cycle CDC
  traversal latency through the TimingModel-owned
  `dramsim3_request_fifo_`. `FixedLatencyMemory::evaluate_dram()` is a
  no-op (single-clock backend). A non-virtual convenience wrapper
  `evaluate()` calls both halves in sweep order for test fixtures
  that drive the backend manually. Concrete backends derive from this.
  `set_next_*_request` are the production REGISTERED stagers used by the
  cache; `submit_read` / `submit_write` are retained as the test-direct
  path (push straight into `in_flight_` for backend-isolation tests in
  `test_dramsim3_memory` and `test_timing_components`). `next_has_response()`
  is preserved as an alias for `current_has_response()` for compatibility.
  - **Cross-stage queues**: the response / write-ack queues are
    **cross-stage FIFOs** — `RegFifo<MemoryResponse>` declared on
    `TimingModel` (a peer of `FixedLatencyMemory` and `L1Cache`, not a
    member of either) and committed in
    `TimingModel::commit_cross_stage_fifos()` — a dedicated ungated
    pass. Both backends accept back-pointers via
    `set_response_queues(RegFifo<MemoryResponse>* responses,
    RegFifo<MemoryResponse>* write_acks)` at TimingModel construction.
    The interface accessors model the RTL-faithful current()/stage_pop()
    shape: the cache reads `current_response_front()` (last cycle's
    committed completion, the natural one-cycle FIFO latency a real
    hardware FIFO presents) and calls `stage_response_pop()`; the staged
    pop applies at the cross-stage commit pass. `DRAMSim3Memory` and
    `FixedLatencyMemory` share this surface — completions flow through
    the same TimingModel-owned slots, with the DRAM-clock half staging
    pushes (one per `on_read_complete`; one per synthetic write-ack
    release) using the multi-push extension to `RegFifo<T>`. The cache
    reads `current_response_front()` (last cycle's committed completion)
    one fabric cycle later — the documented CDC traversal latency for
    memory-bound workloads.
  - **Write-ack channel**: read fills are delivered on
    `current_has_response`/`current_response_front`/`stage_response_pop`;
    write completions on the **separate** `current_has_write_ack` /
    `current_write_ack_front` / `stage_write_ack_pop` channel. The cache
    drains the write-ack channel unconditionally, one ack per cycle, so
    a deferred read fill never blocks a write ack — the deadlock-free
    property the write-ack pin (`cache.*`) depends on. The cache reads
    `current_response_front` (committed end-of-last-cycle state) and
    consumes at most one response per cycle (the `while`-with-early-
    return pattern matches a single hardware read port); a multi-
    completion in one cycle on FixedLatencyMemory is architecturally
    impossible (`set_next_read_request` admits at most one read per
    cycle and constant latency preserves order).
- **`FixedLatencyMemory(latency, stats_ref)`**: Default backend. Every
  request completes after exactly `latency` cycles. Used by all unit tests
  and by the simulator unless a different backend is selected. Derives
  `RegisteredStage`; the REGISTERED request slots are
  `PulseReg<PendingMemoryRequest> read_request_` and `write_request_`,
  enrolled via `register_state(...)`. `PulseReg::commit` resets `next_` to
  `T{}` after the flip, encoding the memoryless-consumer contract directly
  in the type (no tail-of-commit clear required). `in_flight_` is wrapped
  as `Reg<std::deque<MemoryRequest>>` and enrolled in the same
  `register_state(...)` call so `commit_all()` flips it at the cycle
  boundary; `evaluate_fabric()` mutates `in_flight_.next_mut()` in
  place (decrement, push completions, head-pop). The response / write-ack
  queues live on `TimingModel` (see Abstract interface above) — only the
  back-pointers `mem_responses_` / `mem_write_acks_` live in this class.
  `evaluate_dram()` is overridden as a no-op (single-clock backend).
  - `set_response_queues(responses, write_acks)`: wires the cross-stage
    RegFifos from `TimingModel`. nullptr-tolerant for unit tests that own
    a local RegFifo and commit it directly.
  - `set_next_read_request(line_addr, mshr_id)`,
    `set_next_write_request(line_addr)`: REGISTERED forward; stage by
    writing `read_request_.next_mut()` / `write_request_.next_mut()`,
    increment stats. `commit_all()` flips next → current.
  - `next_request_stall()`: COMBINATIONAL backward; one-line forwarder
    to `request_stall_.value()`. The always-false stall is wrapped in a
    `Wire<bool> request_stall_` for consistency with the DRAMSim3
    backend and every other backward-combinational stall in the timing
    model. The wire is default-constructed (`false`) and never driven —
    the `in_flight_` deque is unbounded for FixedLatencyMemory.
  - `submit_read(line_addr, mshr_id)`, `submit_write(line_addr)`:
    Test-direct path; pushes onto `in_flight_.next_mut()`. Tests that
    immediately observe `is_idle()` / `in_flight_count()` interpose a
    `mem_if.commit()` to flip next → current (PulseReg precedent).
    Production cache uses the REGISTERED stagers.
  - `evaluate()`: Drains any valid `read_request_.current()` /
    `write_request_.current()` into `in_flight_.next_mut()` with
    `cycles_remaining = latency`, then decrements all in-flight
    countdowns. Routes completed requests to the right cross-stage
    RegFifo via `stage_push()` — reads to `mem_responses_`, writes to
    the separate `mem_write_acks_`. On read completion, accumulates
    `latency_` into `Stats::external_read_latency_total` /
    `external_read_latency_count`. PulseReg's commit-time reset of
    `next_` handles the request-slot invalidation (no
    `current_mut().valid = false` needed).
  - `current_has_response()` / `next_has_response()` (alias) /
    `current_response_front()` / `stage_response_pop()`: read-fill
    accessors delegating to the cross-stage `mem_responses_` RegFifo.
  - `current_has_write_ack()` / `current_write_ack_front()` /
    `stage_write_ack_pop()` / `write_ack_count()`: write-ack accessors
    delegating to the cross-stage `mem_write_acks_` RegFifo.
  - `is_idle()`: True only when `in_flight_.current()` is empty, no
    requests are staged in `read_request_` / `write_request_`
    current/next slots, and neither cross-stage FIFO holds anything.
  - Snapshot helpers: `in_flight_count()`, `response_count()` (both
    read committed state).
  - Plain members (annotated): `latency_` / `stats_` are config /
    back-pointers; `mem_responses_` / `mem_write_acks_` are
    back-pointers to TimingModel-owned cross-stage RegFifos
    (`timing-naming-allow` annotated).

### `include/gpu_sim/timing/dramsim3_memory.h` -- `src/timing/dramsim3_memory.cpp`

DRAMSim3-backed external memory model. Selected when
`SimConfig::memory_backend == "dramsim3"`. Implements the abstract
`ExternalMemoryInterface` so the cache call sites are unchanged.

`DRAMSim3Memory` is structured as two clock stages —
`evaluate_fabric()` (fabric-clock half: drains the
`PulseReg<PendingMemoryRequest>` request slots, calls `submit_read` /
`submit_write` which stage chunk pushes onto the TimingModel-owned
`RegFifo<DRAMSim3PendingChunk> dramsim3_request_fifo_`) and
`evaluate_dram()` (DRAM-clock half: walks the `phase_ >= 1.0`
`ClockTick` loop, stages per-DRAM-tick pops on the request FIFO via
the `pops_` counter, stages response / write-ack pushes via the
multi-push staging deque, releases pending synthetic write-acks whose
commit latency has elapsed). The two halves are sequenced at
independent positions in `TimingModel::tick()`'s sweep (fabric → DRAM,
both inside the cache/mem_if memory-ordering carve-out unit), so the
request FIFO presents the natural one-fabric-cycle CDC traversal
latency.

The internal DRAM-scheduling state is wrapped in `Reg<T>` /
`RegFifo<T>` and enrolled in the class's `RegisteredStage` so
`commit_all()` flips every sub-state in lockstep at the cycle boundary
(six `Reg<T>`, two `RegFifo<T>`, plus the two
`PulseReg<PendingMemoryRequest>` request slots, ten enrollments
total):

- `write_chunks_in_fifo_` — `Reg<uint32_t>`. Fabric half increments by
  `chunks_per_line` on each `submit_write`; DRAM half decrements by 1
  per chunk issued. The COMBINATIONAL backward stall this state feeds
  (`next_request_stall()`) is produced through a dedicated
  `Wire<bool> request_stall_` (see below) rather than read cross-module
  via `Reg::next()`.
- `request_stall_` — `Wire<bool>`. The canonical COMBINATIONAL-backward
  stall surface every other backward signal in the timing model uses.
  Follows the top-of-evaluate Wire-reset convention —
  `evaluate_fabric()` calls `request_stall_.reset()` at its top, then
  at its END (after any same-cycle `submit_write` has staged its
  chunks) drives `true` when `write_chunks_in_fifo_.next() +
  chunks_per_line_ > write_region_capacity_`. The cache's
  `drain_write_buffer` runs later in the memory-ordering carve-out and
  reads via the one-line `next_request_stall()` forwarder.
- `unscheduled_write_acks_` — `RegFifo<uint32_t>`. Write acks whose
  line has not yet fully issued to DRAM: one `line_addr` per
  `submit_write` (fabric-half `stage_push`, submit order — the same
  order the request FIFO issues write chunks). The DRAM half's
  chunk-issue loop counts accepted write chunks toward the head entry
  via `head_write_chunks_issued_` (`Reg<uint32_t>`); when the line's
  last chunk is accepted by `AddTransaction`, the entry graduates into
  `pending_write_acks_` stamped with `release_dram_tick = issue tick +
  write_commit_latency_tck_`. Anchoring the timer at issuance (not at
  submit) keeps the ack — and the cache's write-through pin — from
  releasing before the write reaches DRAM under
  `WillAcceptTransaction` backpressure or a deep request-FIFO backlog
  (spec §5.6's "after the write is issued to DRAM").
- `pending_write_acks_` — `RegFifo<PendingWriteAck>`. Stamped write
  acks awaiting their commit latency; sorted by `release_dram_tick` by
  construction (graduation order is chunk-issue order, constant
  latency). Producer (the chunk-issue loop) and consumer (the
  release-tick drain, multi-`stage_pop` via the `pops_` counter,
  peeking at `current()[pops_staged()]`) both live in the DRAM half.
  Ownership stays on `DRAMSim3Memory` because producer and consumer
  are sub-stages of one class — the FIFO is not crossing a class
  boundary. Commit happens in the class's ungated `commit_all()` so
  committed-state reads see start-of-tick state, matching the rest of
  the FIFO discipline. The commit-boundary staging introduces one
  fabric cycle of latency on the graduation→release-eligible path; in
  practice this is masked by the much larger
  `write_commit_latency_tck_` DRAM-tick release latency (default 30
  DRAM ticks ≈ 11 fabric cycles at the 400/150 MHz ratio).
- `read_assembly_` — `Reg<std::vector<ReadAssembly>>`, sized to
  `num_mshrs` at construction / reset. Fabric half activates a slot on
  `submit_read`; DRAM half decrements `chunks_remaining` on each
  `on_read_complete` callback (invoked from inside `mem_->ClockTick`)
  and stages a `mem_responses_->stage_push(...)` when a slot's last
  chunk lands.
- `read_chunk_to_mshr_` — `Reg<std::unordered_map<uint64_t, uint32_t>>`.
  DRAM half populates an entry per chunk admitted into DRAMSim3 and
  erases it on the matching `on_read_complete`.
- `phase_` — `Reg<double>`. CDC fractional fabric→DRAM clock
  accumulator: `evaluate_dram` adds `ticks_per_fabric_` and the
  `while (phase_.next() >= 1.0)` loop subtracts 1.0 per DRAM tick
  issued. The residual is staged across the fabric-cycle boundary,
  gating how many DRAM ticks the next fabric cycle will perform.
- `dram_ticks_` — `Reg<size_t>`. DRAM cycle counter that gates
  write-ack release timing. `submit_write` reads start-of-tick
  `dram_ticks_.current()` to schedule a synthetic ack at
  `+ write_commit_latency_tck_` (it runs in `evaluate_fabric`, strictly
  before `evaluate_dram`'s increment); the release-tick gate
  (`release_dram_tick <= dram_ticks_.next()`) inside `evaluate_dram`
  reads the just-incremented staged value.

The shared PulseReg request slots (`read_request_`, `write_request_`)
live conceptually on the fabric half; they enroll in the same
`RegisteredStage` so PulseReg's commit-time reset of `next_` encodes
the memoryless-consumer contract directly in the type.

The cross-stage / CDC `RegFifo<DRAMSim3PendingChunk> dramsim3_request_fifo_`
is owned by `TimingModel` (peer of the fabric and DRAM halves, not a
member of either) and committed in the dedicated ungated
`TimingModel::commit_cross_stage_fifos()` pass alongside the
`addr_gen_fifo_` and the `mem_responses_` / `mem_write_acks_` queues.
The fabric half wires it via `set_request_fifo(...)`; the DRAM half
reads `request_fifo_->current()[pops_staged()]` to peek at the next
not-yet-consumed chunk. The response / write-ack completion path uses
the `mem_responses_` / `mem_write_acks_` slots
(`set_response_queues(...)` is consumed, not stubbed).
`current_has_response` / `current_response_front` /
`stage_response_pop` delegate to the cross-stage RegFifo; the cache
reads last-cycle's committed completion via `current_response_front()`
— the one-fabric-cycle CDC latency.

The multi-push extension to `RegFifo<T>` (a `staged_pushes_`
deque mirroring the `pops_` counter) is what makes `stage_push`
composable across a single submit's `chunks_per_line` pushes and a
single fabric cycle's multiple `on_read_complete` completions.
Single-push callers (cache `write_buffer_`, CoalescingUnit,
FixedLatencyMemory's evaluate-time drain) are byte-identical: one
`stage_push` → one applied push.

- **`DRAMSim3Memory(SimConfig, Stats&)`**: Loads the DRAMSim3 `.ini` at
  `cfg.dramsim3_config_path`, sets `chunks_per_line = cache_line_size_bytes
  / dramsim3_bytes_per_burst`, sizes the per-MSHR read-assembly array to
  `cfg.num_mshrs`, pre-creates `cfg.dramsim3_output_dir` so DRAMSim3 doesn't
  emit its "WARNING: Output directory ... not exists!" line on stdout, and
  binds the DRAMSim3 read callback to its per-MSHR reassembly routine; the
  write callback is a no-op (writes are acked synthetically — see below).
- **Asynchronous fabric/DRAM clocks**: a phase accumulator advances DRAMSim3
  by `dram_clock_mhz / fpga_clock_mhz` ticks per fabric `evaluate()`,
  handling non-integer clock ratios without long-run drift.
- **Bounded request FIFO with reserved regions** (`dramsim3_request_fifo_depth`): logically split into a `num_mshrs * chunks_per_line` read region and a `write_buffer_depth * chunks_per_line` write region. `submit_read` returns false on two failure modes: (a) the entire FIFO is full (architecturally impossible — at most `num_mshrs` reads can be in flight, and the read region holds exactly that many); (b) a per-MSHR slot collision when the cache reuses an MSHR id while one is in flight. It throws `std::out_of_range` if `mshr_id >= num_mshrs`. `submit_write` returns `false` once the write region is full; `next_request_stall()` exposes the same condition as a COMBINATIONAL backward stall, and `L1Cache::drain_write_buffer` reads it before staging a write via `set_next_write_request`. `assert`s at both push sites convert any FIFO-depth violation into an immediate failure.
- **Two bounded completion queues**: read fills land on the TimingModel-owned `mem_responses_` RegFifo (capacity `read_response_queue_capacity_ = num_mshrs`), populated by `on_read_complete`; write acks land on the separate `mem_write_acks_` RegFifo (capacity `write_ack_queue_capacity_ = max_outstanding_writes + chunks_per_line`), populated by the synthetic write-ack release in `evaluate_dram()`. Each push site asserts against its bound. The `worst-case cache traffic` Catch2 case in `test_dramsim3_memory.cpp` drives peak production and verifies both bounds hold (snapshots via `max_observed_response_queue()` / `max_observed_write_ack_queue()`).
- **Synthetic write acks**: write chunks are still issued to DRAMSim3 (bank/bus contention), but DRAMSim3's write callback is a no-op — it fires at submit+1 (a posted write, not durability), is address-only, and folds same-line writes. `submit_write` instead stages one `PendingWriteAck{line_addr, release_dram_tick}` per call onto the `RegFifo<PendingWriteAck> pending_write_acks_`; `evaluate_dram` promotes entries whose `release_dram_tick` has elapsed into `mem_write_acks_`. Exactly one ack per `submit_write` — 1:1 with the cache's outstanding-write counter, no same-line folding. The release latency is `SimConfig::dramsim3_write_commit_latency_tck` DRAM cycles (default 30). `pending_write_acks_` is sorted by release tick, so `evaluate_dram` front-drains it (peek `current()[pops_staged()]`, `stage_pop` per release).
- **Per-request latency tracking**: each `ReadAssembly` records its `submit_cycle` (sampled from a fabric-clock counter incremented in `evaluate()`); on the final chunk callback, the (`fabric_cycle_ - submit_cycle`) delta is accumulated into `Stats::external_read_latency_total` / `external_read_latency_count`. The averaged value is used to calibrate the `FixedLatencyMemory` default against representative DDR3 behavior.
- **Chunked transfers**: `submit_read(line_addr, mshr_id)` allocates the
  per-MSHR `ReadAssembly` slot and pushes one chunk per
  `dramsim3_bytes_per_burst`. The read callback decrements the slot's
  `chunks_remaining`; when it reaches zero, a single `MemoryResponse` for
  the full line is queued.
- **No write reassembly**: there is no per-line write coalescing. Each
  `submit_write` produces exactly one synthetic write ack (see *Synthetic
  write acks* above) — 1:1 with the cache's outstanding-write counter, with
  no same-line folding. Write acks are address-only; `L1Cache` consumes them
  to decrement its outstanding-write / line-pin counters, not as data.
- **`evaluate_fabric()`**: drains `current_*_request_` PulseReg
  slots into `submit_*`. `submit_read` / `submit_write` stage
  `chunks_per_line` chunk pushes onto the TimingModel-owned
  `dramsim3_request_fifo_` and advance `write_chunks_in_fifo_.next_mut()`
  (write side). Increments the sim-instrumentation `fabric_cycle_`
  counter once per call.
- **`evaluate_dram()`**: advances the `phase_` accumulator
  and walks the `while (phase_ >= 1.0)` DRAM-tick loop. Each iteration
  peeks at the next-to-issue chunk via `request_fifo_->current()[pops_staged()]`,
  attempts `mem_->WillAcceptTransaction`, stages a `request_fifo_->stage_pop()`
  on success, and runs `mem_->ClockTick()` (which may invoke
  `on_read_complete` to stage `mem_responses_` pushes). After the loop,
  front-drains `pending_write_acks_` (`RegFifo<PendingWriteAck>`,
  peek `current()[pops_staged()]` / `stage_pop`) for entries whose
  `release_dram_tick` has elapsed and stages each onto `mem_write_acks_`.
- **`reset()`**: `reset_all()` clears every enrolled Reg's `current_`
  AND `next_`, re-sizes `read_assembly_` to `cfg.num_mshrs`, clears the
  fabric/DRAM clock counters, and rebuilds the underlying
  `dramsim3::MemorySystem`. The cross-stage RegFifos are owned by
  `TimingModel` (or by the test fixture for unit tests) and reset
  there.
- **`is_idle()`**: true only when the request/completion FIFOs and
  `pending_write_acks_` are empty and no read-assembly slot is active. (There
  is no write-assembly slot — writes are tracked via `pending_write_acks_`,
  not a `ReadAssembly`-style structure.)
- Snapshot helpers: `in_flight_count()`, `response_count()`,
  `request_fifo_size()`, `chunks_per_line()`, `dram_ticks()`,
  `max_observed_response_queue()`, `read_response_queue_capacity()`,
  `max_observed_write_ack_queue()`, `write_ack_queue_capacity()`.

### `include/gpu_sim/timing/panic_controller.h` -- `src/timing/panic_controller.cpp`

EBREAK state machine.

- **`PanicController(num_warps, warps_ptr, func_model_ref)`**: Derives `RegisteredStage`. Its seven FSM fields — `Reg<bool> active_` / `done_`, `Reg<uint32_t> step_` / `drain_cycles_` / `panic_warp_` / `panic_pc_` / `panic_cause_` — carry in-class default initializers (e.g. `Reg<bool> active_{false}`) for their reset value and are enrolled via `register_state(...)` in the constructor body so `seed_all()` / `commit_all()` / `reset_all()` drive them uniformly. `TimingModel::tick()` calls `panic_->seed_next()` and `panic_->commit()` (ungated — the panic flow runs independently of the writeback-stall gate) on every tick in both panic and non-panic branches.
- **`trigger(warp_id, pc)`**: Activates the decode-detected panic sequence by staging `set_next(...)` on all seven FSM Regs (`active_=true`, `done_=false`, `step_=1`, `drain_cycles_=0`, `panic_warp_=warp_id`, `panic_pc_=pc`, `panic_cause_=0`). Called from `TimingModel::tick()` at the top of the cycle after observing the REGISTERED `decode_->current_ebreak_request()` (one cycle after decode latched the request). The non-panic-branch commit pass at end of tick latches the staged values; the next tick enters the panic branch with `is_active()` true.
- **`trigger_functional(warp_id, pc, cause)`**: Activates the panic sequence for a fault the FUNCTIONAL model already detected and latched at issue (a partial-mask uniform-only op, a non-uniform JALR, a stack overflow, or a divergent branch with no armed SETRPC — spec §2.6/§4.8.3). Identical to `trigger()` except it starts at `step_=2` (the drain) and stages `panic_cause_` to the passed-in cause: unlike EBREAK there is no `r31` convention to reproduce, and the functional model has already latched the real divergence cause, so skipping the r31-read step preserves it instead of clobbering it. Called from `TimingModel::tick()` when it observes `func_model_.is_panicked()` with no active/just-triggered panic (guarded so EBREAK's decode path and this path never double-trigger), so a functional divergence panic drains and halts the timing run instead of spinning on the never-retired offending warp.
- **`evaluate()`**: After trigger, the first controller tick reads `r31` lane 0 and stages panic diagnostics (`panic_cause_.set_next`); the host-visible `FunctionalModel::latch_panic` call uses the same staged value. (This step-1 r31 read is skipped for `trigger_functional`, which starts at step 2.) Later cycles drain execution units and writeback (bounded by `MAX_DRAIN_CYCLES = 32`) by querying the wired `drained_query_` callable; `drain_cycles_` is staged via `next_mut()`-style read-then-write (`set_next(next() + 1)`); once drained (or the cap is hit), stages `step_=3`. Step 3 stages `warps_[w].active_.set_next(false)` for every warp (`TimingModel::tick()`'s panic-branch commit phase flips the Reg into `current_` for the post-commit snapshot) and `done_=true`. The case discriminator reads `step_.current()` because `seed_all()` at top-of-tick guarantees `next_ == current_` on entry. The panic branch does not run `FetchStage::evaluate()`, so no same-cycle Wire mask is required here (the ECALL→fetch `deactivation_request_` Wire is unused in the panic flow). In-flight memory requests are abandoned for architectural purposes and are not part of the drain criterion.
- **`reset()`**: Delegates to `reset_all()`: all seven Regs clear both halves uniformly, including `panic_warp_` / `panic_pc_` / `panic_cause_`. A post-reset snapshot of "last panic info" reads zero. `drained_query_` is preserved (it represents construction-time wiring, not transient state).
- **`set_drained_query(std::function<bool()>)`**: wiring — `TimingModel` registers a callable bound to `execution_units_drained()`. `evaluate()` invokes it inside the controller's own evaluate. nullptr-tolerant: when unset (e.g. tests that never wire it), the controller treats units as drained immediately so the state machine progresses.
- **`seed_next()` / `commit()`**: helpers that drive `seed_all()` / `commit_all()` over the seven Regs. Mirror the same-named helpers on `Scoreboard` / `BranchShadowTracker`. Tests that directly drive `trigger()` / `evaluate()` on a standalone `PanicController` (e.g. `test_panic.cpp`'s state-machine progression and reset fixtures) must call `seed_next()` before each `evaluate()` and `commit()` after each `trigger()` / `evaluate()` so the staged transitions become visible to the public accessors.
- **`is_active()`**, **`is_done()`**: State queries (read committed `current()` on the corresponding Regs).
- **Snapshot helpers**: `step()`, `panic_warp()`, `panic_pc()`, `panic_cause()` (read committed `current()`).

### `include/gpu_sim/timing/timing_model.h` -- `src/timing/timing_model.cpp`

Top-level cycle stepper wiring everything together.

- **`TimingModel(config, func_model_ref, stats_ref, trace_options)`**: Constructs and wires all sub-components. Selects the external-memory backend by branching on `config.memory_backend`: `"dramsim3"` constructs `DRAMSim3Memory`, anything else (default `"fixed"`) constructs `FixedLatencyMemory`. Wiring relevant to the issue/execute path: `scheduler_->set_dependencies(&scoreboard_, &branch_tracker_, ldst_.get())` and `scheduler_->set_writeback_arbiter(wb_arbiter_.get())`; each execution unit and the operand collector get their `set_operand_collector` / `set_scheduler` / `set_writeback_arbiter` / `set_sim_cycle` back-pointers; the ALU gets `set_branch_tracker` / `set_branch_predictor` (it owns branch resolution); fetch and decode get `set_alu(alu_.get())` so their `evaluate()` can read the ALU's combinational-backward `next_redirect()`. The panic drained-query callable is wired via `panic_->set_drained_query([this](){ return execution_units_drained(); })`. The cross-stage `RegFifo<AddrGenFIFOEntry> addr_gen_fifo_` is owned here and back-pointers are wired into LdStUnit / CoalescingUnit via `set_addr_gen_fifo(&addr_gen_fifo_)`. When `trace_options.output_path` is non-empty, opens a `ChromeTraceWriter` and registers warp/hardware/counter tracks.
- **Cross-stage FIFO ownership**: FIFOs touched by more than one pipeline stage are declared as direct members of `TimingModel` (the orchestrator) — not as members of any single stage — and back-pointers are handed to the stages that touch them. The pattern matches `warps_` (a `std::vector<WarpState>` shared by fetch / decode / scheduler via `WarpState*`). The cross-stage FIFOs are committed by a dedicated **ungated** commit pass at the bottom of every `tick()` (`commit_cross_stage_fifos()`), distinct from per-stage `commit_all()` calls. Current members: `addr_gen_fifo_` (LdStUnit producer → CoalescingUnit consumer); `mem_responses_` and `mem_write_acks_` (memory backend producer → L1Cache consumer — both backends route completions through these slots); `dramsim3_request_fifo_` (DRAMSim3 fabric-clock producer → DRAM-clock consumer — the CDC FIFO, wired via `ds3->set_request_fifo(&dramsim3_request_fifo_)` when the DRAMSim3 backend is constructed). The DRAMSim3 request FIFO is always declared even with the fixed-latency backend — it commits to a no-op (no producer / no consumer touches it) and adds one harmless `commit()` call per tick.
- **`commit_cross_stage_fifos()`**: dedicated ungated commit pass — flips `addr_gen_fifo_`, `mem_responses_`, `mem_write_acks_`, and `dramsim3_request_fifo_` (pop-then-push atomically per FIFO, using both multi-pop and multi-push extensions on `RegFifo<T>`). The cross-stage role precludes enrollment in any stage's gated `commit_all()`: a producer-side writeback-stall gating of the FIFO's commit would over-freeze it and block the consumer's pop. The FIFO's clock-enable lives at the producer's evaluate-time `stage_push` AND-gate (the RTL `wr_en && !stall` translation), not at this commit, so on a stalled cycle the producer naturally skips its push and the consumer's pop still applies — pop-only on a stall. For the memory channels: `FixedLatencyMemory::evaluate_fabric()` calls `stage_push()` on completion; `DRAMSim3Memory::evaluate_dram()` calls multi-`stage_push()` from `on_read_complete` and from the synthetic write-ack release loop; `L1Cache::handle_responses()` reads `current_response_front()` and calls `stage_response_pop()` (single read port — at most one consumed per cycle). For the DRAMSim3 CDC channel: `DRAMSim3Memory::evaluate_fabric()` calls multi-`stage_push()` on the request FIFO (one per chunk of the submitted line); `DRAMSim3Memory::evaluate_dram()` calls multi-`stage_pop()` on the same FIFO (one per DRAM tick that admits a chunk into DRAMSim3). The commit pass applies all staged pushes and pops atomically at the fabric-cycle boundary, presenting the natural one-fabric-cycle CDC traversal latency to the consumer.
- **`tick()`** -> `bool` (continue?): One cycle of simulation. See the "Tick discipline" section of `resources/timing_discipline.md` for the full contract. Steps:
  1. **Seed phase**: `seed_next()` for `scoreboard_`, `branch_tracker_`, `opcoll_`, the six units, `decode_`, `gather_file_`, and per-warp `WarpState::seed_next()` (drives the per-warp `pc_` / `active_` Regs) — copies each stage's carry-forward state `current_* -> next_*` so `evaluate()` is a pure function of committed state. The top-of-tick block also resets `deactivation_request_` (the ECALL→fetch combinational Wire) and `instr_buffer_flush_request_` (the fetch→instr_buffer combinational Wire) to their default de-asserted values.
  2. **Top-of-cycle panic observation**: read `decode_->current_ebreak_request()`; if valid and panic not already active, call `panic_->trigger(...)` and arm `pending_panic_flush_`. Then, if that did not fire and panic is not active, observe `func_model_.is_panicked()` — a divergence fault the functional model latched at issue (partial-mask op / non-uniform JALR / stack overflow / no-armed-SETRPC, spec §4.8.3) that raises no decode EBREAK request and never retires the offending warp — and call `panic_->trigger_functional(panic_warp, panic_pc, panic_cause)` (the cause-preserving entry point) + arm `pending_panic_flush_`, so the run drains and halts instead of spinning forever on the never-retired warp. The two observations are mutually guarded so a single tick triggers at most one.
  3. **Evaluate phase (back-to-front sweep)**: `wb_arbiter_` (first — asserts the combinational-backward writeback stall) -> `gather_file_` -> `{cache_.evaluate -> mem_if_.evaluate_fabric -> mem_if_.evaluate_dram -> cache_.drain_write_buffer}` (the memory-ordering carve-out — the fabric-clock and DRAM-clock halves of `mem_if_.evaluate` keep the DRAMSim3 backend's CDC FIFO latency faithful) -> `coalescing_` -> the six units (each pulls `opcoll_->current_output()`; the ALU resolves branches and asserts `next_redirect()`) -> `opcoll_` (pulls `scheduler_->current_output()`) -> `fetch_` -> `decode_` (both read the ALU's `next_redirect()` and apply the redirect) -> `scheduler_` (early-returns on a writeback stall). The issue/execute path is a bare `evaluate()` sweep over the REGISTERED pull-model edges; no tick-level dispatch/accept glue. Two ordering carve-outs: `fetch_` evaluates before `scheduler_` (fetch must read committed `instr_buffer` occupancy, not the scheduler's same-cycle pop), and the units evaluate before the frontend (so the ALU's redirect is asserted before fetch/decode read it).
  4. **Commit phase**: every stage flips `next_* -> current_*`; the six units, `opcoll_`, and `scheduler_` self-gate on `wb_arbiter_->next_writeback_stall()` and hold on a stalled cycle. `scoreboard_.commit()` / `branch_tracker_.commit()` run unconditionally. Per-warp `instr_buffer.commit(flush_bit)` runs over every warp, reading the matching bit of `instr_buffer_flush_request_` (drives a same-tick clear when fetch.apply_redirect asserted it for that warp; otherwise applies the staged pop-then-push pair from scheduler / decode). Per-warp `WarpState::commit()` flips `pc_` / `active_`. `commit_cross_stage_fifos()` runs at the end of this phase to apply the addr-gen FIFO's pop-then-push atomically (ungated by construction).
  5. **Panic-flush cascade**: if `pending_panic_flush_` is armed, `flush()` on `scheduler_` / `opcoll_` / `gather_file_` / `wb_arbiter_` and `branch_tracker_.reset()`, at the commit-phase boundary. The cross-stage `addr_gen_fifo_` is intentionally NOT cleared here — the panic controller's step-2 drain polls `execution_units_drained()` (which checks `ldst_->current_fifo_empty()`) until quiescent, and in-flight FIFO entries naturally drain through the panic-branch ticks that follow.
  6. Termination check: `all_warps_done() && pipeline_drained()`. When panic is active, the controller's `is_done()` arm exits.
- **Panic-branch tick** (when `panic_->is_active()` at start of cycle): a parallel-but-reduced sequence. Seed phase covers only `gather_file_`, `coalescing_`, per-warp `WarpState::seed_next()`, and `panic_->seed_next()`; the frontend (scheduler / opcoll / fetch / decode) and `wb_arbiter_` are NOT seeded. Evaluate phase runs `gather_file_->evaluate()`, `cache_->evaluate()`, `panic_->evaluate()` (advancing the panic FSM), then the six units, `coalescing_->evaluate()`, `mem_if_->evaluate_fabric()` / `evaluate_dram()`, `cache_->drain_write_buffer()`. After the evaluate sweep, `discard_writeback_results()` drains one gather buffer per panic cycle so a stale full-32-lane writeback never retires under panic (the fixed-latency units self-clear via their pipeline-register double-buffer and need no explicit drain). Commit phase runs over every evaluated stage; `panic_->commit()` is ungated; per-warp `instr_buffer.commit(flush_bit)` and `warp.commit()` run as in the non-panic branch; `commit_cross_stage_fifos()` still runs. The tick returns false when `panic_->is_done()` latches (terminating the simulation).
- **`run(max_cycles)`**: Calls `tick()` in a loop.
- **`discard_writeback_results()`**: panic-path helper that drains the gather buffer one buffer per panic cycle so stale full-32-lane writebacks never retire under panic. Used only in the panic branch.
- **SYSTEM (ECALL) retirement**: SYSTEM has no execution unit; `tick()` reads `opcoll_->current_output()` after the opcoll evaluates and, for an ECALL, stages `warps_[w].active_.set_next(false)` AND drives the warp's bit in `deactivation_request_` (a `Wire<std::array<bool, MAX_WARPS>>` reset top-of-tick) so the same-cycle `FetchStage::evaluate()` masks the retiring warp out of its eligibility scan. Idempotent — safe to re-run on a stalled cycle.
- **`pipeline_drained()`**: Includes operand collector, execution units, coalescer, cache, memory interface, and buffered writeback state. Used for normal DONE detection to ensure all stores reach memory.
- **`execution_units_drained()`**: Narrower check covering only operand collector, execution units, LD/ST FIFO, and writeback. Used for panic drain where in-flight memory requests are abandoned.
- **Panic behavior detail:** once panic is active, cache/memory submodels may continue advancing internal timing state, but the timing model discards any would-be committed writebacks from those paths.
- **`build_cycle_snapshot()`**: Classifies each warp after commit into one `WarpTraceState` plus optional `WarpRestReason`, preferring explicit ownership (`fetch`, `decode_pending`, `operand_collect`, `execute_*`, `addr_gen`, `ldst_fifo`, `coalescing`, `memory_wait`, `writeback_wait`, `panic_drain`) and falling back to committed scheduler diagnostics for active rest reasons. A local `set_divergence(warp_id, active_mask, div_outcome)` lambda, called immediately after each `set_warp(...)` call at the sites that have a `TraceEvent`/`WritebackEntry` active mask on hand (`OPERAND_COLLECT`, `EXECUTE_ALU`, `ADDR_GEN`, `LDST_FIFO`, `COALESCING`, and every `WRITEBACK_WAIT` source including the gather buffer's `expected_mask`), stamps `WarpTraceSnapshot::has_active_mask`/`active_mask`/`div_outcome` (§2.6, Phase 5) for that same instruction -- never called standalone, so it always decorates the instruction the preceding `set_warp()` just described.
- **`record_cycle_trace()` / `emit_cycle_events()`**: Coalesce adjacent identical warp/hardware states into complete trace slices, emit per-cycle counters (`active_warps`, unit occupancy, `ldst_fifo_depth`, `active_mshrs`, `secondary_mshrs`, `pinned_lines`, `write_buffer_depth`), and publish instant events (`issue` -- carries `active_lane_count`/`div_outcome` for every issued instruction, §2.6/Phase 5, since `IssueOutput` always has the functional model's `TraceEvent` regardless of target unit --, `branch_redirect`, `writeback`, `panic_trigger`, `cache_miss_alloc` (with `merged_secondary`), `memory_response_complete` (with `chain_length_at_fill`, `deferred`), `secondary_drain`, `line_pin_stall`).
- **`current_cycle_snapshot()`**: Returns the most recent committed `CycleTraceSnapshot` for tests (stored as `last_cycle_snapshot_`).
- **`trace_cycle()`**: Prints per-cycle pipeline state to stderr when `--trace` enabled.

### Structured Trace Workflow

See [`/resources/trace_and_perf_counters.md`](/resources/trace_and_perf_counters.md) for the complete operator-facing reference (CLI flags, Perfetto track layout, slice/counter/instant-event schema, viewer workflow). Helper SQL queries live in [`/resources/perfetto_trace_queries.sql`](/resources/perfetto_trace_queries.sql).

---

## Tests

All tests use Catch2 v2.13.10 (single-header at `sim/tests/vendor/catch.hpp`). Run from the build directory: `./tests/test_<name>`.

| File | Focus |
|------|-------|
| `test_reg.cpp` | State primitives (`reg.h`): `Reg<T>` staged-vs-committed isolation, seed idempotence, stalled-cycle re-run, `next_mut` in-place mutation, reset, `initialize`; `PulseReg<T>` self-clearing default on commit, no-driver vs driven cycles, stalled re-default, producer/consumer pulse handshake, in-place `next_mut` mutation, reset, `initialize`; `RegFifo<T>` staged push/pop ordering, single-enqueue port claim, multi-push and multi-pop; `Wire<T>` drive/reset (with parameterized default); `RegisteredStage` uniform seed/commit/reset, gated-commit freeze, enrollment of `PulseReg` alongside `Reg`/`RegFifo`. |
| `test_decoder.cpp` | Every RV32IM + TLOOKUP + ECALL/EBREAK/CSR encoding, including unsupported CSR/FENCE forms (FENCE decodes to `InstructionType::FENCE` NOP per the RV32I single-hart spec); the five `OP_TENSOR` (custom-0) tensor-core instructions -- `TMMA.LO`/`TMMA.HI` (the rd-field-as-rs2 mux with distinct rs1/rd fields, `tmem_row` extraction including imm bit 11 set to catch sign-extension bugs), `TMEMRD`, `TMEMZ`, `TWAIT` (imm=0 valid, nonzero INVALID); the warp-divergence control ops `SETRPC` (custom-0 funct3=0x5, B-type) and `JOIN` (funct3=0x6, I-type), with funct3=0x7 still reserved/INVALID; `TMEMLD` (custom-2 funct3=0x3, the freed SHLDA slot, routes to TENSOR not LDST); `BARRIER` (custom-2 funct3=0x0 → SYSTEM, no operands) with the regression that SHLD (funct3=0x2) still decodes after the funct3 split and that undefined custom-2 funct3 values (including the deleted SHSTA slot on custom-3) are INVALID. |
| `test_alu.cpp` | All ALU ops, MUL/DIV edge cases (overflow, div-by-zero, INT32_MIN/-1), `execute_tmma_tile` (identity-weight passthrough, signed values, max-magnitude 16x16x16 tile matmul), branch conditions. |
| `test_divergence_functional.cpp` | Functional warp-divergence semantics (§2.6, armed-rpc scheme): uniform-invariance spot check (full mask + `NONE`/`UNIFORM_BRANCH` only on divergence-free code); inactive-lane no-architectural-effect (registers/memory/trace arrays, sentinel-seeded); `TMEMRD` allowed under partial mask; full-mask panics for TMMA/TMEMLD/TMEMZ/TWAIT/BARRIER/ECALL/EBREAK (cause 0x3); JALR target-uniformity (cause 0x4); divergent-branch-without-armed-SETRPC (cause 0x6, including arm-cleared-by-intervening-instruction); uniform branch inside an armed region (no stack effect, `JOIN_NOP`); divergent if/else outcome sequence (`DIVERGE_PUSH` → not-taken-first → `JOIN_SWITCH` → `JOIN_MERGE`) with per-path register isolation; the three §2.6 worked examples verbatim (compare chain with cross-region `JOIN_NOP`, uniform 64-iteration loop at `divergence_stack_depth=1`, ragged loop with multi-entry drain); stack-overflow boundary (cause 0x5). |
| `test_functional.cpp` | End-to-end functional model: ADDI chains, x0 discard, load/store, branches, ECALL/EBREAK, CSR, TLOOKUP, BARRIER (no-op: no GPRF/memory/trace-flag change), kernel args (ARG0–ARG5 → x1–x6), multi-warp independence; tensor core -- `TMMA.LO`/`TMMA.HI` computing a 16x16x16 tile matmul out of staged shared-memory tiles into TMEM (verified against an independent reference GEMM), chained-TMMA `+=` accumulation, `TMEMZ` full-row zero with neighbor-row isolation, `TMEMLD` full-row overwrite with the immediate-is-not-an-address-offset property, `TWAIT` no-op. |
| `test_tensor_memory.cpp` | `FunctionalTensorMemory` storage class: constructor sizing from `tmem_rows`, `zero_row`/`load_row`/`accumulate`/`accumulate_half`/`read`/`read_row` round-trips, wrap-on-INT32-overflow, out-of-range row clamp behavior (writes dropped, reads return 0), `reset()`. |
| `test_tensor_orchestrator.cpp` | Spec-derived orchestrator timing (§4.6.1) through the full `TimingModel`: FIFO arrival order across warps (including a reversed-arrival case proving arrival order, not warp-id priority), single-TMMA counter lifecycle, back-to-back completions exactly 16 apart, TMEMZ-after-TMMA strict ordering, TMEMLD-between-TMMAs bubble, multi-warp counter independence. |
| `test_tensor_backpressure.cpp` | The scheduler's tensor-FIFO occupancy gate (§4.3): chained TMMAs stall at the first over-depth issue (pinned via the warp's architectural PC), depth is pooled across warps (not per-warp), back-to-back issue at depth 1 exercises the issue→accept in-flight accounting (the Debug FIFO-overflow assert polices the gate), stalled ops drain and complete. |
| `test_twait_interlock.cpp` | TWAIT and the TMEMRD auto-interlock (§2.5, §8): TWAIT stalls until the warp's counter clears then is issue-consumed; a zero-counter TWAIT costs no stalls; TMEMRD blocks on its own warp's outstanding ops and returns post-TMMA values; other warps' TMEMRDs are unaffected; full TWAIT+BARRIER producer/consumer handoff with a hand-computed GEMM tile. |
| `test_smem_stream_arbitration.cpp` | The SMEM-streamer ownership handshake (§5.7): an SHLD queued behind back-to-back tensor streams is delayed yet correct; a bank-conflict-heavy SHLD in flight delays a following TMMA by its drain overlap; ownership releases at STREAM END, not completion (an SHLD retires before the TMMA's completion decrement — the sharpest falsifier of held-until-completion); `tensor_stream_smem_blocked_cycles` scales with tile count. Dual-port (1R1W) coverage: an SHST pops and drains during the owned window (including the acquisition cycle) and is counted by `shared_mem_stores_during_stream`; single-port mode blocks it for the whole window; a blocked SHLD at the FIFO head holds back a queued SHST (no bypass); an in-flight SHST does not delay the grant under dual-port banks while an SHLD (or single-port mode) does; an overlapped SHST pays its full bank-conflict occupancy; end-to-end, an SHST queued during a long TMMA stream drains concurrently under `shared_mem_dual_port=true` and waits under `false`. |
| `test_tensor_stall_coincidence.cpp` | The TENSOR frozen-unit contract (§4.6.1/§4.7) at the writeback stall: over a ~2400-cycle run engineered so LDST-over-due-fixed stalls interleave a 150-TMMA chain, asserts a completion NEVER lands on a stalled tick (every tick checked), at most one completion event per tick, total decrements == total issues, and a positive coincidence detector (stall with a due completion → completion lands on the next non-stalled tick) with a nonzero-hit requirement so the scenario cannot pass vacuously. |
| `test_tensor_mixed_contention.cpp` | 8-warp contention storm (~4.6-4.8k cycles, run at `tensor_fifo_depth` 2 and 16): three TMMA-chaining warps on disjoint TMEM regions with real SHST staging, plus DIV/REM, TLOOKUP, dense and scattered global load/store, and SHLD/SHST traffic contending with the streamer. Per-tick invariants (≤1 tensor completion/tick, occupancy histogram shows zero cycles above depth), end-state functional correctness for every role, all warps exit within a bounded budget, stats coherence. |
| `test_scoreboard.cpp` | r0 never pending, set/clear, double-buffer isolation, same-cycle set+clear, multi-warp independence, seed_next, all-registers, reset. |
| `test_cache.cpp` | Load miss-then-hit, transient MSHR retry, store hit write buffer, store miss write-allocate, store-fill write-buffer backpressure, replayed multiple fills, direct-mapped eviction, write buffer full, reset, fill-conflict retry (store/load racing a same-set fill, evicting-fill miss, orphaned-secondary regression, store-hit-vs-evicting-fill, fill never blocked, no spurious retry), write-ack pinning (store hit pins set, pin releases the cycle after the ack, conflicting fill deferred, deadlock regression, N outstanding writes, chain→write-ack handoff, outstanding-write cap), registered write buffer (not fall-through, single enqueue port FILL>HIT, termination with the registered MSHR file). |
| `test_cache_mshr_merging.cpp` | `MSHRFile` chain merging: store-primary blocks dependent load secondary (RAW), store-load-store FIFO chain in program order, cross-warp same-line merging, line-pin-stalled different-tag miss, store-fill deferred when set pinned by another line, secondary-store drain stalled by write-buffer full, FILL-vs-secondary gather-port priority, MSHR exhaustion via 4 same-line misses, reset clears pinned tags / MSHRs / port state, distinct writebacks for primary+secondary loads, same-warp RAW timing respects primary fill latency, secondary-drain wins gather port over HIT, secondary-store write-buffer-full stall unblocks via natural drain, MSHRFile slot freed this cycle not reusable until next, chain-tail freed visibility. |
| `test_coalescing.cpp` | Contiguous addresses coalesce (1 request), scattered addresses serialize (32), boundary case (1 lane different), store serialization walks 32 lanes without gather-buffer use. |
| `test_load_gather_buffer.cpp` | `LoadGatherBufferFile`: coalesced 32-slot writes, partial writes, completeness gating, `gather_buffer_stall_cycles` accounting, `consume_result` release for re-claim, round-robin emission across two completed buffers, FILL beats HIT for the write port, `x0`-destination drop (a completed load to `x0` executes in full but is dropped at commit — no `current_has_result()`, slot freed, `loads_dropped_x0` counted — and the freed slot is reclaimable by a following real load that still retires). |
| `test_warp_scheduler.cpp` | Issues from buffer, skips empty, scoreboard (RAW) stall, TMMA issue + outstanding-tensor counter increment, TMEMRD auto-interlock on its own warp's counter, TWAIT stall/issue-consume, tensor-FIFO occupancy gate, intra-warp WAW destination-register hazard stall (pathological MUL-then-ALU-to-same-rd that would otherwise writeback out of order), unit-busy stall, writeback-bitmap contention including non-default multiply pipeline depth, RR fairness, committed scheduler diagnostics, scoreboard-pending-on-issue, idle pointer advance, scoreboard-stalled warp re-eligibility when the hazard clears, fully-pipelined ALU back-to-back issue; BARRIER (§4.9): arrival parks the warp without dispatch, all warps blocked until the last arrives then released and resumed, re-arm across consecutive barriers, retired-warp drops out of the release target (no deadlock). |
| `test_branch.cpp` | Forward-taken mispredict recovery, non-taken fall-through, backward-loop prediction accuracy, shadow-instruction-no-commit after mispredict, taken-vs-straight-line penalty comparison, fetch decode-FIFO-full backpressure; branch-shadow-tracker re-issue gating; mispredict-flush refill delay; fetch `will_be_full` gate (decode-pending and decode-register accounting); fetch stall only when all decode FIFOs full. |
| `test_panic.cpp` | EBREAK halts simulation, multi-warp EBREAK, state machine step-by-step progression, panic writeback freeze, reset; partial-mask ECALL in a TIMING run drains and halts within a bounded cycle count with the cause preserved (FIX-1 hang regression: `TimingModel::tick()` observing `FunctionalModel::is_panicked()`). |
| `test_integration.cpp` | Full timing model end-to-end: ADD chain, independent ADDIs, RAW chain, load-use stall, store-then-load, write-through completion drain, branch loop, JAL, multi-warp independent computation, multi-warp ECALL, memory coalescing, LUI+ADDI, MUL, MUL-latency-vs-ALU, TMMA (rd-field-as-source decode through the full pipeline), TLOOKUP, EBREAK, stats collection, x0 discard, max-cycles limit, trace snapshot classification, trace-file smoke coverage; serialized load blocks dependent issue until all 32 lanes complete; interleaved fixed-latency ops never alias a writeback cycle (writeback-bitmap regression). |
| `test_timing_components.cpp` | Fetch skips full-buffer warps, fetch-decode backpressure stall, fetch PC steering from the static predictor, fetch redirect flushes buffered state for a warp, backward branch prediction steers warp PC; decode EBREAK detection and pending-drop on redirect; static branch predictor decisions; operand collection latency; ALU / MUL / DIV / SFU timing including pipelined Multiply 3-stage II=1 throughput, iterative Divide 32-cycle not-ready window, SFU per-warp initiation-interval blocking, SFU unit-level occupancy (busy for exactly `compute_sfu_occupancy(num_sfu_lanes)` = 21 cycles @ 2 lanes, 32-lane payload preserved through the collapsed countdown), accessor lifecycle, `get_type` return; LD/ST FIFO backpressure, memory-interface ordering, the external-read-latency counters (`Stats::external_read_latency_total`/`_count` accumulate `latency_` per completed read, writes excluded), writeback arbitration fixed-priority scan, simultaneous queued memory writebacks; `InstructionBuffer` family — default depth-3 capacity, depth-1 boundary, drain restores space, flush from full, FIFO ordering, fill-drain cycles, explicit depth override, depth-3 sustains exactly 3 issues across a full fetch stall, depth-1 starves immediately, plus Fetch eligibility cases keyed off buffer occupancy. |
| `test_instruction_latency.cpp` | Per-pipeline issue->writeback latency measured end-to-end through the `TimingModel` (`committed_cycle - WritebackEntry.issue_cycle`): ALU/MULTIPLY/SFU/DIVIDE each match their expected execute latency and the scheduler's issue→writeback offset helper, including a non-default multiply pipeline depth and the multiply lane count (warp-wide 32 lanes vs the default narrow 4 — the `(groups-1)` drain tail and the `ceil(32/lanes)` back-to-back issue spacing); the front pipeline is decomposed so the scheduler->opcoll issue edge (1 cycle) and the operand-collection cycles (`Stats::operand_collector_busy_cycles` — a uniform 1 cycle for every op, including TMMA's rd-field-as-source two-read gather) are confirmed directly rather than assumed, with TMEMRD landing at the ordinary ALU offset; the load pipeline is variable and exceeds the external-memory latency; writeback contention — a load preempting a fixed-latency unit — extends the preempted op's latency by exactly one cycle per arbiter stall. Writeback-stall freeze idempotence: a DIVIDE/SFU countdown or MULTIPLY pipeline deque frozen mid-flight by an external 2-cycle stall holds its carry-forward state and retires exactly two cycles late; a branch resolving across a 2-cycle stall fires its redirect / predictor-update / shadow-clear / Stats side-effects exactly once (both mispredict and correct-prediction paths). |
| `test_config.cpp` | Default values for memory-backend knobs, default request FIFO depth equals (num_mshrs + write_buffer_depth) * chunks_per_line worst case, JSON parse round-trip for all DRAMSim3 fields, validation rejects unknown `memory_backend`, validation rejects non-positive clocks, validation rejects line size not a multiple of burst, validation rejects undersized DRAMSim3 request FIFO, CLI override parses string/double/uint fields. |
| `test_reference_traces.cpp` | Compares the timing model against the clean-room hand-calculated reference in `resources/timing_reference_traces.md`. Calibration (first-issue cycle, independent-issue spacing, ALU issue→writeback offset); scoreboard RAW at ALU/MUL/DIV latencies, WAW asymmetric-latency hold with no-reorder, WAR-not-tracked, independent no-false-stall, two-warp divide structural serialization; branch correct-not-taken / forward-taken-mispredict with redirect issue-cycle timing / backward-loop / JALR always-mispredict; load-use clear-via-gather and same-line hit-vs-miss external-read count; the Group E tensor-completion offsets; and the Group F warp-divergence scenarios F1–F5 (divergent if/else reconvergence with two-phase JOIN, instrument-all overhead, nested 2-deep stack pop-order, two-warp bubble absorption, divergent loop-exit) plus `F5-multi` — the iterative JOIN multi-merge drain charging one cycle per drained entry (a 3-group ragged loop's N=2 exit merge holds exactly one cycle longer than an N=1 control). Records each committed `WritebackEntry`'s issue/commit cycle and checks issue-cycle *differences* (robust to the absolute first-issue cycle). |
| `test_reference_memory_traces.cpp` | Subsystem-direct comparison of the memory reference (`timing_reference_traces.md` group C / primitive P5): drives coalescing→cache→memory-interface→gather one cycle at a time in the exact `TimingModel::tick()` sweep order (mirrored, not the `test_coalescing.cpp` order), timestamping each milestone (cmd, miss, external-read submit, fill, gather-raises-writeback). Pins the coalesced-miss fill-region edges (`cmd→miss=1`, `miss→fill=MEM_LATENCY+1`, `fill→gather-raise=0`), the coalesced-hit `cmd→raise=1`, the fully-scattered 32-line one-cmd-per-cycle cadence, store-hit write-through (no gather), and MSHR exhaustion with a non-aliasing 5-line address layout. Its findings corrected the reference's P5 fill region (originally 1 cycle high). |
| `test_x0_no_writeback.cpp` | `x0`-destination writeback suppression for the MULTIPLY, SFU, and DIVIDE units (spec §4.7): a MUL/SFU/DIV to `x0` occupies its execution resource for the normal latency but presents **no** result to the arbiter — the fixed-latency units leave their single-entry buffer invalid and the divide enqueues nothing into its completion FIFO (so `current_writeback_due()` never fires past the worst-case reserved deadline). Each negative case is paired with a non-`x0` positive control proving the harness surfaces a real result; the tests fail on the pre-fix unconditional `valid = true` / completion-FIFO push. |
| `test_sfu.cpp` | Functional SFU evaluator (`sfu_evaluate`, spec §2.3): golden-vector parity over the checked-in `sfu_golden_vectors.bin` fixture (every bringup function ID), per-mode PRE/SYM/POST identities (EXP2NEG/RECIP/RSQRT saturation corners, GLU/COMPL/ODD symmetry folds, `RECIP_NORM` exponent-mantissa packing and its cross-check against `RECIP`, LOG2 monotonicity, RAW passthrough), descriptor field decode, and the decoder's custom-1 `funct3` split (TLOOKUP=0 / SFU=1 / 0x2–0x7 reserved-illegal, `imm12[11:4]` reserved-zero). |
| `test_sfu_timing.cpp` | `SfuUnit` driven directly with hand-built `DispatchInput`: busy countdown equals `compute_sfu_occupancy(num_sfu_lanes)` (21 cycles @ 2 lanes, 13 @ 4), single-busy-slot acceptance spacing, TLOOKUP sharing the unified pipeline, x0 guard, and the writeback-stall hold. |
| `test_sfu_integration.cpp` | Full-pipeline SFU integration (fetch→decode→issue→operand-collect→`SfuUnit`→writeback), the coverage the unit-level SFU tests cannot give: a mixed-FID program (EXP2NEG/RSQRT/SILU/RECIP_NORM + interleaved raw TLOOKUP) checked against `sfu_evaluate` on an independently loaded image with exact per-FID `sfu_func_instructions` counts; documented saturation corners through the full model; illegal encodings (`imm12[11:4]≠0`, reserved `funct3`) latch panic cause `0x2` in `FunctionalModel::execute()` while a full `TimingModel` run records the documented timing-model non-propagation gap; SFU under a divergent active mask (parked lanes' `rd` never written); SFU-to-x0 through `TimingModel::run()`. |
| `test_sfu_fid_constants.cpp` | Host-side include of `kernel_cc/include/gpu.h`: static_asserts pin every `GPU_SFU_FID_*` to its spec §2.3.2 locked ID, plus FID-keyed semantic spot-checks re-run through `sfu_evaluate` (catches transposed wrappers, e.g. SILU↔GELU). One-sided by design — it does not exercise the `.insn` encodings themselves (the kernel_cc bench CTests cover those end-to-end). |
| `test_dramsim3_memory.cpp` | DE-10 Nano `.ini` loads, single-read chunk reassembly emits exactly one `MemoryResponse` after at least 16 DRAM ticks, eight reads with distinct mshr_ids each return once, the external-read-latency counters track completed reads only (count == reads, write excluded, mean in a believable DDR3 band), sequential reads drain in fewer cycles than thrashing-strided reads, fabric/DRAM phase accumulator hits ~2667 DRAM ticks per 1000 fabric cycles at 150/400 MHz, `is_idle()` and `reset()` clear all state (write completions arrive on the write-ack channel) and the backend remains usable afterward, worst-case cache traffic (peak read+write production with bool-respecting drain and the outstanding-write cap modeled) drops no requests and keeps both the read-response and write-ack queues within capacity, write-region saturation propagates from DRAMSim3 through the cache, write-ack pinning survives a store→load across a conflicting access (the pin holds, the conflicting store stalls `LINE_PINNED`, and the system terminates), same-line writes each get their own synthetic write ack (1:1, no folding — the write-ack folding deadlock regression). |
| `test_barrier_integration.cpp` | Full `TimingModel` BARRIER kernels (§4.9): a producer warp's `SHST` is deterministically ordered before a consumer warp's `SHLD` by the barrier (would race without it); a warp that exits via ECALL before the barrier does not deadlock the remaining warps; a barrier inside a counted loop re-arms (N releases, N×warps arrivals). |

Per-file `TEST_CASE` counts are not pinned here — they drift constantly. Run `grep -c "^TEST_CASE" sim/tests/test_*.cpp` for an up-to-date inventory.

Python tooling checks registered with top-level CTest:

| Test | Focus |
|------|-------|
| `timing_naming_lint` | Enforces cross-stage accessor naming and the libclang cross-module `next_*` read rule. |
| `signal_diagram_ast_snapshot` | Runs `tests/test_signal_diagram.py`; fails if the AST extractor reports completeness errors, misses the expected module set or edge floor, or drifts from the Markdown cross-check. |

---

## Data Flow Summary

```
                        Functional Model
                       (execute at issue)
                              |
                         TraceEvent
                              |
Fetch --> Decode --> Scheduler --> OpColl --(REGISTERED pull)--> Exec Units
  |                       |                                        |
  |                 (scoreboard                              ALU (1 cyc) ────────┐
  |                  set pending)                            MUL (N cyc pipelined)│
  |                                                          DIV (32 cyc)         │
  |                                                          SFU (21 cyc @2lanes) │
  |                                                          LD/ST -> addr FIFO   │
  |                                                                   |          │
  |                                                            Coalescing Unit   │
  |                                                                   |          │
  |                                                              L1 Cache        │
  |                                                              /        \       │
  |                                                         hit(wb)    miss(MSHR) │
  |                                                            \         |        │
  |                                                             \   Ext Memory IF │
  |                                                              \       |        │
  |                                                               \  MSHR Fill(wb)│
  |                                                                \      |       │
  |                                                          Load Gather Buffer   │
  |                                                                       \      /
  |                                                                        \    /
  +-- branch redirect <-- ALU (combinational-backward)              Writeback Arbiter
                                                                    (scoreboard clear)
```

---

## Validation Strategy

The repository no longer maintains a dedicated manifest-driven performance-alignment gate or a separate analytical timing oracle.

Validation relies on:

- focused Catch2 component tests in `sim/tests/`
- end-to-end timing coverage in `test_integration.cpp`
- targeted timing-path checks in `test_branch.cpp`, `test_cache.cpp`, `test_cache_mshr_merging.cpp`, `test_load_gather_buffer.cpp`, and `test_timing_components.cpp`
- optional ISA compliance runs from `tests/riscv-isa/`
- optional workload-level benchmarking through the canonical suite -- C-primary (`matmul_shared_cc_bench`, `gemv_cc_bench`, `fused_linear_activation_cc_bench`, `softmax_row_cc_bench`, `embedding_gather_cc_bench`, `layernorm_lite_cc_bench`, `softmax_cc_bench`, `rmsnorm_cc_bench`) followed by the hand-written `.S` reference baselines (`matmul_bench`, `matmul_shared_bench`, `gemv_bench`, `fused_linear_activation_bench`, `softmax_row_bench`, `embedding_gather_bench`, `layernorm_lite_bench`); the harness is `tests/run_workload_benchmarks.sh`, which emits structured `RESULT` / `SUMMARY` lines and selects the DRAMSim3 backend (DE-10 Nano DDR3-800) by default with `--fixed-memory` on demand. `matmul_shared_bench` (`tests/matmul_shared/`) is the companion A/B target of `matmul_bench`; both drive the same cooperative K-strip tensor-core kernel design (per-warp M-band ownership, lockstep (n, k) walk, a cooperatively staged double-buffered shared B strip with one `TWAIT`+`BARRIER` collective drain per K-strip round, and line-friendly 64-element A strips — `matmul_shared_kernel.S` carries the full commentary, `matmul_kernel.S` mirrors it), so B is fetched from DRAM once per M-pass instead of once per warp. Host-side shape constraints: `N % 32 == 0`, `K % 64 == 0`, `M % (num_warps*16) == 0`. `softmax_cc_bench` (`tests/softmax_cc/`, kernel `softmax_kernel.c`) and `rmsnorm_cc_bench` (`tests/rmsnorm_cc/`, kernel `rmsnorm_kernel.c`) are the SFU compiled-C demonstration benches: each compiles a co-located `kernel_cc` (C) kernel to a RISC-V ELF via `add_gpu_kernel()` and verifies its output BIT-EXACTLY against `sfu_evaluate` on the loaded SFU image (`tests/common/sfu_bringup_image.bin`, `SFU_IMAGE_PATH` compile definition). `softmax_kernel.c` chains EXP2NEG per element with an IN-KERNEL RECIP_NORM row denominator (shared-memory cross-lane sum + `__syncthreads()`; host supplies only the per-row max); `rmsnorm_kernel.c` computes an in-kernel cross-lane sum of squares, RSQRT, and the `(x*r)>>shift` int8 rescale. Both sweep rows in fixed-count waves so every resident warp executes an equal number of barriers
- targeted spec-edge synthetic kernels under `tests/synthetic/` (`rr_tiebreak_bench`, `line_boundary_load_bench`, `mshr_same_line_race_bench`, `jalr_storm_bench`, `divide_chain_bench`, `panic_drain_test_bench`) — small RV32IM kernels that probe individual spec ambiguities (RR tie-break, coalescer line-boundary, MSHR same-line merging, JALR mispredict, variable-latency early-out DIV, EBREAK panic drain); each bench self-asserts an analytical expectation derived from the spec. The shared header `tests/synthetic/divide_iterations.h` replicates `DivideUnit::compute_iterations` (spec §4.6) for the scalar case, so the divide-bearing benches (`divide_chain_bench`, `panic_drain_test_bench`) compute operand-faithful `div_busy_cycles` expectations rather than assuming a fixed 32-cycle latency
- Python CTest gates: `timing_naming_lint` (cross-stage accessor naming + libclang `next_*`-cross-module rule) and `signal_diagram_ast_snapshot` (AST-driven module/edge extraction with the markdown cross-check)

The expected workflow for architectural changes is to add or update targeted Catch2 coverage near the affected component, then run the normal regression suite with:

```
ctest --test-dir build --output-on-failure
```
