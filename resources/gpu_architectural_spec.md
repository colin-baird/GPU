# GPU Accelerator — Architectural Specification

**Status:** Complete — all architectural questions resolved
**Revision:** 1.0
**Target:** Simulation + FPGA implementation
**Goal:** Quantized LLM inference (INT8×INT8 → INT32 accumulate)

---

## 1. Overview

A single streaming multiprocessor (SM) executing SIMT warps of 32 threads, using the **RV32IM** instruction set with two custom extensions — a packed INT8 dot-product accumulate (`VDOT8`) and a table-lookup instruction (`TLOOKUP`) for nonlinear-function approximation. The design is integer-only, targeting quantized neural network inference workloads. The architecture is modeled loosely on NVIDIA SM concepts but simplified for FPGA feasibility.

**Pipeline:** Fetch → Decode → Issue (Warp Scheduler) → Operand Collect → Dispatch → Execute → Writeback

---

## 2. ISA

### 2.1 Base ISA

- **RISC-V RV32IM** (32-bit integer base + multiply/divide extension), plus a minimal identity-CSR read subset of Zicsr (`CSRRS rd, csr, x0` for `warp_id` / `lane_id` / `num_warps` only — see §6.4).
- **Divide-by-zero** follows standard RV32M behavior: `DIV` / `DIVU` by zero return all-ones (`−1` signed, `2^32−1` unsigned); `REM` / `REMU` by zero return the dividend. No exception or panic is triggered. Software that needs to trap on zero divisors should check explicitly before dividing.
- **Signed-overflow corner.** The `INT32_MIN / -1` case follows RV32M: `DIV` returns `INT32_MIN`; `REM` returns 0.
- **`FENCE` note:** `FENCE` decodes to a recognized instruction and executes as a **NOP**. On a single-hart, in-order machine with no speculative reordering of memory accesses, there is nothing to fence, so the RV32I-compliant behavior is a no-op. Software may emit `FENCE` (e.g., from a stock compiler/runtime) without it being rejected, but it has no ordering effect in this machine model.
- **Alignment requirement (loads and stores).** Every per-lane load and store must be **naturally aligned**: a 4-byte `LW`/`SW` to a 4-byte-aligned address, a 2-byte `LH`/`LHU`/`SH` to a 2-byte-aligned address, and any 1-byte access. In particular, **no access may cross a 128-byte cache-line boundary** — the memory pipeline assumes each lane's access lies entirely within one line (§5.1). Misaligned accesses are **not supported**: the intended hardware behavior is to raise a **fault** (a precise alignment trap), but that fault path is **not yet defined or implemented**, so for now the result of a misaligned load or store is **undefined**. Software (and the compiler/runtime) must guarantee natural alignment. Note that the data-free functional model (§5.4) reads/writes its flat memory without an alignment check today, so a misaligned access may appear to "work" against the functional values while having no faithful representation in the timing model — do not rely on this.

### 2.2 Custom Extension: Packed INT8 Dot-Product Accumulate

Three custom instructions occupy the RISC-V `custom-0` opcode space (opcode `0001011`), split by `funct7` (all use `funct3 = 000`): the packed INT8 dot-product-accumulate `VDOT8`, and the two accumulator-move instructions `MOV_G2A` / `MOV_A2G` (§2.2.1). `VDOT8` accumulates into a dedicated **per-lane accumulator register file** (§7.1), *not* the GPRF — so it reads only `rs1`/`rs2` from the GPRF and never consumes a third GPRF read port.

**Encoding:** R-type format — `VDOT8 rd, rs1, rs2`

```
 31        25  24   20  19   15  14  12  11    7  6       0
┌───────────┬────────┬────────┬───────┬────────┬──────────┐
│  funct7   │  rs2   │  rs1   │funct3 │   rd   │  opcode  │
│  0000000  │ 5 bits │ 5 bits │  000  │ 5 bits │ 0001011  │
└───────────┴────────┴────────┴───────┴────────┴──────────┘
```

- `funct7 = 0000000`, `funct3 = 000`.
- The `rd` field is **reinterpreted** as an accumulator-file index: only its low 4 bits select one of the 16 accumulator registers (`acc_index = rd[3:0]`); bit 4 is reserved/ignored. `rd` does **not** name a GPRF register.

**Semantics:**
```
acc[rd[3:0]] ← acc[rd[3:0]] + sign_extend(rs1[7:0]   × rs2[7:0])
                            + sign_extend(rs1[15:8]  × rs2[15:8])
                            + sign_extend(rs1[23:16] × rs2[23:16])
                            + sign_extend(rs1[31:24] × rs2[31:24])
```

- Four **signed** INT8 × INT8 multiplies producing INT16 intermediates, summed, and accumulated into the 32-bit accumulator register `acc[rd[3:0]]`.
- `rs1`/`rs2` are read from the GPRF; the accumulator `acc[rd[3:0]]` is both read and written in the accumulator file. `VDOT8` writes **no** GPRF register.
- **Signed operands only.** Unsigned and mixed-sign variants are not included in Phase 1. Encoding space is available in `funct7`/`funct3` for future variants if needed.
- **Accumulate-only.** To compute a non-accumulated dot product, software first zeros the target accumulator with `MOV_G2A acc, x0` (§2.2.1) before issuing `VDOT8`; the result is read back into the GPRF with `MOV_A2G` when the dot product completes.
- **Overflow: wrapping.** The 32-bit accumulation wraps on overflow using standard two's complement arithmetic, consistent with RISC-V `MUL`/`ADD` behavior. No saturation or trapping. Software is responsible for managing accumulator range (e.g., periodically shifting or splitting long dot products).

**Overflow headroom analysis:** Each signed INT8 × INT8 product has magnitude at most 16,384 (−128 × −128). A single VDOT8 adds at most 4 × 16,384 = 65,536 to the accumulator. INT32 can hold ±2,147,483,647, so approximately 32,768 VDOT8 instructions can execute before overflow risk — corresponding to a dot product of length 131,072. Typical inference dot products (hidden dimensions of 256–4096) are well within range.

**Hardware mapping:**
- `VDOT8` executes on a **dedicated accumulator (`ACCUM`) execution unit** (§4.6), not the scalar multiply unit. On the target FPGA `VDOT8` and scalar `MUL` do not share DSP slices and write entirely separate register files, so they are modelled as separate, independently-dispatched units. The `ACCUM` unit is the **sole** fixed-latency writer of the accumulator file.
- The `ACCUM` unit's local dispatch controller recognizes `VDOT8` (via opcode + funct7 + funct3) and routes operands to packed INT8 multiply-accumulate logic in its own DSP resources.
- The accumulator read/write uses the dedicated accumulator file's own ports (§7.1), independent of the GPRF read/write ports.
- Pipeline latency for `VDOT8` is the same parameterizable `STAGES` depth as scalar `MUL` (the `ACCUM` unit reuses the multiply pipeline depth `STAGES`; a future `accum_pipeline_stages` knob could decouple them).
- DSP slice packing details (how many INT8 multiplies fit per physical DSP slice) are left as an FPGA-synthesis implementation detail and vary by FPGA family.
- **No accumulator forwarding (Phase 1).** A back-to-back `VDOT8` chain into the *same* accumulator index stalls on the accumulator scoreboard bit (§8) exactly as a dependent `MUL` chain stalls on its `rd` — the in-flight accumulator write must commit before the next read issues. Software hides this latency by interleaving **independent** accumulator indices (register tiling), which issue one per cycle. A future DSP-cascade forwarding path would collapse the same-accumulator chain to one-per-cycle; it is out of scope for Phase 1.

**Operand collection impact:**
- `VDOT8` reads exactly two GPRF operands (`rs1`, `rs2`); the accumulator comes from the separate accumulator file. It therefore completes operand collection in **1 cycle**, like every other 2-operand instruction (see §4.4).

#### 2.2.1 Accumulator Move Instructions

The accumulator file is bridged to and from the GPRF by two moves, also in `custom-0` (`funct3 = 000`), selected by `funct7`:

| Instr | `funct7` | Assembly | Semantics | GPRF reads | GPRF write | Accumulator |
|-------|----------|----------|-----------|-----------|-----------|-------------|
| `VDOT8`   | `0000000` | `VDOT8 rd, rs1, rs2`   | `acc[rd[3:0]] += dot8(rs1, rs2)` | `rs1`, `rs2` | — | reads+writes `acc[rd[3:0]]` |
| `MOV_G2A` | `0000001` | `MOV_G2A rd, rs1`      | `acc[rd[3:0]] ← gpr[rs1]`        | `rs1`        | — | writes `acc[rd[3:0]]` |
| `MOV_A2G` | `0000010` | `MOV_A2G rd, rs1`      | `gpr[rd] ← acc[rs1[3:0]]`        | —            | `rd` | reads `acc[rs1[3:0]]` |

- `MOV_G2A` executes on the **`ACCUM` unit** (§4.6) alongside `VDOT8` — it writes the accumulator file via the writeback arbiter's accumulator port (§4.7). Because it now rides the same single fixed-latency accumulator pipeline as `VDOT8`, its issue→writeback latency is the `ACCUM`/multiply depth (`STAGES`, default 3 → offset 5 with the front-pipeline transit), not the 3-cycle ALU offset it had when it executed on the ALU.
- `MOV_A2G` executes on the **ALU** unit (a per-lane copy) and writes the GPRF normally (`has_rd`, `writes_accum=false`) — it retires as an ordinary GPRF writeback, so it stays on the ALU.
- `MOV_G2A acc, x0` is the canonical accumulator zero-init.
- All other `custom-0` `funct7` values (and any `funct3 ≠ 000`) are **reserved** — earmarked for future accumulator operations such as direct accumulator↔shared-memory moves once shared memory lands. They currently decode as illegal.

### 2.3 Custom Extension: Table Lookup

A custom instruction, `TLOOKUP`, provides fast access to a dedicated lookup table BRAM for nonlinear function approximation, bypassing the data cache path entirely.

**Encoding:** I-type format in the RISC-V `custom-1` opcode space (opcode `0101011`) — `TLOOKUP rd, rs1, imm12`

**Semantics:**
```
table_addr ← rs1 + sign_extend(imm12)
rd ← lookup_table_bram[table_addr]
```

- `rs1` provides the table index (typically computed from the input value).
- `imm12` (12-bit signed immediate) provides the **base offset** selecting which function's sub-table to access (e.g., softmax entries start at offset 0, GELU at offset 256, SiLU at offset 512).
- The sum `rs1 + imm12` forms the BRAM read address. The 12-bit signed immediate spans a 4096-offset range; the actual addressable region is bounded by the lookup-table BRAM size (default 1024 entries; larger with parameterization).
- `rd` receives the 32-bit table entry.
- This is a standard **2-operand instruction** (rs1 + immediate → rd). 1 cycle in the operand collector.

**Hardware mapping:**
- `TLOOKUP` has a **dedicated functional unit** with its own local dispatch controller, independent from ALU, multiply, and LD/ST paths.
- The TLOOKUP unit contains a read port into the lookup table BRAM. It does not use the data cache or coalescing unit.
- **Latency:** Each BRAM read takes 2 cycles (cycle 1: address presented; cycle 2: data out), but reads are **pipelined** — a new read can be issued every cycle. The BRAM is **true dual-port**, so both ports are used for simultaneous reads, giving 2 lanes per cycle throughput. Total warp latency: **17 cycles** (ceil(32 lanes / 2 ports) = 16 issue cycles + 1 pipeline drain cycle for the last pair's results). The TLOOKUP unit asserts busy for the full duration.
- The TLOOKUP unit asserts a **busy signal** back to the global scheduler, like all other functional units.

**Lookup table BRAM:**
- **Size:** Parameterizable (default: 4 KB = 1024 × 32-bit entries).
- **Contents:** Host-loaded via DMA before kernel launch, alongside instruction BRAM loading. Different functions occupy different address ranges within the same BRAM.
- **Read-only at runtime.** A second BRAM port (write) is used only during host loading; it is idle during execution.
- **Typical partitioning (default 1024 entries):**

| Function   | Base offset | Entries | Description                        |
|------------|-------------|---------|------------------------------------|
| exp (softmax) | 0        | 256     | Exponential approximation          |
| GELU       | 256         | 256     | Gaussian error linear unit         |
| SiLU       | 512         | 256     | Sigmoid linear unit                |
| rsqrt      | 768         | 256     | Reciprocal square root (layer norm)|

**Software interpolation pattern:**
```
# Compute interpolated GELU(x):
# Assume r1 = table index (integer part), r2 = fractional part (fixed-point)
TLOOKUP  r3, r1, 256       # r3 = table[256 + index]     (GELU base offset)
ADDI     t0, r1, 1         # t0 = index + 1
TLOOKUP  r4, t0, 256       # r4 = table[256 + index + 1]
SUB      r5, r4, r3        # r5 = table[index+1] - table[index]
MUL      r5, r5, r2        # r5 = diff * frac
SRA      r5, r5, FRAC_BITS # fixed-point shift
ADD      r3, r3, r5        # r3 = interpolated result
```

### 2.4 Custom Extension: Shared Memory Access

Two custom instructions provide GPR-to/from-scratchpad word access for the per-SM shared-memory scratchpad (§5.7). They occupy the RISC-V `custom-2` and `custom-3` opcode spaces and reuse the standard load/store encodings so that the existing address-generation datapath (`rs1 + imm`) and immediate decoders carry them with no new field logic.

| Instr   | Opcode (custom)              | Format | `funct3`             | Semantics |
|---------|------------------------------|--------|----------------------|-----------|
| `SHLD`  | `0b1011011` (custom-2, 0x5B) | I-type | `0x2` (`FUNCT3_SHW`) | `rd ← shmem[rs1 + imm_i]` |
| `SHST`  | `0b1111011` (custom-3, 0x7B) | S-type | `0x2` (`FUNCT3_SHW`) | `shmem[rs1 + imm_s] ← rs2` |
| `SHLDA` | `0b1011011` (custom-2, 0x5B) | I-type | `0x3` (`FUNCT3_SHA`) | `acc[rd[3:0]] ← shmem[rs1 + imm_i]` |
| `SHSTA` | `0b1111011` (custom-3, 0x7B) | S-type | `0x3` (`FUNCT3_SHA`) | `shmem[rs1 + imm_s] ← acc[rs2[3:0]]` |

- **Word-only, 4-byte aligned.** The effective address `rs1 + imm` is a **byte address** (identical in form to a global `LW`/`SW`); the low two bits are masked at the scratchpad backend. Sub-word widths (`funct3 ∉ {0x2, 0x3}`) are **reserved** and decode as illegal.
- **GPR vs accumulator destination.** `SHLD`/`SHST` (`funct3 = 0x2`) move words between the scratchpad and the GPRF: `SHLD` writes `rd` in the GPRF, `SHST` reads `rs2` from the GPRF. `SHLDA`/`SHSTA` (`funct3 = 0x3`) move words between the scratchpad and the **accumulator file** (§7.1): `SHLDA` writes `acc[rd[3:0]]` (the low 4 bits of the `rd` field select the accumulator entry; no GPRF write), `SHSTA` reads `acc[rs2[3:0]]` for the store data (the low 4 bits of the `rs2` field select the accumulator entry — `rs2` is **not** a GPRF source). The accumulator variants let a tiled matmul stage VDOT8 partial sums straight to/from the scratchpad without a GPRF round-trip.
- **Addressing is ALWAYS a GPR.** For all four instructions the effective address is `rs1 + imm` from the GPRF — an accumulator is **never** an address operand. So `SHLDA` reads one GPRF source (`rs1`) and `SHSTA` likewise reads one GPRF source (`rs1`); the accumulator index rides the otherwise-unused `rd`/`rs2` field.
- **Per-SM scope.** A single scratchpad is shared by all resident warps on the SM (see §5.7); cross-warp race conditions are the program's responsibility (the same caveat that already applies to global memory in this single-SM design).
- **Synchronization.** The `BARRIER` instruction (§2.5) shares the `custom-2` opcode (`funct3 = 0x0`) and provides all-warp synchronization, so cross-warp producer/consumer patterns through the scratchpad no longer require a spin-poll or a kernel-level handoff. Races between warps that do **not** synchronize through `BARRIER` remain the program's responsibility.
- **Pipeline routing.** All four instructions target `ExecUnit::LDST` and share the address-generation stage with global `LW`/`SW`. After address generation the AGU routes the entry by trace flag to a SECOND decoupling FIFO (`shared_mem_fifo_`), distinct from the global `addr_gen_fifo_`. The two LDST FIFOs share the AGU's single in-flight slot (so a global and a shared op are never mid-address-generation simultaneously) and share the scheduler's `unit_busy_[LDST]` addr-gen-spacing countdown; the FIFO-occupancy gate is per-FIFO (all four shared instructions gate against the shared FIFO). For `SHLDA` the AGU carries the accumulator destination (`writes_accum` + `accum_index`) through the FIFO so the `SharedMemoryUnit` can present an accumulator-destined writeback; see §4.7 and §5.7.
- **Operand collection.** Standard 1–2-operand GPRF gather: `SHLD`/`SHLDA` read `rs1` (1 source); `SHST` reads `rs1` and `rs2` (2 sources); `SHSTA` reads only `rs1` (1 source — `rs2` is the accumulator index, not a GPRF read). 1 operand-collector cycle, identical to global `LW`/`SW`.
- **Hazard tracking.** `SHLDA` sets the accumulator pending bit at `accum_index` at issue (like VDOT8 / MOV_G2A), cleared when its writeback retires on the accumulator port. `SHSTA` reads an accumulator, so its `accum_index` is checked by the same accumulator RAW hazard as MOV_A2G. Neither reserves a writeback-bitmap slot (LDST target, variable latency).

---

### 2.5 Custom Extension: Barrier Synchronization

A single custom instruction provides an all-warp barrier — the `__syncthreads()` analog for this design. Because there is no concept of thread blocks (a single SM, no divergence handling), the barrier synchronizes **every resident warp on the SM**.

| Instr     | Opcode (custom)              | Format | `funct3`             | Semantics |
|-----------|------------------------------|--------|----------------------|-----------|
| `BARRIER` | `0b1011011` (custom-2, 0x5B) | I-type | `0x0` (`FUNCT3_BARRIER`) | All resident warps synchronize; no architectural effect |

- **Shares the `custom-2` opcode with `SHLD`**, dispatched by `funct3` (`0x2` → `SHLD`, `0x0` → `BARRIER`). This keeps "sync" in the same opcode space as the scratchpad it complements. The remaining `funct3` values stay reserved (illegal).
- **No operands, no result.** `rd`/`rs1`/`rs2`/`imm` are ignored; the instruction reads and writes no GPRF or accumulator register and touches no memory. It is a **functional no-op** (like `FENCE`) — the cross-warp ordering it provides is enforced entirely by the issue-stage gate (§4.9), not by any state change in the functional model.
- **Decode routing.** `BARRIER` decodes to `target_unit = SYSTEM`. Unlike `ECALL`/`EBREAK` it is **consumed at the issue stage** (§4.9) rather than flowing to operand collection — it engages no execution unit and reserves no writeback slot.
- **Memory ordering.** Because the functional model executes in issue order and the barrier gates issue, every pre-barrier `SHST` (across all warps) is executed before any post-barrier `SHLD`. No separate memory-fence drain is modelled: a simple synthesizable barrier blocks issue, and the scratchpad write has committed by the time the release broadcast lands.

---

## 3. Warp and Thread Configuration

| Parameter              | Value                  | Notes                                |
|------------------------|------------------------|--------------------------------------|
| Warp size              | 32 threads             | Fixed                                |
| Resident warps per SM  | 4–8 (target)           | Parameterizable; start with 4. The recommended operating range is 4–8, but the simulator's `num_warps` validator accepts the full `[1, MAX_WARPS]` range (`MAX_WARPS = 8`), so a single-warp config is legal for testing |
| Registers per thread   | 32 × 32-bit            | Matches RV32I register file          |
| Accumulator regs/thread | 16 × 32-bit           | Dedicated `VDOT8` accumulator file, separate from the GPRF (§7.1)            |
| Register file total    | 16–32 KB (logical)     | Scales with active warp count. The simulator always allocates the full `MAX_WARPS × 32 × 32 × 4 = 32 KB` flat array regardless of `num_warps`; only the active warps' banks are used |

---

## 4. Pipeline Organization

### 4.1 Instruction Memory

- **Preloaded BRAM**, read-only at runtime. The program is loaded by the host interface before kernel launch.
- **Single read port.** Only one fetch per cycle is needed (round-robin across warps).
- **Size:** Parameterizable (default 8 KB = 2048 RV32 instructions). Each instruction is 4 bytes.
- All warps execute the **same program** but each warp has its own independent program counter, so warps may be at different points in the program.
- A second BRAM port (write) is used only during program loading from the host; it is idle during execution.

### 4.2 Frontend: Fetch and Decode

Fetch and decode are **two separate pipelined stages**. In steady state, the pipeline delivers one decoded instruction per cycle (fetch of warp N overlaps with decode of warp N−1).

**Fetch stage:**
- A **round-robin pointer** cycles through warps: W0, W1, W2, W3, W0, ...
- Each cycle, the fetch unit starts at the current pointer position and **scans forward** through warps (in round-robin order) to find the first eligible warp — one that is active and whose instruction buffer has space for the new fetch even after every upstream in-flight push targeting that warp commits. Two slots may already hold an instruction destined for warp W: the **decode pending entry** (which pushes at end of this cycle) and the **fetch→decode register** (`fetch.current_output`, which decode will pull next cycle and push the cycle after). Concretely, the gate computes `inflight_to_W = (decode_pending == W ? 1 : 0) + (current_output.warp == W ? 1 : 0)` and treats W as ineligible when `buf.size() + inflight_to_W + 1 > capacity`. Counting the fetch register is required: without it, fetch can pick the same warp two cycles in a row, the second push fails on commit, decode goes pending, and the fetch→decode handshake backpressures every cycle until the warp drains — producing head-of-line stalls that are misattributed as "frontend" idle even though the underlying cause is a backend-busy warp. If an eligible warp is found, the fetch unit reads the instruction BRAM at that warp's PC. If no eligible warp is found in the scan, no fetch occurs that cycle.
- The round-robin pointer always advances to `(original_position + 1) % num_warps` regardless of which warp (if any) was fetched. This ensures fairness: the scan starting point rotates uniformly even when some warps are skipped.
- **Static branch prediction:** after each successful fetch, the frontend predicts the warp's next PC using a fixed policy:
  - backward conditional branches: **taken**
  - forward conditional branches: **not taken**
  - `JAL`: **taken** to `PC + imm`
  - `JALR`: **predicted as fall-through to `PC + 4`** (register-indirect target is unknown at fetch time; always mispredicted, resolved at execute with full refill penalty)
- Each warp maintains its own **program counter (PC)**, updated by the fetch unit after each successful fetch to either the predicted target or `PC + 4`.

**Decode stage:**
- Takes the raw instruction word from the fetch stage output register and decodes it (opcode, register indices, immediate, functional unit target, operand count).
- The decoded instruction is placed into the **per-warp instruction buffer** of the warp it belongs to.
- **Panic detection:** if the decoded instruction is EBREAK, the decode stage triggers the panic sequence (§4.8) instead of placing the instruction into the buffer.

**Per-warp instruction buffer:**
- **Depth:** Parameterizable (default: 3 entries). Implemented as a small FIFO per warp.
- With 4 warps and strict round-robin, each warp receives a new decoded instruction every 4 cycles (assuming no skips). A depth of 3 provides more tolerance for fetch stalls and branch shadow periods, keeping the warp scheduler fed even when the frontend experiences transient disruptions.
- The warp scheduler (§4.3) consumes from the head of this FIFO.

**Decode backpressure:** If the decode stage holds a decoded instruction that cannot be pushed to its target warp's instruction buffer (buffer full), the fetch stage is **stalled** — no new instruction is fetched and no warp PC is updated until the decode stage commits the pending instruction. This prevents instruction loss from unconsumed fetch outputs being overwritten. During a decode stall, the fetch round-robin pointer still advances per the standard rule. Backpressure stalls count toward `fetch_skip_count` statistics.

**EBREAK and decode backpressure:** When the decode stage has a pending instruction stalled on a full warp buffer, EBREAK detection is deferred until the pending instruction commits and frees the decode stage. The stalled instruction takes priority because it was fetched first and must not be lost. The EBREAK instruction remains in the fetch output register and will be decoded once the stall clears.

**Branch handling:**
- Branches, `JAL`, and `JALR` are resolved in the execute stage — specifically inside the **ALU unit's** `evaluate()`. The ALU owns branch resolution: it scores the prediction, updates the branch predictor, and drives the redirect. There is no privileged inline branch-resolution block in the timing-model `tick()`.
- If the predicted next PC matches the actual next PC, execution continues with no frontend recovery penalty; the ALU clears the warp's branch-shadow bit.
- On a misprediction:
  1. The ALU asserts a **combinational-backward** redirect signal (`RedirectRequest{valid, warp_id, target_pc}`) during the same `evaluate()` in which the branch resolves. The redirect is a transient backward control signal — it has no registered slot and no cycle of handoff latency. The execution units evaluate before the frontend, so fetch and decode read the redirect the **same cycle** it is asserted.
  2. The warp's `branch_in_flight` bit stays set through the cycle the redirect is applied, preventing the scheduler from issuing wrong-path shadow instructions during the recovery window.
  3. In that same cycle, the fetch stage applies the redirect in its `evaluate()`: the warp's instruction buffer is **flushed** (all entries invalidated), the warp's PC is updated to the **actual next PC** (branch target for taken control flow, `PC + 4` for fall-through), the in-flight fetch register is invalidated, and the `branch_in_flight` bit is cleared. The decode stage simultaneously drops any pending decode for the warp.
  4. Fetching for that warp resumes at the new PC on the next round-robin slot.
- Because branch resolution is combinational (the resolution datapath is not clock-enabled), a branch held at the ALU's resolve stage by a multi-cycle writeback stall (§4.7) re-runs `evaluate()` each frozen cycle. The dedup of once-per-branch side-effects (predictor update, shadow-bit clear, misprediction-counter increments, redirect assertion) is performed at the consumer side via a REGISTERED signal: the writeback arbiter exposes `current_was_stalled_last_cycle()` (a `Reg<bool>` updated by the arbiter's ungated commit), and the ALU's `evaluate()` skips side-effects iff that signal is asserted — which exactly identifies a repeat-evaluation, since stalls gate the scheduler's and operand-collector's commits and therefore hold opcoll's hand-off unchanged across the frozen cycle. Side-effects fire exactly once per branch even across a stall. The frontend, which is not frozen by the writeback stall, applies the flush on the first (non-repeat) cycle.
- The mispredict-recovery penalty: the warp has an empty buffer until fetch and decode deliver new instructions — the refill latency (minimum 2 cycles for the first instruction, plus round-robin wait). Other warps continue executing during this time, hiding the penalty in workloads with sufficient warp parallelism. This matches real synchronous-logic mispredict recovery in mainstream CPU pipelines, where the branch-resolution stage drives a combinational redirect into the front-end flush logic.

**Steady-state timing (4 warps):**
```
Cycle:   1     2     3     4     5     6     7     8     9
Fetch:   W0    W1    W2    W3    W0    W1    W2    W3    W0
Decode:  --    W0    W1    W2    W3    W0    W1    W2    W3
Buffer:        W0←   W1←   W2←   W3←   W0←   W1←   W2←   W3←
```

### 4.3 Warp Scheduler (Issue Stage)

- **Policy:** Loose round-robin (scan-from-pointer).
- A round-robin pointer increments by 1 each cycle. The scheduler scans from the pointer position through the warp vector to find the **first eligible** warp. The issued warp may differ from the pointer position — this is the "loose" aspect.
- **Eligibility:** `buffer_not_empty AND no_branch_in_flight AND scoreboard_clear AND no_issue_hazard`, where `no_issue_hazard` is evaluated entirely from the scheduler's own issue bookkeeping (see below) — the scheduler does **not** poll the operand collector or execution units for ready signals.
- **Issue bookkeeping (replaces availability polling).** The scheduler predicts unit and writeback-port availability from its own *issue history* rather than reading downstream `busy` signals. This makes the issue→execute path a clean set of REGISTERED forward edges (the scheduler never combinationally reads a downstream consumer). The bookkeeping has four parts:
  - **Per-unit structural-hazard countdown** (`unit_busy_[]`). When an op is issued to a unit, the scheduler arms an iteration-latency countdown for that unit; issue to that unit is blocked while the countdown is non-zero. The countdown decrements once per non-frozen cycle. The fully-pipelined `ALU` and `MULTIPLY` have iteration latency 0 and have **no input-side structural gate** — they are limited only by the writeback bitmap. `TLOOKUP` (17) carries a compile-time latency: its single busy slot a second `accept()` would clobber. `LDST` uses this countdown for the runtime addr-gen latency `ceil(WARP_SIZE / num_ldst_units)`: its address-generation stage holds exactly one op and `LdStUnit::accept()` overwrites it unconditionally, so consecutive LDST issues must be spaced. `DIVIDE` has a **data-dependent compute latency** (its radix-2 early-out resolves on the dividend's leading-zero count), so its **compute** slot is **not** gated by a compile-time 32-cycle countdown. Instead the scheduler gates DIV **compute** issue on the divide unit's backward busy signal (`DivideUnit::current_busy()`, which now reflects **compute occupancy only** — a result buffered in the completion FIFO does not make the unit busy, §4.6), arming the `unit_busy_[DIVIDE]` slot only with a small issue→accept **travel window** (the ~3 registered edges scheduler→opcoll→unit during which the unit's busy bit is not yet observable); once the window elapses the busy signal takes over. The DIVIDE **writeback** hazard is handled separately by the binding writeback bitmap below: a divide reserves its worst-case slot at `issue + 34` exactly like a fixed-latency unit, so it never collides with a fixed writeback.
  - **Binding writeback-slot bitmap** (`writeback_bitmap_`). A circular array modelling the reserved-slot writeback schedule. Each occupied entry marks a near-future cycle on which a writeback is already promised. When an op that writes back via a reserved slot is issued — a fixed-latency unit **or a divide** (which reserves its worst-case slot at `bitmap_head_ + 34`, §4.6) — the scheduler reserves the bitmap entry at `bitmap_head_ + issue_to_writeback_offset`; the issue gate refuses any such op whose predicted writeback cycle is already claimed. This is **binding** — it is enforced at issue and is the reason fixed-vs-fixed (and fixed-vs-due-divide) writeback contention cannot occur (§4.7). `bitmap_head_` advances one slot per non-frozen cycle. The bitmap holds **reserved-slot reservations** (the fixed units and divide); LDST loads retire variably via the gather buffer and reserve nothing. The writeback arbiter does not consult the bitmap directly (it observes each source's `current_has_result()` / `current_writeback_due()`). The bitmap is **frozen** on a writeback-stall cycle (see §4.7) — `bitmap_head_` does not advance. Because the divide's reservation at `34` is the largest offset, it sets the circular bitmap length (1 + 34 = 35).
  - **LDST FIFO-occupancy accounting.** The scheduler tracks a monotonic count of ops ever issued to LDST (`ldst_issued_total_`); the count in transit but not yet in the LdSt addr-gen FIFO is the difference between that and the FIFO's committed push counter. Adding the current FIFO depth gives the exact future FIFO occupancy, and the scheduler blocks an LDST issue that would overflow the FIFO. This is event-driven scheduler-side accounting — it does not poll the FIFO for a "full" signal.
  - **No accumulator writeback-slot bitmap.** Accumulator-writing ops — `VDOT8` and `MOV_G2A` — all execute on the single fixed-latency `ACCUM` unit (§4.6), which retires on the **separate accumulator writeback port** (§4.7). Because the `ACCUM` unit is fully pipelined (single latency) and the scheduler issues at most one op per cycle, two accumulator-destined results can never collide at that port — so no writeback-slot bitmap is needed to deconflict them, and an accumulator-writing op reserves **no** bitmap slot at issue (its `issue_to_writeback_offset` is 0). Ordering of accumulator reads/writes is still enforced by the accumulator scoreboard (RAW/WAW pending bit, §8). This replaces the earlier parallel accumulator bitmap, which existed only to deconflict `VDOT8` (then on MULTIPLY) against `MOV_G2A` (then on ALU) — now one unit.
  - The operand collector is now a uniform single-cycle gather for every instruction (`VDOT8` reads its accumulator from the dedicated accumulator file, not a third GPRF port), so it imposes **no** per-issue cooldown. With a single-slot operand collector and at most one issue per cycle, the slot is always free for the next issue.
- **Branch shadow stall:** When the scheduler issues a branch, JAL, or JALR instruction, it sets a per-warp `branch_in_flight` bit (maintained as REGISTERED state in `BranchShadowTracker`, written to `next_` at issue and read from `current_` at scheduler eligibility). While set, the warp is ineligible for scheduling — this prevents shadow instructions (fetched speculatively after an unresolved branch) from being issued and executing in the functional model. The bit is cleared when the branch resolves in the ALU (§4.2 Branch handling): immediately on a correctly-predicted branch (no shadow path to flush), or deferred by one cycle on a misprediction (cleared by `FetchStage::evaluate()` when it applies the redirect-flush, so the scheduler keeps observing `branch_in_flight=true` through the cycle the redirect propagates).
- **Scoreboard check at issue covers source operands (RAW) and the destination register (WAW), for both the GPRF and the accumulator file.** For standard 2-operand instructions, rs1 and rs2 must not be pending. In addition, the destination register `rd` of any GPRF-writing instruction must not have an in-flight write: because execution-unit latencies are asymmetric (§4.6), issuing a second writer to `rd` while the first is still outstanding could let the two writes retire out of program order. The scheduler holds the warp ineligible until the earlier write commits and the scoreboard clears. The accumulator file has a **parallel** pending array (§8): any instruction that reads or writes an accumulator (`VDOT8`, `MOV_G2A`, `MOV_A2G`) is ineligible while that accumulator index is pending — one bit covers `VDOT8` RAW+WAW, `MOV_G2A` WAW, and `MOV_A2G` RAW. The two pending arrays are independent, so an accumulator dependency never stalls an unrelated GPRF reader and vice versa.
- If no warp is eligible, no instruction issues that cycle.
- The RR pointer always advances to `(original_position + 1) % num_warps` regardless of which warp (if any) actually issued. This ensures fairness: the scan starting point rotates uniformly. Both fetch and scheduler use the same pointer-advance rule.
- **Writeback-stall freeze.** When the writeback arbiter asserts the writeback stall (§4.7), the scheduler's `evaluate()` early-returns: it issues nothing this cycle and advances no issue bookkeeping (the bitmap head, the writeback bitmap, the unit countdowns, the LDST counters all hold). The already-issued instruction it holds in its output register is retained. This freezes the modelled issue stage in lockstep with the rest of the pipeline so the cycle re-evaluates identically once the stall clears. The stall is asserted both for a GPRF-port preemption (a load over a due writeback) **and** for an accumulator-port preemption (a `SHLDA` result over the `AccumUnit`, §4.7) — the latter rides the same global freeze rather than a separate lane-local stall, which is what keeps the op already sitting in the scheduler's output register (waiting for the then-frozen operand collector to consume it) from being dropped.
- **Implementation:** Combinational priority scan over 4–8 eligible bits with rotating base, plus the small issue-bookkeeping arrays above. Trivial at this width.

### 4.4 Operand Collection Stage

A pipeline stage between issue and functional unit dispatch. It reads source operands from the register file and assembles a complete operand set before handing off to the target dispatch controller.

- **Single slot:** the operand collector holds one warp's instruction at a time. While occupied, the warp scheduler cannot issue another instruction. Because every gather now completes in a single cycle, the slot is free for the next issue every cycle and the scheduler imposes no operand-collector cooldown (§4.3).
- **Uniform single-cycle gather.** Every instruction reads at most two GPRF operands and completes operand collection in **1 cycle**:
  - **2-operand instructions** (ALU, MUL, DIV, loads, stores, branches): read rs1 and rs2 simultaneously using the register file's two read ports.
  - **`VDOT8`** reads rs1 and rs2 from the GPRF in the same single cycle; its accumulator operand is read from the **separate accumulator register file** (§7.1) on that file's own read port, so it needs no third GPRF read and no second gather cycle. `VDOT8` therefore costs **1 cycle**, identical to a plain `MUL`.
  - **0- and 1-operand instructions** (ECALL, EBREAK, CSR reads, LUI, AUIPC, `MOV_G2A`, `MOV_A2G`): complete in **1 cycle**.
- After collection completes, the full operand set (warp tag + decoded instruction + operand values) is handed to the target functional unit's dispatch controller, and the operand collector becomes free.
- **Stores** read rs1 (base address) and rs2 (store data) — 2 register reads, 1 cycle. The offset is an immediate from the instruction word, not a register read.

### 4.5 Functional Unit Dispatch

- Each functional unit group (ALU, multiply, ACCUM, divide, LD/ST, TLOOKUP) has its **own local dispatch controller**.
- The operand collector hands off (warp tag + decoded instruction + operand values) to the target unit's dispatch controller.
- The local dispatch controller drains 32 threads through its execution units over multiple cycles and asserts a **busy signal** back to the global scheduler.
- This enables overlapped execution: e.g., one warp draining through ALU while another warp's lookup dispatches to TLOOKUP simultaneously.

### 4.6 Execution Units

All units use a **valid-in / valid-out interface**. Warp tag and destination register ID travel alongside data through the pipeline.

| Unit            | Behavior                                                        | Latency                     |
|-----------------|-----------------------------------------------------------------|-----------------------------|
| ALU             | Add, subtract, shift, bitwise logic; also `MOV_A2G` (acc→GPR copy, ordinary GPRF writeback) | 1 cycle                     |
| Multiply        | Pipelined scalar `MUL`/`MULH*`; accepts new op every cycle. GPRF-only (no longer hosts `VDOT8`) | Parameterizable (`STAGES`, default: 3) |
| ACCUM           | Pipelined packed INT8 multiply-accumulate (`VDOT8`) and the GPR→accumulator move (`MOV_G2A`); the **sole** fixed-latency writer of the accumulator file (§7.1), retiring on the separate accumulator writeback port (§4.7); accepts a new op every cycle; reserves no GPRF writeback-bitmap slot | Parameterizable (reuses `STAGES`, default: 3) |
| Divide          | Iterative (radix-2) with **early-out**; **decoupled compute/writeback** — compute frees early, but the result reserves a worst-case writeback slot at `issue + 34` and drains opportunistically (never preempts a fixed unit); follows stock RV32M div-by-zero behavior (DIV/0 → −1, REM/0 → dividend) | Per-warp compute = `clamp(max over lanes of (msb(\|dividend\|) + 1), 1, 32)` (divisor-independent); writeback at-or-before `issue + 34` |
| LD/ST           | Address generation only; decoupled from cache via FIFO          | Variable (see §5)           |
| TLOOKUP         | Pipelined dual-port BRAM read; bypasses data cache              | 17 cycles (2 lanes/cycle pipelined) |

**Divide early-out.** The radix-2 divider models a standard sequential (restoring / non-restoring) FSM that starts at the dividend's most-significant set bit and emits one quotient bit per cycle down to bit 0 — so it resolves early when the dividend has leading zeros, before the worst-case 32 iterations. For each of the 32 (always-active — there is no divergence) lanes, the iteration count is `msb(|dividend|) + 1` (the number of significant dividend bits), where `msb(x)` is the 0-based index of the most-significant set bit. This count is **divisor-independent**: a leading-zero-skip FSM scans the dividend and does not inspect the divisor. Signed ops (DIV/REM) use the dividend magnitude; unsigned ops (DIVU/REMU) use the raw value. Edge cases: a zero dividend takes 1; `|INT_MIN|` and any 32-significant-bit dividend take the full 32. Division by zero is **not** special-cased in the latency model — the FSM iterates over the dividend regardless, and the architectural RV32M result (`−1` / dividend) is produced by the functional model, not by this timing count. The per-warp **compute** count is the max iteration count across the 32 lanes, clamped to `[1, 32]`. The iteration-count policy is computed in the timing model when the divide unit accepts the warp; the functional model only forwards the raw per-lane dividend.

**Decoupled compute and writeback.** The divide early-out frees the single compute slot sooner (higher divide *throughput*), but the divide does **not** preempt the writeback port. Instead, every divide reserves a **worst-case writeback slot at issue** — at `issue + kIssueToWritebackOffset[DIVIDE]` (= `issue + 34`), exactly as a fixed-latency unit does — so a divide can never collide with a fixed-latency writeback. When compute finishes (which may be far earlier than the reserved slot), the result lands in an in-unit **completion FIFO**. The writeback arbiter (§4.7) drains the FIFO front **opportunistically** into any otherwise-idle writeback cycle — preserving the early-exit latency benefit whenever the port has slack — and **guaranteed** at the reserved slot otherwise. So the divide's writeback cycle is bounded above by `issue + 34` (matching the original fixed-latency design's exact writeback cycle in the worst case) and may be earlier; it is the **only** writeback source whose actual drain cycle is decoupled from a single fixed offset.

- **Compute-only busy.** The unit's backward busy signal (`DivideUnit::current_busy()`, the compute-hazard gate read by the scheduler, §4.3) reflects **compute occupancy only** — a result waiting in the completion FIFO does **not** make the unit busy. The FIFO is bounded and never blocks a new accept, so a second divide may enter the freed compute slot while an earlier result still waits for its reserved writeback slot.
- **Completion-FIFO depth bound (load-proof).** The FIFO never exceeds the issue→writeback horizon `L = kIssueToWritebackOffset[DIVIDE] = 34`, so a fixed depth of 34 can never overflow and the scheduler does **not** gate issue on FIFO occupancy. Proof (in *logical time* = cycles the pipeline is not writeback-stall-frozen): the scheduler issues ≤ 1 op / logical cycle and the unit is single-slot, so ≤ 1 divide pushes / logical cycle; each divide reserves a distinct slot at `issue + 34` and divides issue in order, so reserved deadlines are monotonic and ≤ 1 / logical cycle; an entry is buffered iff `finish ≤ now < reserved_slot`, i.e. its issue cycle is in `(now − 34, now − 3]` — at most **31** distinct issue cycles, hence **≤ 31 entries**. A writeback-stall freeze adds no entries (no issue) and loses no slots (the bitmap head is frozen), so the bound survives load preemption. Depth 34 = 31 + margin is a hard bound.

### 4.7 Writeback

**Parallel bank writes:** The register file has 32 independent banks (one per thread lane), each with its own write port. Since all threads in a warp map to distinct banks, an entire warp's results (32 × 32-bit values) can be written to the register file **in a single cycle** — all 32 banks are written simultaneously.

**Two independent writeback ports.** The arbiter drives two physically separate writeback ports each cycle, concurrently:
- The **GPRF port** — the single-winner priority lattice below (load > reserved fixed writeback > opportunistic divide drain). Clears the GPRF scoreboard bit on commit.
- The **accumulator port** — the writeback-arbiter bypass. Accumulator-destined results retire here instead of the GPRF port, clearing the **accumulator** scoreboard bit (§8) at the result's accumulator index. Because the two ports are independent, a GPRF writeback and an accumulator writeback retire in the **same** cycle — this is the bypass that keeps `VDOT8` accumulation off the contended GPRF port. The accumulator port is a **two-source lattice** with two contenders:
  - **`SHLDA`** — an accumulator-destined shared-memory load (the `SharedMemoryUnit`, §5.7), the higher-priority source. It is exempt from the writeback-stall freeze and drains via its loser-holds release wire.
  - **`AccumUnit`** — the single fixed-latency accumulator writer (`VDOT8`, `MOV_G2A`; §4.6), the lower-priority source. It honors the global writeback stall exactly like the fixed-latency GPRF units.

  When **only** the `AccumUnit` presents (the common case), it drains and the port needs no arbitration. When a `SHLDA` accumulator result and the `AccumUnit`'s result present on the **same** cycle, the `SHLDA` wins and the `AccumUnit` is preempted — the arbiter asserts the global writeback stall described below (`accum_writeback_preempted_cycles++`). The accumulator port is also frozen by that same writeback stall so a stall-held accumulator result drains exactly once.

**Accumulator-port preemption asserts the global writeback stall.** A `SHLDA` accumulator result retires on the accumulator port from the `SharedMemoryUnit` and takes precedence over the `AccumUnit`. When both present the same cycle the arbiter asserts the **global** `writeback_stall` (the same signal a GPRF-port load-vs-fixed preemption raises), so the **whole front end freezes uniformly for one cycle** rather than just the accumulator lane:

1. **`AccumUnit`** — its `commit()` gate is `if (writeback_stall) return;` (identical to every other fixed-latency unit). On the stall it freezes (pipeline + result buffer held; `consume_result()` is a pure read, so the held result re-presents next cycle with no release wire). The arbiter's accumulator drain gates on `!writeback_stall`, so a stall-held `AccumUnit` result is never drained twice.
2. **Operand collector** — freezes on the global stall like every other issue/execute stage (it holds whatever op it is presenting, including a held `ACCUM` op).
3. **Warp scheduler** — early-returns on the global stall, holding the op already in its output register so the (frozen) operand collector can consume it once the stall clears. **GPRF reserved-slot deconfliction:** because the freeze is uniform — `bitmap_head_` halts in lockstep with the units — a fixed/divide GPRF writeback coinciding with an accumulator-port preemption is **held**, not consumed-then-frozen: the arbiter's GPRF reserved-slot drains gate on `!writeback_stall`. (The LDST GPRF winner stays exempt and still retires, so a global load and a `SHLDA` can both drain on an accum-preemption cycle.)

This is why the accumulator-port preemption reuses the global freeze instead of a lane-local stall: a lane-local stall that left the scheduler running would clear the scheduler's output register while the frozen operand collector could not consume the op it held — dropping the instruction and wedging its scoreboard bit. Because the `SharedMemoryUnit` is single-in-flight, a `SHLDA` accumulator result is produced at most once per `bram_latency + bank_conflict_degree` (≥ 2) cycles, so the `AccumUnit` is preempted at most one cycle at a time and always gets a free cycle to drain — no completion FIFO or issue throttle is needed.

**Per-unit writeback buffer:** Each fixed-latency execution unit (ALU, multiply, ACCUM, TLOOKUP) has a **single-entry buffer** that holds one complete warp result (32 values + warp tag + destination register ID). The dispatch controller collects results as threads exit the execution unit; once all 32 threads have completed, the buffer is marked valid. The divide unit instead uses a small **completion FIFO** (§4.6): its compute frees early, but the result waits for a reserved writeback slot, so several early-finished results may buffer at once (depth-34 bound, §4.6). Variable-latency loads retire through a separate **per-warp gather buffer file** (§5.2.1) rather than a single-entry per-unit buffer — the MSHR fill path may have multiple outstanding loads (one per warp) assembling in parallel, so the gather buffer holds `num_warps` buffer slots.

**`x0`-destined ops occupy no writeback port.** An op whose architectural destination is `x0` writes nothing — the write is silently discarded (§8) — and the scheduler reserves **no** writeback-bitmap slot for it at issue (the bitmap is armed only when `has_rd && rd != 0`, §4.3). To keep the producing unit consistent with that reservation, the unit suppresses the result it would otherwise present to the arbiter: a fixed-latency unit (ALU, multiply, TLOOKUP) leaves its single-entry buffer **invalid**, and the divide unit enqueues **nothing** into its completion FIFO when compute finishes. The op still occupies its execution resource for the normal latency (it consumed a pipeline stage / a divide compute slot), but it presents no writeback and so cannot collide with a genuine bitmap-scheduled writeback at the port — preserving the "at most one *due* writeback per cycle" invariant below. A **load** to `x0` is handled at its retirement point rather than at issue (it reserves no bitmap slot — loads are variable-latency): the load executes in full — it claims a gather buffer, accesses the cache/memory, and assembles all 32 lanes — but when its gather buffer completes it is **dropped** rather than presented to the writeback arbiter (§5.2.1), so it occupies no writeback-port cycle. (Accumulator-destined ops — `VDOT8`, `MOV_G2A` on the `ACCUM` unit — are unaffected: they carry no GPRF `rd`, retire on the separate accumulator port, and reserve no bitmap slot, §4.3/§4.7.)

**Writeback arbiter:** the per-cycle priority lattice is:

1. **Gather-buffer load** (the load gather buffer file, §5.2.1; the memory-system load source that internally serves all resident warps) — top priority. A memory-system load is on the critical path of every dependent instruction and is the only writeback source whose latency is set by external memory, so it retires first.
2. **Shared-memory completion** (the `SharedMemoryUnit`, §5.7) — second priority. Preempts a ready fixed/divide writeback exactly as the gather buffer does. A shared-memory completion's only contention source is a same-cycle gather-buffer retirement; it drains on the first cycle without memory-system contention.
3. **Reserved fixed writeback** — the (at most one, by the binding bitmap) ready fixed-latency unit, where "ready fixed writeback" **includes a divide whose reserved slot is this cycle** (a *due* divide counts as a reserved fixed writeback). Drains the divide's completion-FIFO front when the due divide wins.
4. **Opportunistic divide drain** — if the port is otherwise idle (no LDST-typed source, no due fixed/divide writeback) and the divide completion FIFO is non-empty, its **front** (oldest = earliest reserved deadline) drains *early*. This is the early-exit latency win: the divide's actual writeback can land well before its reserved slot whenever the port has slack.
5. Otherwise the port is idle.

- A reserved-slot source not selected holds until the next cycle; a merely-buffered (not-yet-due) divide simply stays in its FIFO. A shared-memory completion that loses to a gather-buffer retirement holds its result via the **loser-holds mechanic** — `consume_result()` is a pure read on both LDST-typed sources, so re-presenting next cycle is sound — and retires on the first subsequent cycle without gather-buffer contention.
- **Fixed-vs-fixed (and fixed-vs-due-divide) contention cannot occur.** The scheduler's binding writeback bitmap (§4.3) reserves a writeback slot at issue for every fixed-latency op **and for every divide** (the divide reserves its worst-case slot at `issue + 34`), and refuses any second op that would land on the same cycle. So at most one *due* writeback — a fixed unit **or** a due divide — presents on any cycle; the arbiter asserts this as a hardware invariant.
- **Combinational-backward writeback stall.** When **either** LDST-typed source (the gather buffer or the shared-memory completion) takes the port while a **due** reserved-slot writeback (a ready fixed unit, or a divide whose reserved slot is this cycle) must hold, the arbiter asserts a combinational-backward **writeback stall** signal for that cycle. The stall freezes the issue/execute path — the six canonical execution units (`ALU`/`MULTIPLY`/`ACCUM`/`DIVIDE`/`TLOOKUP`/`LDST`), the operand collector, and the warp scheduler all hold their state (the units and operand collector skip their register flip; the scheduler early-returns and skips its flip, including freezing the writeback bitmap). The `ACCUM` unit honors this global stall exactly like the fixed-latency units (it skips its `commit()` flip), so a stall-held accumulator result is retained and re-presents on the next non-stalled cycle. The held loser's result is retained by the frozen flip; the next cycle re-evaluates identically and the now-uncontested due writeback wins the port. **The divide no longer preempts a fixed unit** (it buffers in its completion FIFO instead), so an LDST-over-due-writeback collision is the *only* writeback-stall source; a merely-buffered, not-due divide is never a loser and triggers no stall. There is no winner-exemption among the frozen units: the divide is never consumed while a stall is asserted (it wins only in the no-loser due/opportunistic tiers, and is the held loser when an LDST source preempts it). The arbiter is sequenced first in the cycle so the stall is visible same-cycle to every consumer.
- **Shared-memory unit is exempt from the writeback-stall freeze.** Unlike the canonical five units, the `SharedMemoryUnit` does **not** gate its `commit()` on `writeback_stall_`. Its internal advancement — the bank-conflict drain countdown, idle FIFO pops on `shared_mem_fifo_`, and x0-drop accounting — proceeds every cycle, since the BRAM read pipeline is independent of the writeback port. The unit's only hold mechanism is the **loser-holds mechanic** against the gather buffer: when the arbiter selects the gather buffer as the LDST winner, it never calls `consume_result()` on the shared-memory unit, so the unit's `next_release_` wire stays de-asserted, its `commit()` skips the release block, and `result_buffer_` re-presents next cycle. This narrows the shared-memory unit's hold sensitivity to "a memory-system load is retiring this cycle" — the only contention source spec-§5.7 promises it must worry about.
- LDST-vs-LDST contention (gather + shared both presenting the same cycle) does **not** assert the writeback stall — the loser-holds mechanic absorbs the conflict without freezing the rest of the pipeline.

**Issue-to-writeback latency.** The issue/execute path is fully synchronous: every forward edge on the `scheduler → operand collector → execution unit → writeback arbiter` path is a registered (one-cycle) edge. The number of cycles from a fixed-latency op's issue to the cycle the writeback arbiter consumes its result is:

| Unit       | Issue → arbiter-consume offset (cycles) |
|------------|-----------------------------------------|
| ALU        | 3                                       |
| Multiply   | `multiply_pipeline_stages` + 2 (default `STAGES`=3 → 5) |
| ACCUM      | `multiply_pipeline_stages` + 2 (default `STAGES`=3 → 5), retiring on the **accumulator** port; reserves **no** GPRF writeback-bitmap slot (its bitmap offset is 0) |
| Divide     | `DIVIDE_MAX_ITERATIONS` + 2 (= 34) — the **reserved** (worst-case) slot; the actual drain may be earlier (opportunistic, §4.6/§4.7) |
| TLOOKUP    | `TLOOKUP_LATENCY` + 2 (= 19)             |

The constant `+2`/`+3` term is the sum of the three registered forward edges on the issue/execute path (operand-collector latency contributes the rest). `VDOT8` and `MOV_G2A` run on the `ACCUM` unit; they gather in a single operand-collector cycle like every other op (the accumulator comes from the separate accumulator file), so their pipeline latency is the same `STAGES`+2 as `Multiply`, but they retire on the **accumulator** port and reserve **no** GPRF writeback-bitmap slot — the single-latency `ACCUM` unit and one-issue-per-cycle scheduler make an accumulator-port collision impossible. The GPRF offsets are correctness-critical: they are the exact values the scheduler's writeback bitmap reserves against, and the writeback arbiter asserts at runtime that at most one *due* GPRF writeback (a fixed unit or a due divide) presents per cycle. The bitmap is sized from the configured offsets — the Divide reservation at `34` is the largest, so it sets the circular bitmap length (1 + 34 = 35) — and changing `multiply_pipeline_stages` changes the Multiply reservation distance. The divide's reserved offset bounds its writeback *no later than* `issue + 34`; the actual drain is decoupled and may be earlier (§4.6). (LDST loads still retire variably through the gather buffer, and the `ACCUM` unit retires on the accumulator port; neither reserves a GPRF bitmap slot.)

**Scoreboard interaction:** The scoreboard uses **double-buffered state**. When the writeback arbiter selects a unit, the scoreboard's pending flag for the destination register is cleared in the "next" buffer. At the end of the cycle, the next buffer is committed to the current buffer. This means scoreboard clears are visible to the scheduler at the **next cycle boundary**, not in the same cycle as the writeback. The clear is triggered by the arbiter's selection, not by the unit's buffer becoming valid.

**No forwarding:** There is no bypass path from writeback to the operand collector. The scoreboard prevents a warp from issuing an instruction that reads a pending register. Once the write commits and the scoreboard clears (visible next cycle), the warp becomes eligible on the next scheduler scan. There is a minimum **1-cycle gap** between a write committing and the dependent warp reading the result (scoreboard clear → next scheduler cycle → operand collect reads committed value). This gap is acceptable; warp-switching hides it.

### 4.8 Panic Mechanism

EBREAK is a **panic instruction** that immediately halts the entire SM and captures diagnostic state for host inspection. Unlike ECALL (which marks only the executing warp inactive), EBREAK is a fatal, whole-SM halt.

#### 4.8.1 Panic Sequence

When the decode stage identifies an EBREAK instruction, the SM performs the following sequence atomically from the perspective of the host:

1. **Assert panic-pending.** The warp scheduler is immediately inhibited — no new instructions are issued to any warp.
2. **Read cause register.** The panic controller performs a single-cycle direct read of `r31` (lane 0) from the panicking warp's register file bank — no operand-collector involvement. Register `r31` holds the software-defined cause code (see §4.8.3).
3. **Latch diagnostics.** The panic diagnostic registers (§6.1) are written:
   - `PANIC_WARP` ← warp ID of the panicking warp
   - `PANIC_LANE` ← 0 (EBREAK is detected at decode, before per-lane execution; since all threads in a SIMT warp execute the same instruction, lane 0 is reported)
   - `PANIC_PC` ← program counter of the EBREAK instruction
   - `PANIC_CAUSE` ← value read from `r31`
4. **Assert global panic wire.** The single-bit `panic` signal propagates to the SM top-level controller.
5. **Drain in-flight instructions.** Instructions already dispatched to execution units are allowed to complete and write back. Their results are architecturally irrelevant (the SM is halting), but allowing drain avoids the complexity of mid-pipeline squash logic.
6. **Mark all warps inactive.** After drain completes, all warps (not just the panicking warp) are marked inactive.
7. **Signal host.** `STATUS.PANIC` (bit 2) and `STATUS.DONE` (bit 1) are both set. The SM is now idle.

**Timing:** Steps 1–4 take 3 cycles (1 cycle for decode to detect the EBREAK, 1 cycle for the panic-pending request to register through to the SM controller, 1 cycle for r31 read + latch + panic assertion). The middle cycle reflects the REGISTERED panic-trigger boundary mirroring real EBREAK→panic-controller hardware: decode publishes a `panic_request{warp, pc}` register at end-of-cycle, and the SM controller observes it at the start of the next cycle to call `panic.trigger`. The same boundary cycle also propagates the scheduler / operand-collector / gather-buffer / writeback-arbiter `flush()` cascade and resets the branch-shadow tracker, so the pipeline is quiesced before drain begins. Step 5 takes a variable number of cycles, bounded by `MAX_DRAIN_CYCLES = 32`. The drain covers **execution units and writeback only** — in-flight external memory requests (MSHR fills, write buffer drains) are abandoned for architectural purposes and are not part of the drain-completion criterion. Cache, coalescer, and memory submodels may continue advancing internal timing state for observability, but they must not produce any new architecturally committed effects after panic is active. Steps 6–7 occur once drain completes or the drain timeout is reached. The host sees `STATUS.DONE` and `STATUS.PANIC` set simultaneously.

**Priority:** EBREAK is detected at the decode stage, which processes one instruction per cycle. With single-issue decode, two warps cannot have EBREAK detected in the same cycle. If future hardware panic sources (§4.8.2) can assert simultaneously from multiple warps, the **lowest-numbered warp** wins the diagnostic latch via a fixed-priority mux.

#### 4.8.2 Panic Signal Microarchitecture

A single-bit global `panic` wire connects all potential panic sources to the SM top-level controller. In Phase 1, the only source is EBREAK at the decode stage; the wire is designed for extensibility.

| Source   | Detection point | Signals provided to panic latch                                                    |
|----------|-----------------|-------------------------------------------------------------------------------------|
| EBREAK   | Decode stage    | warp_id, lane_id (hardwired 0), PC, r31 value (read from register file)            |

**Extensibility:** Future hardware panic sources (e.g., illegal instruction detection, MSHR timeout watchdogs) connect to the same global `panic` wire with their own cause codes in the reserved 0x01–0xFF range. Adding a new source requires only a new input to the priority mux and a defined cause code — no changes to the panic sequencing logic.

#### 4.8.3 Panic Cause Codes

Cause codes occupy the full 32-bit `PANIC_CAUSE` register. Values 0x0000_0000 through 0x0000_00FF are reserved for hardware-defined causes. Values 0x0000_0100 and above are available for software use.

| Code                       | Source   | Meaning                                               |
|----------------------------|----------|-------------------------------------------------------|
| 0x0000_0000                | Software | Generic / unspecified panic (software did not set r31) |
| 0x0000_0002                | Hardware | Illegal / unrecognized instruction (see note below)   |
| other 0x0000_0001–0x0000_00FF | —     | Reserved for future hardware-defined causes            |
| ≥ 0x0000_0100              | Software | Application-defined                                   |

> *Illegal-instruction panic (cause `0x2`).* The functional model latches a panic with cause `0x2` when it executes an instruction that decodes to `INVALID` (an unrecognized opcode). This is the one hardware-defined cause implemented in Phase 1. **Model-divergence caveat:** the timing model does not currently raise this panic — `INVALID` is enrolled into the instruction buffer with no execution unit and retired silently, so cycle-accurate runs do not halt on an illegal instruction the way the functional model does. The two paths are reconciled by the functional model being the source of truth for architectural state; the timing-model drop is a known gap, not a contract.

To trigger a panic with a meaningful cause code, software writes the cause value to register `r31` before executing EBREAK:

```
LI   r31, 0x100     # application-defined cause: e.g., "assertion failed"
EBREAK               # panic — SM halts, PANIC_CAUSE latched from r31
```

If software does not write `r31` before EBREAK, `PANIC_CAUSE` will contain whatever value `r31` held at the time (which is 0 if registers were not otherwise modified since launch, per §6.3).

**Register `r31` convention:** `r31` (aliased `t6` in the standard RISC-V ABI) is designated as the panic cause register by software convention only. The hardware reads `r31` of the panicking thread's lane unconditionally on any EBREAK — no ISA encoding change is needed.

---

### 4.9 Barrier Synchronization (Issue-Stage Gate)

`BARRIER` (§2.5) is implemented entirely as a gate in the warp scheduler (§4.3) — there is no barrier "execution unit." The synthesizable form is a per-warp **arrived** register bit plus a comparator beside the issue logic; the barrier never enters operand collection, engages no execution unit, and reserves no writeback slot.

- **Per-warp arrived bitmask** (`barrier_arrived_`). One registered bit per warp. Bit *w* is set when warp *w* issues a `BARRIER` and is parked; it is cleared for all warps atomically on the release broadcast.
- **Arrival.** When the scheduler selects a warp whose head instruction is `BARRIER`, it consumes the instruction scheduler-side: it advances the architectural PC (a functional no-op), pops the instruction buffer, sets the warp's arrived bit, and counts the cycle's single issue — but produces **no** dispatch output. The arriving warp is now parked.
- **Park.** A warp with its arrived bit set is skipped in the round-robin scan (issue outcome `AT_BARRIER`); it cannot issue any further instruction — including instructions already in its buffer past the barrier — until released. This is what enforces the cross-warp ordering: no warp executes past the barrier (and the functional model executes in issue order) until every warp has reached it.
- **Release broadcast.** Evaluated at the top of every (non-frozen) cycle from committed state: let `active_count` be the number of resident warps (`active_ == true`) and `arrived_count` the number with their arrived bit set. When `active_count > 0` and `arrived_count == active_count`, all arrived bits are cleared in one atomic step and the released warps resume issuing the following cycle. The single atomic clear makes the barrier **re-arm** correctly for barriers in a loop: a just-released warp cannot be miscounted into the wave it left. The release has a one-cycle broadcast latency (realistic for a fan-out-to-all-warps signal).
- **Retired warps drop out.** The release target is the **resident** warp count. A warp that retires (ECALL → `active_ == false`) is excluded, so a barrier reached only by the still-resident warps still releases — it does not wait for an exited warp.
- **Deadlock is a program contract.** If a resident warp never reaches the barrier (e.g. divergent control flow that skips it), the arrived warps park indefinitely — exactly as a real `__syncthreads()` deadlocks on non-uniform arrival. There is no watchdog; the operator's `--max-cycles` cap is the backstop (a hung run surfaces as "Max cycles reached" rather than an infinite loop).
- **Writeback-stall freeze.** The arrival, park, and release logic all live after the scheduler's writeback-stall early-return (§4.3, §4.7) and ride the same gated `commit()`, so on a stalled cycle the barrier state neither mutates nor latches — it freezes in lockstep with the rest of the issue stage and re-evaluates identically once the stall clears.

---

## 5. Memory System

### 5.1 Load/Store Address Generation

- 8 LD/ST units (parameterizable) compute effective addresses (base + offset) for a warp's 32 threads over multiple cycles.
- Results are written into a **decoupling FIFO** (4 entries, parameterizable). Each entry holds: 32 addresses, warp ID, destination register info, operation type (load/store).
- The address generation side fills an entry and moves on; the cache side consumes entries asynchronously.
- **Each lane's access must lie within a single 128-byte cache line.** The coalescer groups lanes by line tag (`address / 128`, §5.2) and the gather buffer is populated one line at a time — its write granularity is **bounded by a single cache line** (§5.2.1), so the per-lane byte offsets carried with a line request all index into the *one* line being extracted. An access that straddles two lines (any misaligned `LW`/`LH`/`SW`/`SH` whose bytes span a 128-byte boundary) has no representation in this path: there is no cross-line multiplexer feeding a single gather slot. Such accesses are **not supported** and are required by the ISA to be naturally aligned (§2.1); the intended hardware response is an alignment **fault**, but that fault path is not yet defined, so the behavior of a line-crossing access is currently **undefined**.

### 5.2 Coalescing Unit

- Sits between the address generation FIFO and the L1 cache.
- Pulls one warp's 32-address batch from the FIFO.
- **Blocking per-warp:** the coalescing unit completes all transactions for one warp before pulling the next FIFO entry. The FIFO absorbs rate mismatches.
- **Coalescing strategy (minimum-line-request / leader-election):** the unit issues the **minimum** number of 128-byte line requests for a warp by iteratively electing a leader lane and grouping every lane that aliases the leader's line into one request.
  - On pulling a warp batch, a **residual lane mask** is initialized to all 32 lanes.
  - Each cycle the unit is processing the warp, it elects the **leader** = the lowest set lane in the residual mask (a priority encoder), computes the leader's line tag (`address / 128`), and forms a **match mask** = all residual lanes whose line tag equals the leader's (32 parallel equality comparisons — a 1-to-N broadcast compare, **not** associative/CAM matching).
  - It issues **one** line request for the leader's line carrying the match mask as the lane mask, then clears the matched lanes from the residual mask.
  - When the residual mask is empty the warp is fully serviced and the unit pulls the next FIFO entry.
  - At most **one** line request is issued per cycle, gated by the cache's combinational ready/stall handshake; the residual mask advances only on an accepted request. A warp therefore occupies the coalescer for exactly the number of unique 128-byte lines it touches: **1 cycle** for a fully coalesced warp, up to **32 cycles** for a fully scattered warp.
- Badly uncoalesced accesses naturally slow down (one cycle per unique line), matching real GPU performance characteristics.
- **Loads always flow through the requesting warp's gather buffer.** The coalescing unit does not produce load writebacks directly. On picking up a load FIFO entry, it first checks that the target warp's gather buffer is free (see §5.2.1); if not, it stalls until the buffer is released. Once the buffer is claimed, the coalescing unit issues one cache transaction per unique line (the match-mask line request described above, one per cycle) and tags each with the claiming warp's gather-buffer ID plus the per-lane slot index and byte offset within the line (byte offsets are an RTL detail; the timing model carries only the lane mask — see the §5.3.1 simulator note). The gather buffer collects results as hits and MSHR fills resolve; the single writeback fires when all 32 slots are valid. This holds uniformly regardless of how many lines a load touches — the gather buffer is the one and only assembly point for load data.
- **Stores are sequenced in place.** The coalescing unit issues one cache store transaction per unique line (one match-mask line request per cycle, leader-elected exactly as for loads), pushing each through the cache's store path (write-through on hit, write-allocate MSHR on miss). Stores do not use the gather buffer, do not produce a writeback, and do not clear a scoreboard entry. The coalescing unit holds the FIFO entry until the final line request has been accepted by the cache.

### 5.2.1 Load Gather Buffers

Each resident warp owns a dedicated **load gather buffer** that assembles the 32 per-lane values for an in-flight load into a single writeback packet. This is the only mechanism by which load data reaches the register file.

**Structure (one per resident warp; not separately parameterized in Phase 1 — `num_warps` is the single knob):**

| Field             | Width                | Description                                                            |
|-------------------|----------------------|------------------------------------------------------------------------|
| `busy`            | 1                    | Buffer is claimed by an in-flight load                                 |
| `warp_id`         | log2(max warps)      | Owning warp (fixed — one buffer per warp slot)                         |
| `dest_reg`        | 5                    | Destination register for the pending writeback                         |
| `values`          | 32 × 32 bits         | Per-lane data slots                                                    |
| `slot_valid`      | 32                   | Per-lane valid bits; when all 32 are set, the buffer raises a writeback |
| `filled_count`    | 6                    | Population count of `slot_valid` (cached; avoids 32-wide reduction)    |
| `pc`, `issue_cycle`, `raw_instruction` | —     | Carried for writeback-arbitration metadata                             |

**Allocation and release:**
- Claimed by the coalescing unit when it begins processing a load FIFO entry for that warp. If `busy` is already set, the coalescing unit stalls — this is a structural hazard attributable to the gather buffer.
- Released when the buffer's writeback commits to the register file via the writeback arbiter (§4.7).
- **One buffer per warp serializes that warp's loads.** The scoreboard only blocks re-issue against registers with pending writes; two loads from the same warp targeting different destination registers could otherwise overlap, but the single gather buffer per warp forces them to serialize at coalescing time. This is an intentional consequence of the one-buffer-per-warp choice: it matches the physical reality that a single gather structure holds the in-flight line-extracted data for only one load at a time. Workloads with deep per-warp load parallelism will see `gather_buffer_stall_cycles` dominate; adding more buffers per warp is a possible future optimization but is out of scope for Phase 1.

**Write port:**
- Gather-buffer writes are served by a **single global cache line-extraction port** — the L1 performs at most one line-to-gather-buffer extraction per cycle, across *all* warps' buffers, shared by the hit path, the fill path, and the secondary-load drain path (see the §5.3.1 *Port model*). At most one of these may write a gather buffer on a given cycle; when more than one is ready, arbitration is **FILL > secondary drain > HIT** and the loser retries the next cycle (a one-cycle structural hazard; expected to be rare in practice). This is a machine-wide limit, not per-buffer: a fill into warp A's buffer and a hit extraction into warp B's buffer also contend, because both need the single extraction port.
- **Write granularity is bounded by a single cache line.** The port can populate any subset of the 32 slots in one cycle — up to and including all 32 — provided every value in that write is sourced from the *same* cache line. A fully-coalesced hit or fill populates all 32 slots in one write (all values come from one line). A leader-elected line request that grouped a subset of lanes populates exactly that subset of slots — the lanes whose addresses aliased to the line being extracted. A single-lane access (a scattered lane that grouped no peers) populates exactly one slot. This matches the physical reality that cache-line extraction logic operates on one line at a time; there is no cross-line multiplexer feeding the gather buffer.

**Writeback emission:**
- When `filled_count == 32`, the buffer asserts a writeback request to the writeback arbiter (§4.7).
- On commit, the arbiter writes all 32 values to the register file in one cycle (§4.7 single-cycle warp writeback), clears the scoreboard pending bit for `(warp_id, dest_reg)` (§8), and releases the buffer (`busy ← 0`, `slot_valid ← 0`, `filled_count ← 0`).
- **`x0`-destination drop.** If a completed buffer's `dest_reg` is `x0`, writing the register file is a nop (§8), so the buffer is **dropped** the cycle it completes: it is released (`busy ← 0`, `slot_valid ← 0`, `filled_count ← 0`) without ever asserting a writeback request, so it consumes **no** shared writeback-port cycle and never reaches the arbiter. The drop does **not** advance the round-robin writeback pointer — an `x0` load never competes for the port, so it must not perturb the fairness ordering among real loads. The load itself still executed in full (it claimed a buffer and drove the cache/memory access); only the dead register write is elided. `Stats::loads_dropped_x0` counts these.

### 5.3 L1 Data Cache

| Parameter         | Value                              |
|-------------------|------------------------------------|
| Size              | 4 KB (parameterizable)             |
| Associativity     | Direct-mapped                      |
| Line size         | 128 bytes (fixed — `SimConfig::validate()` rejects any other value in Phase 1) |
| Write policy      | Write-through + write-allocate     |
| Allocation policy | Allocate on any miss (read or write) |
| MSHRs             | Parameterizable (default: 4)       |

**Read hit:** Cache line is present. The cache extracts the bytes for each lane indicated by the incoming request's lane mask (using per-lane byte offsets within the line) and writes the extracted values into the requesting warp's gather buffer (§5.2.1) in a single write. Because all values in a single hit-path write come from the one line being extracted, any number of slots from 1 to 32 can be populated in that one cycle — 32 for a fully-coalesced hit, a subset for a leader-elected partial-coalesced hit, 1 for a single scattered lane. The hit path contends with the fill and secondary-drain paths for the cache's single global line-extraction port (§5.3.1 *Port model*); on conflict (priority FILL > secondary drain > HIT) the hit path stalls one cycle. Hit extraction is single-cycle in the current simulator (the slots are written atomically the cycle the hit resolves); the architectural contract only requires atomic write at extraction completion, so a multi-cycle pipelined extraction would be a conforming Phase 2 change but is not parameterized today.

**Read miss:** A free MSHR is allocated (see §5.3.1). The request is sent to external memory via the memory interface (§5.6). The MSHR records which warp, which gather-buffer slots, and which byte offsets are waiting on the fill, so that the fill path can deposit the extracted values into the correct gather buffer. The requesting warp's destination register was marked pending in the scoreboard at load issue and remains pending until the gather buffer's writeback commits; the warp continues executing non-dependent instructions (stall-on-use).

**Fill-port cadence:** the cache accepts at most one line delivery from external memory per cycle. A line delivery that coincides with a hit-path extraction wins the single global extraction port (priority FILL > secondary drain > HIT), regardless of which warps' buffers the two target; the hit path stalls one cycle.

**Tag array — registered, fill-priority arbitration:** the L1 tag array is a registered structure. Every lookup in a given cycle resolves its hit/miss decision against the tag state latched at the *start* of that cycle; a fill installs its tag for the *next* cycle. When a fill installs into a set in the same cycle a load or store command also addresses that set, the fill always wins — it is never blocked by a command — and the racing command (load **and** store, alike) is rejected and retried one cycle later, when it reads the committed post-fill tags. A retried command therefore observes a consistent post-fill view: a command to the just-filled line hits; a command to a conflicting line misses cleanly. This is the architectural contract for same-cycle fill/lookup arbitration; it replaces the earlier implicit "write-first tag array" assumption (a lookup seeing a same-cycle fill) with an explicit one-cycle command retry. The retry is bounded — a command retries only on a cycle a fill installs into its set — and is observable via the `fill_conflict_retry_cycles` counter.

**Write hit:** The cache line is updated in L1 **and** the full cache line is pushed into the write buffer for draining to external memory (write-through).

**Write miss (write-allocate):** A free MSHR is allocated. The cache line is fetched from external memory, installed in L1, then the store data is written into the newly installed line. The updated full cache line is pushed to the write buffer for write-through to external memory. While the installed line remains resident, a subsequent load to the same address hits in L1 and sees the store's data; read-after-write correctness for a load that arrives while this store miss is still outstanding is provided by same-line MSHR merging (§5.3.1). The residency caveat and the ordering limits that apply once the line is evicted are detailed in §5.4.

#### 5.3.1 MSHRs (Miss Status Holding Registers)

Each MSHR entry tracks one outstanding cache line fetch from external memory (for both load misses and store misses due to write-allocate).

**MSHR entry contents:**

| Field             | Width                | Description                                                             |
|-------------------|----------------------|-------------------------------------------------------------------------|
| `valid`           | 1                    | Entry is active                                                         |
| `cache_line_addr` | Address bits         | Cache line address of the miss                                          |
| `is_store`        | 1                    | 0 = load miss, 1 = store miss (write-allocate)                          |
| `warp_id`         | log2(max warps)      | Requesting warp (also selects the target gather buffer for loads)       |
| `lane_mask`       | 32                   | Which lanes of the owning warp are waiting on this line (loads only — the gather buffer owns per-slot destination tracking; stores currently ignore this field) |
| `next_in_chain`   | log2(num_mshrs)+1    | Index of next dependent MSHR, or INVALID                                |
| `is_secondary`    | 1                    | 0 = primary (owns external fetch), 1 = secondary (inherits primary's fetch) |

> *Simulator note.* The timing model is **data-free** (see §5.4 — the simulator carries no cache-line payloads). For RTL purposes the MSHR also needs `byte_offsets[32]`, `store_data[32]`, and `store_byte_en[32]` to merge per-lane store data into the installed line before write-through. The performance simulator skips those because functional store data lives in `FlatMemory` and per-lane store reads are replayed from the trace, so the timing model only tracks the line address. The C++ `MSHREntry` instead carries `mem_addresses[32]`, `mem_size[32]`, `store_data[32]`, `results[32]`, `dest_reg`, `pc`, `raw_instruction`, and `issue_cycle` — these are simulator-only bookkeeping for trace/writeback metadata and the timing-model fill path. In the C++ model `next_in_chain` is a full `uint32_t` with an `INVALID_MSHR = 0xFFFFFFFF` sentinel, rather than the `log2(num_mshrs)+1`-bit field in the table above (the RTL may narrow it).

`lane_mask` reflects the lanes that the coalescer's leader election grouped onto this line: all 32 bits for a fully-coalesced access, a subset for a partial group, and exactly one bit for a scattered lane that grouped no peers.

**Allocation:** On any cache miss (read or write), the cache allocates the first free MSHR. If no MSHR is free, the coalescing unit **stalls** (`MSHR_FULL`). If a new miss would install a tag into a set whose current tag is pinned, the coalescing unit stalls (`LINE_PINNED`). Secondary allocation does not introduce a new stall condition beyond `MSHR_FULL`.

**MSHR file is a registered structure.** The MSHR file is double-buffered: a cycle's allocations and frees latch at the cycle boundary, and lookups (free-slot scan, `find_chain_tail`, active-count) resolve against the state latched at the start of the cycle. A slot freed by a fill in cycle T is therefore not reusable until cycle T+1 — there is no same-cycle free→reuse — and a chain tail freed this cycle still appears valid to a same-cycle lookup. This is consistent with the synchronous-pipeline discipline (§11, Principle 7); it makes a miss arriving the cycle the file becomes non-full stall `MSHR_FULL` one extra cycle, and shifts the start of a dependent-chain drain one cycle later. The same-cycle fill/lookup command retry (§5.3) is what keeps the registered MSHR file safe: no command reaches `find_chain_tail` in a cycle a primary for its set is freed, so a fresh miss can never chain onto a just-freed primary.

**Same-line merging:** On any cache miss (read or write), before allocating an MSHR the cache linearly scans all valid MSHRs for a matching `cache_line_addr`. If no match is found, the new MSHR is a **primary**: allocated, submits an external memory read, starts a new dependent chain. If a match is found, the new MSHR is a **secondary**: allocated but does **not** issue an external read, and is linked to the tail of the matching line's chain. Secondary MSHRs inherit the external fetch of the primary. This eliminates redundant external bandwidth for same-line accesses and guarantees read-after-write correctness when a load to a line arrives while a prior store miss to that line is still outstanding.

**Chain ordering:** Entries within a chain are ordered by allocation time. Because the LD/ST coalescing unit emits operations from a single warp in program order and the cache accepts one request per cycle, allocation order equals program order within a warp. Cross-warp entries on the same chain have no inter-warp ordering requirement; their relative order is determined by allocation order and is observationally consistent.

**Chain representation:** Each MSHR entry carries `next_in_chain` (MSHR index or `INVALID`) and `is_secondary` (1 bit).

**Implementation note (Phase 1):** Same-line detection is a linear scan over the MSHR file on every miss. At the default MSHR count (4) this is trivial. If the MSHR count grows (Phase 2 candidate: 16+), revisit with a per-set head pointer or per-line CAM.

**Load miss fill path:** When external memory returns a cache line for a load miss (subject to the 1-line-per-cycle cache fill-port cap, §5.3):
1. The line is installed in L1 at `cache_line_addr`.
2. The cache extracts per-lane values using the MSHR's `lane_mask` and `byte_offsets`.
3. The extracted values are written into the owning warp's gather buffer (§5.2.1), populating the slots selected by `lane_mask`. This write contends for the gather buffer's single write port; it takes priority over a same-cycle hit-path extraction.
4. If this fill fills the last outstanding slot (`filled_count` reaches 32), the gather buffer raises a writeback request; the writeback arbiter eventually commits the full 32-lane writeback and clears the scoreboard pending flag.
5. The MSHR entry is freed.

**Store miss fill path (write-allocate):** When external memory returns a cache line for a store miss:
1. The line is installed in L1.
2. The store data (`store_data`, `store_byte_en`) is written into the cache line at the appropriate byte positions.
3. The full updated cache line is pushed to the write buffer for write-through to external memory. **If the write buffer is full, the fill stalls until space is available.** While stalled, no other MSHR fills (including load-miss fills) can be processed — this creates potential cascading stalls under heavy store-miss traffic with a full write buffer.
4. The MSHR entry is freed.
5. No register writeback or scoreboard update is needed (stores don't write to the register file).

**Secondary MSHR wake path:** When a primary MSHR retires (its load or store fill path has completed), the cache pins the filled line (see below) and promotes `next_in_chain` to the new chain head. On each subsequent cycle, the head secondary is drained through its appropriate path:
- **Load secondary:** extracts per-lane values from the resident line and writes them into the owning warp's gather buffer — the same extraction path as a read hit. On success, the MSHR is freed and `next_in_chain` is promoted.
- **Store secondary:** merges `store_data`/`store_byte_en` into the resident line and pushes the updated line to the write buffer. If the write buffer is full, the drain stalls and the MSHR remains until space is available. On success, the MSHR is freed and `next_in_chain` is promoted.

**Port model:** The cache can perform one line-to-gather-buffer extraction per cycle (populating any number of slots in that one target gather buffer in that cycle); this port is shared by the hit path, the fill path, and the secondary-load drain path. Arbitration priority: **FILL > secondary drain > HIT**. Losers retry next cycle. Gather-buffer writebacks use the shared writeback port between functional units (§5.2), not a cache-local resource, so secondary-load drains do not contend for writeback bandwidth beyond the normal gather-buffer writeback arbitration.

**Line pinning:** A cache set is **pinned** (un-evictable) for either of two independent reasons; the effective pin is the OR of both:

1. **Chain pin** — a tag-entry `pinned` bit, set when a primary fill installs the line and that primary has a non-empty dependent chain. Cleared when the last secondary in the chain retires.
2. **Write-ack pin** — a per-set count of enqueued-but-unacked write-throughs (§5.3.2). Non-zero from the moment a write-through is queued for the set until the external **write ack** for that store is received. While non-zero, the set is pinned.

A miss that would install a different tag into a pinned set (either reason) stalls with the `LINE_PINNED` stall reason until the pin clears; a fill that would evict a pinned line is deferred (§5.3.3). The two reasons have independent lifecycles — a chain pin can hand off to a write-ack pin on the same line (a store-miss fill both starts a chain and queues a write-through), so the set stays continuously pinned across the handoff.

#### 5.3.2 Write Buffer

A FIFO buffer between the L1 cache and the external memory interface, absorbing write-through traffic so stores don't stall the pipeline waiting for external memory.

| Parameter | Value                          |
|-----------|--------------------------------|
| Depth     | Parameterizable (default: 4)   |
| Entry     | Cache line address + full cache line data (128 bytes) |
| Drain     | FIFO order (oldest first)      |

- On a store (hit or after write-allocate fill completes), the full updated cache line is pushed to the back of the write buffer. If the buffer is full, the store (and the coalescing unit) **stalls** until an entry drains.
- The write buffer drains to external memory via the same memory interface (§5.6) as cache miss reads. Within a cycle, cache miss read submissions are processed before write buffer drain submissions. The external memory interface processes requests in FIFO order with no read/write priority distinction.
- **No write coalescing:** each store generates its own buffer entry. Multiple stores to the same cache line are not merged. (Phase 2 optimization candidate.)
- **Registered, single-enqueue-port FIFO.** The write buffer is double-buffered: a push or a pop staged during a cycle latches at the cycle boundary. It is not fall-through — a line enqueued in cycle T is submittable to external memory no earlier than T+1. It has a single enqueue port: in a cycle where more than one of {store hit, store-miss fill, store-secondary drain} wants to enqueue, exactly one wins — priority **FILL > secondary drain > HIT** — and the losers take their existing backpressure/retry path (the fill defers, the secondary stays pinned, the store-hit command retries). Depth checks read the committed occupancy; with at most one enqueue per cycle the depth bound holds.
- Write-buffer-full stalls also apply to secondary store drains; a stalled secondary drain keeps its line pinned.

**Write-through pinning and the outstanding-write cap:** Queuing a write-through pins its cache set (the write-ack pin, §5.3.1) from enqueue until the external **write ack** for that store is received — i.e. until the store is durable in external memory. A line cannot be evicted while a write to it is in flight, which closes the store→load memory-ordering hole described in §5.4. A write leaves the write buffer at *submit* time but stays *outstanding* (pinning its set) until its ack, so the depth of the write buffer does not bound the number of outstanding writes. A parameterized global ceiling, **`max_outstanding_writes`**, caps the number of enqueued-but-unacked write-throughs across all sets, enforced as enqueue backpressure: a write-through that would exceed the cap is refused and the requesting store / fill / secondary retries (reusing the `WRITE_BUFFER_FULL` stall reason). `max_outstanding_writes` must be ≥ 1 and should be ≥ `write_buffer_depth` (otherwise part of the write buffer is structurally unreachable); the default is sized well above both `write_buffer_depth` and the external-memory latency window so it does not bottleneck store throughput.

#### 5.3.3 Memory-Path Cross-Stage Discipline

The two boundaries inside the memory path follow the same synchronous handshake shape as the issue/execute path: a **registered forward edge** for the request/data, and a **combinational-backward stall** for the back-pressure.

- **Coalescing ↔ cache.** The coalescing unit submits a load/store command into a registered command slot; the cache consumes it the next cycle. The cache exposes a combinational-backward ready/stall signal that the coalescing unit reads the same cycle it would stage a command, so a command is never overwritten while one is still pending. The cache itself is a memoryless command consumer — it attempts the staged command and clears the slot regardless of outcome; producer-side retry lives entirely in the coalescing unit.
- **Cache ↔ external memory interface.** The cache stages read and write requests into registered request slots on the memory interface; the interface admits them to its in-flight set one cycle later. The interface exposes a combinational-backward request-stall signal (driven by the backend's request-FIFO occupancy — always clear for the fixed-latency backend, asserted by DRAMSim3 when its write region is saturated); the cache checks it before staging a write-buffer drain. Read fills travel back through a registered response queue, read by the cache one cycle after the interface produces them. **Write acks travel on a separate registered forward channel**, distinct from the read-fill queue: the cache drains it **unconditionally**, at most one ack per cycle, *every* cycle — including cycles a read fill is deferred. This separation is required for deadlock freedom: a fill deferred because its target set holds a write-ack pin can only make progress once the blocking ack is consumed, so the ack drain must not sit behind the deferred fill. One ack per cycle matches a real write-response channel (Avalon `writeresponse` / AXI B). The `max_outstanding_writes` cap (§5.3.2) bounds the write-ack channel's depth.

These boundaries, together with the issue/execute path, mean every forward data edge in the timing model is registered and every backward edge is a combinational stall — the synchronous-pipeline discipline (§11, Principle 7).

### 5.4 Memory Ordering

This section states the memory-ordering guarantees of the design. It distinguishes two layers, because they differ:

- **Simulator behavior.** In the performance simulator, all load and store *values* are produced by the functional model, which executes every warp in strict program order against a flat memory. The timing model carries no cache-line data — it tracks tags, residency, and timing only (see `perf_sim_arch.md`). The simulator therefore never returns a wrong value, regardless of any reordering the timing model exhibits.
- **Modeled microarchitecture.** The guarantees and non-guarantees below describe the hardware this spec defines — the ordering that RTL synthesized faithfully from this spec would provide. They are *not* statements about simulator output.

**Issue / scoreboard ordering:**

- **Stall-on-use:** a warp continues executing after issuing a load; it stalls only when a subsequent instruction reads the load's destination register before data arrives.
- The scoreboard marks load destinations as pending on issue and clears them when the MSHR fill completes and data is written to the register file. This enforces register-level (RAW) dependences for load results.

**Guaranteed:**

- **Same-line read-after-write across misses.** Same-line MSHR merging (§5.3.1) serializes a load to a cache line behind an outstanding store *miss* to that same line: the primary store-miss MSHR fetches the line, merges the store data, and pushes the write-through; dependent load secondaries then extract lane values from the resident, updated line. This holds whether the load finds the line already resident, finds a tag becoming valid during a fill, or arrives during an in-flight miss.
- **Same-line store ordering.** Stores from one warp to the same cache line drain in program order: the coalescing unit emits them in program order, and a second same-line store either hits the line the first installed or allocates a secondary MSHR in the first's chain, which drains in allocation = program order (§5.3.1, "Chain ordering").
- **No store buffer or store-to-load forwarding.** A store updates L1 directly — on a hit, or into the installed line after a write-allocate fill. There is no speculative forwarding path from an in-flight store to a younger load.
- **Same-address store→load across an eviction.** A store→load to the same address within a warp returns the store's value, even across a would-be direct-mapped conflict eviction. Write-through pinning (§5.3.1, §5.3.2) keeps the line un-evictable from the moment the write-through is queued until its external write ack returns — i.e. for the whole window in which the load could otherwise miss and fetch the stale pre-store value. The eviction the stale read depends on therefore cannot happen, and once the write is durable any later miss/fetch is correct. This holds for a store *hit* (which never allocates an MSHR, so same-line MSHR merging cannot cover it) as well as for a store miss.

**Not guaranteed (accepted Phase-1 limitation):**

The single-SM Phase-1 machine has no external observer of memory other than its own load-miss traffic. The one reordering below is documented as a known limitation of the Phase-1 design, not a defect to be fixed; a multi-SM or coherent design would have to close it.

- **Cross-line store→store order at external memory.** The write buffer (§5.3.2) drains FIFO in *insertion* order, and a store's line is inserted at different times for hits versus misses: a store *hit* inserts immediately, a store *miss* inserts only when its write-allocate fill completes (~`external_memory_latency_cycles` later). A younger store that hits a different line therefore reaches external memory *before* an older store that missed. Store→store order is **not** preserved across distinct cache lines. (Same-line store order *is* preserved — see Guaranteed, above.)

### 5.5 Instruction Memory

See §4.1. Instruction memory is a preloaded BRAM, separate from the data memory path. No instruction cache or miss handling.

### 5.6 External Memory Interface

The SM connects to external memory (DDR3 on the DE-10 Nano FPGA board; DDR4 is a future port) to serve L1 data cache misses and write-through traffic.

**Bus protocol:** Avalon Memory-Mapped for Phase 1, targeting Intel/Altera FPGA memory controller IP. The interface is isolated behind a **bus wrapper module** (`mem_bus_wrapper`) so the protocol can be swapped (e.g., to AXI4 for Xilinx) by replacing only the wrapper, with no changes to SM-internal logic.

> *Not modeled in the C++ simulator.* The `mem_bus_wrapper` module and the Avalon signal table below are the **planned RTL bus surface** and do not exist in the C++ performance simulator. The actual SM-side surface is the C++ abstract class `ExternalMemoryInterface` (`set_next_read_request`, `set_next_write_request`, `next_request_stall`, `evaluate_fabric`, `evaluate_dram`, `commit`, `is_idle`, `current_has_response` / `current_response_front` / `stage_response_pop`, `current_has_write_ack` / `current_write_ack_front` / `stage_write_ack_pop`, `write_ack_count`), detailed under "Simulator memory backends" below. Note also that the simulator carries **read fills and write acks on two separate channels** — the single `mem_resp_*` read-data port in the table is the planned RTL form; the C++ model adds an explicit write-ack channel (§5.3.3). Burst/chunk conversion is **not** done by a wrapper in the simulator: the `DRAMSim3Memory` backend chunks each 128-byte line into `chunks_per_line` DRAMSim3 transactions itself; the `fixed` backend transfers a whole line in one event.

**Interface signals (SM side of wrapper — planned RTL):**

| Signal              | Direction | Width          | Description                                    |
|---------------------|-----------|----------------|------------------------------------------------|
| `mem_req_valid`     | Out       | 1              | SM requests a memory transaction               |
| `mem_req_ready`     | In        | 1              | External memory accepts the request            |
| `mem_req_addr`      | Out       | 32             | Byte address                                   |
| `mem_req_write`     | Out       | 1              | 0 = read, 1 = write                            |
| `mem_req_wdata`     | Out       | Cache line width | Write data (one cache line)                   |
| `mem_resp_valid`    | In        | 1              | Read data available                            |
| `mem_resp_data`     | In        | Cache line width | Read data (one cache line)                    |
| `mem_writeack_valid`| In        | 1              | Write-through completion ack (modeled as a separate channel in the C++ simulator; see §5.3.3) |

- Transactions are **cache-line granularity** (128 bytes). In RTL the wrapper would handle burst conversion to match the external memory controller's native burst size; in the C++ simulator the chunking lives in the DRAMSim3 backend (see note above).
- Valid/ready handshake: the SM asserts `req_valid` with address and data; it holds until `req_ready` is asserted. Responses return asynchronously via `resp_valid`.
- The wrapper module translates this simple interface to the target bus protocol (Avalon burst transactions, AXI4 AR/AW/R/W/B channels, etc.).

**Simulation defaults:** External memory latency is parameterizable (default: **17 cycles**). External memory size is parameterizable (default: **64 MB**). The 17-cycle default is calibrated to the weighted-mean DRAMSim3 read latency observed across the workload benchmark suite under the DE-10 Nano DDR3-800 config, so the fixed backend approximates the DDR3 backend's average per-request cost on representative workloads. Re-run the calibration if the suite or the DDR3 config changes materially.

**Simulator memory backends.** The performance simulator selects between two backends behind the same `ExternalMemoryInterface` (`set_next_read_request`, `set_next_write_request`, `next_request_stall`, `evaluate_fabric`, `evaluate_dram`, `commit`, `is_idle`, `current_has_response`, `current_response_front`, `stage_response_pop`, `current_has_write_ack`, `current_write_ack_front`, `stage_write_ack_pop`, `write_ack_count`, plus the test-direct `submit_read`/`submit_write` for backend-isolation tests) via `SimConfig::memory_backend`. Read fills are delivered on the `current_has_response` / `current_response_front` / `stage_response_pop` channel; write acks are delivered on the **separate** `current_has_write_ack` / `current_write_ack_front` / `stage_write_ack_pop` channel (§5.3.3) — the cache drains it unconditionally, one ack per cycle. The cache stages requests via the REGISTERED `set_next_*_request` setters, gated on the COMBINATIONAL backward `next_request_stall()` (DRAMSim3 raises it when its write-region FIFO is at capacity; FixedLatencyMemory hardwires it false). `commit()` flips next_*_request_ → current_*_request_; the next evaluate admits the request to the backend's in-flight set (`FixedLatencyMemory` uses `in_flight_`; `DRAMSim3Memory` admits via its request FIFO and read-assembly path). The cross-stage surface is the two halves `evaluate_fabric()` / `evaluate_dram()` (the fabric-clock and DRAM-clock phases); `evaluate()` is a non-virtual convenience wrapper that runs both, used by test fixtures.

- **`fixed`** (default): `FixedLatencyMemory`. Every request completes after exactly `external_memory_latency_cycles`, FIFO-ordered. Used by all unit tests so cycle counts are predictable.
- **`dramsim3`**: `DRAMSim3Memory`, a thin wrapper around upstream DRAMSim3 (`umd-memsys/DRAMsim3`, vendored via `FetchContent`). Configured by `dramsim3_config_path`; the canonical config for the DE-10 Nano target is `sim/configs/dram/DDR3_4Gb_x16_800.ini` (DDR3-800, 1 GB, x16 device, 32-bit fabric bus, BL8). Used by performance benchmarks once selected (see step 8 of the integration plan).

The DRAMSim3 backend models four effects the fixed-latency backend ignores:

1. **Asynchronous fabric/DRAM clocks.** Two independent clocks (`fpga_clock_mhz`, `dram_clock_mhz`) are crossed by a request FIFO and two completion FIFOs (a read-response queue and a separate write-ack queue, §5.3.3). A phase accumulator advances DRAMSim3 by `dram_clock_mhz / fpga_clock_mhz` ticks per fabric `evaluate()`, handling non-integer ratios without long-run drift.
2. **Bounded request FIFO with reserved regions.** The request FIFO is logically split into two regions whose sizes are exactly the cache's worst-case in-flight chunk count for each direction:
   - **Read region:** `num_mshrs * chunks_per_line` slots. At most `num_mshrs` reads can be in flight at once (one per MSHR), so reads are guaranteed to fit by construction. The read region is never starved by writes, so `set_next_read_request` always succeeds — required because the cache miss path (`cache.cpp`) reaches mem_if via `set_next_read_request → evaluate()`, which discards the bool return; if a submit could fail, the MSHR would be left allocated forever waiting for a fill that never arrives.
   - **Write region:** `write_buffer_depth * chunks_per_line` slots. `next_request_stall()` returns `true` when the write region is full; `L1Cache::drain_write_buffer` reads the stall before staging a write via `set_next_write_request`, so the write-buffer entry stays at the buffer's head until the stall clears. A silent pop while stalled would lose the write entirely (the timing model's tag-only write protocol means the lost write never re-enters the system). The synchronous `submit_write` retains its `false` return for the test-direct path.
   - **Total depth:** `dramsim3_request_fifo_depth = (num_mshrs + write_buffer_depth) * chunks_per_line`. `validate()` enforces this as the lower bound; sizing larger is wasteful (the cache cannot produce more outstanding chunks than the architectural sum). Both `submit_read` and `submit_write` carry `assert`s against the FIFO bound to convert a violation into an immediate failure rather than a silent drop.

   **Completion queue bounds.** Read fills and write acks travel on two separate queues (§5.3.3), each with its own architectural bound asserted at its push site:
   - **Read response queue:** at most `num_mshrs` entries — one long-running read response per in-flight MSHR, drained at one read per cache cycle.
   - **Write-ack queue:** at most `max_outstanding_writes + chunks_per_line` entries. The cache caps enqueued-but-unacked write-throughs at `max_outstanding_writes` (§5.3.2) and the write-ack queue holds a subset of those; `chunks_per_line` is the cushion for the bounded same-cycle multi-enqueue overshoot.

   `on_read_complete` asserts against the read bound; the synthetic write-ack release (next item) asserts against the write-ack bound. The test `DRAMSim3Memory: worst-case cache traffic never drops requests` exercises peak production for hundreds of cycles and verifies neither queue exceeds capacity.
3. **Chunked cache-line transfers.** The DE-10 Nano DDR3 bus is 32 bits wide; with BL8 each DRAMSim3 transaction moves 32 bytes (8 beats × 4 bytes/beat) and occupies the data bus for 4 tCK (8 beats ÷ 2 beats-per-tCK on a DDR interface). A 128-byte cache line is issued as `chunks_per_line = cache_line_size_bytes / dramsim3_bytes_per_burst` (default 4) DRAMSim3 transactions. Back-to-back column reads pipeline at `tCCD_S = 4` cycles, so the data-bus floor for a full line is 4 × 4 = **16 tCK**, with CAS latency (CL = 6) and an ACT (tRCD = 6) on top when the row is not already open — empirically ~24–31 tCK per line under the DE-10 Nano timings. Read completions are reassembled per-MSHR; one `MemoryResponse` is emitted to the cache once all chunks of a line return.

   **Write acks are synthetic, one per write-through.** Write chunks are issued to DRAMSim3 so writes contend for banks and the bus, but DRAMSim3's own write callback is *not* used to ack the cache: it fires at submit+1 (DRAMSim3 models a posted write — it is not a durability signal), it is address-only, and it folds multiple in-flight same-line writes into a single event. Using it would break the cache's per-write-through outstanding-write counter (N same-line writes → 1 ack → the write-ack pin would stick → deadlock). Instead `DRAMSim3Memory` synthesizes **exactly one write ack per `submit_write`**, released a parameterized `dramsim3_write_commit_latency_tck` DRAM cycles after the write is issued to DRAM. This is 1:1 with the cache's outstanding-write counter by construction and models the DDR write-commit window (≈ `CWL` + `3·tCCD_S` + `BL/2` + `tWR` for a 4-chunk line; default 30 tCK). The latency is device-anchored (tCK), so it is stable under fabric/DRAM clock-ratio changes.
4. **Bank/bus contention, refresh, row-buffer locality.** All emergent from DRAMSim3's internal model.

The two backends share `MemoryResponse` semantics so the cache code is agnostic to which is selected.

### 5.7 Shared Memory / Scratchpad

A small **per-SM scratchpad** backs the `SHLD` / `SHST` instructions (§2.4). It is on-chip BRAM with no MSHRs, no external-memory path, and no coherence hardware -- a pure low-latency banked SRAM staging area for tiled compute (matmul tiles, softmax staging, etc.).

| Parameter                       | Default | Notes                                                                                       |
|---------------------------------|---------|---------------------------------------------------------------------------------------------|
| Size (`shared_mem_size_words`)  | 4096    | 32-bit words. Default = 16 KB.                                                              |
| Banks (`shared_mem_banks`)      | 32      | Power-of-two, ≤ `WARP_SIZE`. `bank = (byte_addr >> 2) & (banks - 1)`.                       |
| BRAM latency (`shared_mem_bram_latency_cycles`) | 1 | Fixed per-warp cycles added on top of bank-conflict serialization.            |
| Decoupling FIFO depth (`shared_mem_fifo_depth`) | 4 | The second AGU FIFO. Mirrors `addr_gen_fifo_depth` for the global path.       |

**Word/bank mapping.** Word index = `byte_addr >> 2`; bank index = `word & (banks - 1)`. With 32 banks consecutive words fall in consecutive banks, so a stride-1 access pattern hits all 32 banks exactly once and serializes in one cycle.

**Per-SM scope.** A single backing store is shared by all resident warps. Stores from one warp become visible to a later load from a different warp through the same scratchpad. Cross-warp race conditions are the program's responsibility -- the same caveat that applies to global memory in this single-SM design.

**Bank-conflict serialization (the dominant timing behavior).** Given the 32 per-lane byte addresses of a warp's access, the unit drains them iteratively under a residual-mask leader-election loop, **broadcast-aware and bank-parallel**:

- Initially every lane is "residual".
- Each cycle, the unit serves **one distinct word per bank** (up to `banks` words in parallel) plus, for every served bank, every other residual lane that reads the **same word** as that bank's leader (broadcast merge). Lanes whose bank is already claimed this cycle but whose word differs stay residual and are deferred.
- Total **bank-conflict-degree** of the access = the maximum (over banks) of distinct words mapping to that bank, after broadcast merging. Conflict-free or fully-broadcast = 1; all-lanes-same-bank-distinct-words = 32.
- Total per-warp unit occupancy = `shared_mem_bram_latency_cycles + bank_conflict_degree`.

A pure helper (`bank_conflict_degree(addresses, banks)`) is the single source of truth shared by the per-cycle drain, the `Stats::shared_mem_conflict_histogram[]`, and any future trace classification -- so the three views cannot drift.

**Second decoupling FIFO.** The AGU (`LdStUnit`) routes each completed address-gen entry to one of two cross-stage FIFOs by trace flag: the existing `addr_gen_fifo_` for global `is_load`/`is_store`, and a SECOND `shared_mem_fifo_` for `is_shared_load`/`is_shared_store` (which covers `SHLD`/`SHST` AND the accumulator variants `SHLDA`/`SHSTA`). The `SharedMemoryUnit` consumes `shared_mem_fifo_`, runs the residual-mask drain, and (for a load) holds a 32-lane writeback packet for the writeback arbiter. The two FIFOs are independent peers of the AGU; the scheduler gates each issue against the matching FIFO's occupancy.

**Writeback path.** The `SharedMemoryUnit` registers as the second `ExecUnit::LDST` source on the writeback arbiter. It produces two kinds of load writeback:

- A **GPRF** load (`SHLD`) presents at the GPRF port at **lower priority than the global gather buffer** (§4.7 priority lattice tier 2 vs tier 1). A shared-memory completion preempts a ready fixed/divide writeback exactly as the gather buffer does, but **yields** to a same-cycle gather-buffer retirement (memory-system loads are on the dependency-chain critical path and retire first). When the shared-memory completion loses to a gather-buffer retirement, it holds its result via the **loser-holds mechanic** — `consume_result()` is a pure read on both LDST-typed sources, so the held buffer re-presents next cycle — and retires on the first subsequent cycle without gather-buffer contention. The held loser is bounded: the gather buffer issues at most one completed warp-load per cycle, so the shared-memory completion never defers by more than the gather's instantaneous backlog. The usual **x0-drop** applies: a `SHLD` to `x0` completes the access but presents no writeback (`loads_dropped_x0++`).
- An **accumulator** load (`SHLDA`, carried through the AGU as `writes_accum` + `accum_index`) is built **unconditionally** — the accumulator file has no hardwired-zero entry, so the x0-drop **never** applies (an `accum_index` of 0 is a real destination). It is routed via `route_dest(true, 0, accum_index)` and presents on the **separate accumulator port** (§4.7), where it takes precedence over the `AccumUnit`; when both present the same cycle the arbiter asserts the global writeback stall (§4.7). `current_result_writes_accum()` distinguishes the two cases so the arbiter never mistakes a `SHLDA` result for a GPRF load.

The shared-memory unit is **exempt from the writeback-stall freeze** that the canonical six execution units honor (§4.7). Its bank-conflict drain countdown, idle pops on `shared_mem_fifo_`, and x0-drop accounting all advance every cycle — the BRAM read pipeline is independent of the writeback port, so a stall asserted because the gather buffer preempted a fixed/divide writeback does not freeze the shared-memory unit. The only hold signal the shared-memory unit observes is "did my `consume_result()` fire this cycle?" — i.e., did I lose to the gather buffer — which is the only contention source it needs to worry about.

**No fault path.** Out-of-range addresses are clamp-tolerant (out-of-range reads return 0; out-of-range writes are silently dropped), mirroring `LookupTable`. Misaligned addresses are required by the ISA to be naturally aligned (§2.1); the simulator masks the low two bits on access.

**Synchronization.** The all-warp `BARRIER` instruction (§2.5, §4.9) pairs with the scratchpad: a producer/consumer pattern can `SHST` its data, `BARRIER`, then `SHLD` a peer's data, with the barrier guaranteeing every pre-barrier store is visible before any post-barrier load. Warps that exchange scratchpad data **without** synchronizing through `BARRIER` still race (the same caveat that applies to global memory in this single-SM design).

---

## 6. Host Interface and Kernel Launch

The SM is controlled by an external host CPU (soft-core on FPGA or external processor) via a **memory-mapped control/status register (CSR) block** accessible over a simple bus (Avalon-MM slave or AXI4-Lite slave, matching the platform).

> *Not modeled in the C++ simulator.* This entire section describes the **planned RTL host surface** — the CSR register map (§6.1), the CSR-driven launch handshake (§6.2), the `STATUS` register, `CTRL.RESET` (§6.6), the `PANIC_LANE` register, and the DMA engine (§6.7) **do not exist in the C++ performance simulator**. None of these CSRs, the DMA state machine, or a `TimingModel::reset()` path are implemented. Instead, the runner (`runner/src/backends/perf_sim_backend.cpp`) emulates kernel launch directly: it constructs a `FunctionalModel`, calls `load_image()` / `load_lookup_table()` (a synchronous `memcpy`-style load, not a DMA burst sequence), calls `init_kernel()` to preload arguments and PCs, constructs a `TimingModel`, and runs to completion while polling `FunctionalModel::is_warp_active()` / `is_panicked()` rather than a `STATUS` register. Panic diagnostics surface as `panic_warp` / `panic_pc` / `panic_cause` (no lane — see §4.8.3 and Appendix B.2). Reset is achieved by constructing a fresh model, not by a `CTRL.RESET` write. Treat §6 as the hardware-realization contract for when the host interface is built in RTL; the simulator's direct-call launch path is the current reality.

### 6.1 Control/Status Register Map

| Offset | Name              | R/W | Description                                                       |
|--------|-------------------|-----|-------------------------------------------------------------------|
| 0x00   | `CTRL`            | R/W | Bit 0: START (write 1 to launch). Bit 1: RESET (write 1 to reset SM, including all panic state). |
| 0x04   | `STATUS`          | R   | Bit 0: BUSY (1 while kernel is running). Bit 1: DONE (1 when all warps inactive). Bit 2: PANIC (1 if SM halted due to a panic; when set, DONE is always also set). |
| 0x08   | `NUM_WARPS`       | R/W | Number of active warps (1–N, where N is the parameterized max).   |
| 0x0C   | `START_PC`        | R/W | Starting program counter for all warps.                           |
| 0x10   | `DMA_SRC_ADDR`    | R/W | External memory source address for DMA transfer.                  |
| 0x14   | `DMA_LENGTH`      | R/W | Number of bytes to DMA.                                           |
| 0x18   | `DMA_CTRL`        | R/W | Bit 0: DMA_START. Bit 1: DMA_BUSY (read-only). Bit 2: DMA_DONE (read-only). Bits 4–5: DMA_TARGET (00 = instruction BRAM, 01 = lookup table BRAM). |
| 0x20–0x34 | `ARG0`–`ARG5` | R/W | Kernel argument values. Preloaded into registers x1–x6 of every warp's every thread before launch. |
| 0x40   | `PANIC_WARP`      | R   | Warp ID of the panicking warp (0 to NUM_WARPS−1). Undefined when `STATUS.PANIC` is not set. |
| 0x44   | `PANIC_LANE`      | R   | Lane ID of the panicking thread (0–31). Undefined when `STATUS.PANIC` is not set. |
| 0x48   | `PANIC_PC`        | R   | Program counter of the instruction that triggered the panic. Undefined when `STATUS.PANIC` is not set. |
| 0x4C   | `PANIC_CAUSE`     | R   | Cause code: software-defined via r31, or hardware-defined (see §4.8.3). Undefined when `STATUS.PANIC` is not set. |

### 6.2 Kernel Launch Sequence

The host follows this sequence to launch a kernel:

1. **Load program:** Write `DMA_SRC_ADDR`, `DMA_LENGTH`, and set `DMA_TARGET = 00` (instruction BRAM) in `DMA_CTRL`. Set `DMA_START`. Poll `DMA_DONE` until complete.
2. **Load lookup tables:** Write `DMA_SRC_ADDR`, `DMA_LENGTH`, and set `DMA_TARGET = 01` (lookup table BRAM) in `DMA_CTRL`. Set `DMA_START`. Poll `DMA_DONE` until complete.
3. **Configure kernel:** Write `NUM_WARPS`, `START_PC`, and `ARG0`–`ARG5`.
4. **Launch:** Write 1 to `CTRL.START`. The SM initializes all active warps (sets PCs, preloads argument registers, clears scoreboards) and begins fetch/decode/execute.
5. **Wait for completion:** Poll `STATUS`. When `DONE` is set:
   - If `PANIC` is clear: normal completion. Proceed to step 6.
   - If `PANIC` is set: kernel panicked. Read `PANIC_WARP`, `PANIC_LANE`, `PANIC_PC`, and `PANIC_CAUSE` for diagnostics. Handle error (log, reset SM via `CTRL.RESET`, retry, etc.).
6. **Read results:** Results are in external memory (written by store instructions during execution). The host reads them via the normal memory interface.

### 6.3 Kernel Arguments

- Registers **x1–x6** of every thread in every active warp are preloaded with `ARG0`–`ARG5` before launch.
- These typically hold base addresses for input/output buffers, matrix dimensions, or other scalar parameters.
- Register **x0** remains hardwired to 0 per RV32I convention.
- Registers x7–x31 are initialized to 0.

### 6.4 Thread Identity

Threads discover their position via **read-only CSRs** using the standard RISC-V `CSRRS` instruction (Zicsr extension):

| CSR Address | Name         | Description                                         |
|-------------|--------------|-----------------------------------------------------|
| 0xC00       | `warp_id`    | Warp index (0 to NUM_WARPS−1) for the executing warp |
| 0xC01       | `lane_id`    | Thread lane index (0–31) within the warp            |
| 0xC02       | `num_warps`  | Total number of active warps                        |

A thread computes its global thread ID as: `global_id = warp_id × 32 + lane_id`.

**Supported encoding restriction:** Phase 1 supports only `CSRRS rd, csr, x0` for these three identity CSRs (`warp_id`, `lane_id`, `num_warps`). `CSRRW`, `CSRRC`, any `CSRRS` with nonzero `rs1`, and `CSRRS` to any CSR address outside the identity set are unsupported encodings.

**Pipeline routing:** CSR read instructions are routed through the **ALU** execution unit with **1-cycle latency**, consistent with their simple register-read semantics. No dedicated CSR unit exists in the pipeline.

### 6.5 Warp Completion and Panic

- A warp signals **normal completion** by executing the **ECALL** instruction (standard RV32I, opcode `1110011`). ECALL flows through the full pipeline: it is decoded and buffered normally, issued by the warp scheduler (which triggers functional execution), passes through operand collection (1 cycle, no source operands), and reaches the dispatch stage. At dispatch, the hardware marks the warp **inactive**. ECALL has no destination register and produces no writeback. An inactive warp is excluded from fetch round-robin and warp scheduler eligibility. When **all active warps** are inactive, the SM sets `STATUS.DONE` and halts.
- A warp signals a **panic** by executing the **EBREAK** instruction (standard RV32I, opcode `1110011`). On EBREAK, the hardware halts the **entire SM** — all warps, not just the executing warp — and latches diagnostic state into the panic registers (§6.1). See §4.8 for the full panic sequence. When a panic occurs, `STATUS.DONE` and `STATUS.PANIC` are both set.
- ECALL and EBREAK are the only supported environment calls. No trap handler or exception vector.

### 6.6 Reset Behavior

Writing 1 to `CTRL.RESET` resets the entire SM to its initial state:

- All warps are marked inactive; PCs, instruction buffers, and scoreboards are cleared.
- `STATUS` is zeroed (BUSY, DONE, PANIC all cleared).
- `PANIC_WARP`, `PANIC_LANE`, `PANIC_PC`, `PANIC_CAUSE` are zeroed.
- Pipeline state (operand collector, dispatch controllers, writeback buffers) is flushed.
- The L1 cache, MSHRs, and write buffer are invalidated/cleared.
- Instruction BRAM and lookup table BRAM contents are **not** cleared (they persist across resets; the host reloads them only if the program or tables change).

The SM is ready for a new kernel launch after reset completes.

### 6.7 DMA Engine

A simple DMA engine transfers data from external memory into on-chip BRAMs (instruction BRAM or lookup table BRAM) before kernel launch. It is controlled by the host via the DMA CSRs (§6.1).

**Architecture:** A state machine with no internal FIFO. It reads fixed-size bursts from external memory and writes sequentially to the target BRAM.

**Operation:**
1. Host writes `DMA_SRC_ADDR` (external memory source), `DMA_LENGTH` (byte count), and `DMA_TARGET` (00 = instruction BRAM, 01 = lookup table BRAM) into the CSRs.
2. Host sets `DMA_START` in `DMA_CTRL`.
3. The DMA state machine issues burst read requests to external memory via the memory interface (§5.6), starting at `DMA_SRC_ADDR`.
4. As each burst returns, the data is written sequentially to the target BRAM, starting at BRAM address 0.
5. The state machine continues until `DMA_LENGTH` bytes have been transferred, then asserts `DMA_DONE`.

**Parameters:**

| Parameter         | Value                              |
|-------------------|------------------------------------|
| Burst size        | 32 bytes (fixed)                   |
| FIFO              | None (direct state machine)        |
| Target BRAMs      | Instruction BRAM, lookup table BRAM |
| Arbitration       | DMA has exclusive memory access before kernel launch (no contention with cache) |

- The DMA engine operates **only before kernel launch** and is idle during execution. There is no arbitration with the L1 cache for the external memory interface because the SM is not executing when DMA is active.
- The 32-byte burst size keeps address logic simple (5-bit aligned offsets). Multiple bursts are issued sequentially until the full transfer is complete.
- The DMA engine writes to the target BRAM's write port, which is otherwise idle at runtime (instruction BRAM and lookup table BRAM are read-only during execution).

---

## 7. Register File

- **32 banks**, one per thread lane in a warp. Thread lane N in every warp maps to bank N.
- Each bank provides **2 read ports + 1 write port** (via BRAM replication — an FPGA-synthesis implementation detail).
- Each bank stores all warps' copies of its thread lane's registers. Bank address = {warp_id, register_index}.
- **Single-cycle operand read:** both source operands A and B for all 32 thread lanes are read simultaneously (one read per bank × 2 read ports × 32 banks) in the operand collection stage.
- **Single-cycle warp writeback:** all 32 banks are written simultaneously (one write per bank), committing an entire warp's results in 1 cycle. Since threads within a warp map to distinct banks, there are no write port conflicts.
- **Register `x0` is hardwired to zero per RV32I.** Reads return 0; writes are silently discarded. The scoreboard does not track pending bits for `x0`.
- The scoreboard tracks pending writes per (warp, register) pair (excluding `x0`).
- **No forwarding/bypass.** Reads always see committed register file state. The scoreboard ensures no read occurs while a write is pending.

> *Simulator note.* The C++ performance simulator models the timing contract (1-cycle 2-operand read, 1-cycle whole-warp writeback, no forwarding) but does not implement the banked port structure as separate addressable banks — its register file is a flat `regs[MAX_WARPS][WARP_SIZE][NUM_REGS]` array. The banked-port description above is a hardware-realization spec consumed by §4.4 and §4.7; bank/port-pressure modeling would be added if synthesis ever exposes contention not implied by the timing contract.

### 7.1 Accumulator Register File

A small, per-lane **special-purpose accumulator register file**, separate from the 32-entry GPRF, holds the `VDOT8` accumulators (§2.2).

- **16 registers per thread lane** (`NUM_ACCUM_REGS = 16`), indexed by the low 4 bits of the relevant 5-bit register field (`VDOT8`/`MOV_G2A`/`SHLDA` use `rd[3:0]`; `MOV_A2G` uses `rs1[3:0]`; `SHSTA` uses `rs2[3:0]`). Bit 4 of the field is reserved/ignored.
- **Own read and write ports**, independent of the GPRF's two read ports and write port. This is what lets `VDOT8` gather `rs1`/`rs2` from the GPRF (1 cycle) while reading its accumulator from this file simultaneously — no third GPRF read port, no second operand-collection cycle (§4.4). On FPGA this is a shallow distributed-RAM register file, far cheaper than replicating a BRAM for a third GPRF read port.
- **No hardwired-zero register.** Unlike the GPRF's `x0`, accumulator index 0 is an ordinary read/write register. The accumulator file is zeroed on `CTRL.RESET` / kernel launch; software zero-inits a specific accumulator with `MOV_G2A acc, x0` (§2.2.1).
- **Written by** `VDOT8` and `MOV_G2A` (via the `ACCUM` unit) and by `SHLDA` (via the `SharedMemoryUnit`), all retiring on the writeback arbiter's dedicated accumulator port (§4.7). **Read by** `VDOT8` (accumulate), `MOV_A2G` (read-out to the GPRF), and `SHSTA` (store-out to the scratchpad).
- **Hazards** are tracked by a parallel accumulator pending array in the scoreboard (§8), independent of the GPRF pending bits. With no accumulator forwarding, a same-index `VDOT8` chain stalls on this bit exactly as a `MUL` chain stalls on its `rd` (§2.2); `SHLDA` sets the bit at issue, `SHSTA` is held by it (RAW on a pending accumulator).
- The `custom-0` opcode space reserves `funct7` values beyond the three defined (§2.2.1) for future accumulator operations. Direct accumulator↔scratchpad moves are now provided by `SHLDA`/`SHSTA` in the `custom-2`/`custom-3` shared-memory opcode space (§2.4).

> *Simulator note.* Modeled as a flat `accum[MAX_WARPS][WARP_SIZE][NUM_ACCUM_REGS]` array (`FunctionalAccumulatorFile`), mirroring `FunctionalRegisterFile` but without `x0` pinning.

---

## 8. Scoreboard

- Tracks in-flight writes to the register file via a **pending bit** per (warp, register) pair, plus a **parallel accumulator pending array** per (warp, accumulator index) for the accumulator register file (§7.1). Both arrays live in one double-buffered scoreboard state value.
- **Set pending:** on instruction issue, the destination register is marked pending for the issuing warp. A `VDOT8` / `MOV_G2A` / `SHLDA` issue marks the destination **accumulator** index pending in the accumulator array instead of the GPRF array (`SHLDA`'s accumulator write is cleared when its load retires on the accumulator port, §4.7/§5.7).
- **Clear pending:** when the writeback arbiter selects a unit and the write commits to the register file (not when the unit's buffer becomes valid — only on actual commit). A GPRF writeback clears the GPRF bit via the GPRF port; an accumulator writeback clears the accumulator bit via the **separate accumulator port** (§4.7), in the same cycle.
- **Issue-time check covers source operands (RAW) and the destination register (WAW), across both arrays:** for 2-operand instructions, rs1 and rs2 must not be pending. Additionally, an instruction's GPRF destination register `rd` must not already be pending: because execution-unit latencies are asymmetric (§4.6), two outstanding writes to the same `rd` could retire out of program order, so issue stalls until the earlier write commits. For accumulator instructions a single accumulator-index pending bit is checked: any op that reads or writes the accumulator (`VDOT8` reads+writes, `MOV_G2A` writes, `MOV_A2G` reads, `SHLDA` writes, `SHSTA` reads) is ineligible while that index is pending — covering `VDOT8` RAW+WAW, `MOV_G2A`/`SHLDA` WAW, and `MOV_A2G`/`SHSTA` RAW. A warp is ineligible if any required GPRF source is pending, if its GPRF `rd` has an in-flight write, or if its accumulator index is pending. The GPRF and accumulator arrays are independent — a GPRF dependency never stalls an accumulator-only op and vice versa.
- **Accumulator index 0 is tracked** (no `x0`-style exemption); the accumulator file has no hardwired-zero register.
- **Load destinations:** marked pending on load issue; cleared when the owning warp's load gather buffer (§5.2.1) asserts its writeback to the writeback arbiter and the 32-lane write commits to the register file. A fully-coalesced load resolves its gather buffer in a single extraction (hit) or on the single fill (miss); a multi-line load resolves it incrementally as each unique line's transaction hits and/or its MSHR fill returns, each populating the slots for the lanes grouped onto that line. In either case the scoreboard does not clear until all 32 slots are valid and the arbiter commits the packet.
- **Minimum read-after-write latency:** 1 cycle after scoreboard clear (write commits → scoreboard clears → next scheduler cycle the warp becomes eligible → operand collect reads committed value). Warp-switching hides this gap.
- **Panic interaction:** when a panic is triggered, the scoreboard state is abandoned (not explicitly cleared). The `CTRL.RESET` path handles full cleanup before the next kernel launch.

---

## 9. LLM Inference Support

### 9.1 Core Compute

- INT8 × INT8 multiply with INT32 accumulate — the primary matmul kernel.
- Weights and activations are quantized to INT8 via post-training quantization (GPTQ, AWQ, absmax, zero-point).
- Inter-layer rescaling is integer multiply-and-shift.

### 9.2 Nonlinear Function Approximation

- Implemented via the **TLOOKUP** custom instruction (§2.3), which reads from a dedicated lookup table BRAM bypassing the data cache.
- Table BRAM: parameterizable size (default 4 KB = 1024 × 32-bit entries), host-loaded before kernel launch.
- Default partitioning: 256 entries each for exp (softmax), GELU, SiLU, and reciprocal square root (layer norm).
- **Linear interpolation** between adjacent table entries is performed in software using standard ALU and MUL instructions (see §2.3 for the instruction sequence).
- Covers: softmax (exp), GELU, SiLU, layer normalization (reciprocal square root approximation).

### 9.3 Practical Constraints

- Memory bandwidth is the dominant bottleneck for inference. A 1B-parameter INT8 model requires ~1 GB of weight storage.
- Realistic FPGA demo targets: 100M–300M parameter models.

---

## 10. Phase 1 Exclusions

The following features are explicitly deferred:

| Feature                          | Reason for deferral                                                   |
|----------------------------------|-----------------------------------------------------------------------|
| Floating point                   | Integer-only is sufficient for quantized inference                    |
| Special function units (SFU)     | Replaced by lookup tables                                            |
| Divergence handling / reconvergence stack | Adds significant control complexity                         |
| Multiple SMs / inter-SM fabric   | Single SM first; multi-SM is a scaling exercise                       |
| Most hardware-triggered panic sources | Phase 1 panic is primarily software-driven (EBREAK). The one exception implemented is the illegal-instruction panic (cause `0x2`) in the functional model, per §4.8.3. Other cause codes 0x01–0xFF (e.g., watchdog timeout) remain reserved for future hardware faults |

---

## 11. Design Principles

1. **Parameterize everything.** Warp count, pipeline depths, cache size, execution unit widths — retarget by changing parameters, not rewriting RTL.
2. **Decouple stages with FIFOs/buffers.** Fetch ↔ decode, decode ↔ schedule, address generation ↔ cache — no single slow stage blocks the whole pipeline.
3. **Uniform execution unit interfaces.** Valid-in / valid-out with warp tags. The scheduler is agnostic to pipeline depths.
4. **Hide latency via warp switching.** Multiple resident warps cover memory, multiply, and divide latency.
5. **FPGA-friendly structures.** DSP slices for multiply, BRAMs for storage, avoid associative matching and multi-ported structures.
6. **Fail loud.** EBREAK panics the entire SM with full diagnostic capture. No silent failure modes — software bugs produce actionable halt state rather than corrupt output.
7. **Synchronous pipeline discipline.** Every cross-stage edge is either a *registered forward* edge (the consumer reads the producer's committed state one cycle later — every forward data path: fetch→decode, scheduler→operand-collector→unit→writeback-arbiter, coalescing→cache, cache→memory-interface) or a *combinational-backward control* edge (a same-cycle back-pressure or redirect signal, asserted by the downstream stage and read by the upstream one within the cycle — decode-busy back to fetch, the writeback stall, the branch redirect, the cache and memory-interface stalls). There are no combinational-forward data edges: no stage's output reaches another stage's input within the same cycle. This is what makes the timing model a faithful synchronous-logic model and what lets a back-pressure stall freeze a whole stage by gating its register flip. The discipline is specified in detail for the C++ timing model in `resources/timing_discipline.md` and `resources/cpp_coding_standard.md`.

---

## Appendix A: Resolved Questions

All architectural questions have been resolved. This appendix records the resolution of each item for traceability.

- ~~Custom ISA extensions~~ → Resolved: VDOT8 signed INT8×4 dot-product accumulate using custom-0 opcode, accumulating into a dedicated per-lane accumulator register file (§2.2, §7.1); plus the MOV_G2A/MOV_A2G accumulator moves (§2.2.1).
- ~~Accumulator storage for VDOT8~~ → Resolved: a dedicated 16-entry per-lane accumulator register file (§7.1) with its own ports, so VDOT8 reads only rs1/rs2 from the GPRF and the operand collector is a uniform single-cycle gather (§4.4).
- ~~Instruction buffer depth~~ → Resolved: parameterizable, default 3 entries per warp (§4.2).
- ~~Instruction memory architecture~~ → Resolved: preloaded BRAM, no cache (§4.1).
- ~~External memory interface~~ → Resolved: Avalon-MM behind modular wrapper (§5.6).
- ~~Thread block / kernel launch~~ → Resolved: CSR-based host interface with DMA program loading (§6).
- ~~Program loading interface~~ → Resolved: DMA from external memory (§6.1, §6.2, §6.7).
- ~~Interrupt and exception handling~~ → Resolved: no exceptions; ECALL marks warp inactive, EBREAK triggers whole-SM panic with diagnostic capture, host polls STATUS.DONE and STATUS.PANIC (§6.5).
- ~~Coalescing granularity~~ → Resolved: minimum-line-request (leader-election) coalescing — one request per unique 128-byte line touched, issued one per cycle (§5.2).
- ~~MSHR design details~~ → Resolved: parameterizable count (default 4), stall on exhaustion, no duplicate detection/merging, separate fill paths for load and store misses (§5.3.1).
- ~~Writeback arbiter policy~~ → Resolved: fixed-priority — variable-latency load gather buffers win the port over fixed-latency units; fixed-vs-fixed contention is prevented at issue by the scheduler's binding writeback bitmap; single-cycle parallel write to all 32 banks (§4.7).
- ~~Register file forwarding~~ → Resolved: no forwarding; scoreboard prevents reads of pending registers; 1-cycle gap after clear is acceptable (§4.7, §8).
- ~~Lookup-table instruction~~ → Resolved: TLOOKUP custom instruction in custom-1 opcode space, I-type encoding, dedicated functional unit, pipelined dual-port BRAM with 17-cycle warp latency, host-loaded BRAM (§2.3).
- ~~VDOT8 overflow behavior~~ → Resolved: wrapping (2's complement), consistent with RV32I convention; software manages range (§2.2).
- ~~VDOT8 encoding details~~ → Resolved: R-type in custom-0, funct7=0000000, funct3=000 (§2.2).
- ~~DSP slice packing for VDOT8~~ → Resolved: left as an FPGA-synthesis implementation detail (physical mapping, not architecture); see the §2.2 note. There is no separate "FPGA Implementation Notes" document.
- ~~DMA engine details~~ → Resolved: simple state machine, 32-byte fixed bursts, no FIFO, exclusive memory access before kernel launch (§6.7).
- ~~Read-after-write across cache misses~~ → Resolved: same-line MSHR merging (§5.3.1) serializes loads behind outstanding store misses on the same line. Combined with write-allocate, this eliminates the RAW hazard across cache misses (§5.3, §5.4).
- ~~EBREAK / panic behavior~~ → Resolved: EBREAK triggers whole-SM panic with diagnostic latch (warp, lane, PC, cause). Software convention: r31 holds cause code. Divide-by-zero follows stock RV32M (no panic). Panic wire extensible for future hardware sources (§4.8).

---

## Appendix B: Performance Validation Contract

This appendix defines which timing behaviors are part of the architectural contract for validation purposes.

### B.1 Exact Contracted Behavior

The following are architecturally contracted and may be used as exact expectations in validation:

- fetch/decode/issue ordering and visibility across cycle boundaries
- static branch-prediction policy and mispredict recovery semantics
- scoreboard set/clear timing
- execution-unit latency parameters
- duplicate-miss behavior for same-line outstanding misses
- write-through drain before completion
- writeback preemption (load over a due reserved-slot writeback — a fixed unit or a due divide) delaying scoreboard clear; the divide's opportunistic vs reserved-slot drain timing
- DONE/PANIC waiting for full pipeline drain

### B.2 Contracted Validation Surfaces

The following simulator outputs are part of the validation surface:

- `total_cycles`
- `total_instructions_issued`
- `branch_flushes`
- per-unit instruction counts
- cache hit/miss and external-memory traffic counters
- `fixed_writeback_preempted_cycles`, `divide_opportunistic_drain_count`, `divide_reserved_drain_count`, `divide_completion_fifo_max_occupancy`
- per-warp stall counters when a scenario cites them
- committed `CycleTraceSnapshot` state classifications
- final architected register state
- panic diagnostics (`warp`, `pc`, `cause`)

### B.3 Informational Counters

The following counters are useful diagnostics but are not frozen architectural metrics by default:

- `branch_predictions`
- `branch_mispredictions`
- `fetch_skip_count`

They may be checked by tests when explicitly called out, but they are not the core performance contract.
