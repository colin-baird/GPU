# GPU Accelerator — Architectural Specification

**Status:** Complete — all architectural questions resolved
**Revision:** 1.0
**Target:** Simulation + FPGA implementation
**Goal:** Quantized LLM inference (INT8×INT8 → INT32 accumulate)

---

## 1. Overview

A single streaming multiprocessor (SM) executing SIMT warps of 32 threads, using the **RV32IM** instruction set with two custom extensions — a weight-stationary systolic tensor core (SMEM-fed, TMEM-backed, async multi-outstanding) for INT8×INT8→INT32 tile matrix-multiply-accumulate, and a programmable piecewise-linear Special Function Unit (`SFU`, with a raw `TLOOKUP` mode) for nonlinear-function approximation. The design is integer-only, targeting quantized neural network inference workloads. The architecture is modeled loosely on NVIDIA SM concepts but simplified for FPGA feasibility.

**Pipeline:** Fetch → Decode → Issue (Warp Scheduler) → Operand Collect → Dispatch → Execute → Writeback

---

## 2. ISA

### 2.1 Base ISA

- **RISC-V RV32IM** (32-bit integer base + multiply/divide extension), plus a minimal identity-CSR read subset of Zicsr (`CSRRS rd, csr, x0` for `warp_id` / `lane_id` / `num_warps` only — see §6.4).
- **Divide-by-zero** follows standard RV32M behavior: `DIV` / `DIVU` by zero return all-ones (`−1` signed, `2^32−1` unsigned); `REM` / `REMU` by zero return the dividend. No exception or panic is triggered. Software that needs to trap on zero divisors should check explicitly before dividing.
- **Signed-overflow corner.** The `INT32_MIN / -1` case follows RV32M: `DIV` returns `INT32_MIN`; `REM` returns 0.
- **`FENCE` note:** `FENCE` decodes to a recognized instruction and executes as a **NOP**. On a single-hart, in-order machine with no speculative reordering of memory accesses, there is nothing to fence, so the RV32I-compliant behavior is a no-op. Software may emit `FENCE` (e.g., from a stock compiler/runtime) without it being rejected, but it has no ordering effect in this machine model.
- **Alignment requirement (loads, stores, and control-flow targets).** Every per-lane load and store must be **naturally aligned**: a 4-byte `LW`/`SW` to a 4-byte-aligned address, a 2-byte `LH`/`LHU`/`SH` to a 2-byte-aligned address, and any 1-byte `LB`/`LBU`/`SB` access (which is always aligned). Every taken control-transfer target PC (`JAL`, `JALR`, and taken conditional `BRANCH`) must be **4-byte aligned** — note `JALR` masks only bit 0 per RV32I, so a target ≡ 2 (mod 4) is reachable and must be caught. A misaligned data address or a misaligned taken-control-flow target is a **fatal fault**, cause **`0x9` (`PANIC_MISALIGNED`)**, registered under the fault-registration & termination contract (§4.8.4): detected at **issue** on the committed path, **drain-imprecise**, with the faulting instruction's **own writes suppressed** — for a data access no lane commits a read or store, and for `JAL`/`JALR` the link-register write (pc+4 to rd) is suppressed by hoisting the target check above the lane sweep; a conditional branch has no register write and only its redirect is suppressed. A **not-taken** branch with a misaligned *encoded* target does **not** fault (standard RISC-V semantics — the target is never used). For a data load/store the fault is evaluated **per active lane in lane order, checking alignment before bounds**: the first violating lane latches the cause, and within a lane a misalignment (`0x9`) is latched ahead of an out-of-bounds (`0x7`). Because natural alignment guarantees each access lies entirely within one 128-byte cache line, the memory pipeline's no-line-crossing assumption (§5.1, §5.2) is now **enforced** by this fault rather than merely assumed. The per-SM scratchpad (`SHLD`/`SHST`, §5.7) is **carved out**: it is word-masked and clamp-tolerant with no alignment fault. Software (and the compiler/runtime) must guarantee natural alignment; a stock RV32IM toolchain emits only aligned accesses and 4-byte-aligned control targets, so conforming code never trips this fault.

### 2.2 Custom Extension: Weight-Stationary Tensor Core

A **16×16 weight-stationary systolic array** computes `C[N×16] = A[N×K] · B[K×16]` tile matmuls directly out of shared memory (§5.7), accumulating into a dedicated SM-global **Tensor Memory** (TMEM, §7.1). `K` and `M` are fixed at the array dimension (`tensor_array_dim`, default 16); `N`, the number of streamed activation rows, is fixed at 16 in v1 (square tiles only — see §10). Weight tile `B` is loaded into the array and held stationary; activation tile `A` streams through row by row, and one INT32 output row exits per cycle (after pipeline skew). Five tensor-core instructions occupy the RISC-V `custom-0` opcode space (opcode `0001011`), all I-type, selected by `funct3` (the same opcode also carries the two warp-divergence control instructions `SETRPC`/`JOIN` in `funct3` `0x5`/`0x6` — §2.6):

| Instr      | `funct3` | Assembly                    | Semantics |
|------------|----------|------------------------------|-----------|
| `TMMA.LO`  | `0x0`    | `TMMA.LO  rd, rs1, imm12`   | Enqueue a 16×16×16 multiply-accumulate, output columns 0–15 |
| `TMMA.HI`  | `0x1`    | `TMMA.HI  rd, rs1, imm12`   | Enqueue a 16×16×16 multiply-accumulate, output columns 16–31 |
| `TMEMRD`   | `0x2`    | `TMEMRD   rd, imm12`         | Read one TMEM row into all 32 GPRF lanes (§2.2.1) |
| `TMEMZ`    | `0x3`    | `TMEMZ    imm12`             | Zero one TMEM row (§2.2.1) |
| `TWAIT`    | `0x4`    | `TWAIT    imm12`             | Stall the warp until its outstanding-tensor counter ≤ `imm12` (§2.5) |
| `SETRPC`   | `0x5`    | `SETRPC   <label>` (B-type) | Arm the reconvergence PC for the next branch — warp divergence (§2.6) |
| `JOIN`     | `0x6`    | `JOIN`                       | Drain matching reconvergence-stack entries — warp divergence (§2.6) |
| reserved   | `0x7`    | —                            | Illegal |

**Encoding (I-type, all five instructions):**

```
 31                      20  19    15  14  12  11    7  6       0
┌──────────────────────────┬────────┬───────┬────────┬──────────┐
│         imm[11:0]        │  rs1   │funct3 │   rd   │  opcode  │
│         12 bits          │ 5 bits │ 3 bits│ 5 bits │ 0001011  │
└──────────────────────────┴────────┴───────┴────────┴──────────┘
```

**`TMMA.LO` / `TMMA.HI` field usage and semantics:**
- `rs1` names the GPR holding the **activation** SMEM byte base (`a_base`).
- `rd` names the GPR holding the **weight** SMEM byte base (`b_base`) — **read as a source, not written**. The instruction has `has_rd = false` (no GPRF write); decode routes the `rd` field's bits onto the operand collector's standard second-operand (rs2) gather path, so `TMMA` is a plain two-source-read instruction from the operand collector's point of view — no third GPRF port, no extra operand-collector cycle (a **field mux, not a port**, §4.4). The scoreboard treats the register named by the `rd` field as an ordinary RAW source (§8), not a WAW destination.
- `imm12` is the **TMEM base row literal** (the row that output row 0 accumulates into), interpreted relative to the per-warp TMEM base register: `effective_row = (tmem_base[warp] + imm12) & 0xFFF` (§2.5, §3).
- **All three register values (`a_base`, `b_base`, and later `TMEMRD`'s destination) are read from lane 0 only** — every tensor instruction is warp-uniform (the `kernel_cc` uniformity contract).

**Tile math and memory layout.** Both tiles are contiguous 256 B INT8 blocks in shared memory, stored under the **intra-tile XOR row swizzle**: logical tile row `r` occupies the 16-byte chunk `swz(r, base)` of the tile, with bytes linear within the chunk:

```
swz(r, base) = (r & 8) | ((r & 7) ^ T),   T = (base >> 8) & 7      (≡ r ^ T, since T has no bit 3)

A[i][k] at byte  a_base + swz(i, a_base)*16 + k     (i, k in 0..15)
B[k][j] at byte  b_base + swz(k, b_base)*16 + j     (k, j in 0..15)
```

The swizzle is architectural — software stores operand tiles through it and `TMMA` reads them back through it. Its properties:

- **`T` comes from the operand base alone** (bits 10:8) — one 3-bit extract in the streamer's address generator, no side-band state and no encoding change. For the 256 B-aligned tiles every kernel stages, the swizzled byte address of an element is obtained from its plain row-major address `a` as `a ^ ((a >> 4) & 0x70)` (self-keying; the `gpu_tile_swz` helper in `kernel_cc`).
- **The permutation is a bijection on rows 0..15 for every `T` and keeps the tile contiguous**: it reorders rows only *within* each 128 B half (bit 3 of the row index is preserved), so the tile still occupies its own 256 B span and the staging buffer's fixed two-bank-row fill (§4.6.1) is unchanged.
- **Purpose: conflict-free cooperative staging.** Consecutive 256 B tile slots carry consecutive `T`, so when a cooperative staging pass writes one matrix row across 8 consecutive tiles (the `matmul_shared` idiom), the 8 within-tile destinations land on 8 *distinct* bank quads (`(r ^ T) & 7`) instead of one — `SHST` staging drops from 8-way bank conflict to conflict-free. A layout in which the 8 tiles of one pass occupy one contiguous 2,048 B group is what realizes this; kernels whose passes touch fewer tiles get a smaller (or no) reduction — e.g. 64 B half-line tail passes reach degree 2, not 1.
- **Scope.** The swizzle applies to `TMMA` operand tiles only. `TMEMLD`'s 32-word burst (§2.2.1) and all non-tile SMEM data remain linear.

Output row `i` accumulates into TMEM row `effective_row + i` (where `effective_row = (tmem_base[warp] + imm12) & 0xFFF`, §2.2 base-relative addressing), in the half selected by `LO`/`HI` (`half = 0` for `LO`, `half = 1` for `HI`), columns `half*16 + j`:

```
tmem[effective_row + i][half*16 + j] += Σ_{k=0..15} sext(A[i][k]) × sext(B[k][j])     for j in 0..15
```

The `+ i` sweep is not re-wrapped (§2.2 wrap-once-then-clamp): a row past the last physical TMEM row is dropped.

i.e. one `TMMA` computes a full 16×16×16 tile-matmul (4096 MACs) and accumulates (`+=`, wrapping INT32) its 16×16 output block into one 16-column half of 16 consecutive TMEM rows.

- **Signed operands only.** Unsigned and mixed-sign variants are not included in Phase 1.
- **Accumulate-only into TMEM; overwrite via `TMEMLD`/`TMEMZ`.** To compute a non-accumulated tile matmul, software first zeros the target rows with `TMEMZ` (or overwrites a bias via `TMEMLD`, §2.2.1) before issuing `TMMA`.
- **Overflow: wrapping.** TMEM accumulation wraps on overflow using standard two's complement arithmetic, consistent with RISC-V `MUL`/`ADD` behavior. No saturation or trapping.

**Overflow headroom analysis:** Each signed INT8 × INT8 product has magnitude at most 16,384 (−128 × −128). One `TMMA` sums 16 such products into a given output element, so it adds at most 16 × 16,384 = 262,144 to that TMEM element. INT32 can hold ±2,147,483,647, so approximately 8,192 chained `TMMA`s accumulating into the same output element (`K` ≈ 8192 × 16 = 131,072) can execute before overflow risk. Typical inference reduction dimensions (hidden dimensions of 256–4096) are well within range; very deep split-K reductions (§9.1) should periodically drain via `TMEMRD` and re-stage.

**Hardware mapping and async issue model:**
- `TMMA` executes on the **`TENSOR`** unit (§4.6) — the tensor orchestrator's FIFO plus the systolic array and its SMEM streamer. It is **off-arbiter**: it presents no result at the writeback arbiter (§4.7) and reserves no GPRF writeback-bitmap slot. Issuing a `TMMA` increments the issuing warp's **outstanding-tensor counter** (§8); the orchestrator's asynchronous completion decrements it via a backward wire (§4.6.1).
- **Async, multi-outstanding.** A warp may have multiple `TMMA`/`TMEMLD`/`TMEMZ` ops in flight at once — there is no per-warp serialization requirement. The orchestrator's single FIFO retires all TMEM-writing ops (from every warp) in arrival order, so a warp's own writes can never reorder relative to each other (§4.6.1, §7.1).
- **Base-relative TMEM addressing.** Because both operand-collector reads are consumed by the SMEM bases, the TMEM row `imm12` in every tensor op is still a literal — it cannot be computed at runtime from a register. It is **not** an absolute row, however: each warp carries a 12-bit **per-warp TMEM base register** (§3), written by `TMEMBASE imm12` (§2.5), and every TMEM row reference resolves to
  ```
  effective_row = (tmem_base[warp] + imm12) & 0xFFF
  ```
  computed **once per instruction at issue**. The base resets to 0 on every kernel launch (§6.6), so a binary that never issues `TMEMBASE` addresses rows exactly as the literal `imm12` — identical to the pre-`TMEMBASE` model. **Wrap-once-then-clamp:** the `& 0xFFF` wrap is applied only to `(tmem_base + imm12)`; a multi-row op (`TMMA`'s 16-row accumulate, `TMEMLD`) then indexes `effective_row + i` with **no re-wrap** — rows past the last physical row hit the §7.1 clamp (out-of-range write dropped, read returns zero), exactly as an oversized literal behaves. Per-warp output regions are therefore addressed by the **set-once idiom**: branch once on `warp_id` to set the base, then run a single shared kernel body using base-relative literals (§9.1). The **split-K** alternative — every warp accumulating a different K-slice into the *same* rows with a shared base, synchronized by `TWAIT` + `BARRIER` before the epilog reads — remains available (§9.1).

#### 2.2.1 Tensor Memory Move Instructions

Two of the five `custom-0` tensor instructions (§2.2) move data between shared memory / the GPRF and TMEM, plus one dedicated `custom-2` load:

| Instr    | Opcode          | `funct3` | Format | `rs1`                         | `rd`                   | `imm12`         | Semantics |
|----------|-----------------|----------|--------|--------------------------------|-------------------------|------------------|-----------|
| `TMEMLD` | custom-2 (`0b1011011`) | `0x3` (freed by deleting `SHLDA`) | I-type | SMEM **byte address** (imm is **not** added) | ignored | TMEM destination row | `tmem[imm12][c] ← smem_word(gpr[rs1] + 4*c)` for `c` in 0..31 — **overwrite** |
| `TMEMRD` | custom-0 (`0b0001011`) | `0x2`    | I-type | unused                         | real GPRF destination   | TMEM source row  | `gpr_lane_c[rd] ← tmem[imm12][c]` for `c` in 0..31 — 32-lane GPRF write, lane `c` gets TMEM column `c` |
| `TMEMZ`  | custom-0 (`0b0001011`) | `0x3`    | I-type | unused                         | unused                   | TMEM row         | `tmem[imm12][c] ← 0` for `c` in 0..31 — **overwrite**, full row only |

- **`TMEMLD`** is a **single full-bandwidth 32-word SMEM read** (all 32 banks, one word per column) written to TMEM row `imm12`, overwriting all 32 columns. It reuses the `custom-2` opcode and the freed `funct3 = 0x3` slot vacated by the deleted `SHLDA` (§2.4). Unlike `SHLD`, the effective address is `rs1` alone — **the immediate is not added to the address**; `imm12` is entirely consumed by the TMEM row. `TMEMLD` never touches the AGU/LDST path: it is routed to `ExecUnit::TENSOR` and enters the same orchestrator FIFO as `TMMA` (§4.6.1), incrementing the issuing warp's outstanding-tensor counter. The corresponding `custom-3` `funct3 = 0x3` slot (formerly `SHSTA`) is **deleted, not retargeted** — there is no TMEM→SMEM store path (§7.1); it decodes as reserved/illegal.
- **`TMEMRD`** reads one full TMEM row out to all 32 GPRF lanes in a 1:1 column↔lane map. It executes on the **ALU** as an ordinary side-file read with a normal GPRF writeback: 1-cycle unit latency, an ordinary GPRF writeback through the arbiter, reserving the ALU's writeback-bitmap slot (offset 3, §4.3/§4.7). `TMEMRD` is the **only** TMEM-reading instruction and the only TMEM op that does not enter the orchestrator FIFO — it therefore carries **no hardware ordering against the issuing warp's own queued TMEM writes**; that ordering is software's `TWAIT` discipline (§4.3, §7.1).
- **`TMEMZ`** zeros an entire TMEM row (all 32 columns) in one op — full-row only, so tiles that pack `LO`/`HI` halves into the same rows cannot zero independently; either don't share rows across independently-reused tiles, or re-initialize via `TMEMLD`. Routed to `ExecUnit::TENSOR`, rides the orchestrator FIFO, increments the outstanding-tensor counter.
- **Base-relative rows.** The `imm12` row in `TMEMLD`, `TMEMRD`, and `TMEMZ` is interpreted through the per-warp TMEM base register exactly as in `TMMA`: `effective_row = (tmem_base[warp] + imm12) & 0xFFF` (§2.2, §2.5). These are all single-row ops, so the wrap-once rule reduces to a single masked add; an out-of-range `effective_row` is dropped (`TMEMLD`/`TMEMZ`) or reads zero (`TMEMRD`) per the §7.1 clamp.
- `custom-0` `funct3` `0x5`/`0x6` are the warp-divergence control instructions `SETRPC`/`JOIN` (§2.6); `funct3 = 0x7` is **reserved** and decodes as illegal.

### 2.3 Custom Extension: Special Function Unit (SFU)

The **Special Function Unit (SFU)** is a programmable piecewise-linear (PWL) function evaluator that computes INT8-grade nonlinear activations, reciprocals, roots, exponentials, and logarithms in **one instruction per element**, plus a raw table-read mode for legacy `TLOOKUP` and arbitrary user tables. It bypasses the data cache path entirely and is fed from a host-loaded segment-table BRAM.

Both instructions live in the RISC-V `custom-1` opcode space (opcode `0101011`) and route to the same functional unit (`ExecUnit::SFU`), split by `funct3`:

| Instr     | `funct3` | Format | Semantics |
|-----------|----------|--------|-----------|
| `TLOOKUP` | `0x0`    | I-type | `rd ← table[rs1 + sign_extend(imm12)]` — raw table read |
| `SFU`     | `0x1`    | I-type | `rd ← f_fid(rs1)` where `fid = imm12[3:0]` selects a function descriptor |

- **`TLOOKUP` (funct3 = 0)** is byte-for-byte the legacy behavior: `rs1 + imm12` addresses the BRAM and the 32-bit entry is returned verbatim. `imm12` is the base offset selecting a sub-table region. It is also **function ID 0** in the SFU per-function stats.
- **`SFU` (funct3 = 1)** evaluates one of **16 host-loaded function descriptors** selected by `imm12[3:0]`. The upper immediate bits `imm12[11:4]` are **reserved-zero** — a nonzero value decodes as an illegal instruction (§4.8.3). `funct3` values `0x2–0x7` are reserved and decode as illegal.
- Both are standard **2-operand instructions** (`rs1` + immediate → `rd`), 1 cycle in the operand collector.

#### 2.3.1 The PWL datapath

Every non-RAW function decomposes into the same three steps — **range-reduce → look up a linear segment → denormalize** — realized by one shared per-lane datapath configured by a function descriptor:

```
 rs1 ─▶ PRE (clamp / CLZ-normalize / int-frac split / phase-wrap, symmetry fold)
     ─▶ segment table read: 32-bit entry = base[15:0] | slope[31:16] (slope int16)
     ─▶ DSP interpolate: y = ((base << 16) + slope·f16 + 2^15) >> 16
     ─▶ POST (barrel shift by sideband e/i, exponent add/pack, symmetry fixup, saturate) ─▶ rd
```

**PRE modes (range reduction):**
- **RAW** — bypass: `rd ← table[rs1 + table_base]`, entry returned verbatim (legacy `TLOOKUP`; an all-zero descriptor is RAW).
- **CLAMP** — saturate `|x|` to `[0, 2^AUX)`, split into a segment index and fraction; the input is a **signed** value (Q(.)`F_IN`). For the sigmoid family. An **overflow mode** bit selects behavior beyond the clamp: **flat** (bounded functions hold the boundary value) or **linear**, which **substitutes the unclamped `|x|` for the interpolant, bypassing the table read**. Linear overflow feeds the substituted value into the symmetry fixup so the GLU family yields `y = x` above the clamp and `y = 0` below it (both correct limits). Substituting the *unclamped* value is load-bearing: clamp-into-table followed by the `−|x|` fixup would give `f(bound) − |x|` on the folded negative branch, which is catastrophically wrong.
- **EXP_SPLIT** — treat the input as an **unsigned magnitude** `u` (u16), split into integer part `i` (→ POST shift sideband) and fraction `f` (→ table). Beyond the table domain the output underflows to a true zero rather than piling up phantom mass at a clamp edge.
- **CLZ_NORM** — count leading zeros, normalize the mantissa into `[1, 2)`; the shift amount `e` rides the sideband. For `RECIP`, `LOG2`, `RECIP_NORM`.
- **CLZ_NORM_EVEN** — force the normalization shift even so the mantissa is in `[1, 4)`, indexed as two per-octave halves selected by the mantissa MSB (`[1,2)` fine, `[2,4)` 2× coarser). POST then shifts by exactly `e/2` — no odd/even correction. For `RSQRT`.
- **WRAP** — mask the phase to one turn (a free bit mask), fold by quarter-wave symmetry. `AUX` is a quarter-turn phase offset (0 = sin, 1 = cos). Exact `+1.0` saturation at the quarter point. For `SIN`/`COS`.

**Symmetry folds** (halve the stored domain): **ODD** `f(−x) = −f(x)` (tanh; also the sin half-wave sign), **GLU** `f(−x) = f(x) − x` (SiLU, GELU), **COMPL** `f(−x) = 1 − f(x)` (sigmoid).

**Interpolation** is a fixed convention, **not** a per-descriptor shift: the slope is stored in base-LSBs-per-segment, the intra-segment fraction `f` is left-aligned to Q0.16 (zero-padded), and the DSP computes `y = ((base << 16) + slope·f16 + 2^15) >> 16` (the rounding half OR'd into the zero low bits). This is provably bit-identical to a variable-fraction-width form; the table generator owns the slope scaling. `base` is interpreted as int16 or uint16 per the descriptor's `BASE_UNSIGNED` bit; `slope` is always a two's-complement int16.

**POST modes (denormalize):**
- **NONE** — no shift (CLAMP family; the symmetry fixup and saturation apply).
- **SHR_I** — `>> i` with round-to-nearest (EXP2NEG). Output Q0.16.
- **SHR_E** — shift by exponent `e` into Q0.31 (RECIP): `sh = e − 15`, `y = (sh ≥ 0) ? round(interp >> sh) : interp << −sh`.
- **SHR_E_HALF** — shift by `e/2` into Q0.31 (RSQRT).
- **ADD_E** — `(e << 16) + interp` (LOG2). Output Q5.16.
- **NORM_PACK** — **bypass the shifter**: `rd = (e << 16) | mantissa` (RECIP_NORM). This preserves the full ~16-bit relative precision at any input magnitude; the fixed-Q0.31 `RECIP` output otherwise collapses to `31 − e` significant bits, a **row-wide scale error** on a softmax denominator. `RECIP_NORM` is the standard softmax epilog and shares `RECIP`'s table region (zero extra entries).

All POST shifts round to nearest (add `2^(sh−1)` before shifting); this is load-bearing for the EXP2NEG underflow-to-zero behavior. Because a 16-bit fraction cannot represent 1.0 exactly, the interpolant for `EXP2NEG(0)`, `RECIP(1)`, and `RSQRT(1)` saturates to the mantissa cap `65535` (−1.5e-5): `EXP2NEG(0)` returns that value directly (Q0.16), while for `RECIP(1)`/`RSQRT(1)` the `SHR_E`/`SHR_E_HALF` projection left-shifts it into Q0.31, so the architectural result is `65535 << 15 = 2147450880` (`0x7fff8000`). `SIN(¼ turn)` is exactly `+16384`. The golden model encodes these saturations explicitly so the RTL matches bit-for-bit.

#### 2.3.2 Locked per-function configuration

The formats below are locked by the accuracy study (`tools/sfu_tablegen.py`, the bit-exact golden model and production table generator). Table images are **per-workload** — descriptors bind function IDs to whatever regions a loaded image defines; no real workload needs all functions resident.

| Fn ID | Name | PRE | SYM | POST | Input | Output | Segs |
|-------|------|-----|-----|------|-------|--------|------|
| 0  | `RAW` / `TLOOKUP` | RAW | — | — | address | raw 32b | n/a |
| 1  | `EXP2NEG` (`2^-u`) | EXP_SPLIT | — | SHR_I | u16 U5.11, `[0,32)` | Q0.16 | 128 |
| 2  | `RECIP` | CLZ_NORM | — | SHR_E | u32 ≥ 1 | Q0.31 | 128 |
| 3  | `RSQRT` | CLZ_NORM_EVEN | — | SHR_E_HALF | u32 ≥ 1 | Q0.31 | 128 (2×64) |
| 4  | `SILU` | CLAMP ±8, linear ovf | GLU | NONE | S Q4.11 | S Q4.11 | 128 |
| 5  | `GELU` | CLAMP ±8, linear ovf | GLU | NONE | S Q4.11 | S Q4.11 | 128 |
| 6  | `SIGMOID` | CLAMP ±8, flat ovf | COMPL | NONE | S Q4.11 | Q0.15 | 128 |
| 7  | `TANH` | CLAMP ±8, flat ovf | ODD | NONE | S Q4.11 | S Q1.14 | 128 |
| 8  | `LOG2` | CLZ_NORM | — | ADD_E | u32 ≥ 1 | U Q5.16 | 64 |
| 9  | `SIN` | WRAP (AUX=0) | ODD | NONE | Q0.16 turns | S Q1.14 | 64 |
| 10 | `COS` | WRAP (AUX=1) | ODD | NONE | Q0.16 turns | S Q1.14 | 64 |
| 11 | `RECIP_NORM` | CLZ_NORM | — | NORM_PACK | u32 ≥ 1 | `(e<<16)\|mant` | 0 (shares `RECIP`) |

For the CLZ-normalized families (`RECIP`/`RSQRT`/`LOG2`/`RECIP_NORM`) the intra-segment fraction width is a fixed **12 bits** (a datapath convention, not a descriptor field; `F_IN` is 0 for these). `SIGMOID` is the only COMPL function, so its complement constant is the Q0.15 representation of 1.0 (`1 << 15`).

#### 2.3.3 Image + descriptor layout

The host image is a single DMA stream of **1040 little-endian 32-bit words**:
- **Words `[0 .. 1023]`** — the segment-table BRAM. Each entry packs one `(base, slope)` pair: `entry = base[15:0] | slope[31:16]`.
- **Words `[1024 .. 1039]`** — the 16 function descriptors (one per function ID). Words at or above 1024 route to descriptor state regardless of the configured table size.

A plain **1024-word** (table-only) load leaves every descriptor zero — an all-zero descriptor decodes as RAW, so unconfigured slots behave like legacy `TLOOKUP` over the table region. The image is generated together with the tables by `tools/sfu_tablegen.py` (model and production artifact are the same code, so they cannot drift). Descriptor bit fields:

| Bits | Field | Meaning |
|------|-------|---------|
| `[3:0]`   | PRE           | 0 RAW, 1 CLAMP, 2 EXP_SPLIT, 3 CLZ_NORM, 4 CLZ_NORM_EVEN, 5 WRAP |
| `[5:4]`   | SYM           | 0 NONE, 1 ODD, 2 GLU, 3 COMPL |
| `[8:6]`   | POST          | 0 NONE, 1 SHR_I, 2 SHR_E, 3 SHR_E_HALF, 4 ADD_E, 5 NORM_PACK |
| `[9]`     | OVF           | 0 flat, 1 linear (substitute unclamped `|x|`, bypass table) |
| `[13:10]` | F_IN          | input fraction bits (CLAMP / EXP_SPLIT families) |
| `[17:14]` | LOG2SEGS      | log2 of the segment count |
| `[27:18]` | TABLE_BASE    | word index of the function's table region |
| `[28]`    | BASE_UNSIGNED | 0 → base is int16 (sign-extended); 1 → uint16 |
| `[30:29]` | AUX           | CLAMP: log2 of domain bound; WRAP: quarter-turn phase offset |
| `[31]`    | reserved      | 0 |

These constants live in `sim/include/gpu_sim/sfu_descriptor.h` (the single C++ source of truth, mirroring the tablegen layout).

#### 2.3.4 Hardware mapping

- The SFU has a **dedicated functional unit** with its own local dispatch controller, independent of ALU, multiply, and LD/ST. It reads the segment BRAM and evaluates the descriptor; it does not use the data cache or coalescing unit.
- **Datapath:** one true-dual-port BRAM36 + `num_sfu_lanes` DSP48 lanes (default 2 lanes = 2 DSPs). The 5-stage pipeline (`SFU_PIPE_DEPTH`) is: S0 PRE, S1 BRAM address, S2 BRAM data, S3 DSP multiply, S4 DSP post-add + POST.
- **Latency:** the per-warp occupancy is `ceil(WARP_SIZE / num_sfu_lanes)` issue cycles + the 5-stage pipeline drain. At the default 2 lanes: `ceil(32/2) + 5 = 21` cycles. The unit asserts busy for the full duration; its single busy slot means a second warp cannot be accepted until the countdown completes and the result is consumed. A raw `TLOOKUP` shares this unified pipeline, so its warp latency is 21 cycles (was 17 before the rework).
- `num_sfu_lanes` is parameterizable (default 2, must divide `WARP_SIZE`) like `num_multiply_lanes`; each +2 lanes adds one BRAM36 replica + 2 DSPs.

**Host loading:** the image is host-loaded via DMA before kernel launch, alongside instruction BRAM loading (§6.2). Read-only at runtime; the write port is used only during host loading.

**Software (pre-SFU) interpolation pattern** — the old multi-instruction TLOOKUP idiom that the `SFU` instruction replaces with a single op:
```
# Compute interpolated GELU(x) the old way (now one `SFU rd, rs1, GELU_ID`):
TLOOKUP  r3, r1, 256       # r3 = table[256 + index]
ADDI     t0, r1, 1
TLOOKUP  r4, t0, 256       # r4 = table[256 + index + 1]
SUB      r5, r4, r3
MUL      r5, r5, r2
SRA      r5, r5, FRAC_BITS
ADD      r3, r3, r5        # interpolated result
```

### 2.4 Custom Extension: Shared Memory Access

Two custom instructions provide GPR-to/from-scratchpad word access for the per-SM shared-memory scratchpad (§5.7). They occupy the RISC-V `custom-2` and `custom-3` opcode spaces and reuse the standard load/store encodings so that the existing address-generation datapath (`rs1 + imm`) and immediate decoders carry them with no new field logic.

| Instr   | Opcode (custom)              | Format | `funct3`             | Semantics |
|---------|------------------------------|--------|----------------------|-----------|
| `SHLD`  | `0b1011011` (custom-2, 0x5B) | I-type | `0x2` (`FUNCT3_SHW`) | `rd ← shmem[rs1 + imm_i]` |
| `SHST`  | `0b1111011` (custom-3, 0x7B) | S-type | `0x2` (`FUNCT3_SHW`) | `shmem[rs1 + imm_s] ← rs2` |

- **Word-only, 4-byte aligned.** The effective address `rs1 + imm` is a **byte address** (identical in form to a global `LW`/`SW`); the low two bits are masked at the scratchpad backend. `SHLD` is `custom-2 funct3 = 0x2`; `SHST` is `custom-3 funct3 = 0x2`. `custom-2 funct3 = 0x0` is `BARRIER` (§2.5), `custom-2 funct3 = 0x1` is `TMEMBASE` (§2.5), `custom-2 funct3 = 0x3` is `TMEMLD` (§2.2.1), and `custom-2 funct3 = 0x4/0x5/0x6` are the asynchronous-copy instructions `CPASYNC`/`CPSHAPE`/`CPWAIT` (§2.7). The remaining slots in either opcode — `custom-2 funct3 = 0x7` (the **only** free custom-2 encoding point) and `custom-3 funct3 = 0x0/0x1/0x3–0x7` (including the deleted `SHSTA` slot, `0x3`) — are **reserved** and decode as illegal.
- **Per-SM scope.** A single scratchpad is shared by all resident warps on the SM (see §5.7); cross-warp race conditions are the program's responsibility (the same caveat that already applies to global memory in this single-SM design).
- **Synchronization.** The `BARRIER` instruction (§2.5) shares the `custom-2` opcode (`funct3 = 0x0`) and provides all-warp synchronization, so cross-warp producer/consumer patterns through the scratchpad no longer require a spin-poll or a kernel-level handoff. Races between warps that do **not** synchronize through `BARRIER` remain the program's responsibility.
- **Pipeline routing.** Both instructions target `ExecUnit::LDST` and share the address-generation stage with global `LW`/`SW`. After address generation the AGU routes the entry by trace flag to a SECOND decoupling FIFO (`shared_mem_fifo_`), distinct from the global `addr_gen_fifo_`. The two LDST FIFOs share the AGU's single in-flight slot (so a global and a shared op are never mid-address-generation simultaneously) and share the scheduler's `unit_busy_[LDST]` addr-gen-spacing countdown; the FIFO-occupancy gate is per-FIFO (both shared instructions gate against the shared FIFO).
- **Operand collection.** Standard 1–2-operand GPRF gather: `SHLD` reads `rs1` (1 source); `SHST` reads `rs1` and `rs2` (2 sources). 1 operand-collector cycle, identical to global `LW`/`SW`.
- **The freed `funct3 = 0x3` slots.** `SHLDA` (`custom-2`) is **deleted, not retargeted** — its slot becomes `TMEMLD` (§2.2.1), which routes to `ExecUnit::TENSOR`, not `LDST`, and does not share this FIFO. `SHSTA` (`custom-3`, `funct3 = 0x3`) is **deleted with no replacement** — there is no TMEM→SMEM store path (§7.1) — and decodes as reserved/illegal.
- **Tensor-streamer read-port ownership.** While the tensor orchestrator's SMEM streamer (§4.6.1) is running an operand staging **fill** or a `TMEMLD` burst, it holds the scratchpad banks' **read ports** exclusively, blocking `SHLD` from being drained by the `SharedMemoryUnit`; with the default simple-dual-port (1R1W) banks (`shared_mem_dual_port`, §5.7), `SHST` drains concurrently on the independent **write ports**. §5.7 has the full ownership contract, including the single-port fallback mode in which both instructions are blocked. A queued `SHLD` waits in `shared_mem_fifo_` (in-order, so it also holds back stores queued behind it), but only for the length of a fill run — the operand staging buffer means the streamer does **not** hold the ports while a tile streams into the array, so a run of back-to-back tensor tiles no longer starves loads (§4.6.1, §5.7). A `SHST` racing the stream for the same words is a software-managed hazard (§5.7).
- **Copy-engine write-port ownership.** Symmetrically, while the asynchronous copy engine (§2.7, §4.6.2) holds the scratchpad banks' **write ports** to land a descriptor row, `SHST` is blocked from being drained by the `SharedMemoryUnit` (the engine has absolute priority); under the default dual-port banks `SHLD` drains concurrently on the independent read ports. The engine's ownership window is one cycle per bank-row-wide group of a descriptor row, not a whole descriptor. §5.7 has the full write-port ownership contract, including the single-port fallback ordering (streamer > engine > SIMT). A `SHST` or `SHLD` racing an engine write for the same words is a software-managed hazard (§5.7).

---

### 2.5 Custom Extension: Barrier Synchronization

This section covers the design's **issue-consumed** custom instructions — those the warp scheduler retires at the issue stage without ever dispatching them to an execution unit (no operand collection, no writeback slot). Two provide synchronization: an all-warp barrier (`BARRIER`), and a per-warp drain gate on outstanding tensor-core operations (`TWAIT`, §2.2). A third, `TMEMBASE`, writes the per-warp TMEM base register (§2.2, §3). `BARRIER` is the `__syncthreads()` analog for this design; because there is no concept of thread blocks (a single SM, no thread-block hierarchy), it synchronizes **every resident warp on the SM**. (Intra-warp divergence, §2.6, is orthogonal — all three require a full active mask like the other warp-scoped ops.) A fourth issue-consumed instruction, **`CPWAIT`** — the copy-engine twin of `TWAIT`, gating on the per-warp outstanding-**copy** counter — follows the identical shape but is documented with the rest of the asynchronous-copy extension in §2.7.

| Instr      | Opcode (custom)              | Format | `funct3`             | Semantics |
|------------|------------------------------|--------|----------------------|-----------|
| `BARRIER`  | `0b1011011` (custom-2, 0x5B) | I-type | `0x0` (`FUNCT3_BARRIER`) | All resident warps synchronize; no architectural effect |
| `TWAIT`    | `0b0001011` (custom-0, 0x0B) | I-type | `0x4`                 | Issuing warp stalls until its outstanding-tensor counter (§8) is ≤ `imm12` |
| `TMEMBASE` | `0b1011011` (custom-2, 0x5B) | I-type | `0x1` (`FUNCT3_TMEMBASE`) | Latch `tmem_base[warp] ← imm12`; every later TMEM row reference resolves to `(tmem_base + row_imm) & 0xFFF` (§2.2) |

**`BARRIER`:**
- **Shares the `custom-2` opcode with `SHLD`/`TMEMLD`/the copy extension**, dispatched by `funct3` (`0x2` → `SHLD`, `0x3` → `TMEMLD`, `0x4`/`0x5`/`0x6` → `CPASYNC`/`CPSHAPE`/`CPWAIT` (§2.7), `0x0` → `BARRIER`). This keeps "sync" in the same opcode space as the scratchpad it complements. Only `funct3 = 0x7` stays reserved (illegal).
- **No operands, no result.** `rd`/`rs1`/`rs2`/`imm` are ignored; the instruction reads and writes no GPRF register and touches no memory. It is a **functional no-op** (like `FENCE`) — the cross-warp ordering it provides is enforced entirely by the issue-stage gate (§4.9), not by any state change in the functional model.
- **Decode routing.** `BARRIER` decodes to `target_unit = SYSTEM` and is **consumed at the issue stage** (§4.9) rather than flowing to operand collection — it engages no execution unit and reserves no writeback slot. `EBREAK` (also `SYSTEM`) is issue-consumed the same way (its issue registers the panic, §4.8); `ECALL` is the one `SYSTEM` op that still flows to operand collection, where its whole-warp retirement is applied.
- **Memory ordering.** Because the functional model executes in issue order and the barrier gates issue, every pre-barrier `SHST` (across all warps) is executed before any post-barrier `SHLD`. No separate memory-fence drain is modelled: a simple synthesizable barrier blocks issue, and the scratchpad write has committed by the time the release broadcast lands.
- **`BARRIER` alone provides no tensor ordering.** `BARRIER` says nothing about a warp's *own* outstanding TMEM writes — a warp can park at a barrier with `TMMA`s still draining through the orchestrator. Cross-warp TMEM handoff therefore requires the producer(s) to `TWAIT` (drain their own outstanding counter to the threshold) *before* the `BARRIER`, so that every producer's TMEM writes are guaranteed complete by the time consumers are released to read: `TWAIT` (producer flush) → `BARRIER` → consumers `TMEMRD`. There is no dedicated "tensor barrier" instruction; this two-instruction idiom is the whole mechanism (§9.1).

**`TWAIT`:**
- **Issue-stage gate, not a dispatched instruction** — handled exactly like `BARRIER`: consumed by the warp scheduler at issue (§4.3), never enters operand collection, engages no execution unit, reserves no writeback slot, and is a functional no-op.
- **Semantics:** the issuing warp is ineligible for scheduling while its own **outstanding-tensor counter** (§8) is greater than `imm12`. Once the counter is at or below `imm12`, the instruction issues (advancing the PC, popping the instruction buffer) as a no-op.
- **`imm12` is an unsigned wait threshold (`wait_group(N)`).** The 12-bit immediate is zero-extended and compared directly against the counter: the warp is held while `counter > imm12` and issues once `counter ≤ imm12`. `imm12 = 0` is the full producer-side flush — the warp waits until every `TMMA`/`TMEMLD`/`TMEMZ` it has issued has completed — and is bit-for-bit the original `TWAIT` behavior. A nonzero `imm12` releases the warp with up to `imm12` of its own tensor ops still outstanding, so a kernel can overlap the current round's tensor batch with the next round's staging (issue round *r*'s TMMA batch, then `TWAIT imm12 = BATCH` to wait for all *prior* rounds while round *r* keeps running). The outstanding-tensor counter counts `TMMA` + `TMEMLD` + `TMEMZ` exactly as before; the threshold changes only *when* the gate releases.
- **Per-warp only.** `TWAIT` observes only the issuing warp's own counter — there is no cross-warp rendezvous. Cross-warp producer/consumer handoff is the `TWAIT` + `BARRIER` idiom described above.

**`TMEMBASE`:**
- **Shares the `custom-2` opcode** with `SHLD`/`TMEMLD`/`BARRIER`, dispatched by `funct3 = 0x1` (§2.4). Assembly: `.insn i 0x5b, 0x1, x0, x0, imm12` (`rs1`/`rd` ignored).
- **Immediate-only.** `imm12` is the 12-bit base value; no GPRF register is read or written and no memory is touched. It latches the issuing warp's **per-warp TMEM base register** (§3): after `TMEMBASE b`, every subsequent TMEM row reference by this warp — `TMMA`, `TMEMLD`, `TMEMRD`, `TMEMZ` — resolves to `effective_row = (b + row_imm) & 0xFFF` (§2.2). A register-operand form (`TMEMBASE rs1`) is a Phase-1 exclusion (§10); bases used in practice are small literals.
- **Decode routing.** Decodes to `target_unit = SYSTEM` and is **consumed at the issue stage** like `BARRIER`/`TWAIT` (§4.3): it engages no execution unit, reserves no writeback-bitmap slot, and arms no structural countdown. Unlike `BARRIER` it does **not** park the warp; unlike `TWAIT` it has **no scan-time gate** — nothing is waited on.
- **No hazard — issue-consumed, applied in program order.** The functional model updates the base at issue, in program order, exactly where the scheduler consumes the instruction. Every TMEM op *after* the `TMEMBASE` therefore sees the new base and no TMEM op *before* it can — so there is no read/write hazard on the base, no scoreboard bit, no issue gate, and no divergence/rest reason. (The timing model copies the decoded `imm12` into the tensor op it dispatches but never consumes the base behaviorally; the functional model is the sole row-resolving site.)
- **Warp-uniform.** `TMEMBASE` requires a full active mask (partial-mask panic cause `0x3`, §2.6) — the base is a whole-warp register, not per-lane.

### 2.6 Custom Extension: Warp Divergence (Active Mask + Reconvergence Stack)

Intra-warp control-flow divergence is supported through a per-warp **active mask** and a fixed-depth **parked-group stack**, driven by two explicit control instructions (`SETRPC`, `JOIN`) in an **armed-rpc** reconvergence scheme (a robust variant of stack-based immediate-post-dominator reconvergence). Lane-varying `if`/`for` written in `kernel_cc` works directly; a post-compilation assembly pass (`tools/divergence_pass.py`) inserts `SETRPC` immediately before each conditional branch and a `JOIN` at that branch's reconvergence point — these instructions are compiler/pass-generated, not hand-written in the normal flow.

The armed-rpc scheme was chosen over a naive "`SETRPC` pushes a SYNC entry / `JOIN` pops" design because the naive form breaks on two ordinary CFG shapes the pass emits: (a) a **compare chain** where several branches share one reconvergence block — a path that skips one branch's `SETRPC` still executes that branch's `JOIN`, so pushes and pops no longer balance; and (b) a **uniform loop** whose in-body `SETRPC` pushes one entry per iteration but whose single `JOIN` at the exit pops only one — a leak that overflows the stack. The armed-rpc scheme fixes both: `SETRPC` never pushes (it only *arms* a pending reconvergence PC that the very next branch consumes), and a `JOIN` acts only on stack entries tagged with its own address, so a `JOIN` a path never diverged into is a harmless no-op.

**Per-warp architectural state:**
- **Active mask** — a 32-bit lane mask (bit *c* = lane *c* active). Reset to all-ones (fully converged) at kernel launch. An instruction executes, and has architectural effect, only on its active lanes; inactive lanes read/write no register and issue no memory/SFU/TMEM access.
- **Armed rpc** — a `{valid, addr}` slot. `SETRPC` sets it; the next instruction consumes it (a divergent branch) or clears it (anything else). Not a stack — a single pending value.
- **Parked-group stack** — up to `divergence_stack_depth` entries (default 32), each `{rpc, other_pc, other_mask, restore_mask}`. Pushed by a divergent branch: `rpc` is the armed reconvergence address (the `JOIN` that will drain the entry), `other_pc`/`other_mask` are the parked taken-side's resume PC and lanes, and `restore_mask` is the full active mask at the branch (restored at reconvergence).

**Encodings** (custom-0 opcode `0b0001011`, the free `funct3` slots `0x5`/`0x6`):

| Instr    | `funct3` | Format | Fields | Semantics |
|----------|----------|--------|--------|-----------|
| `SETRPC` | `0x5`    | **B-type** | `rs1 = rs2 = x0`; B-imm = signed byte offset to the reconvergence PC | Arm `armed_rpc = {valid, pc + sext(B-imm)}` (no stack effect, no redirect) |
| `JOIN`   | `0x6`    | **I-type** | `rd = rs1 = x0`, `imm = 0` | Drain stack entries tagged with this `JOIN`'s address (switch to a parked group, or reconverge) |

`SETRPC` is B-type so the assembler emits a native PC-relative fixup to the reconvergence label (`.insn b 0x0b, 0x5, x0, x0, <label>`); the ±4 KB B-immediate bounds the `SETRPC`→`JOIN` span, not kernel size. `JOIN` takes no operands (`.insn i 0x0b, 0x6, x0, x0, 0`). Both resolve on the ALU (the branch-resolver home). `funct3 = 0x7` remains reserved/illegal.

**Semantics (evaluated per instruction, in program order):**

| Op | Action |
|----|--------|
| `SETRPC rpc` | Set `armed_rpc = {valid = true, addr = pc + sext(B-imm)}`. No stack effect, never redirects. (`DivergenceOutcome::NONE`.) |
| Conditional branch | Evaluate the comparison **per active lane** → `taken_mask ⊆ active_mask`. **Uniform** (`taken_mask == 0` or `taken_mask == active_mask`): behave exactly as the pre-divergence model (scalar taken/target redirect; `UNIFORM_BRANCH`). **Divergent** (otherwise): if `armed_rpc` is not valid → panic (cause `0x6`, divergent branch with no armed `SETRPC`); else push `{rpc = armed_rpc.addr, other_pc = branch_target, other_mask = taken_mask, restore_mask = active_mask}`, set `active_mask &= ~taken_mask`, and continue at the fall-through (not-taken side first; `DIVERGE_PUSH`). Overflow → panic (cause `0x5`). |
| Any other instruction | After executing, clears `armed_rpc` (only `SETRPC` leaves it armed for the following branch). |
| `JOIN` at address `A` | **Drain loop:** while the stack is non-empty and `top.rpc == A`: if `top.other_mask != 0` (a live parked group) → set `active_mask ← top.other_mask`, redirect PC to `top.other_pc`, mark the entry spent (`top.other_mask ← 0`, entry **stays** on the stack), stop (`JOIN_SWITCH`); else (a spent entry) → set `active_mask ← top.restore_mask`, pop, and **continue draining** (`JOIN_MERGE`; several same-`A` entries — e.g. a loop that diverged in several iterations — can merge in one `JOIN` execution). If the stack is empty or `top.rpc != A`, the `JOIN` is a **no-op** (`JOIN_NOP`) — a legitimate outcome for a path that skipped the `SETRPC` for this region. |

A `JOIN` reached by a branch that stayed **uniform** finds no entry tagged with its address (none was pushed) and is a `JOIN_NOP` — the uniform overhead is two cheap instructions (`SETRPC` + `JOIN`) that touch no stack. `JOIN` is **never** an error, even on an empty stack: a skipped-`SETRPC` path legitimately executes other regions' `JOIN`s.

**Worked examples:**
1. **Compare chain.** `SETRPC J1; b1` (divergent, splits lanes) then, on the not-taken side, `SETRPC J2; b2` (uniform); both reconverge at a shared exit block holding `JOIN J2` then `JOIN J1`. `b1` pushes one entry tagged `rpc = J1`; `b2` is uniform and pushes nothing. The not-taken side reaches `JOIN J2` → top entry's `rpc = J1 ≠ J2` → **no-op**; then `JOIN J1` → top matches, its group is live → **switch** to `b1`'s taken lanes. Those lanes run and reach `JOIN J2` (no-op) then `JOIN J1` again → top now spent → **merge** (restore the full pre-`b1` mask), pop, stack empty, reconverged.
2. **Uniform 64-iteration loop.** The in-body `SETRPC` arms each iteration and the loop branch is uniform every iteration, so nothing is ever pushed. **Stack depth stays 0** for the whole loop; the single exit `JOIN` is a no-op.
3. **Ragged loop** (lanes exit in different iterations). Each iteration that diverges pushes **one** entry tagged with the exit `JOIN`'s address (`other_mask` = that iteration's parked group, `restore_mask` = the lanes active that iteration). All entries share the same `rpc`. The single exit `JOIN` drains them across repeated dynamic executions — **switch** into a parked group, which re-executes to the same `JOIN` and **merges**, then the drain continues to the next same-`rpc` entry, switch → re-execute → merge, until the stack empties and every lane has reconverged. (When a single `JOIN` execution merges several same-`rpc` entries at once, the functional model drains them **atomically** — the architectural result is exact — while the timing model models the per-warp stack as a RAM structure and charges **one cycle per drained entry**: an N-entry `JOIN_MERGE` holds the ALU N−1 extra cycles at resolve, so a single-entry merge is single-cycle and unchanged.)

**Uniform-only contracts** (runtime-asserted in the functional model — all fatal panics naming the offending PC and warp):
- **Full-mask-required ops.** `TMMA`, `TMEMLD`, `TMEMZ`, `TMEMBASE`, `TWAIT`, `CPSHAPE`, `CPASYNC`, `CPWAIT`, `BARRIER`, `ECALL`, and `EBREAK` require `active_mask` = all-ones. Executing any of them under a partial mask panics (cause `0x3`). These are warp-scoped: tensor and copy ops read GPR operands from lane 0 only, `TMEMBASE`/`CPSHAPE` write whole-warp registers, the barrier/`TWAIT`/`CPWAIT` gates count whole warps, and `ECALL` retires the whole warp — none has a coherent partial-mask meaning.
- **`TMEMRD` is explicitly per-lane-maskable.** `TMEMRD` is the one tensor op that is genuinely per-lane (`gpr_lane_c[rd] ← tmem[row][c]`); under a partial mask the inactive lanes simply do not read. This is a feature: it lets a divergent (e.g. lanes 0–15) region read a 16-column TMEM result without the LO/HI super-tile forcing that a full-mask read would require.
- **`JALR` must be uniform.** `JALR` computes its target for every active lane; if the targets differ across active lanes the model panics (cause `0x4`, "non-uniform indirect jump"). `JAL` is unconditional and never diverges. `-fno-jump-tables` in kernel builds keeps a lane-varying `switch` from becoming an indirect jump.

**Stack depth parameter and overflow.** `divergence_stack_depth` (default 32, `SimConfig`) sizes the per-warp parked-group stack. Only a divergent branch pushes, and **every live entry parks at least one lane that is disjoint from the still-active set and from every other live entry's parked lanes** — and this holds in *either* entry state: a *pending* entry (`other_mask != 0`) parks its taken-side lanes, while a *spent* entry (`other_mask == 0`, awaiting its merge) parks the lanes that switched away at its `JOIN` and are held in `restore_mask` pending reconvergence — still ≥1 lane, disjoint from the active set and from every other entry's parked lanes. So with 32 lanes and a non-empty active set at most **31** entries can be live at once. This 31-entry ceiling is a **global runtime bound**, independent of *how* the entries arose (deep static nesting or a single ragged loop whose lanes exit across many iterations), so the default depth 32 **always** suffices with one slot of margin. Overflow (a divergent branch past the configured depth) and a divergent branch with no armed `SETRPC` are **fatal runtime panics** (causes `0x5`/`0x6`), not silent wraps. The instrumentation pass's build-time depth check guards **static nesting only** — it counts one entry per statically nested divergent region and cannot see the *runtime* entry count of a ragged loop, whose single region can accumulate up to 31 same-`rpc` entries (bounded by lane count, not nesting). At the default depth 32 the 31-entry bound makes overflow vacuously impossible; but a *smaller* configured depth can still overflow at runtime on a ragged loop that passes the static nesting check. Note that `SETRPC` never pushes and `JOIN` on an empty (or non-matching) stack is a no-op, so neither can overflow or underflow.

**Design decision — the functional model owns the mask and stack.** The active mask, armed rpc, and parked-group stack are architectural state, exactly like the register file, and live in the **functional model**. It updates them at execute time, in program order — because the stack serializes the diverged paths (the not-taken side runs to the join, then each parked group runs to the join in turn), a single in-order pass is sound. Every `TraceEvent` is stamped with the `active_mask` the instruction executed under and, for control ops, a `DivergenceOutcome` (`UNIFORM_BRANCH` / `DIVERGE_PUSH` / `JOIN_SWITCH` / `JOIN_MERGE` / `JOIN_NOP` / `NONE`) plus the resulting next-PC (`div_next_pc`). The timing model consumes these to reproduce the identical push/redirect/merge without re-deriving the taken-mask itself. The **control-path** timing home is now implemented in the timing core: the ALU resolves `DIVERGE_PUSH`/`JOIN_SWITCH` as mispredict-style flushes and `JOIN_MERGE`/`JOIN_NOP` as correct predictions, the scheduler enters the branch shadow for `JOIN`, and the per-lane mask rides `WritebackEntry` for observability (§4.2, §4.7). Because the mask and stack are functional-owned, the timing model keeps **no** mask/stack registers of its own and needs **no** extended redirect payload — both divergence redirects are ordinary "flush + set PC" on the existing `RedirectRequest{valid, warp_id, target_pc}` wire, with fetch the sole PC writer. The **memory-path** and execution-unit mask effects (coalescer residual seed §5.2, gather-buffer completion §5.2.1, shared-memory bank-conflict seed §5.7, divide latency §3/§4.6) read the mask directly off the in-flight instruction's `TraceEvent.active_mask` — no new timing-model state was needed there either. Because a fully-converged warp carries an all-ones mask on every instruction and `DivergenceOutcome::NONE`, a binary with no `SETRPC`/`JOIN` and no divergent branch is bit-identical to the pre-divergence model.

### 2.7 Custom Extension: Asynchronous Global→SMEM Copy

Staging operand tiles from external memory into the scratchpad is, without this extension, entirely SIMT-mediated: a warp issues global loads, computes swizzled destination addresses, and issues `SHST`s, one word-per-lane at a time. That work is pure overhead against the tensor array it feeds — on the `matmul_shared` bench 11,235 instructions issue over 15,823 cycles and only 512 of them are `TMMA`; the rest is staging and its address math, ~71% of the issue port spent moving bytes. It is also capped by the cache's miss parallelism (`num_mshrs`, default 4), which is why `mshr_stall_cycles` is 17% of that run.

Three instructions offload that movement to a fixed-function **copy engine** (§4.6.2): a 2D-strided global→SMEM mover with its own descriptor FIFO, its own outstanding-read budget, and absolute priority on the scratchpad write ports. They occupy the three remaining low `funct3` slots of the `custom-2` opcode (`0b1011011`, 0x5B) — the memory/system-flavored space that already carries `BARRIER`, `TMEMBASE`, `SHLD`, and `TMEMLD` (§2.4, §2.5):

| Instr     | Opcode (custom)              | Format | `funct3` | Fields                                        | Semantics |
|-----------|------------------------------|--------|----------|-----------------------------------------------|-----------|
| `CPASYNC` | `0b1011011` (custom-2, 0x5B) | S-type | `0x4`    | `rs1` = global source base G, `rs2` = SMEM destination base D, S-imm reserved-zero | Enqueue one 2D copy descriptor `{G, D, S, R, L, mode}` to the copy engine; increment the issuing warp's outstanding-copy counter (§8) |
| `CPSHAPE` | `0b1011011` (custom-2, 0x5B) | S-type | `0x5`    | `rs1` = global row stride S (bytes), `rs2` = packed shape, S-imm reserved-zero | Latch the issuing warp's **copy shape register** (below) |
| `CPWAIT`  | `0b1011011` (custom-2, 0x5B) | I-type | `0x6`    | `rd`/`rs1` ignored, `imm12` = wait threshold  | Issuing warp stalls until its outstanding-copy counter (§8) is ≤ `imm12` |

After this extension `custom-2 funct3 = 0x7` is the **only** free encoding point left in the opcode; a further copy-family instruction (e.g. an SMEM→global direction, §10) would have to take it or move to another custom opcode.

**Encoding notes.** `CPASYNC` and `CPSHAPE` are **S-type** because each reads two GPRs and writes none — byte-for-byte the same field usage as `SHST` (§2.4), so the existing S-immediate decode path carries them with no new field logic. Their S-immediate is **reserved-zero**: assemblers emit 0 and the hardware ignores the field in v1 (it is the natural home for a future descriptor-variant selector). `CPWAIT` is I-type with the same "`imm12` is the whole contract" shape as `TWAIT` (§2.5).

**Warp-uniformity.** All three require a full active mask; executing any of them under a partial mask panics (cause `0x3`, §2.6). All register operands are read from **lane 0** only, exactly like the tensor ops — a descriptor is a whole-warp request, not a per-lane one.

#### 2.7.1 The per-warp copy shape register

`CPSHAPE` latches a per-warp register describing the *shape* of subsequent copies, in the `TMEMBASE` set-once mould (§2.5) but register-operand, because the fields need 32-bit values:

| Operand | Field | Meaning |
|---------|-------|---------|
| `rs1`      | `S` — global row stride | Byte distance between consecutive source rows in external memory |
| `rs2[15:0]`  | `L` — `row_bytes` | Bytes copied per row |
| `rs2[27:16]` | `R` — `rows`      | Number of rows |
| `rs2[31:28]` | `mode`            | `0` = LINEAR, `1` = TILE; `2–15` reserved |

- **Set-once, snapshot-at-`CPASYNC`.** `CPASYNC` snapshots `{S, R, L, mode}` from the register at the moment it issues and embeds them in the enqueued descriptor. A later `CPSHAPE` does **not** retro-apply to descriptors already issued — the shape register is a staging convenience, not shared mutable state the engine reads asynchronously. A kernel that stages one shape throughout issues exactly one `CPSHAPE`.
- **Reset.** The shape register is cleared to zero on `CTRL.RESET` and on every kernel launch (§6.6). A `CPASYNC` issued with no preceding `CPSHAPE` therefore sees `R = L = 0`, which fails the legality rules below and panics rather than silently copying nothing.
- **No hazard, no scoreboard bit on the shape itself.** Like `TMEMBASE`, the functional model applies the update at **issue**, in program order, at exactly the point the pipeline consumes the instruction, so every later `CPASYNC` sees the new shape and no earlier one can. (Its two GPR *sources* are of course ordinary RAW scoreboard reads, §8.)
- **Timing routing.** `CPSHAPE` targets the **ALU** as a 1-cycle op with no `rd` and no writeback — the `SETRPC` precedent (§2.6) — so it adds no timing machinery of its own.

#### 2.7.2 `CPASYNC` descriptor semantics

A descriptor copies `R` rows of `L` bytes each, reading row `r` from `G + r·S` in external memory and writing it into the scratchpad under one of two destination layouts. Architecturally, the functional model performs the **whole** copy at issue, in program order — exactly as `TMMA` computes its whole tile at issue (§2.2) — and the engine models only the timing of the movement. For row `r ∈ [0, R)` and byte `j ∈ [0, L)`, source byte `G + r·S + j` is written to scratchpad byte `d`:

- **LINEAR** (`mode = 0`) — rows packed contiguously at the destination:
  ```
  d = D + r·L + j
  ```
- **TILE** (`mode = 1`) — the §2.2 tensor-operand layout: the plain row-major **grouped** address followed by the self-keyed intra-tile XOR swizzle:
  ```
  d = D + (r >> 4)·(L/16)·256 + (j >> 4)·256 + ((r & 15) << 4) + (j & 15)
  d ^= (d >> 4) & 0x70
  ```
  Read structurally: chunk `c = j >> 4` of row `r` becomes within-tile row `r & 15` of the `c`-th 256 B tile slot of group `r >> 4`, and the swizzle then permutes that row inside its tile exactly as §2.2 specifies (`a ^ ((a >> 4) & 0x70)`, the `gpu_tile_swz` helper). This is the `matmul_shared` cooperative staging walk expressed in closed form, so the functional model, the engine's RTL address generator, and the kernel-side helper are provably the same function. In the engine the swizzle is three XOR gates on three address bits of the generated address — the layout costs the hardware nothing, and buys the conflict-free scatter the same way it does for `SHST` staging (§2.2).

TILE mode's alignment rules (below) make the swizzle a **per-tile row permutation**, so the first `4·shared_mem_banks` bytes of a row — and each subsequent such span — land one word per bank (§4.6.2, §5.7).

**Legality — checked at issue; violation is a fatal fault, cause `0xB` (`PANIC_COPY_DESC`, §4.8.3):**

| Rule | Applies to |
|---|---|
| `R ≥ 1` | both modes |
| `L ≥ 4` and `L % 4 == 0` | both modes |
| `S % 4 == 0` | both modes |
| `G % 4 == 0` | both modes |
| `D % 4 == 0` | LINEAR |
| `L % 16 == 0` and `D % 256 == 0` (tile-slot aligned) | TILE |
| `mode ∈ {0, 1}` — a reserved mode value faults | both modes |

The word-granularity rules keep the engine's datapath word-wide with no byte-rotate network; TILE's stronger rules are what make the self-keyed XOR a within-tile permutation rather than an arbitrary scatter, and therefore what keep every engine SMEM write conflict-free. The fault registers at **issue** on the committed path with the descriptor's own writes suppressed — no byte is copied and no counter is incremented — per the fault-registration contract (§4.8.4).

**Out-of-range behavior.** The two sides differ, matching what each side already does:

- **Global source.** Any source byte outside external memory raises the existing memory-out-of-bounds fault, cause `0x7` (§4.8.3). The whole source extent is checked before any byte is copied, so the faulting `CPASYNC` commits nothing. **Descriptor legality is evaluated first**: a `CPASYNC` that is both illegal and out-of-range reports `0xB`, a fixed ordering in the mould of the `0x9`-before-`0x7` rule for lane faults (§4.8.4).
- **SMEM destination.** **Clamp-tolerant**, exactly like `SHST` (§5.7): a destination word outside the scratchpad is silently dropped, byte-granular within the containing word (the legality rules already force every row start word-aligned, so no address bits need masking). The scratchpad has no fault path, and the copy engine does not add one.

#### 2.7.3 `CPWAIT imm12` — wait_group on the outstanding-copy counter

`CPWAIT` is the `TWAIT` twin (§2.5) against the per-warp **outstanding-copy** counter (§8):

- **Issue-stage gate, not a dispatched instruction.** Consumed by the warp scheduler at issue (§4.3), never enters operand collection, engages no execution unit, reserves no writeback slot, and is a functional no-op.
- **`imm12` is an unsigned wait threshold (`wait_group(N)`).** Zero-extended and compared directly: the warp is held while `counter > imm12` and issues once `counter ≤ imm12`. `imm12 = 0` is the full drain — every descriptor this warp enqueued has landed in the scratchpad.
- **Release means "the data is in the scratchpad."** A descriptor decrements the counter when its **last SMEM write commits**, not when its last global line returns (§4.6.2) — that is what makes `CPWAIT` a usable visibility gate rather than a memory-latency gate.
- **Per-warp only.** `CPWAIT` observes only the issuing warp's own counter. Cross-warp visibility of engine-staged data uses the standard promotion `CPWAIT` → `BARRIER` → consumers read, exactly as `TWAIT` + `BARRIER` promotes tensor completion (§2.5, §5.7 *Copy-engine ordering contract*).

A `TWAIT` variant carrying a counter selector in its unread `rd`/`rs1` fields was considered and **rejected**: a clean opcode point costs nothing here (custom-2 had the room), it keeps `TWAIT`'s "`imm12` is the whole contract" specification simple, and it avoids giving architectural meaning to a silently-zero field that every existing binary already depends on.

**What this extension deliberately does not do.** The descriptor format is one 2D-strided shape and two destination layouts — no transpose, no im2col, no gather, no multicast, no SMEM→global or TMEM-involved direction (§10). **Computed** operands — a transposed Kᵀ tile, a repacked probability matrix — stay on the SIMT staging path permanently; that path is preserved in full as the general-purpose route and as the correctness oracle for converted kernels. Memory-side ordering is likewise deliberately relaxed: engine reads bypass the L1 and carry no coherence guarantee against same-launch SIMT global stores (§5.3.4, §5.7).

---

## 3. Warp and Thread Configuration

| Parameter              | Value                  | Notes                                |
|------------------------|------------------------|--------------------------------------|
| Warp size              | 32 threads             | Fixed                                |
| Resident warps per SM  | 4–8 (target)           | Parameterizable; start with 4. The recommended operating range is 4–8, but the simulator's `num_warps` validator accepts the full `[1, MAX_WARPS]` range (`MAX_WARPS = 8`), so a single-warp config is legal for testing |
| Registers per thread   | 32 × 32-bit            | Matches RV32I register file          |
| Reconvergence stack depth (`divergence_stack_depth`) | 32 | Per-warp parked-group entries for intra-warp divergence (§2.6, armed-rpc scheme); every live entry — pending or spent — parks ≥1 disjoint lane, so ≤31 can ever be live (from deep nesting or a single ragged loop alike) and 32 always suffices. The build-time check guards static nesting only; a smaller configured depth can overflow (fatal runtime panic) on a ragged loop |
| Register file total    | 16–32 KB (logical)     | Scales with active warp count. The simulator always allocates the full `MAX_WARPS × 32 × 32 × 4 = 32 KB` flat array regardless of `num_warps`; only the active warps' banks are used |
| Tensor array dimension (`tensor_array_dim`) | 16 | K = M = N = array dimension for the weight-stationary systolic array (§2.2, §4.6.1); fixed at 16 in v1 |
| Tensor Memory (`tmem_rows`) | 512 (64 KB) | SM-global, 32 banks (columns) × 32-bit × `tmem_rows`; parameterizable, validated ≤ 4096 (the 12-bit immediate's range), §7.1. Default 512 rows = two M10Ks per bank, twice the 256 rows the recommended 64×128 SM tile occupies (8 warps × 32 rows, §9.1) — the second half is the per-warp accumulator double-buffer that lets an epilog read one parity while the array accumulates into the other |
| Tensor orchestrator FIFO (`tensor_fifo_depth`) | 128 | Depth of the single FIFO holding all in-flight `TMMA`/`TMEMLD`/`TMEMZ` ops across all warps (§4.6.1). Legal range [1, 255]: the FIFO-occupancy gate is the only bound on one warp's outstanding count, and the per-warp outstanding-tensor counter (§8) is 8-bit |
| Outstanding-tensor counter | 1 per warp, width bounded by `tensor_fifo_depth` | Replaces the old per-warp accumulator pending array; tracks each warp's in-flight TMEM-writing ops (§8) |
| Per-warp TMEM base register | 1 × 12-bit per warp | Written by `TMEMBASE` (§2.5); every TMEM row reference resolves to `(tmem_base + row_imm) & 0xFFF` (§2.2, §7.1). Resets to 0 on every kernel launch (§6.6), so a binary that never issues `TMEMBASE` is bit-identical to the pre-`TMEMBASE` model |
| Copy-engine command FIFO (`copy_fifo_depth`) | 16 | Depth of the single FIFO holding all enqueued-but-incomplete copy descriptors across all warps (§4.6.2). Legal range [1, 255]: the FIFO-occupancy gate is the only bound on one warp's outstanding-copy count, and the per-warp outstanding-copy counter (§8) is 8-bit — the same coupling `tensor_fifo_depth` has |
| Copy-engine in-flight line reads (`copy_engine_max_inflight`) | 8 | Concurrent 128 B global line reads the copy engine may have outstanding, one 128 B line buffer each (§4.6.2). Deliberately above `num_mshrs` (default 4) — this is the staging-concurrency lever. It is also the size of the engine's response-id range `[num_mshrs, num_mshrs + copy_engine_max_inflight)` (§5.3.4) and a term in the DRAMSim3 request-FIFO capacity bound (§5.6) |
| Outstanding-copy counter | 1 per warp, 8-bit (bounded by `copy_fifo_depth`) | Tracks each warp's enqueued-but-incomplete copy descriptors (§8); `CPWAIT` gates the warp on it (§2.7) |
| Per-warp copy shape register | 1 per warp: `S` (32-bit) + packed `{L, R, mode}` (32-bit) | Written by `CPSHAPE` (§2.7); snapshotted into each `CPASYNC` descriptor at issue. Resets to 0 on every kernel launch (§6.6), so an un-configured `CPASYNC` faults (cause `0xB`) rather than copying nothing |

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
- **No fault role.** The decode stage does not detect or register any fault. `EBREAK` (like every other instruction, including `INVALID`) is enrolled into the instruction buffer and reaches the scheduler; its panic is registered at **issue**, on the committed path, behind the branch-shadow issue gate (§4.8). This is what makes a speculatively-fetched `EBREAK` in a branch shadow harmless — it is squashed by the redirect flush before it can issue.

**Per-warp instruction buffer:**
- **Depth:** Parameterizable (default: 3 entries). Implemented as a small FIFO per warp.
- With 4 warps and strict round-robin, each warp receives a new decoded instruction every 4 cycles (assuming no skips). A depth of 3 provides more tolerance for fetch stalls and branch shadow periods, keeping the warp scheduler fed even when the frontend experiences transient disruptions.
- The warp scheduler (§4.3) consumes from the head of this FIFO.

**Decode backpressure:** If the decode stage holds a decoded instruction that cannot be pushed to its target warp's instruction buffer (buffer full), the fetch stage is **stalled** — no new instruction is fetched and no warp PC is updated until the decode stage commits the pending instruction. This prevents instruction loss from unconsumed fetch outputs being overwritten. During a decode stall, the fetch round-robin pointer still advances per the standard rule. Backpressure stalls count toward `fetch_skip_count` statistics. `EBREAK` carries through this backpressure exactly like any instruction — it holds in the pending slot or the fetch output register until a buffer slot frees, with no special deferral logic, because decode has no fault role (§4.8).

**Branch handling:**
- Branches, `JAL`, and `JALR` are resolved in the execute stage — specifically inside the **ALU unit's** `evaluate()`. The ALU owns branch resolution: it scores the prediction, updates the branch predictor, and drives the redirect. There is no privileged inline branch-resolution block in the timing-model `tick()`.
- **Per-lane branch resolution and divergence (§2.6).** The functional model evaluates each conditional branch **per active lane** at execute (issue time in the timing model) and produces a `taken_mask`, narrowing the active mask and pushing/draining the parked-group stack in program order; it stamps every `TraceEvent` with a `DivergenceOutcome` and, where a control transfer results, `div_next_pc`. The timing model **consumes these outcomes** at ALU resolve and reproduces the identical redirect/flush timing — it never re-derives the mask (which, with the armed-rpc/parked-group stack, stays functional-model-owned, §2.6). The branch shadow keeps the warp ineligible between issue and resolve, so the functional model executes each instruction exactly once, in program order, even though the frontend fetches speculatively. Concretely:
  - **Uniform conditional branch** (`UNIFORM_BRANCH`): bit-identical to the pre-divergence model — the scalar `branch_taken`/`branch_target` fields drive the predicted-vs-actual check and redirect below.
  - **Divergent conditional branch** (`DIVERGE_PUSH`): the ALU **always** resolves it as a mispredict-style flush redirecting to the **fall-through** PC (`div_next_pc = pc + 4`), *regardless of what the static predictor guessed*. Even when the predictor guessed not-taken and the fall-through was already being fetched, the fetch is still flushed: the active mask narrowed at execute, so the speculatively-fetched full-mask instructions are invalid and must be refetched under the narrowed mask. The flush credits `branch_flushes` and **never** `branch_mispredictions`: a divergent branch executes *both* directions, so "predicted vs actual direction" is meaningless for it, and counting it would make the stat depend on branch direction (a backward diverging branch predicts taken and is then forced to the fall-through side first, while a forward one predicts the fall-through it is forced to). Only uniform branches can mispredict.
  - **`SETRPC`**: a plain single-cycle ALU op. It neither enters the branch shadow nor redirects nor flushes — it only arms a reconvergence PC as a functional-model side effect at execute. Timing-side it is just an issue slot (it issues to the ALU like any independent ALU op).
  - **`JOIN`**: resolves on the ALU and **enters the branch shadow at issue** (the scheduler treats `InstructionType::JOIN` as shadow-setting, exactly like a branch — its top-of-stack outcome is unknown at issue and it may redirect). Its static prediction is fall-through. `JOIN_SWITCH` resolves like a mispredicted branch — a full per-warp instruction-buffer flush + redirect to the parked group's `other_pc` (`div_next_pc`), crediting `branch_flushes`; `JOIN_MERGE`/`JOIN_NOP` resolve like a correctly-predicted (fall-through) branch — no flush, shadow cleared at ALU resolve. A multi-merge (several same-`rpc` entries) is drained atomically by the functional model at execute and surfaces to the timing model as a single `JOIN_MERGE` outcome carrying the count of entries drained; the timing model models the per-warp stack as a RAM structure and charges **one cycle per drained entry**, holding the `JOIN` at ALU resolve for N−1 extra cycles before clearing the shadow (`join_merges` is still counted once per merge resolution, and N=1 — every non-ragged merge — is single-cycle and unchanged), §2.6.
- **Redirect request (unchanged payload).** Both divergence redirects are mechanically "flush the warp's instruction buffer + set its PC," so they reuse the existing `RedirectRequest{valid, warp_id, target_pc}` combinational-backward wire and `FetchStage::apply_redirect` path — no new redirect *kind* and no mask field on the wire are needed. Fetch remains the sole writer of the warp PC. The per-lane active mask is **not** a timing-model register (it is functional-owned); it is surfaced on `WritebackEntry` for observability (§4.7). The **memory-path** and execution-unit mask effects (coalescer residual seed §5.2, gather-buffer completion §5.2.1, shared-memory bank-conflict seed §5.7, divide latency §3/§4.6) read `TraceEvent.active_mask` directly and do not affect the control-flow timing described here.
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
  - **Per-unit structural-hazard countdown** (`unit_busy_[]`). When an op is issued to a unit, the scheduler arms an iteration-latency countdown for that unit; issue to that unit is blocked while the countdown is non-zero. The countdown decrements once per non-frozen cycle. The fully-pipelined `ALU` has iteration latency 0 and **no input-side structural gate** — it is limited only by the writeback bitmap. `MULTIPLY` uses this countdown with a **runtime** spacing of `ceil(WARP_SIZE / num_multiply_lanes)` (default `ceil(32/4)` = 8): its lane front end holds exactly one op while the warp drains through in groups, so a second issue before the front end frees would clobber the drain — the same single-slot shape as LDST addr-gen below. `SFU` uses this countdown with a **runtime** occupancy `ceil(WARP_SIZE / num_sfu_lanes) + SFU_PIPE_DEPTH` (default `ceil(32/2) + 5` = 21): its single busy slot holds one op for the whole occupancy, so a second issue before it frees would clobber the drain — the same single-slot shape as MULTIPLY. Its compile-time `kUnitIterationLatency[SFU]` slot is 0; the spacing is armed from the scheduler's `sfu_iteration_latency_`. `LDST` uses this countdown for the runtime addr-gen latency `ceil(WARP_SIZE / num_ldst_units)`: its address-generation stage holds exactly one op and `LdStUnit::accept()` overwrites it unconditionally, so consecutive LDST issues must be spaced. `DIVIDE` has a **data-dependent compute latency** (its radix-2 early-out resolves on the dividend's leading-zero count), so its **compute** slot is **not** gated by a compile-time 32-cycle countdown. Instead the scheduler gates DIV **compute** issue on the divide unit's backward busy signal (`DivideUnit::current_busy()`, which now reflects **compute occupancy only** — a result buffered in the completion FIFO does not make the unit busy, §4.6), arming the `unit_busy_[DIVIDE]` slot only with a small issue→accept **travel window** (the ~3 registered edges scheduler→opcoll→unit during which the unit's busy bit is not yet observable); once the window elapses the busy signal takes over. The DIVIDE **writeback** hazard is handled separately by the binding writeback bitmap below: a divide reserves its worst-case slot at `issue + 34` exactly like a fixed-latency unit, so it never collides with a fixed writeback.
  - **Binding writeback-slot bitmap** (`writeback_bitmap_`). A circular array modelling the reserved-slot writeback schedule. Each occupied entry marks a near-future cycle on which a writeback is already promised. When an op that writes back via a reserved slot is issued — a fixed-latency unit **or a divide** (which reserves its worst-case slot at `bitmap_head_ + 34`, §4.6) — the scheduler reserves the bitmap entry at `bitmap_head_ + issue_to_writeback_offset`; the issue gate refuses any such op whose predicted writeback cycle is already claimed. This is **binding** — it is enforced at issue and is the reason fixed-vs-fixed (and fixed-vs-due-divide) writeback contention cannot occur (§4.7). `bitmap_head_` advances one slot per non-frozen cycle. The bitmap holds **reserved-slot reservations** (the fixed units and divide); LDST loads retire variably via the gather buffer and reserve nothing. The writeback arbiter does not consult the bitmap directly (it observes each source's `current_has_result()` / `current_writeback_due()`). The bitmap is **frozen** on a writeback-stall cycle (see §4.7) — `bitmap_head_` does not advance. Because the divide's reservation at `34` is the largest offset, it sets the circular bitmap length (1 + 34 = 35).
  - **LDST FIFO-occupancy accounting.** The scheduler tracks a monotonic count of ops ever issued to LDST (`ldst_issued_total_`); the count in transit but not yet in the LdSt addr-gen FIFO is the difference between that and the FIFO's committed push counter. Adding the current FIFO depth gives the exact future FIFO occupancy, and the scheduler blocks an LDST issue that would overflow the FIFO. This is event-driven scheduler-side accounting — it does not poll the FIFO for a "full" signal.
  - **Tensor-FIFO occupancy accounting (`WAIT_TENSOR_FIFO_FULL`).** `TMMA`/`TMEMLD`/`TMEMZ` — every TMEM-writing op — issue into the tensor orchestrator's single FIFO (§4.6.1). This is a direct clone of the LDST FIFO-occupancy gate above: the scheduler tracks a monotonic `tensor_issued_total_`, subtracts the FIFO's committed push counter to get the in-flight-but-not-yet-pushed count, adds the current committed FIFO depth, and blocks issue (`WAIT_TENSOR_FIFO_FULL`) when that sum would overflow `tensor_fifo_depth`. This event-driven accounting subsumes the issue→FIFO travel window — there is no separate countdown. Tensor ops have **no unit-busy poll** (no `unit_busy_[TENSOR]` countdown) and reserve **no** GPRF writeback-bitmap slot — the orchestrator is off-arbiter (§4.6.1, §4.7); this replaces the old "no accumulator writeback-slot bitmap" bullet.
  - **Copy-FIFO occupancy accounting (`WAIT_COPY_FIFO_FULL`).** `CPASYNC` (§2.7) issues into the copy engine's command FIFO (§4.6.2) through a gate that is a direct clone of the tensor one above: a monotonic `copy_issued_total_`, minus the FIFO's committed push counter, plus the committed FIFO depth, blocked when the sum would overflow `copy_fifo_depth`. `CPASYNC` likewise has **no unit-busy poll** and reserves **no** GPRF writeback-bitmap slot — the copy engine is off-arbiter (§4.6.2, §4.7).
  - The operand collector is now a uniform single-cycle gather for every instruction (`TMMA` reads its weight base through the `rd`-field mux on the existing two-source gather path, §4.4 — no third GPRF port), so it imposes **no** per-issue cooldown. With a single-slot operand collector and at most one issue per cycle, the slot is always free for the next issue.
- **Branch shadow stall:** When the scheduler issues a branch, JAL, or JALR instruction, it sets a per-warp `branch_in_flight` bit (maintained as REGISTERED state in `BranchShadowTracker`, written to `next_` at issue and read from `current_` at scheduler eligibility). While set, the warp is ineligible for scheduling — this prevents shadow instructions (fetched speculatively after an unresolved branch) from being issued and executing in the functional model. The bit is cleared when the branch resolves in the ALU (§4.2 Branch handling): immediately on a correctly-predicted branch (no shadow path to flush), or deferred by one cycle on a misprediction (cleared by `FetchStage::evaluate()` when it applies the redirect-flush, so the scheduler keeps observing `branch_in_flight=true` through the cycle the redirect propagates).
- **Scoreboard check at issue covers source operands (RAW) and the destination register (WAW) for the GPRF, plus the `TWAIT` gate on the per-warp outstanding-tensor counter (§8).** For standard 2-operand instructions, rs1 and rs2 must not be pending. In addition, the destination register `rd` of any GPRF-writing instruction must not have an in-flight write: because execution-unit latencies are asymmetric (§4.6), issuing a second writer to `rd` while the first is still outstanding could let the two writes retire out of program order. The scheduler holds the warp ineligible until the earlier write commits and the scoreboard clears. `TMMA`'s `rd`-field source (§2.2, §4.4) is checked as an ordinary GPRF RAW read, not a WAW destination (the instruction has `has_rd = false`). Tensor ops need **no scoreboard ordering among themselves** — the orchestrator's single FIFO retires every warp's TMEM writes in program order by construction (§4.6.1, §7.1) — and the outstanding-tensor counter drives exactly **one** issue gate: **`TWAIT imm` is ineligible while the counter is `> imm`** and issues once the counter is `≤ imm` (`imm` is the unsigned 12-bit wait threshold; `imm = 0` is a full producer-side drain).

  **`TMEMRD` has no issue gate.** It is scheduled like any other ALU-path op and may issue at any outstanding-tensor count. Consequently a `TMEMRD` of a TMEM row targeted by **any of the issuing warp's own not-yet-retired `TMMA`/`TMEMLD`/`TMEMZ` ops returns an UNPREDICTABLE value** — hardware makes no promise about whether the queued write has landed, partially landed, or not started. The software discipline is an explicit `TWAIT` before the readback: either the full drain (`imm = 0`) or a wait-group `TWAIT imm = N` whose threshold provably retires the rows about to be read, which the orchestrator's per-warp in-order completion (§4.6.1) makes an exact predicate — `counter ≤ N` means every op but the newest `N` has retired. This is verbatim the contract engine-written scratchpad carries under `CPWAIT` (§2.7.3, §5.7 *Copy-engine ordering contract*): an asynchronous unit, a per-warp counter, and software placing the wait. Cross-warp rules are unchanged — `TMEMRD` observes only its own warp's TMEM ordering, and a cross-warp handoff still uses `TWAIT` → `BARRIER` → consumers read (§2.5, §7.1, §9.1).

  A second counter-driven gate of `TWAIT`'s identical shape sits beside it: **`CPWAIT imm` is ineligible while its warp's outstanding-**copy** counter (§8) is `> imm`** (§2.7). Neither counter gates anything else: both reader sides — engine-written scratchpad read by ordinary `SHLD`/`TMMA`, TMEM rows read by `TMEMRD` — are software's discipline (§5.7, §7.1).
- If no warp is eligible, no instruction issues that cycle.
- The RR pointer always advances to `(original_position + 1) % num_warps` regardless of which warp (if any) actually issued. This ensures fairness: the scan starting point rotates uniformly. Both fetch and scheduler use the same pointer-advance rule.
- **Writeback-stall freeze.** When the writeback arbiter asserts the writeback stall (§4.7), the scheduler's `evaluate()` early-returns: it issues nothing this cycle and advances no issue bookkeeping (the bitmap head, the writeback bitmap, the unit countdowns, the LDST and tensor-FIFO counters all hold). The already-issued instruction it holds in its output register is retained. This freezes the modelled issue stage in lockstep with the rest of the pipeline so the cycle re-evaluates identically once the stall clears. With the accumulator port deleted (§4.7), the writeback stall now has a single source — a GPRF-port preemption (a load over a due reserved-slot writeback).
- **Implementation:** Combinational priority scan over 4–8 eligible bits with rotating base, plus the small issue-bookkeeping arrays above. Trivial at this width.

### 4.4 Operand Collection Stage

A pipeline stage between issue and functional unit dispatch. It reads source operands from the register file and assembles a complete operand set before handing off to the target dispatch controller.

- **Single slot:** the operand collector holds one warp's instruction at a time. While occupied, the warp scheduler cannot issue another instruction. Because every gather now completes in a single cycle, the slot is free for the next issue every cycle and the scheduler imposes no operand-collector cooldown (§4.3).
- **Uniform single-cycle gather.** Every instruction reads at most two GPRF operands and completes operand collection in **1 cycle**:
  - **2-operand instructions** (ALU, MUL, DIV, loads, stores, branches, and the S-type copy ops `CPSHAPE`/`CPASYNC`, §2.7): read rs1 and rs2 simultaneously using the register file's two read ports.
  - **`TMMA.LO`/`TMMA.HI`** read `rs1` (activation SMEM base) and the `rd` field (weight SMEM base) in the same single cycle: decode sets `has_rd = false` and flags the `rd` field as a *source*, so the operand collector routes it onto the existing second-operand (rs2) gather port instead of treating it as a destination — a **field mux, not a port**. No third GPRF read, no second gather cycle. `TMMA` therefore costs **1 cycle**, identical to a plain `MUL`. (See §2.2, §4.3, §8 for the corresponding RAW-not-WAW scoreboard treatment.)
  - **0- and 1-operand instructions** (ECALL, EBREAK, CSR reads, LUI, AUIPC, `TMEMRD`, `TMEMZ`, `TWAIT`): complete in **1 cycle**. `TMEMLD` reads one GPRF source (`rs1`, the SMEM address) in the same single cycle.
- After collection completes, the full operand set (warp tag + decoded instruction + operand values) is handed to the target functional unit's dispatch controller, and the operand collector becomes free.
- **Stores** read rs1 (base address) and rs2 (store data) — 2 register reads, 1 cycle. The offset is an immediate from the instruction word, not a register read.

### 4.5 Functional Unit Dispatch

- Each functional unit group (ALU, multiply, TENSOR, COPY, divide, LD/ST, SFU) has its **own local dispatch controller**.
- The operand collector hands off (warp tag + decoded instruction + operand values) to the target unit's dispatch controller.
- The local dispatch controller drains 32 threads through its execution units over multiple cycles and asserts a **busy signal** back to the global scheduler.
- This enables overlapped execution: e.g., one warp draining through ALU while another warp's lookup dispatches to SFU simultaneously.

### 4.6 Execution Units

All units use a **valid-in / valid-out interface**. Warp tag and destination register ID travel alongside data through the pipeline.

| Unit            | Behavior                                                        | Latency                     |
|-----------------|-----------------------------------------------------------------|-----------------------------|
| ALU             | Add, subtract, shift, bitwise logic; also `TMEMRD` (TMEM row→GPR, ordinary GPRF writeback) | 1 cycle                     |
| Multiply        | Pipelined scalar `MUL`/`MULH*`, `num_multiply_lanes` lanes wide (default 4). A warp drains through the lane front end in `ceil(32 / lanes)` groups (default 8), one group entering the `STAGES`-deep pipeline per cycle, so a new op is accepted every `ceil(32 / lanes)` cycles. Narrow by design: post-tensor-core-pivot, scalar multiply traffic (rescale, interpolation, address math) no longer justifies a warp-wide bank of 32 32×32 multipliers — ~4 DSPs/lane, comparable to the entire 16×16 INT8 systolic array | Pipeline depth parameterizable (`STAGES`, default: 3); warp completes `STAGES + ceil(32/lanes) − 1` cycles after accept (default 10) |
| TENSOR          | The tensor orchestrator: a FIFO of queued `TMMA`/`TMEMLD`/`TMEMZ` ops (all TMEM writers) plus the 16×16 weight-stationary systolic array and its SMEM streamer (§4.6.1); off-arbiter, async completion via a backward per-warp counter-decrement wire; reserves no GPRF writeback-bitmap slot | See §4.6.1 — steady state 16 cycles/tile (`tensor_array_dim`), first-tile fill ~33 cycles |
| COPY            | The asynchronous copy engine: a FIFO of queued `CPASYNC` descriptors plus a row walker that reads full 128 B lines from external memory and lands them in the scratchpad (§4.6.2); off-arbiter, async completion via a backward per-warp counter-decrement wire; reserves no GPRF writeback-bitmap slot | See §4.6.2 — descriptor-length and memory-latency dependent; one SMEM-write-port cycle per bank-row-wide row group |
| Divide          | Iterative (radix-2) with **early-out**; **decoupled compute/writeback** — compute frees early, but the result reserves a worst-case writeback slot at `issue + 34` and drains opportunistically (never preempts a fixed unit); follows stock RV32M div-by-zero behavior (DIV/0 → −1, REM/0 → dividend) | Per-warp compute = `clamp(max over ACTIVE lanes of (msb(\|dividend\|) + 1), 1, 32)` (§2.6, divisor-independent); writeback at-or-before `issue + 34` |
| LD/ST           | Address generation only; decoupled from cache via FIFO          | Variable (see §5)           |
| SFU             | PWL evaluator (raw TLOOKUP + PWL functions); bypasses data cache | `ceil(WARP_SIZE/num_sfu_lanes) + 5` cycles (= 21 @ 2 lanes) |

**Divide early-out.** The radix-2 divider models a standard sequential (restoring / non-restoring) FSM that starts at the dividend's most-significant set bit and emits one quotient bit per cycle down to bit 0 — so it resolves early when the dividend has leading zeros, before the worst-case 32 iterations. For each **active** lane (§2.6; inactive lanes are excluded from the reduction entirely — a stale masked-off dividend must not lengthen the operation), the iteration count is `msb(|dividend|) + 1` (the number of significant dividend bits), where `msb(x)` is the 0-based index of the most-significant set bit. This count is **divisor-independent**: a leading-zero-skip FSM scans the dividend and does not inspect the divisor. Signed ops (DIV/REM) use the dividend magnitude; unsigned ops (DIVU/REMU) use the raw value. Edge cases: a zero dividend takes 1; `|INT_MIN|` and any 32-significant-bit dividend take the full 32. Division by zero is **not** special-cased in the latency model — the FSM iterates over the dividend regardless, and the architectural RV32M result (`−1` / dividend) is produced by the functional model, not by this timing count. The per-warp **compute** count is the max iteration count across the active lanes, clamped to `[1, 32]`; a fully-converged warp reduces over all 32 lanes, unchanged from the pre-divergence behavior. The iteration-count policy is computed in the timing model when the divide unit accepts the warp; the functional model only forwards the raw per-lane dividend (and the active mask via `TraceEvent.active_mask`).

**Decoupled compute and writeback.** The divide early-out frees the single compute slot sooner (higher divide *throughput*), but the divide does **not** preempt the writeback port. Instead, every divide reserves a **worst-case writeback slot at issue** — at `issue + kIssueToWritebackOffset[DIVIDE]` (= `issue + 34`), exactly as a fixed-latency unit does — so a divide can never collide with a fixed-latency writeback. When compute finishes (which may be far earlier than the reserved slot), the result lands in an in-unit **completion FIFO**. The writeback arbiter (§4.7) drains the FIFO front **opportunistically** into any otherwise-idle writeback cycle — preserving the early-exit latency benefit whenever the port has slack — and **guaranteed** at the reserved slot otherwise. So the divide's writeback cycle is bounded above by `issue + 34` (matching the original fixed-latency design's exact writeback cycle in the worst case) and may be earlier; it is the **only** writeback source whose actual drain cycle is decoupled from a single fixed offset.

- **Compute-only busy.** The unit's backward busy signal (`DivideUnit::current_busy()`, the compute-hazard gate read by the scheduler, §4.3) reflects **compute occupancy only** — a result waiting in the completion FIFO does **not** make the unit busy. The FIFO is bounded and never blocks a new accept, so a second divide may enter the freed compute slot while an earlier result still waits for its reserved writeback slot.
- **Completion-FIFO depth bound (load-proof).** The FIFO never exceeds the issue→writeback horizon `L = kIssueToWritebackOffset[DIVIDE] = 34`, so a fixed depth of 34 can never overflow and the scheduler does **not** gate issue on FIFO occupancy. Proof (in *logical time* = cycles the pipeline is not writeback-stall-frozen): the scheduler issues ≤ 1 op / logical cycle and the unit is single-slot, so ≤ 1 divide pushes / logical cycle; each divide reserves a distinct slot at `issue + 34` and divides issue in order, so reserved deadlines are monotonic and ≤ 1 / logical cycle; an entry is buffered iff `finish ≤ now < reserved_slot`, i.e. its issue cycle is in `(now − 34, now − 3]` — at most **31** distinct issue cycles, hence **≤ 31 entries**. A writeback-stall freeze adds no entries (no issue) and loses no slots (the bitmap head is frozen), so the bound survives load preemption. Depth 34 = 31 + margin is a hard bound.

#### 4.6.1 Tensor Orchestrator Microarchitecture

The `TENSOR` unit is the tensor orchestrator: a single FIFO of queued TMEM-writing ops (`TMMA.LO`/`TMMA.HI`/`TMEMLD`/`TMEMZ`, from every resident warp, in arrival order) driving a 16×16 weight-stationary systolic array and its dedicated SMEM streamer.

**Array microarchitecture (occupancy-modelled, not per-PE simulated).** Per the timing-models-match-target-RTL principle, no per-PE state is simulated in the timing model — the functional model computes each tile's full result at issue (§2.2), and the timing model schedules stream slots and completion events only.

- **Weight load via row broadcast.** A weight tile's 16 rows are presented on a shared bus to all 16 array rows, one row latched per cycle via per-row enables — 16 cycles to load a tile.
- **Diagonal wavefront, double-buffered weights.** Each PE holds two weight slots; as the diagonal activation wavefront passes a PE, it switches from the front buffer to the back buffer. Tile *n+1*'s weights can stream into the back buffer while tile *n*'s activations are still streaming through the front buffer — **bubble-free back-to-back tiles** for consecutive `TMMA`s (no idle cycles between tiles in steady state).
- **Array feed cadence.** A `TMMA`'s weight stream and its activation stream each consume **one tile row per cycle** (`tensor_array_dim` bytes = 16 B/cyc at the default geometry). The activation stream starts **1 cycle after** the weight stream starts, subject to the *previous* `TMMA`'s activation stream having finished (activation streams of consecutive `TMMA`s do not overlap; weight streams of consecutive `TMMA`s run back-to-back, feeding the double buffer). Both streams read the **operand staging buffer**, not the scratchpad — see below.

##### Operand staging buffer (SMEM → array)

The array is not fed directly from the scratchpad. An SM-global **operand staging buffer** sits between them, and the streamer's job is to keep it filled.

- **Full-width fetch.** The streamer fills the buffer with **aligned bank-row reads** — `shared_mem_banks × 4` bytes (128 B at the default geometry), one word per bank, so a fill read is **conflict-free by construction**: an aligned 128 B read touches each of the 32 banks exactly once. A contiguous 256 B tile at a bank-row-aligned base is exactly **2** such reads with 100% of the bytes used; a tile that satisfies C1's 16 B alignment but straddles a bank-row boundary spans **3** reads. The extra read is the *only* cost of such a base — it cannot cause a conflict, because each read is still one word per bank.
- **A and B are fetched on separate cycles**, never concurrently. This is load-bearing: it is what makes inter-stream bank contention (C2) **structurally impossible** rather than a software obligation.
- **Start gate, not mid-stream stall.** A `TMMA`'s weight stream may only **begin** once **both** of its operands are fully resident in the buffer. The array is never stalled mid-tile — which is exactly what a fixed-cadence systolic array with no backpressure path requires. A slow fill delays a tile *start*; it never interrupts a tile.
- **Capacity.** `tensor_stage_pair_slots` (default **2**) tile-pair slots, one pair being an activation tile plus a weight tile (2 × 256 B = 512 B), so ~**1 KB** at the default geometry. A slot is held from the cycle its fill starts until its operand stream ends. Two slots mean one pair streams into the array while the next pair fills — the double buffering that keeps the steady-state cadence at `tensor_array_dim` cycles/tile despite the start gate. Configuring one slot serializes fill behind stream and degrades the cadence (an A/B knob, not a supported operating point).
- **A-operand reuse.** When an incoming `TMMA`'s activation base equals the activation tile already resident in the buffer, the A refetch is **skipped** — the fill costs the weight tile's reads alone. The `MM_TMMA8` idiom (§9.1) issues `TMMA.LO`/`TMMA.HI` against the *same* A tile with different B tiles, so this halves that pair's activation fetch traffic. Controlled by `tensor_stage_a_reuse` (default on); observable through `tensor_stage_a_reuse_hits`/`_misses`.
- **`TMEMLD` and `TMEMZ` bypass the buffer.** `TMEMLD`'s 32-word burst is already a single full-bandwidth bank-row read landing straight in TMEM, and `TMEMZ` reads no SMEM at all. Neither consumes a slot. A staging fill may not overlap a `TMEMLD`'s burst (same read ports, no arbitration between them), so a fill for an op queued behind a `TMEMLD` is held until that burst cycle has passed.

**Consequence for scratchpad arbitration.** The streamer owns the scratchpad read ports only while a fill is running (plus the one-cycle registered grant acquire), not for the whole tile period — at the default geometry 4 cycles per cold tile or 2 on a reuse hit, out of a 16-cycle steady-state period. `SHLD` starvation under a long `TMMA` run is therefore no longer a characteristic of the design; see §5.7.

##### Operand alignment contract

The streamer reads the scratchpad through the same 32-bank structure as `SHLD`/`SHST` (`bank = (byte_addr >> 2) & (banks − 1)`, §5.7). Unlike `SHLD`/`SHST`, a conflict on the array's operand path **cannot be absorbed as extra cycles** — a fixed-cadence systolic array has no backpressure path. The staging buffer above resolves this **structurally rather than by software obligation**, which collapses what used to be a three-clause contract to a single rule:

> **The operand rule.** A `TMMA`'s two operand bases and a `TMEMLD`'s burst base must be **bank-row aligned** — a multiple of `shared_mem_banks × 4` bytes (128 B at the default geometry). Violation raises `PANIC_TENSOR_OPERAND_ALIGN` (cause `0xA`, §4.8.3) at issue.

What each of the former clauses became, and why only one survived:

| Former clause | Status under the staging buffer |
|---|---|
| **C2** — the weight and activation streams must not contend for a bank in the same cycle | **Vacuous.** The two tiles are fetched on *separate cycles* into the buffer, so they cannot occupy a bank simultaneously. The old static condition `((a_base >> 4) − (b_base >> 4)) & 7 == 1` is unreachable. |
| **C3** — a stream's own words in one cycle must occupy distinct banks | **Structural.** Every fill is an *aligned bank-row* read: `shared_mem_banks` consecutive words, one per bank, by construction. Software cannot violate it. |
| **C1** — operand base alignment | **Survives, with a different job.** It no longer prevents a *conflict* (impossible now); it keeps the fill **fixed-length**. |

**Why C1 is still enforced rather than absorbed.** An unaligned base is not a correctness hazard under the buffer — it costs an extra *fetch*, because a 256 B tile that straddles a bank row spans three aligned reads instead of two (§ Operand staging buffer). Enforcing alignment nonetheless is a deliberate hardware-simplicity trade: a fixed two-read fill needs only a fixed-count sequencer, whereas a variable-length fill needs a span calculation and a per-tile counter in the orchestrator. The cost to software is nil — every kernel already stages 256 B-aligned tiles, which are a fortiori bank-row aligned — so the alignment is bought for free and the control path stays simple. This is the same reasoning that makes the array's own no-stall property affordable.

**Historical note.** An earlier revision of this section carried an additional guarantee that a `TMMA`'s weight stream occupies SMEM channels 16–31 and its activation stream channels 0–15. That is unachievable — a 256 B tile walked linearly at one tile row per cycle spans two full 128 B bank rows and therefore touches all 32 banks — and it has been withdrawn. **The hardware promises nothing about *which* banks an operand occupies**; software may place tiles anywhere satisfying the alignment rule above.

The performance model evaluates the rule in `analyze_stream_banks()` (a pure function shared with the functional model's issue-time check so the two cannot drift) and reports it through the `tensor_stream_*` counters.

**Timing constants (pinned).** Let `a_start` be the cycle the activation stream begins (1 cycle after the weight stream begins). Activation row `i` enters the array at `a_start + i`; output row `i` commits to TMEM at `(a_start + i) + tensor_array_dim + 1`. From an idle array (`tensor_array_dim = 16`):

```
cycle  0–15 : weight stream (16 rows, one per cycle)
cycle  1–16 : activation stream (16 rows, one per cycle; a_start = 1)
cycle    33 : last output row (row 15) commits: (1 + 15) + 16 + 1 = 33
```

So first-tile fill to first completion is **33 cycles** from idle. In **steady state**, back-to-back `TMMA`s complete one every `tensor_array_dim` = **16 cycles** (the weight-stream period), sustaining the full **256 MAC/cyc** (512 int-ops/cyc) array throughput.

**`TMEMLD`/`TMEMZ`: strictly ordered, no overlap (v1 simplification).** Unlike `TMMA`, `TMEMLD` and `TMEMZ` do not pipeline against neighboring FIFO entries: a `TMEMLD`/`TMEMZ` starts only after **every** prior FIFO op has fully completed — its single execute cycle may land **on** the cycle the prior op's completion fires (the same "cycle after execute == completion cycle" identity used below, applied symmetrically: a `TMEMZ` following a `TMMA` completing at cycle `C` executes at `C` and completes at `C+1`) — and the FIFO op immediately after it (of any kind) starts only once it has completed. This creates bubbles when a `TMEMLD`/`TMEMZ` is interleaved between `TMMA`s — an accepted Phase-1 simplification (see §10). Their own timing:
- **`TMEMLD`** is a single full-bandwidth 32-word SMEM burst: 1 SMEM cycle to read, and the TMEM row write commits (completion fires) the cycle after.
- **`TMEMZ`** is 1 cycle (no SMEM access), and its TMEM row write commits (completion fires) the cycle after.
- A `TMMA` that follows a `TMEMLD`/`TMEMZ` in FIFO order starts its weight stream the cycle after that op's SMEM/execute cycle (i.e., immediately once it is known to have completed — see the ordering rule above).

**Orchestration and completion.** The FIFO (depth `tensor_fifo_depth`, default 128 — sized so the wait_group double-buffered matmul keeps a full round's batches queued behind the draining ones; the 2026-07 sweep found 128 optimal and the old 16 = `2 × MAX_WARPS` throttled issue) holds every queued TMEM-writing op from all warps in arrival order; ops **start** in FIFO order, and **completions** — a `TMMA`'s last output row committing, or a `TMEMLD`/`TMEMZ`'s row write committing — are strictly serialized through the FIFO head, at most one completion per cycle. Each completion drives a **backward counter-decrement wire** for the issuing warp (modelled on the load gather buffer's `next_release_` / the `DivideUnit`'s `next_drain_` precedent, §5.2.1/§4.6), read by the scoreboard's outstanding-tensor counter (§8) the same cycle. Because the orchestrator is the **sole** TMEM writer and retires strictly in FIFO (= arrival) order, a single warp's own TMEM writes can never reorder relative to each other — no additional scoreboard ordering is needed within a warp (§7.1, §8). (**RTL obligation:** this per-warp in-order completion is now *load-bearing for correctness*, not just an ordering convenience — a `TWAIT imm=N` release infers "everything before my last N ops is done" from it (§2.5, §9.1 wait_group idiom), so any future completion shortcut that retires ops out of arrival order — e.g. a `TMEMZ` fast path — silently breaks wait_group kernels, with no functional-simulator symptom because the functional model consumes SMEM operands at issue.)

**`TENSOR` is a canonical frozen unit.** `TENSOR` is added to the set of units whose `commit()` gates on the global writeback stall (§4.7): on a stalled cycle, stream slot advancement pauses and no completion fires, so the cycle re-evaluates identically once the stall clears — the same `seed_next()`/gated-`commit()` discipline as `ALU`/`MULTIPLY`/`COPY`/`DIVIDE`/`SFU`/`LDST`.

**SMEM streamer.** The orchestrator's streamer performs all SMEM reads for `TMMA` operand fills and `TMEMLD` bursts; address generation is internal to the streamer (aligned bank-row reads walking the operand tile for a fill, one 32-word burst for `TMEMLD`) and takes its bases from the instruction's operands. The §2.2 intra-tile XOR row swizzle costs the fill path **nothing**: a swizzled tile still occupies the same contiguous 256 B (the permutation stays within each 128 B half), so the fill is the same fixed two-bank-row read; the row *un-permutation* (`chunk = r ^ ((base >> 8) & 7)`, a 3-bit XOR on the buffer read index) is applied when rows are read **out of the staging buffer** into the array, off the SMEM critical path entirely. While a fill or a `TMEMLD` burst is active, the streamer owns the scratchpad banks' **read ports** exclusively — `SHLD` waits, while `SHST` drains concurrently on the write ports under the default dual-port banks — see §5.7 for the full ownership/arbitration contract with the `SharedMemoryUnit`.

Note the streamer now uses the **full** read bandwidth it holds: a fill read is `shared_mem_banks` words, all 32 the banks can supply, for the few cycles it holds the grant — as opposed to the pre-buffer design, which reserved the read ports for the whole tile period while consuming 8 words/cycle of 32. Holding all the ports for a quarter of the time and using all of them beats holding them all the time and using a quarter, and it is what makes the exclusive grant an honest arbitration simplification rather than a starvation source.

#### 4.6.2 Copy Engine Microarchitecture

The `COPY` unit is the asynchronous global→SMEM copy engine: a single FIFO of queued `CPASYNC` descriptors (from every resident warp, in arrival order) driving a row walker that reads full cache lines from external memory over the *shared* memory transport (§5.3.4) and lands each completed row in the scratchpad under a write-port grant it wins by priority (§5.7). It is a sibling of the tensor orchestrator (§4.6.1) and shares its structural shape: **off-arbiter** (it presents nothing at the writeback arbiter, reserves no GPRF writeback-bitmap slot, and writes no GPRF), async completion through a backward per-warp counter-decrement wire, and issue backpressure from FIFO occupancy alone.

**Command FIFO.** One FIFO of depth `copy_fifo_depth` (default 16) holds every enqueued-but-incomplete descriptor. Its legal range is **[1, 255]**: the FIFO-occupancy issue gate (§4.3) is the only bound on how many descriptors one warp can have in flight, and the per-warp outstanding-copy counter (§8) is 8 bits — the identical coupling `tensor_fifo_depth` has, validated the same way.

**Row walker.** The head descriptor is unpacked into a row walker that processes rows `0 … R−1` **in order**:

- For row `r`, the source extent is `[G + r·S, G + r·S + L)`. The walker issues the covering aligned line reads (`cache_line_size_bytes`, 128 B at the default geometry) — `⌈(offset_in_line + L) / cache_line_size_bytes⌉` of them, where `offset_in_line = (G + r·S) mod cache_line_size_bytes`. Reads are **pipelined across rows**: the walker runs ahead into subsequent rows while earlier rows' lines are still in flight, subject only to the in-flight budget below.
- **Line reads are issued per row, with no reuse across rows.** The walker holds no residency check against the line buffers, so a descriptor whose consecutive rows fall in the *same* source line re-fetches that line once per row (and consequently has several concurrent reads of one line address outstanding). This costs nothing for the shapes the format targets — `S > L` with `L` a bank row or wider keeps every row in its own line — but a dense descriptor (`S == L`, `L ≪ cache_line_size_bytes`) multiplies its external read traffic by `cache_line_size_bytes / L`. It is a performance property, not a correctness one, and it is a load-bearing input to the kernel-side "when to use which path" rule (`resources/kernel_cc_programming_model.md`).
- Concurrency is bounded by `copy_engine_max_inflight` (default 8) outstanding line reads, each holding one **line buffer** of `cache_line_size_bytes`. The default is deliberately above the cache's `num_mshrs` (default 4): the engine's whole point on the memory side is that staging concurrency is no longer capped by the cache's miss parallelism (§5.3.4).
- **Why the buffering is shallow.** The engine has absolute priority on the scratchpad write ports (§5.7), so a row whose last line has landed drains on the very next cycle — there is no need to buffer against `SHST` serialization the way a lower-priority mover would. `copy_engine_max_inflight × cache_line_size_bytes` (1 KB at the defaults) is therefore the engine's entire storage: enough to cover the memory round trip, not enough to matter in the FPGA budget. (In the timing model no data moves — the functional model committed the copy at issue, §2.7 — so the line buffers are occupancy bookkeeping; in RTL they are real.)

**Scratchpad writes.** As each row becomes complete, it is written under the write-port grant. A row's destination words occupy **distinct banks by construction** in both modes: LINEAR places a row's words at consecutive scratchpad addresses, and TILE places its 16 B chunks in consecutive 256 B tile slots whose self-keyed XOR swizzle (§2.2, §2.7) drives them onto distinct bank quads. A row is therefore written as `⌈L / (4 · shared_mem_banks)⌉` **conflict-free** bank-row writes, one per port-owned cycle — a single cycle for every row of at most `shared_mem_banks × 4` bytes (128 B at the default geometry), which is the shape kernels stage. This is also why the recorded ragged-tail limitation of the §2.2 swizzle (a 64 B half-line staging pass reaching conflict degree 2, not 1) does not apply on the engine path: the engine writes a whole row in its own port-owned cycles regardless of quad overlap between rows.

**Completion.** A descriptor completes when its **last SMEM write commits** — not when its last memory response arrives. That is exactly the point at which `CPWAIT`'s release may mean "the data is in the scratchpad" (§2.7). Completions are strictly serialized through the FIFO head, **at most one per cycle**, and drive a **registered backward counter-decrement wire** for the issuing warp (the same shape as the tensor orchestrator's, §4.6.1, and read by the scoreboard's outstanding-copy counter the same cycle, §8). Like every canonical unit, the engine freezes on the global writeback stall (§4.7): on a stalled cycle no row advances and no completion fires, so the cycle re-evaluates identically once the stall clears. Unlike the other frozen units the gate sits at the **top of the engine's evaluate**, not only at its commit — the engine is the one unit that touches *ungated* shared state during evaluate (the response FIFO's staged pop and the memory interface's read-request slot, both committed outside its own gated commit, §5.3.4), so a staged action on a frozen cycle would apply while the matching bookkeeping was discarded. Gating the whole evaluate is the literal `wr_en && !stall` AND-gate: nothing is staged anywhere, and the committed write-port grant simply holds.

> **RTL obligation** (the mirror of §4.6.1's). Per-warp **in-order** completion is *load-bearing for correctness*, not merely an ordering convenience: a `CPWAIT imm = N` release infers "everything before my last N descriptors has landed" from it. Any future completion shortcut that retires descriptors out of arrival order — a fast path for short descriptors, say — silently breaks `wait_group` kernels, with **no functional-simulator symptom**, because the functional model performs each copy at issue.

**Memory side.** The engine is an **id-range client** of the existing external-memory transport — same request slot, same in-flight set, same response FIFO as the L1, with routing by response id and cache priority on the request slot. Engine reads bypass the L1 entirely (no tag probe, no MSHR entry, no fill, no gather buffer, no writeback). The full contract, including the deferred-fill head-of-line coupling and the deadlock-freedom argument, is §5.3.4.

**Scratchpad side.** The engine acquires the banks' **write ports** through a registered grant plus a combinational-backward acquire wire, with absolute priority over `SHST`; `SHLD` and the tensor streamer's read-port grant are unaffected under the default dual-port banks. The full ownership contract, the single-port fallback ordering (streamer > engine > SIMT), and the software ordering rules are §5.7.

**Scheduler surface.** Three distinct routings, each cloning an existing precedent so the engine adds no new scheduler *shape*:

| Instr | Routing | Precedent |
|---|---|---|
| `CPASYNC` | `ExecUnit::COPY`, through operand collection (2 GPRF sources, 1 cycle) to the engine's `accept()`; issue gated by copy-FIFO occupancy accounting (§4.3); increments the warp's outstanding-copy counter at issue | `TMMA` → `TENSOR` (§4.6.1) |
| `CPSHAPE` | `ExecUnit::ALU`, 1 cycle, no `rd`, no writeback — architectural effect applied by the functional model at issue | `SETRPC`/`JOIN` (§2.6) |
| `CPWAIT`  | Issue-consumed (`SYSTEM`): no operand collection, no execution unit, no writeback slot; scan-time eligibility gate on the outstanding-copy counter | `TWAIT` (§2.5, §4.3) |

As with tensor ops, the panic flush (§4.8.1 step 3) compensates the outstanding-copy counter for any `CPASYNC` squashed in the issue→accept travel window, so a leaked count cannot defeat the drain's quiescence check.

**Drain.** The engine joins the pipeline-drained predicate: end-of-kernel requires the command FIFO empty, no line read in flight, and every warp's outstanding-copy counter at zero — the peer of the tensor-counter drain condition (§4.6.1, §6.5).

**Evaluate ordering.** The engine evaluates **after** the cache / memory-interface block (so it observes the cache's claim on the read-request slot and the cycle's responses) and **before** the `SharedMemoryUnit` (so its backward acquire wire is driven before its consumer reads it) — the standard producer-before-consumer ordering for a combinational-backward wire (§11, Principle 7), the same window in which the tensor streamer's grant is sequenced.

### 4.7 Writeback

**Parallel bank writes:** The register file has 32 independent banks (one per thread lane), each with its own write port. Since all threads in a warp map to distinct banks, an entire warp's results (32 × 32-bit values) can be written to the register file **in a single cycle** — all 32 banks are written simultaneously.

**Per-lane write enables under divergence (§2.6).** Under a partial active mask only the active lanes' banks are enabled; inactive lanes write nothing. In the simulator the **functional model** owns the architectural GPRF and already applies the masked per-lane write at execute, so the timing writeback path carries **no** architectural register data — it is timing/scoreboard-only (it clears the scoreboard bit and records the retiring entry for the trace). To keep the modelled per-lane enables visible, `WritebackEntry` carries an `active_mask` field (defaulting to the full 32-lane mask, so a divergence-free binary is bit-identical): each producing unit copies the op's `TraceEvent.active_mask` onto the entry it presents, and the cycle snapshot / trace surfaces it. Two paths of one divergent branch that write the same register do not clobber each other's lanes precisely because the functional model applies each write under its own mask; the timing model models this via the per-entry mask rather than a physical per-bank enable.

**Single GPRF writeback port.** The arbiter drives one physically single writeback port per cycle: the single-winner priority lattice below (load > reserved fixed writeback > opportunistic divide drain). Clears the GPRF scoreboard bit on commit. There is no separate accumulator port — TMEM has no writeback-arbiter presence at all. `TMMA`/`TMEMLD`/`TMEMZ` present **nothing** at the arbiter: the tensor orchestrator is the **sole** TMEM writer and writes it directly (§4.6.1, §7.1), so they never contend for the GPRF port. `CPASYNC`/`CPSHAPE`/`CPWAIT` likewise present nothing — the copy engine writes only the scratchpad, through its own write-port grant (§4.6.2, §5.7), and `CPSHAPE`/`CPWAIT` write no register at all. `TMEMRD` is the one TMEM-adjacent op that *does* use this port — it retires as an **ordinary fixed-latency ALU-path source**, exactly like any other ALU op, with a normal writeback-bitmap reservation (§4.3, offset 3).

**Per-unit writeback buffer:** Each fixed-latency execution unit (ALU, multiply, SFU) has a **single-entry buffer** that holds one complete warp result (32 values + warp tag + destination register ID). The dispatch controller collects results as threads exit the execution unit; once all 32 threads have completed, the buffer is marked valid. `TMEMRD` uses the ALU's buffer like any other ALU op. The divide unit instead uses a small **completion FIFO** (§4.6): its compute frees early, but the result waits for a reserved writeback slot, so several early-finished results may buffer at once (depth-34 bound, §4.6). Variable-latency loads retire through a separate **per-warp gather buffer file** (§5.2.1) rather than a single-entry per-unit buffer — the MSHR fill path may have multiple outstanding loads (one per warp) assembling in parallel, so the gather buffer holds `num_warps` buffer slots.

**`x0`-destined ops occupy no writeback port.** An op whose architectural destination is `x0` writes nothing — the write is silently discarded (§8) — and the scheduler reserves **no** writeback-bitmap slot for it at issue (the bitmap is armed only when `has_rd && rd != 0`, §4.3). To keep the producing unit consistent with that reservation, the unit suppresses the result it would otherwise present to the arbiter: a fixed-latency unit (ALU, multiply, SFU — including a `TMEMRD` to `x0`) leaves its single-entry buffer **invalid**, and the divide unit enqueues **nothing** into its completion FIFO when compute finishes. The op still occupies its execution resource for the normal latency (it consumed a pipeline stage / a divide compute slot), but it presents no writeback and so cannot collide with a genuine bitmap-scheduled writeback at the port — preserving the "at most one *due* writeback per cycle" invariant below. A **load** to `x0` is handled at its retirement point rather than at issue (it reserves no bitmap slot — loads are variable-latency): the load executes in full — it claims a gather buffer, accesses the cache/memory, and assembles every active lane (§2.6) — but when its gather buffer completes it is **dropped** rather than presented to the writeback arbiter (§5.2.1), so it occupies no writeback-port cycle.

**Writeback arbiter:** the per-cycle priority lattice is:

1. **Gather-buffer load** (the load gather buffer file, §5.2.1; the memory-system load source that internally serves all resident warps) — top priority. A memory-system load is on the critical path of every dependent instruction and is the only writeback source whose latency is set by external memory, so it retires first.
2. **Shared-memory completion** (the `SharedMemoryUnit`, §5.7) — second priority. Preempts a ready fixed/divide writeback exactly as the gather buffer does. A shared-memory completion's only contention source is a same-cycle gather-buffer retirement; it drains on the first cycle without memory-system contention.
3. **Reserved fixed writeback** — the (at most one, by the binding bitmap) ready fixed-latency unit, where "ready fixed writeback" **includes a divide whose reserved slot is this cycle** (a *due* divide counts as a reserved fixed writeback). Drains the divide's completion-FIFO front when the due divide wins.
4. **Opportunistic divide drain** — if the port is otherwise idle (no LDST-typed source, no due fixed/divide writeback) and the divide completion FIFO is non-empty, its **front** (oldest = earliest reserved deadline) drains *early*. This is the early-exit latency win: the divide's actual writeback can land well before its reserved slot whenever the port has slack.
5. Otherwise the port is idle.

- A reserved-slot source not selected holds until the next cycle; a merely-buffered (not-yet-due) divide simply stays in its FIFO. A shared-memory completion that loses to a gather-buffer retirement holds its result via the **loser-holds mechanic** — `consume_result()` is a pure read on both LDST-typed sources, so re-presenting next cycle is sound — and retires on the first subsequent cycle without gather-buffer contention.
- **Fixed-vs-fixed (and fixed-vs-due-divide) contention cannot occur.** The scheduler's binding writeback bitmap (§4.3) reserves a writeback slot at issue for every fixed-latency op **and for every divide** (the divide reserves its worst-case slot at `issue + 34`), and refuses any second op that would land on the same cycle. So at most one *due* writeback — a fixed unit **or** a due divide — presents on any cycle; the arbiter asserts this as a hardware invariant.
- **Combinational-backward writeback stall.** When **either** LDST-typed source (the gather buffer or the shared-memory completion) takes the port while a **due** reserved-slot writeback (a ready fixed unit, or a divide whose reserved slot is this cycle) must hold, the arbiter asserts a combinational-backward **writeback stall** signal for that cycle. The stall freezes the issue/execute path — the canonical execution units (`ALU`/`MULTIPLY`/`TENSOR`/`COPY`/`DIVIDE`/`SFU`/`LDST`), the operand collector, and the warp scheduler all hold their state (the units and operand collector skip their register flip; the scheduler early-returns and skips its flip, including freezing the writeback bitmap and the tensor-FIFO in-flight accounting). The `TENSOR` and `COPY` units honor this global stall exactly like the fixed-latency units (§4.6.1, §4.6.2): their stream/row slots pause and no completion fires on a stalled cycle, so they re-present/re-evaluate identically on the next non-stalled cycle — even though neither ever presents at this arbiter. The held loser's result is retained by the frozen flip; the next cycle re-evaluates identically and the now-uncontested due writeback wins the port. **The divide no longer preempts a fixed unit** (it buffers in its completion FIFO instead), so an LDST-over-due-writeback collision is the *only* writeback-stall source; a merely-buffered, not-due divide is never a loser and triggers no stall. There is no winner-exemption among the frozen units: the divide is never consumed while a stall is asserted (it wins only in the no-loser due/opportunistic tiers, and is the held loser when an LDST source preempts it). The arbiter is sequenced first in the cycle so the stall is visible same-cycle to every consumer.
- **Shared-memory unit is exempt from the writeback-stall freeze.** Unlike the canonical execution units, the `SharedMemoryUnit` does **not** gate its `commit()` on `writeback_stall_`. Its internal advancement — the bank-conflict drain countdown, idle FIFO pops on `shared_mem_fifo_`, and x0-drop accounting — proceeds every cycle, since the BRAM read pipeline is independent of the writeback port. The unit's only hold mechanism is the **loser-holds mechanic** against the gather buffer: when the arbiter selects the gather buffer as the LDST winner, it never calls `consume_result()` on the shared-memory unit, so the unit's `next_release_` wire stays de-asserted, its `commit()` skips the release block, and `result_buffer_` re-presents next cycle. This narrows the shared-memory unit's hold sensitivity to "a memory-system load is retiring this cycle" — the only contention source spec-§5.7 promises it must worry about.
- LDST-vs-LDST contention (gather + shared both presenting the same cycle) does **not** assert the writeback stall — the loser-holds mechanic absorbs the conflict without freezing the rest of the pipeline.

**Issue-to-writeback latency.** The issue/execute path is fully synchronous: every forward edge on the `scheduler → operand collector → execution unit → writeback arbiter` path is a registered (one-cycle) edge. The number of cycles from a fixed-latency op's issue to the cycle the writeback arbiter consumes its result is:

| Unit       | Issue → arbiter-consume offset (cycles) |
|------------|-----------------------------------------|
| ALU        | 3 (also `TMEMRD`)                       |
| Multiply   | `multiply_pipeline_stages` + 2 + (`ceil(32 / num_multiply_lanes)` − 1) — the lane-drain tail: the last lane-group enters the pipeline (groups − 1) cycles after accept (default `STAGES`=3, 4 lanes → 3 + 2 + 7 = 12) |
| Divide     | `DIVIDE_MAX_ITERATIONS` + 2 (= 34) — the **reserved** (worst-case) slot; the actual drain may be earlier (opportunistic, §4.6/§4.7) |
| SFU        | `ceil(WARP_SIZE/num_sfu_lanes)+5` + 2 (= 23 @ 2 lanes) |

The constant `+2`/`+3` term is the sum of the three registered forward edges on the issue/execute path (operand-collector latency contributes the rest). `TMEMRD` runs on the `ALU` and gathers in a single operand-collector cycle like every other op, so it reserves the ordinary ALU bitmap offset (3) and retires on the single GPRF port. `TMMA`/`TMEMLD`/`TMEMZ` present **no** entry in this table — they are off-arbiter (§4.6.1, §4.7) and reserve no GPRF writeback-bitmap slot at all; their completion timing is governed entirely by the tensor orchestrator (§4.6.1). `CPASYNC` is off-arbiter for the same reason (§4.6.2), and `CPSHAPE` — although it runs on the ALU — has no `rd` and so reserves no slot either, exactly like `SETRPC`. The GPRF offsets are correctness-critical: they are the exact values the scheduler's writeback bitmap reserves against, and the writeback arbiter asserts at runtime that at most one *due* GPRF writeback (a fixed unit or a due divide) presents per cycle. The bitmap is sized from the configured offsets — the Divide reservation at `34` is the largest, so it sets the circular bitmap length (1 + 34 = 35) — and changing `multiply_pipeline_stages` or `num_multiply_lanes` changes the Multiply reservation distance. The divide's reserved offset bounds its writeback *no later than* `issue + 34`; the actual drain is decoupled and may be earlier (§4.6). (LDST loads still retire variably through the gather buffer; neither they nor tensor ops reserve a GPRF bitmap slot.)

**Scoreboard interaction:** The scoreboard uses **double-buffered state**. When the writeback arbiter selects a unit, the scoreboard's pending flag for the destination register is cleared in the "next" buffer. At the end of the cycle, the next buffer is committed to the current buffer. This means scoreboard clears are visible to the scheduler at the **next cycle boundary**, not in the same cycle as the writeback. The clear is triggered by the arbiter's selection, not by the unit's buffer becoming valid.

**No forwarding:** There is no bypass path from writeback to the operand collector. The scoreboard prevents a warp from issuing an instruction that reads a pending register. Once the write commits and the scoreboard clears (visible next cycle), the warp becomes eligible on the next scheduler scan. There is a minimum **1-cycle gap** between a write committing and the dependent warp reading the result (scoreboard clear → next scheduler cycle → operand collect reads committed value). This gap is acceptable; warp-switching hides it.

### 4.8 Panic Mechanism

EBREAK is a **panic instruction** that halts the entire SM and captures diagnostic state for host inspection. Unlike ECALL (which marks only the executing warp inactive), EBREAK is a fatal, whole-SM halt. It is one of several fault sources that all register through a single mechanism at the **issue** stage; the invariants they share are stated in the **fault-registration & termination contract** (§4.8.4).

#### 4.8.1 Panic Sequence

A fault is registered at **issue**, the same pipeline event at which the functional model executes an instruction — never at decode, never speculatively. For `EBREAK`, the warp scheduler issues it like a `BARRIER` (issue-consumed: no operand collector, no execution unit, no writeback slot; §4.9) and the functional execute step reads `r31` (lane 0) and latches the cause. For a divergence fault (causes `0x3`–`0x6`, §2.6) or an illegal instruction (cause `0x2`), the functional execute step latches the cause at the same issue event. Because issue sits behind the branch-shadow gate (§4.3), a fault can only ever be registered for an instruction on the **committed (non-speculative) path**. From the host's perspective the SM then performs the following sequence:

1. **Register the fault (at issue, cycle N).** The scheduler issues the faulting instruction; the functional model reads the offending architectural state and latches the diagnostics (§6.1): `PANIC_WARP` ← the offending warp, `PANIC_PC` ← the faulting instruction's PC, `PANIC_CAUSE` ← the cause (`r31` lane 0 for `EBREAK`; the divergence/illegal cause otherwise), `PANIC_LANE` ← 0 (whole-warp fault; all lanes execute the same instruction). **First-fault-wins:** an already-latched fault is never overwritten (§4.8.4 point 4).
2. **Observe and inhibit (cycle N+1, top-of-tick).** The SM top-level controller observes the latched fault at the start of the next tick, asserts panic-pending, and **inhibits the warp scheduler for this tick** — no further instruction issues (nothing functionally executes) after the registration cycle. This closes the boundary-cycle commit window.
3. **Flush.** The same cycle propagates the scheduler / operand-collector / gather-buffer / writeback-arbiter `flush()` cascade and resets the branch-shadow tracker, discarding every speculatively-fetched wrong-path instruction (including any `EBREAK` sitting in a branch shadow) so the pipeline is quiesced before drain. The flush compensates the per-warp outstanding-tensor counter (§8) for any `TMMA`/`TMEMLD`/`TMEMZ` still in the issue→accept travel window (the scheduler's or operand collector's output register): such an op was counted at issue but is dropped by the flush before the tensor orchestrator accepts it, so its decrement is applied at the flush boundary — otherwise the leaked count would defeat the drain's tensor-quiescence check and force the drain timeout. Tensor ops the orchestrator has already accepted are not flushed; they complete during the drain and decrement through the normal completion wire, which the drain observes cycle by cycle. The **outstanding-copy** counter (§8) is compensated identically for any `CPASYNC` squashed in the same window (§4.6.2).
4. **Assert global panic wire.** The single-bit `panic` signal propagates to the SM top-level controller; the panic FSM enters its drain step.
5. **Drain in-flight instructions.** Instructions already dispatched to execution units are allowed to complete and write back. Their results are architecturally irrelevant (the SM is halting), but allowing drain avoids the complexity of mid-pipeline squash logic. Bounded by `MAX_DRAIN_CYCLES = 32`. The drain covers **execution units and writeback only** — in-flight external memory requests (MSHR fills, write buffer drains) are abandoned for architectural purposes and are not part of the drain-completion criterion. Cache, coalescer, and memory submodels may continue advancing internal timing state for observability, but they must not produce any new architecturally committed effects after panic is active. **Drain-timeout observability (defect D9).** The two ways the drain step can exit are distinguished: a **clean drain** (the pipeline went quiescent) versus the **escape-hatch timeout** (`MAX_DRAIN_CYCLES` reached with a unit still busy — a stuck-unit symptom). The FSM behavior is identical either way (it still halts), but the timeout path latches a `drain_timed_out()` flag on the panic controller and sets the `panic_drain_timeout` Stats field; the runner's `PANIC:` diagnostic then appends `drain_timeout=1`. A clean drain leaves the flag and stat false.
6. **Mark all warps inactive.** After drain completes (or the timeout is reached), all warps (not just the offending warp) are marked inactive.
7. **Signal host.** `STATUS.PANIC` (bit 2) and `STATUS.DONE` (bit 1) are both set simultaneously. The SM is now idle.

**Timing:** Registration→observation is **one REGISTERED cycle**: the fault latched during cycle N's issue is observed at the top of cycle N+1, which fires the trigger, drives the issue-inhibit, and arms the flush cascade (applied at the end of cycle N+1). Drain (step 5) then takes a variable number of cycles bounded by `MAX_DRAIN_CYCLES`. Compared with the earlier decode-registered design the trigger moves ~2–3 cycles later (decode→buffer→issue) — irrelevant for a fatal halt — in exchange for the wrong-path-immunity guarantee. Steps 6–7 occur once drain completes or the drain timeout is reached.

**Priority:** faults register at issue, which handles one instruction per cycle, so two faults cannot register in the same cycle from the same or different warps — single-issue serializes them, and first-fault-wins (§4.8.4 point 4) keeps the earliest. If future hardware panic sources (§4.8.2) can assert simultaneously from multiple warps, the **lowest-numbered warp** wins the diagnostic latch via a fixed-priority mux.

#### 4.8.2 Panic Signal Microarchitecture

A single-bit global `panic` wire connects all potential panic sources to the SM top-level controller. All present sources register at the **issue** stage (through the functional execute step); the wire is designed for extensibility.

| Source                     | Detection point | Signals provided to panic latch                                        |
|----------------------------|-----------------|------------------------------------------------------------------------|
| EBREAK                     | Issue stage     | warp_id, lane_id (hardwired 0), PC, r31 value (read from register file) |
| Illegal instruction (0x2)  | Issue stage     | warp_id, lane_id (0), PC, cause 0x2                                     |
| Divergence faults (0x3–0x6)| Issue stage     | warp_id, lane_id (0), PC, cause 0x3–0x6                                 |
| Memory out-of-bounds (0x7) | Issue stage     | warp_id, lane_id (0), PC, cause 0x7 — every active lane's data address bounds-checked before any lane commits |
| Runaway instruction fetch (0x8) | Issue stage | warp_id, lane_id (0), PC, cause 0x8 — committed-path fetch past the end of instruction memory |
| Misaligned access (0x9)    | Issue stage     | warp_id, lane_id (0), PC, cause 0x9 — a data address not naturally aligned (checked per active lane, alignment before bounds) or a taken control-flow target not 4-byte aligned |
| Tensor operand misalignment (0xA) | Issue stage | warp_id, lane_id (0), PC, cause 0xA — a `TMMA`/`TMEMLD` operand base that is not bank-row aligned (§4.6.1) |
| Illegal copy descriptor (0xB) | Issue stage  | warp_id, lane_id (0), PC, cause 0xB — a `CPASYNC` whose snapshotted descriptor violates the §2.7 legality rules (including a reserved `mode`) |

**Extensibility:** Future hardware panic sources (e.g., MSHR timeout watchdogs) connect to the same global `panic` wire with their own cause codes in the reserved 0x01–0xFF range. Adding a new source requires only a new input to the priority mux and a defined cause code — no changes to the panic sequencing logic. New sources must register on the committed path per §4.8.4.

#### 4.8.3 Panic Cause Codes

Cause codes occupy the full 32-bit `PANIC_CAUSE` register. Values 0x0000_0000 through 0x0000_00FF are reserved for hardware-defined causes. Values 0x0000_0100 and above are available for software use.

| Code                       | Source   | Meaning                                               |
|----------------------------|----------|-------------------------------------------------------|
| 0x0000_0000                | Software | Generic / unspecified panic (software did not set r31) |
| 0x0000_0002                | Hardware | Illegal / unrecognized instruction (see note below)   |
| 0x0000_0003                | Hardware | Uniform-only op executed under a partial active mask (§2.6) |
| 0x0000_0004                | Hardware | Non-uniform indirect jump — `JALR` targets differ across active lanes (§2.6) |
| 0x0000_0005                | Hardware | Reconvergence-stack overflow — divergent branch past `divergence_stack_depth` (§2.6) |
| 0x0000_0006                | Hardware | Divergent branch with no armed `SETRPC` (uninstrumented branch, §2.6) |
| 0x0000_0007                | Hardware | Memory out-of-bounds — a data load/store whose effective address falls outside external memory. Issue-registered on the committed path; every active lane's address is checked before any lane commits, so the faulting access's own writes are suppressed (§4.8.4 point 8) |
| 0x0000_0008                | Hardware | Runaway instruction fetch — the committed-path fetch PC ran past the end of instruction memory (§4.8.4 point 8) |
| 0x0000_0009                | Hardware | Misaligned access — a data load/store whose effective address is not naturally aligned (§2.1), or a taken `JAL`/`JALR`/`BRANCH` whose target PC is not 4-byte aligned. Issue-registered on the committed path with the faulting instruction's own writes suppressed; data addresses are checked per active lane in lane order, alignment before bounds (§4.8.4 point 8) |
| 0x0000_000A                | Hardware | Tensor operand misalignment — a `TMMA` activation/weight base or a `TMEMLD` burst base that is not bank-row aligned (`PANIC_TENSOR_OPERAND_ALIGN`, the §4.6.1 operand rule). Issue-registered on the committed path from the warp-uniform lane-0 operand values, before the tile is consumed, so a violating op commits no TMEM write |
| 0x0000_000B                | Hardware | Illegal copy descriptor — a `CPASYNC` whose snapshotted `{S, R, L, mode}` violates the §2.7 legality rules (`R < 1`; `L < 4` or `L % 4 ≠ 0`; `S % 4 ≠ 0`; `G % 4 ≠ 0`; LINEAR `D % 4 ≠ 0`; TILE `L % 16 ≠ 0` or `D % 256 ≠ 0`; a reserved `mode` value) — `PANIC_COPY_DESC`. Issue-registered on the committed path from the warp-uniform lane-0 operand values, before any byte is copied, so a violating descriptor writes nothing and increments no counter. A `CPASYNC` whose *source extent* falls outside external memory instead raises `0x7`; an out-of-range scratchpad *destination* is clamp-tolerant and never faults (§2.7, §5.7) |
| other 0x0000_0001, 0x0000_000C–0x0000_00FF | — | Reserved for future hardware-defined causes            |
| ≥ 0x0000_0100              | Software | Application-defined                                   |

> *Illegal-instruction panic (cause `0x2`).* Both backends latch a panic with cause `0x2` when an instruction that decodes to `INVALID` (an unrecognized opcode) issues on the committed path. The timing scheduler routes `INVALID` through `func_model_.execute()` at issue exactly like `EBREAK` — issue-consumed (no execution unit, no writeback slot) — and the top-of-tick `is_panicked()` observation drives the drain-and-halt. This closes the former model-divergence gap: the two backends now agree on `(halts?, warp, pc, cause)` (§4.8.4 point 5). The one `INVALID` that does **not** panic is fetch-ahead padding past a terminating `ECALL`: such a word is off the committed path (its warp was marked inactive at the `ECALL`'s issue), so the scheduler retires it silently rather than executing it. A committed-path `INVALID` whose PC also ran past instruction memory registers cause `0x8` (runaway fetch) instead of `0x2`.

> *Whole-SM issue-registered panics (`EBREAK`, causes `0x3`–`0x6`).* Every one of these registers inside the functional `execute()` step at **issue** and latches the offending warp and PC. `EBREAK` reads its cause from `r31` (lane 0). The warp-divergence causes arise when a warp violates a divergence contract (§2.6): a uniform-only op (`TMMA`/`TMEMLD`/`TMEMZ`/`TMEMBASE`/`TWAIT`/`CPSHAPE`/`CPASYNC`/`CPWAIT`/`BARRIER`/`ECALL`/`EBREAK`) under a partial mask (`0x3`); a `JALR` whose active lanes compute different targets (`0x4`); a divergent branch that would push past `divergence_stack_depth` (`0x5`); or a divergent branch with no armed `SETRPC` — an uninstrumented branch (`0x6`). (Note `JOIN` is never an error — on an empty or non-matching stack it is a no-op.) All of them **are surfaced in cycle-accurate runs** through one path: `TimingModel::tick()` observes `FunctionalModel::is_panicked()` (set when `execute()` latched the fault at last cycle's issue) at the top of the next tick and drives the panic controller via the cause-preserving `trigger_functional` entry point — which starts the FSM directly at the drain step, since the functional model has already latched the cause — so the SM drains and halts (`STATUS.DONE`/`STATUS.PANIC`) instead of spinning forever on the never-retired offending warp. The runner's end-of-run `is_panicked()` check then returns the panic exit code.

To trigger a panic with a meaningful cause code, software writes the cause value to register `r31` before executing EBREAK:

```
LI   r31, 0x100     # application-defined cause: e.g., "assertion failed"
EBREAK               # panic — SM halts, PANIC_CAUSE latched from r31
```

If software does not write `r31` before EBREAK, `PANIC_CAUSE` will contain whatever value `r31` held at the time (which is 0 if registers were not otherwise modified since launch, per §6.3).

**Register `r31` convention:** `r31` (aliased `t6` in the standard RISC-V ABI) is designated as the panic cause register by software convention only. The hardware reads `r31` of the panicking thread's lane unconditionally on any EBREAK — no ISA encoding change is needed.

#### 4.8.4 Fault registration & termination contract

This contract states what must complete before a fault is registered, at which pipeline event it is registered, and what architectural state the host may trust afterward. It governs every present and future fault source. Points are marked **[implemented]** where the current model conforms and **[specified; later phase]** where the contract is stated now but the implementation lands in a subsequent phase.

1. **Registration point.** [implemented] A fault is registered only for an instruction on the **committed (non-speculative) path** — for this in-order machine, at **issue**, the same event at which the functional model executes the instruction. Decode-detected conditions (`EBREAK`, illegal instruction) must not become architecturally visible while the instruction could still be squashed by an unresolved same-warp redirect. This aligns `EBREAK` with the divergence panics, which already register at issue and are therefore immune to wrong-path artifacts.

2. **Wrong-path suppression.** [implemented] Any instruction discarded by a redirect flush — including an `EBREAK` or `INVALID` — has **no architectural effect of any kind**, panic included. A speculatively-fetched `EBREAK` in a branch shadow is squashed by the flush before it can issue; it never registers a panic.

3. **Precision (drain-imprecise, boundary-exact).** The panic remains drain-based: no mid-pipeline squash, in-flight results architecturally irrelevant, external memory abandoned (§4.8.1 step 5). Two boundary guarantees sharpen it: (a) [implemented] **no instruction issues (= functionally executes) after the cycle in which the fault is registered** — the issue-inhibit closes the boundary-cycle commit window; and (b) [implemented] **the faulting instruction's own architectural writes are suppressed** at every latch site — the partial-mask (`0x3`) and stack-overflow (`0x5`) sites latch before any mutation; the `JALR` (`0x4`) uniformity check is hoisted above the lane sweep so a non-uniform indirect jump latches with zero link-register writes; and the memory faults (`0x7`) check every active lane's address before any lane commits a read or write. Register/memory state at `PANIC_PC` therefore reflects exactly the instructions issued before the fault, with previously-issued in-flight ops completing during drain (their functional effects already landed at their own issue — the existing model).

4. **First-fault-wins.** [implemented] `latch_panic()` is first-latch-wins: a later trigger cannot overwrite an earlier latched cause/warp/PC. Priority between sources: an execute-registered fault (older in program order, provably correct-path) beats a later one; single-issue serializes fault sources so no two register in one cycle. Multi-warp simultaneous future sources: lowest-numbered warp (§4.8.1).

5. **Backend parity.** [implemented] The functional-only and timing backends agree on `(halts?, warp, pc, cause)` for the same program. The timing backend raises the illegal-instruction panic (`0x2`) by routing `INVALID` through `func_model_.execute()` at issue (fetch-ahead padding past a terminating `ECALL` is off the committed path and is retired without executing), and the functional-only backend checks `is_panicked()` after **each** `execute()` — stopping immediately, with the faulting warp's PC frozen — rather than only after a whole per-cycle warp loop.

6. **Termination (DONE) memory guarantee.** [implemented] On **normal** termination, `STATUS.DONE` implies all stores are globally visible: the drained-pipeline check (`all_warps_done() && pipeline_drained()`) already includes the write buffer, MSHRs, and memory interface (§4.7 / §5), so a host that observes `DONE` may read the kernel's output buffers with no further fence (§6.5). This behavior is promoted to a contract and locked by a dedicated ECALL-with-outstanding-stores test.

7. **Host-visible taxonomy.** [implemented] Distinct runner exit codes — `0` = DONE (clean), `2` = panic, `3` = timeout/hang, `4` = load/config error — defined once as shared named constants (`runner_exit::CLEAN` / `PANIC` / `TIMEOUT` / `LOAD_CONFIG`, `runner/include/runner/exit_codes.h`) and used by every runner exit path. Value `1` is left unused so a stray uncaught-exception path stays distinguishable. Both backends emit the same `PANIC: warp= pc=0x… cause=0x…` diagnostic line to stderr via one shared helper, followed by the faulting warp's lane-0 register dump. A drain-timeout — the `MAX_DRAIN_CYCLES` escape hatch firing instead of a clean drain — sets the `panic_drain_timeout` Stats flag (surfaced in the text and JSON stat reports) and appends a `drain_timeout=1 (…)` note to the `PANIC:` line rather than halting silently.

8. **New fault causes.** [implemented] Memory out-of-bounds access is cause **`0x7`** (data load/store), runaway instruction fetch is cause **`0x8`**, misaligned access is cause **`0x9`**, a `TMMA`/`TMEMLD` operand base that is not bank-row aligned is cause **`0xA`** (`PANIC_TENSOR_OPERAND_ALIGN`, the §4.6.1 operand rule — checked at issue from the warp-uniform lane-0 operand values, before the tile is consumed, so a violating op commits no TMEM write), and an illegal `CPASYNC` descriptor is cause **`0xB`** (`PANIC_COPY_DESC`, the §2.7 legality rules — likewise checked at issue from the lane-0 operand values and the snapshotted shape register, before any byte is copied, so a violating descriptor writes nothing and increments no outstanding-copy counter; its global source extent is bounds-checked **after** legality — a descriptor that is both illegal and out-of-bounds reports `0xB` — and raises `0x7` when it leaves external memory); all follow this contract — registered at issue on the committed path, with all active lanes' addresses checked **before** any lane's read/write commits (own-write suppression). The functional model detects them: a non-throwing `FlatMemory::in_bounds()` predicate gates the `0x7` latch (the speculative timing fetch stays throw-free via `InstructionMemory::read_relaxed()`, which returns a benign `INVALID` word for a wrong-path or past-end PC), and an `InstructionMemory::in_bounds()` check on the committed-path fetch gates the `0x8` latch. For the `0x9` latch, the load/store pre-pass checks each active lane's effective address in lane order — **alignment (natural-alignment mask) before bounds**, so a misaligned lane latches `0x9` ahead of an out-of-bounds `0x7` — and the taken control-flow target check latches `0x9` when a `JAL`/`JALR`/`BRANCH` redirect PC has a nonzero low two bits, hoisted above the lane sweep for `JAL`/`JALR` so the link-register write is suppressed (a not-taken branch never faults). The scratchpad (`SHLD`/`SHST`) is word-masked and clamp-tolerant (§5.7) and has no alignment fault. Natural alignment additionally enforces the §5.1/§5.2 no-128-byte-line-crossing assumption rather than leaving it as a software contract.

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
- **Each lane's access must lie within a single 128-byte cache line.** The coalescer groups lanes by line tag (`address / 128`, §5.2) and the gather buffer is populated one line at a time — its write granularity is **bounded by a single cache line** (§5.2.1), so the per-lane byte offsets carried with a line request all index into the *one* line being extracted. An access that straddles two lines (any misaligned `LW`/`LH`/`SW`/`SH` whose bytes span a 128-byte boundary) has no representation in this path: there is no cross-line multiplexer feeding a single gather slot. Such accesses cannot reach this path — the ISA requires natural alignment (§2.1) and the functional model enforces it: a misaligned data address latches a fatal misaligned-access fault (cause `0x9`, §4.8.3) at issue before any coalescing occurs. Natural alignment guarantees every access lies entirely within one 128-byte line, so the no-line-crossing assumption here is enforced rather than merely assumed.

### 5.2 Coalescing Unit

- Sits between the address generation FIFO and the L1 cache.
- Pulls one warp's 32-address batch from the FIFO.
- **Blocking per-warp:** the coalescing unit completes all transactions for one warp before pulling the next FIFO entry. The FIFO absorbs rate mismatches.
- **Coalescing strategy (minimum-line-request / leader-election):** the unit issues the **minimum** number of 128-byte line requests for a warp by iteratively electing a leader lane and grouping every lane that aliases the leader's line into one request.
  - On pulling a warp batch, a **residual lane mask** is initialized to the warp's **active mask** (§2.6) — a lane that is inactive at issue carries a stale address (left over from a divergent instruction) and must generate no line request or MSHR allocation. A fully-converged warp initializes to all 32 lanes, unchanged from the pre-divergence behavior.
  - Each cycle the unit is processing the warp, it elects the **leader** = the lowest set lane in the residual mask (a priority encoder), computes the leader's line tag (`address / 128`), and forms a **match mask** = all residual lanes whose line tag equals the leader's (32 parallel equality comparisons — a 1-to-N broadcast compare, **not** associative/CAM matching).
  - It issues **one** line request for the leader's line carrying the match mask as the lane mask, then clears the matched lanes from the residual mask.
  - When the residual mask is empty the warp is fully serviced and the unit pulls the next FIFO entry.
  - At most **one** line request is issued per cycle, gated by the cache's combinational ready/stall handshake; the residual mask advances only on an accepted request. A warp therefore occupies the coalescer for exactly the number of unique 128-byte lines it touches: **1 cycle** for a fully coalesced warp, up to **32 cycles** for a fully scattered warp.
- Badly uncoalesced accesses naturally slow down (one cycle per unique line), matching real GPU performance characteristics.
- **Loads always flow through the requesting warp's gather buffer.** The coalescing unit does not produce load writebacks directly. On picking up a load FIFO entry, it first checks that the target warp's gather buffer is free (see §5.2.1); if not, it stalls until the buffer is released. Once the buffer is claimed, the coalescing unit issues one cache transaction per unique line (the match-mask line request described above, one per cycle) and tags each with the claiming warp's gather-buffer ID plus the per-lane slot index and byte offset within the line (byte offsets are an RTL detail; the timing model carries only the lane mask — see the §5.3.1 simulator note). The gather buffer collects results as hits and MSHR fills resolve; the single writeback fires when all 32 slots are valid. This holds uniformly regardless of how many lines a load touches — the gather buffer is the one and only assembly point for load data.
- **Stores are sequenced in place.** The coalescing unit issues one cache store transaction per unique line (one match-mask line request per cycle, leader-elected exactly as for loads), pushing each through the cache's store path (write-through on hit, write-allocate MSHR on miss). Stores do not use the gather buffer, do not produce a writeback, and do not clear a scoreboard entry. The coalescing unit holds the FIFO entry until the final line request has been accepted by the cache. Because the store path drives its line requests off the same residual-mask loop as loads, a divergent store's inactive lanes are excluded automatically — no separate mask plumbing is needed on the store side.

### 5.2.1 Load Gather Buffers

Each resident warp owns a dedicated **load gather buffer** that assembles the 32 per-lane values for an in-flight load into a single writeback packet. This is the only mechanism by which load data reaches the register file.

**Structure (one per resident warp; not separately parameterized in Phase 1 — `num_warps` is the single knob):**

| Field             | Width                | Description                                                            |
|-------------------|----------------------|------------------------------------------------------------------------|
| `busy`            | 1                    | Buffer is claimed by an in-flight load                                 |
| `warp_id`         | log2(max warps)      | Owning warp (fixed — one buffer per warp slot)                         |
| `dest_reg`        | 5                    | Destination register for the pending writeback                         |
| `values`          | 32 × 32 bits         | Per-lane data slots                                                    |
| `slot_valid`      | 32                   | Per-lane valid bits; when the count of set bits reaches `expected_mask`'s population count, the buffer raises a writeback |
| `filled_count`    | 6                    | Population count of `slot_valid` (cached; avoids 32-wide reduction)    |
| `expected_mask`   | 32                   | The load's active mask (§2.6), latched at buffer claim; completion is `filled_count == popcount(expected_mask)`, not a fixed 32 |
| `pc`, `issue_cycle`, `raw_instruction` | —     | Carried for writeback-arbitration metadata                             |

**Allocation and release:**
- Claimed by the coalescing unit when it begins processing a load FIFO entry for that warp. If `busy` is already set, the coalescing unit stalls — this is a structural hazard attributable to the gather buffer.
- Released when the buffer's writeback commits to the register file via the writeback arbiter (§4.7).
- **One buffer per warp serializes that warp's loads.** The scoreboard only blocks re-issue against registers with pending writes; two loads from the same warp targeting different destination registers could otherwise overlap, but the single gather buffer per warp forces them to serialize at coalescing time. This is an intentional consequence of the one-buffer-per-warp choice: it matches the physical reality that a single gather structure holds the in-flight line-extracted data for only one load at a time. Workloads with deep per-warp load parallelism will see `gather_buffer_stall_cycles` dominate; adding more buffers per warp is a possible future optimization but is out of scope for Phase 1.

**Write port:**
- Gather-buffer writes are served by a **single global cache line-extraction port** — the L1 performs at most one line-to-gather-buffer extraction per cycle, across *all* warps' buffers, shared by the hit path, the fill path, and the secondary-load drain path (see the §5.3.1 *Port model*). At most one of these may write a gather buffer on a given cycle; when more than one is ready, arbitration is **FILL > secondary drain > HIT** and the loser retries the next cycle (a one-cycle structural hazard; expected to be rare in practice). This is a machine-wide limit, not per-buffer: a fill into warp A's buffer and a hit extraction into warp B's buffer also contend, because both need the single extraction port.
- **Write granularity is bounded by a single cache line.** The port can populate any subset of the 32 slots in one cycle — up to and including all 32 — provided every value in that write is sourced from the *same* cache line. A fully-coalesced hit or fill populates all 32 slots in one write (all values come from one line). A leader-elected line request that grouped a subset of lanes populates exactly that subset of slots — the lanes whose addresses aliased to the line being extracted. A single-lane access (a scattered lane that grouped no peers) populates exactly one slot. This matches the physical reality that cache-line extraction logic operates on one line at a time; there is no cross-line multiplexer feeding the gather buffer.

**Writeback emission:**
- When `filled_count == popcount(expected_mask)`, the buffer asserts a writeback request to the writeback arbiter (§4.7). `expected_mask` is the load's active mask (§2.6), latched at the moment the coalescing unit claims the buffer — not re-sampled afterward. A fully-converged load has `expected_mask = 0xFFFFFFFF`, so this is exactly the pre-divergence `filled_count == 32` check; a divergent load's inactive lanes are never claimed a slot (§5.2's residual-mask seed excludes them at the source) and so correctly never block completion.
- On commit, the arbiter writes the active lanes' values to the register file in one cycle (§4.7 single-cycle warp writeback, per-lane write enables), clears the scoreboard pending bit for `(warp_id, dest_reg)` (§8), and releases the buffer (`busy ← 0`, `slot_valid ← 0`, `filled_count ← 0`).
- **`x0`-destination drop.** If a completed buffer's `dest_reg` is `x0`, writing the register file is a nop (§8), so the buffer is **dropped** the cycle it completes: it is released (`busy ← 0`, `slot_valid ← 0`, `filled_count ← 0`) without ever asserting a writeback request, so it consumes **no** shared writeback-port cycle and never reaches the arbiter. The drop does **not** advance the round-robin writeback pointer — an `x0` load never competes for the port, so it must not perturb the fairness ordering among real loads. The load itself still executed in full (it claimed a buffer and drove the cache/memory access); only the dead register write is elided. `Stats::loads_dropped_x0` counts these.

### 5.3 L1 Data Cache

| Parameter         | Value                              |
|-------------------|------------------------------------|
| Size              | 32 KB (parameterizable). Default 256 lines fills the L1 data array's 32 M10K blocks at their native ×32 depth (256 words/block) — the same zero-cost depth-fill argument as the SMEM 128 → 256 word/bank capacity migration; see the FPGA resource budget |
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

#### 5.3.4 Second Read Requester: the Copy Engine as an Id-Range Client

The copy engine (§2.7, §4.6.2) is the design's second consumer of external read bandwidth. It does **not** get a second memory port. It rides the existing transport as an **id-range client**: the same registered read-request slot, the same in-flight set, and the same response FIFO the L1 uses, with ownership decided by a range check on the response id. This is the smallest possible addition — no new plumbing, the `fixed` backend untouched, only per-id sizing in the DRAMSim3 backend — and it is faithful to how a real SoC shares one read-return path between two masters (ID-routed AXI/Avalon returns: one port owner, two clients with disjoint ID ranges).

**Id ranges.** A read response is routed purely by its id, which is **opaque to the request/in-flight transport and to the `fixed` backend** — interpretation is confined to the requesters and, for per-id bookkeeping (its read-assembly array and read-response-queue bound), the DRAMSim3 backend (§5.6, *Backend sizing* below). The two clients therefore partition the id space:

| Id range | Owner | Meaning of the id |
|---|---|---|
| `[0, num_mshrs)` | L1 cache | MSHR index (§5.3.1) |
| `[num_mshrs, num_mshrs + copy_engine_max_inflight)` | Copy engine | Line-buffer slot index (§4.6.2) |

**Request slot — cache priority.** The interface has exactly one registered read-request slot per cycle. The **cache takes it whenever it wants it**; the engine stages a read only on cycles the cache left the slot empty (the engine evaluates after the cache in the sweep, §4.6.2, and reads the slot's this-cycle claim through the combinational-backward `next_read_request_staged` peek — asserted == blocking, the same polarity as the interface's own request stall). Cache priority is deliberate even though the engine has priority on the *scratchpad write* side, for three reasons: a cache miss is latency-critical (a warp is blocked on it) while the engine is a pipelined prefetcher that tolerates request-slot jitter; the cache's read acceptance is guaranteed by MSHR-reserved backend capacity (§5.6) and must stay unconditional; and — decisive for validation — an **idle engine perturbs nothing**, which is what makes "the engine is provably inert when unused" a checkable property rather than a hope.

**Response FIFO — disjoint head ownership.** Both clients read the same committed response FIFO. The cache's response handling **skips** (leaves un-popped) a head whose id is in the copy range; the engine, evaluating later in the same sweep, pops it. Pops are mutually exclusive by the range check, and at most one pop is staged per cycle by construction.

**No cache involvement whatsoever.** Engine reads **bypass the L1 entirely**: no tag probe, no MSHR entry, no line install, no fill, no gather-buffer write, no writeback, no set pin. The id range is precisely the mechanism that keeps them out. The rationale is workload-shaped: staging data has a ~0% hit rate by design (its reuse lives in the scratchpad, not the cache), a full-line consumer needs no per-lane gather, and bypassing avoids both cache pollution and the `num_mshrs` concurrency ceiling without raising it. Raising `num_mshrs` remains an independent experiment, deliberately not conflated with this feature.

**Write side untouched.** The engine never uses the write-request slot and never touches the write-ack channel. The ack-drain deadlock invariant of §5.3.3 — the cache drains write acks unconditionally, every cycle, ahead of any deferred fill — is therefore untouched by construction: the copy-range skip adds no early return before the ack drain.

**Accepted coupling: deferred-fill head-of-line.** A cache fill deferred at the response-FIFO head (because its target set holds a write-ack pin, §5.3.1/§5.3.3) briefly holds copy lines queued behind it. This is a real, documented property of the shared return path, not a defect: it is rare, bounded by the deferral window, and exactly what a single ID-routed return channel does in RTL. It delays copy lines; it cannot wedge them.

**Deadlock freedom.** The shared FIFO always drains: (a) the engine's pop of a copy-range head is **unconditional bookkeeping** — the scratchpad write happens later, under a grant the engine wins by absolute priority (§5.7), so acceptance never waits on another resource; (b) the cache's range skip introduces no early return before the unconditional ack drain; and (c) the engine stops requesting once its id-range slots are all occupied. Response-FIFO occupancy is therefore bounded by `num_mshrs + copy_engine_max_inflight`, and no dependency cycle exists through the ack-drain invariant.

**Backend sizing.** The `fixed` backend works unchanged — the id is opaque to it (it only echoes the field). `DRAMSim3Memory` is **not** id-blind: it indexes two per-id structures with the response id — its per-request read-assembly array and its read-response-queue bound — so both are sized `num_mshrs + copy_engine_max_inflight`, the reserved read region includes the engine's share, and `dramsim3_request_fifo_depth`'s default is 64 at the default parameters (§5.6). `SimConfig::validate()` enforces the widened lower bound.

### 5.4 Memory Ordering

This section states the memory-ordering guarantees of the design. It distinguishes two layers, because they differ:

- **Simulator behavior.** In the performance simulator, all load and store *values* are produced by the functional model, which executes every warp in strict program order against a flat memory. The timing model carries no cache-line data — it tracks tags, residency, and timing only (see `perf_sim_arch.md`). The simulator therefore never returns a wrong value, regardless of any reordering the timing model exhibits. A committed-path load or store whose effective address falls outside that flat memory does **not** silently wrap or abort the process: the functional model checks every active lane's address with a non-throwing bounds predicate before committing any lane, and on a violation latches a memory-out-of-bounds panic (cause `0x7`, §4.8.3) with the faulting instruction's own writes suppressed (§4.8.4 point 8). A misaligned effective address latches a misaligned-access panic (cause `0x9`, §2.1) from the same pre-pass, checked per active lane in lane order with alignment ahead of bounds — so the functional model no longer reads or writes flat memory at an unaligned address.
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
   - **Read region:** `(num_mshrs + copy_engine_max_inflight) * chunks_per_line` slots — one term per read requester (§5.3.4). At most `num_mshrs` cache reads can be in flight at once (one per MSHR) and at most `copy_engine_max_inflight` copy-engine line reads (one per line buffer, §4.6.2), so reads from both clients are guaranteed to fit by construction. The read region is never starved by writes, so `set_next_read_request` always succeeds — required because the cache miss path (`cache.cpp`) reaches mem_if via `set_next_read_request → evaluate()`, which discards the bool return; if a submit could fail, the MSHR would be left allocated forever waiting for a fill that never arrives (and the engine would leak a line buffer the same way).
   - **Write region:** `write_buffer_depth * chunks_per_line` slots. `next_request_stall()` returns `true` when the write region is full; `L1Cache::drain_write_buffer` reads the stall before staging a write via `set_next_write_request`, so the write-buffer entry stays at the buffer's head until the stall clears. A silent pop while stalled would lose the write entirely (the timing model's tag-only write protocol means the lost write never re-enters the system). The synchronous `submit_write` retains its `false` return for the test-direct path.
   - **Total depth:** `dramsim3_request_fifo_depth = (num_mshrs + copy_engine_max_inflight + write_buffer_depth) * chunks_per_line` — **64** at the defaults (4 + 8 + 4 chunked by 4), the copy engine's share of the read region included. `validate()` enforces this as the lower bound; sizing larger is wasteful (the three clients together cannot produce more outstanding chunks than the architectural sum). Omitting the engine's term is a real hazard, not a conservatism: a full request FIFO would stall cache **writes** in a way that did not previously exist. Both `submit_read` and `submit_write` carry `assert`s against the FIFO bound to convert a violation into an immediate failure rather than a silent drop.

   **Completion queue bounds.** Read fills and write acks travel on two separate queues (§5.3.3), each with its own architectural bound asserted at its push site:
   - **Read response queue:** at most `num_mshrs + copy_engine_max_inflight` entries — one long-running read response per in-flight MSHR plus one per in-flight copy-engine line buffer (§5.3.4), drained at one read per cycle by whichever client owns the head's id.
   - **Write-ack queue:** at most `max_outstanding_writes + chunks_per_line` entries. The cache caps enqueued-but-unacked write-throughs at `max_outstanding_writes` (§5.3.2) and the write-ack queue holds a subset of those; `chunks_per_line` is the cushion for the bounded same-cycle multi-enqueue overshoot.

   `on_read_complete` asserts against the read bound; the synthetic write-ack release (next item) asserts against the write-ack bound. The test `DRAMSim3Memory: worst-case cache traffic never drops requests` exercises peak production for hundreds of cycles and verifies neither queue exceeds capacity.
3. **Chunked cache-line transfers.** The DE-10 Nano DDR3 bus is 32 bits wide; with BL8 each DRAMSim3 transaction moves 32 bytes (8 beats × 4 bytes/beat) and occupies the data bus for 4 tCK (8 beats ÷ 2 beats-per-tCK on a DDR interface). A 128-byte cache line is issued as `chunks_per_line = cache_line_size_bytes / dramsim3_bytes_per_burst` (default 4) DRAMSim3 transactions. Back-to-back column reads pipeline at `tCCD_S = 4` cycles, so the data-bus floor for a full line is 4 × 4 = **16 tCK**, with CAS latency (CL = 6) and an ACT (tRCD = 6) on top when the row is not already open — empirically ~24–31 tCK per line under the DE-10 Nano timings. Read completions are reassembled per-MSHR; one `MemoryResponse` is emitted to the cache once all chunks of a line return.

   **Write acks are synthetic, one per write-through.** Write chunks are issued to DRAMSim3 so writes contend for banks and the bus, but DRAMSim3's own write callback is *not* used to ack the cache: it fires at submit+1 (DRAMSim3 models a posted write — it is not a durability signal), it is address-only, and it folds multiple in-flight same-line writes into a single event. Using it would break the cache's per-write-through outstanding-write counter (N same-line writes → 1 ack → the write-ack pin would stick → deadlock). Instead `DRAMSim3Memory` synthesizes **exactly one write ack per `submit_write`**, released a parameterized `dramsim3_write_commit_latency_tck` DRAM cycles after the write is issued to DRAM — counted from the acceptance of the line's **last chunk** by `AddTransaction`, not from submission into the request FIFO: under `WillAcceptTransaction` backpressure or a request-FIFO backlog deeper than the commit latency, a submission-anchored timer would release the ack (and the cache's write-through pin, §5.3.2) before the write ever reached DRAM. This is 1:1 with the cache's outstanding-write counter by construction and models the DDR write-commit window (≈ `CWL` + `3·tCCD_S` + `BL/2` + `tWR` for a 4-chunk line; default 30 tCK). The latency is device-anchored (tCK), so it is stable under fabric/DRAM clock-ratio changes.
4. **Bank/bus contention, refresh, row-buffer locality.** All emergent from DRAMSim3's internal model.

The two backends share `MemoryResponse` semantics so the cache code is agnostic to which is selected.

### 5.7 Shared Memory / Scratchpad

A small **per-SM scratchpad** backs the `SHLD` / `SHST` instructions (§2.4), is the sole input source for the tensor core's `TMMA`/`TMEMLD` operations (§2.2, §4.6.1), and is the sole destination of the asynchronous copy engine (§2.7, §4.6.2). The bank-conflict serialization described below applies to `SHLD`/`SHST`; the tensor streamer reads the same banks but **cannot** serialize (it has no backpressure path into the array), so its operand placement is governed by the single operand-alignment rule (C1) in §4.6.1 instead — the operand staging buffer discharged the former C2/C3 clauses structurally. The copy engine's writes are conflict-free by construction from the §2.7 descriptor legality rules and so never serialize either. It is on-chip BRAM with no MSHRs, no external-memory path, and no coherence hardware -- a pure low-latency banked SRAM staging area for tiled compute (matmul tiles, softmax staging, etc.).

| Parameter                       | Default | Notes                                                                                       |
|---------------------------------|---------|---------------------------------------------------------------------------------------------|
| Size (`shared_mem_size_words`)  | 8192    | 32-bit words. Default = 32 KB — exactly holds the recommended 64×128 SM tile's decoupled double-buffered A super-strips + B strips (2×8 KB A + 2×8 KB B = 32 KB, §9.1). |
| Banks (`shared_mem_banks`)      | 32      | Power-of-two, ≤ `WARP_SIZE`. `bank = (byte_addr >> 2) & (banks - 1)`.                       |
| BRAM latency (`shared_mem_bram_latency_cycles`) | 1 | Fixed per-warp cycles added on top of bank-conflict serialization.            |
| Decoupling FIFO depth (`shared_mem_fifo_depth`) | 4 | The second AGU FIFO. Mirrors `addr_gen_fifo_depth` for the global path.       |
| Dual-port banks (`shared_mem_dual_port`) | `true` | Simple-dual-port (1R1W) banks: the tensor streamer's grant covers only the read ports, so `SHST` drains on the write ports during a stream; symmetrically the copy engine's grant covers only the write ports, so `SHLD` drains during an engine row write. `false` models a single shared read/write port per bank (the original exclusive arbitration), under which the three requesters are ordered streamer > engine > SIMT. |

**Word/bank mapping.** Word index = `byte_addr >> 2`; bank index = `word & (banks - 1)`. With 32 banks consecutive words fall in consecutive banks, so a stride-1 access pattern hits all 32 banks exactly once and serializes in one cycle.

**Per-SM scope.** A single backing store is shared by all resident warps. Stores from one warp become visible to a later load from a different warp through the same scratchpad. Cross-warp race conditions are the program's responsibility -- the same caveat that applies to global memory in this single-SM design.

**Bank-conflict serialization (the dominant timing behavior).** Given the per-lane byte addresses of a warp's access, the unit drains them iteratively under a residual-mask leader-election loop, **broadcast-aware and bank-parallel**:

- Initially every **active** lane (§2.6) is "residual"; an inactive lane carries a stale address and is excluded from the residual set entirely -- it contributes no word to any bank and cannot inflate the conflict degree. A fully-converged warp starts with all 32 lanes residual, unchanged from the pre-divergence behavior.
- Each cycle, the unit serves **one distinct word per bank** (up to `banks` words in parallel) plus, for every served bank, every other residual lane that reads the **same word** as that bank's leader (broadcast merge). Lanes whose bank is already claimed this cycle but whose word differs stay residual and are deferred.
- Total **bank-conflict-degree** of the access = the maximum (over banks) of distinct words mapping to that bank, after broadcast merging, over the active lanes. Conflict-free or fully-broadcast = 1; all-active-lanes-same-bank-distinct-words = `popcount(active_mask)` (32 in the fully-converged case).
- Total per-warp unit occupancy = `shared_mem_bram_latency_cycles + bank_conflict_degree`.

A pure helper (`bank_conflict_degree(addresses, banks, active_mask)`) is the single source of truth shared by the per-cycle drain, the `Stats::shared_mem_conflict_histogram[]`, and any future trace classification -- so the three views cannot drift. `active_mask` defaults to all-ones so a uniform (non-divergent) caller is bit-identical to the pre-divergence behavior; the functional model guarantees `active_mask != 0` for any executing instruction.

**Second decoupling FIFO.** The AGU (`LdStUnit`) routes each completed address-gen entry to one of two cross-stage FIFOs by trace flag: the existing `addr_gen_fifo_` for global `is_load`/`is_store`, and a SECOND `shared_mem_fifo_` for `is_shared_load`/`is_shared_store` (which now covers only `SHLD`/`SHST` — `TMEMLD` bypasses this path entirely, routing directly to the tensor orchestrator's FIFO, §4.6.1). The `SharedMemoryUnit` consumes `shared_mem_fifo_`, runs the residual-mask drain, and (for a load) holds a 32-lane writeback packet for the writeback arbiter. The two FIFOs are independent peers of the AGU; the scheduler gates each issue against the matching FIFO's occupancy.

**Writeback path.** The `SharedMemoryUnit` registers as the second `ExecUnit::LDST` source on the writeback arbiter. It produces exactly one kind of load writeback:

- A **GPRF** load (`SHLD`) presents at the GPRF port at **lower priority than the global gather buffer** (§4.7 priority lattice tier 2 vs tier 1). A shared-memory completion preempts a ready fixed/divide writeback exactly as the gather buffer does, but **yields** to a same-cycle gather-buffer retirement (memory-system loads are on the dependency-chain critical path and retire first). When the shared-memory completion loses to a gather-buffer retirement, it holds its result via the **loser-holds mechanic** — `consume_result()` is a pure read on both LDST-typed sources, so the held buffer re-presents next cycle — and retires on the first subsequent cycle without gather-buffer contention. The held loser is bounded: the gather buffer issues at most one completed warp-load per cycle, so the shared-memory completion never defers by more than the gather's instantaneous backlog. The usual **x0-drop** applies: a `SHLD` to `x0` completes the access but presents no writeback (`loads_dropped_x0++`).

The `SharedMemoryUnit` has **no TMEM path** — the `SHLDA`/`SHSTA` machinery is deleted, not retargeted (§2.4, §7.1); nothing about the unit presents at or reads from an accumulator/TMEM port. `TMEMLD`'s SMEM read is instead performed directly by the tensor orchestrator's own streamer (below), and its TMEM row write commits inside the orchestrator (§4.6.1) — it never touches `SharedMemoryUnit` state.

The shared-memory unit is **exempt from the writeback-stall freeze** that the canonical execution units honor (§4.7). Its bank-conflict drain countdown, idle pops on `shared_mem_fifo_`, and x0-drop accounting all advance every cycle — the BRAM read pipeline is independent of the writeback port, so a stall asserted because the gather buffer preempted a fixed/divide writeback does not freeze the shared-memory unit. The only hold signal the shared-memory unit observes is "did my `consume_result()` fire this cycle?" — i.e., did I lose to the gather buffer — which is the only contention source it needs to worry about.

**Bank porting (simple dual-port by default).** Each bank is a simple-dual-port (**1R1W**) BRAM — one read port plus one independent write port, the natural zero-cost FPGA block-RAM configuration (`shared_mem_dual_port = true`, the default). The tensor streamer (§4.6.1) only ever **reads** the scratchpad; `SHST` only ever **writes** it — so the two can proceed concurrently on a bank's two ports with no arbitration beyond port classification. `SHLD` reads, and therefore contends with the streamer. Setting `shared_mem_dual_port = false` models a single shared read/write port per bank — the original v1 exclusive arbitration, retained for A/B comparison.

**Tensor-streamer ownership (read ports, absolute priority).** While the tensor orchestrator's SMEM streamer (§4.6.1) has an **operand staging fill** or a `TMEMLD` burst active, it owns the banks' **read ports** exclusively — it blocks `SHLD` from being drained by the `SharedMemoryUnit`, with **absolute priority and no yielding** between back-to-back tensor tiles (the scheduler keeps issuing non-SMEM instructions from other warps in the meantime; only the shared-memory load-*drain* path is blocked). Under the default dual-port banks, a `SHST` at the head of `shared_mem_fifo_` drains **concurrently** with an active stream on the write ports: its full bank-conflict serialization (`shared_mem_bram_latency_cycles + bank_conflict_degree`) applies unchanged — the write ports of a bank still serialize distinct words — and is independent of the stream's read traffic. The FIFO is in-order with no bypass, so a blocked `SHLD` at the head also holds back stores queued behind it until the grant releases. With `shared_mem_dual_port = false` the grant blocks the whole pop path — both `SHLD` and `SHST` wait, the original exclusive behavior. The ownership handoff is a **REGISTERED grant** (`Reg<bool>`, one cycle to acquire, one cycle to release — the same double-buffered shape as every other cross-stage `Reg`, §11 Principle 7): the streamer requests ownership and waits for any in-flight `SharedMemoryUnit` access **that occupies the read ports** to finish draining — it reads the `SharedMemoryUnit`'s **committed** stream-port-busy state (`current_stream_port_busy()`: a load in flight under dual-port banks, including a drained `SHLD` result still held for the writeback arbiter; any in-flight access under single-port banks), a REGISTERED backward read — before asserting the grant. An in-flight `SHST` does **not** delay stream start under dual-port banks. Symmetrically, once asserted, the `SharedMemoryUnit` does not pop a new `SHLD` (single-port: any entry) from `shared_mem_fifo_` while ownership is asserted; it reads the grant as **committed** state each cycle. Two committed-state reads alone, however, leave a one-cycle acquisition race: on the cycle the streamer observes the read ports free and stages the grant, the `SharedMemoryUnit` (whose committed-grant read still sees false) could simultaneously pop a new `SHLD` — and the next cycle both sides would occupy the read ports. The handshake therefore carries one **COMBINATIONAL backward acquire wire** (`next_smem_acquire`): the streamer asserts it during the evaluate of the cycle it stages the grant, and the `SharedMemoryUnit`'s load-pop gate ORs it with the committed grant (the streamer evaluates before the `SharedMemoryUnit` in the sweep, the standard producer-before-consumer ordering for a backward wire). A same-cycle tie thus resolves in the streamer's favor, consistent with its absolute priority; a `SHST` popping on the acquisition cycle is legal under dual-port banks — the write ports are outside the grant. In RTL terms this is the request wire of an ordinary request/grant arbiter cell — the grant register plus the requester's combinational request into the other side's enable gate.

**The ownership window is the FILL window, not the tile period.** Because the array is fed from the operand staging buffer (§4.6.1), the streamer requests the grant only when it has a fill to run (or a `TMEMLD` burst to issue) and releases it as soon as that fill's last bank-row read retires — it does **not** hold the grant while a tile streams into the array. At the default geometry that is one acquire cycle plus 2–4 fetch cycles per tile, against a 16-cycle steady-state tile period, so a `SHLD` queued behind a long back-to-back `TMMA` run waits at most one fill window rather than the whole run. `SHLD` starvation under a tensor stream is therefore **no longer a characteristic of the design** — the earlier revision of this section documented it as an accepted Phase-1 limitation, and the staging buffer removes it. What remains is ordinary short-window arbitration: consecutive fills that become startable back-to-back keep the grant without yielding, so a `SHLD` can still be held for the length of one fill run, and the store side is additionally covered by the dual-port banks above.

**Copy-engine ownership (write ports, absolute priority).** The copy engine (§4.6.2) is the mirror image of the tensor streamer: it only ever **writes** the scratchpad, so under the default dual-port banks it contends with `SHST` for the **write ports** and with nothing else — `SHLD` and the streamer's fills proceed concurrently on the read ports. The handshake is the streamer's, with the roles swapped:

- **Registered grant + combinational-backward acquire wire.** Ownership is a `Reg<bool>` (one cycle to acquire, one to release), closed against the same one-cycle acquisition race by a **COMBINATIONAL backward acquire wire** (`next_smem_write_acquire`) that the `SharedMemoryUnit`'s **store**-pop gate ORs with the committed grant. The engine evaluates before the `SharedMemoryUnit` in the sweep (§4.6.2), the standard producer-before-consumer ordering. A same-cycle tie therefore resolves in the **engine's** favor — its absolute priority, exactly the shape the streamer already has on the read side.
- **Request only with work, hold while work remains.** The engine requests the grant only when it has at least one complete descriptor row to write, and releases it as soon as no row is pending. Consecutive ready rows keep the grant back-to-back without yielding.
- **In-flight `SHST`s finish first.** Before asserting the acquire, the engine reads the `SharedMemoryUnit`'s committed **write-port-busy** predicate (`current_write_port_busy()`: a store mid-drain under dual-port banks; any in-flight access under single-port banks) — the mirror of the streamer's `current_stream_port_busy()`. A multi-cycle `SHST` bank-conflict serialization already in flight completes before the engine takes over; the engine never truncates one.
- **What the grant blocks.** While the grant (or the acquire wire) is asserted, a `SHST` at the head of `shared_mem_fifo_` does not pop. `SHLD` pops are **unaffected** under dual-port banks — they contend with the streamer's read grant, not this one. The FIFO is in-order with no bypass, so a blocked `SHST` at the head also holds back loads queued behind it, symmetrically to a blocked `SHLD` holding back stores.
- **One-cycle ownership windows.** An engine row is written as conflict-free bank-row-wide groups, one word per bank (§4.6.2), so an ownership window is one cycle per group — a single cycle for the ≤128 B rows kernels stage. `SHST` starvation is therefore bounded by descriptor row cadence, which external-memory latency naturally paces; the `copy_write_port_blocked_shst_cycles` counter watches the residual anyway (Appendix B.3).
- **Single-port fallback.** With `shared_mem_dual_port = false` there is one shared port per bank and exactly one owner at a time, ordered **streamer > engine > SIMT**: the engine may not acquire while the tensor streamer holds its read grant, and the engine's own grant blocks the whole pop path (both `SHLD` and `SHST`), just as the streamer's does.

**Read-during-write hazard (software-managed).** Hardware provides **no ordering guarantee** between a concurrent `SHST` and the stream reads of an active `TMMA`/`TMEMLD`: a store to a word the streamer reads in the same window may be observed by the stream as either the old or the new data (BRAM cross-port read-during-write semantics), and the timing model does not attempt to resolve it — architecturally the functional model applies effects in program order at issue (§2.2), so a program that races a store against a stream it overlaps gets timing-model overlap but no defined data ordering. Software owns the hazard: partition the scratchpad (e.g. double-buffered tiles, the natural pattern this feature exists to accelerate) or synchronize with `TWAIT`/`BARRIER` (§2.5) before overwriting a region a queued tensor op will stream.

The hazard extends **verbatim** to the copy engine's writes: a copy-engine row write racing an active `TMMA`/`TMEMLD` stream read, or a `SHLD`, for the same words may be observed as either the old or the new data. The engine's write-port grant is an *arbitration* mechanism, not an ordering one — it decides who drives the banks in a cycle, and says nothing about which cycle a given word is read. Nor is the engine ordered against the SIMT store path: an engine write and an `SHST` to the same word in the same window have no defined outcome. The software contract is the ordering contract below.

**Copy-engine ordering contract.** The engine is asynchronous and counter-tracked; all of its ordering is software-established, through exactly the mechanisms that already exist:

1. **`CPWAIT` observes only the issuing warp's own counter** (§2.7) — there is no cross-warp rendezvous. Cross-warp visibility of engine-staged data uses the standard promotion: producer warp `CPWAIT` → `BARRIER` → consumers read. The two-barrier round structure the cooperative matmul already runs (visibility barrier atop the round, drain barrier after the wait, §9.1) has exactly the right slots; the barriers' roles are unchanged.
2. **No hardware ordering between engine writes and tensor streams.** Software must `CPWAIT` (plus `BARRIER` for cross-warp) before a `TMMA` reads a destination region the engine wrote — the same double-buffered-parity discipline that already governs `SHST` versus streams above, with the engine's outstanding-copy counter replacing in-order `SHST` completion as the thing the visibility barrier orders.
3. **Relaxed global-side coherence (v1).** Engine reads bypass the L1 (§5.3.4) and are guaranteed coherent **only with data written before kernel launch** — by the host, by DMA, or by a prior launch. Copying a region that SIMT global stores wrote **within the same launch** is **undefined** in v1; no fence instruction is provided (§10). *Model-vs-hardware divergence, stated explicitly* (the same caveat shape as the read-during-write note above): the functional model applies every effect in program order at issue, so a kernel that violates this rule still produces correct values in simulation while being timing-implausible on hardware. **The spec text is the contract, not the functional model's behavior.**
4. **`BARRIER` release versus in-flight copies** needs no new hardware rule. Unlike fire-and-forget `SHST`s — whose drain the barrier release must not outrun (the RTL note under *Synchronization* below) — copies are counter-tracked, so the software rule is simply "`CPWAIT` before the barrier you rely on."

**No fault path.** Out-of-range addresses are clamp-tolerant (out-of-range reads return 0; out-of-range writes are silently dropped), mirroring `LookupTable`. The scratchpad is explicitly **carved out** of the misaligned-access fault (cause `0x9`, §2.1/§4.8.3) that governs global `LW`/`SW`/`LH`/`SH`: `SHLD`/`SHST` are word-only and the backend masks the low two bits, so a non-4-byte-aligned `SHLD`/`SHST` address silently maps to its containing word rather than faulting. Alignment is still an ISA requirement for well-formed code, but there is no scratchpad fault path. The copy engine's destination writes inherit this behavior exactly (§2.7): an out-of-range destination word is silently dropped and low address bits are masked — a `CPASYNC` faults on an illegal *descriptor* (cause `0xB`) or an out-of-bounds *global source* (cause `0x7`), never on where it lands in the scratchpad.

**Synchronization.** The all-warp `BARRIER` instruction (§2.5, §4.9) pairs with the scratchpad: a producer/consumer pattern can `SHST` its data, `BARRIER`, then `SHLD` a peer's data, with the barrier guaranteeing every pre-barrier store is visible before any post-barrier load. (**RTL note:** this visibility guarantee is an obligation on the barrier *release* — the synthesized scheduler must not release a barrier while any arrived warp's `SHST`s are still draining toward the scratchpad banks; the arrived-bitmask mechanism of §4.9 does not provide this by itself. The simulator satisfies it trivially because the functional model applies stores at issue.) Warps that exchange scratchpad data **without** synchronizing through `BARRIER` still race (the same caveat that applies to global memory in this single-SM design).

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
2. **Load the SFU image:** Write `DMA_SRC_ADDR`, `DMA_LENGTH`, and set `DMA_TARGET = 01` (lookup table BRAM) in `DMA_CTRL`. Set `DMA_START`. Poll `DMA_DONE` until complete. The image is the SFU segment-table + descriptor stream (§2.3.3): a plain 1024-word load populates only the table (descriptors stay zero = RAW), a 1040-word load also populates the 16 function descriptors.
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
- **DONE memory-visibility contract (§4.8.4 point 6).** On **normal** termination, `STATUS.DONE` implies **every store the kernel issued is globally visible** — the write buffer, all MSHRs, and the memory interface are drained before `DONE` is asserted. The simulator enforces this because the termination check is `all_warps_done() && pipeline_drained()`, and `pipeline_drained()` includes cache, MSHR, write-buffer, and mem-if idleness (§4.7 / §5) — plus copy-engine quiescence, an empty command FIFO with no line read in flight and every outstanding-copy counter at zero (§4.6.2) — not just an empty execution pipeline. A host that observes `DONE` may therefore read the kernel's output buffers from external memory without any further fence. (This guarantee is about *normal* termination; a **panic** abandons in-flight external memory per §4.8.1 step 5, so post-panic memory state is not covered.)
- A warp signals a **panic** by executing the **EBREAK** instruction (standard RV32I, opcode `1110011`). On EBREAK, the hardware halts the **entire SM** — all warps, not just the executing warp — and latches diagnostic state into the panic registers (§6.1). See §4.8 for the full panic sequence. When a panic occurs, `STATUS.DONE` and `STATUS.PANIC` are both set.
- ECALL and EBREAK are the only supported environment calls. No trap handler or exception vector.

### 6.6 Reset Behavior

Writing 1 to `CTRL.RESET` resets the entire SM to its initial state:

- All warps are marked inactive; PCs, instruction buffers, and scoreboards (including the per-warp outstanding-tensor counters, §8) are cleared.
- `STATUS` is zeroed (BUSY, DONE, PANIC all cleared).
- `PANIC_WARP`, `PANIC_LANE`, `PANIC_PC`, `PANIC_CAUSE` are zeroed.
- Pipeline state (operand collector, dispatch controllers, writeback buffers) is flushed.
- **Tensor Memory (TMEM) is zeroed**, and the tensor orchestrator's FIFO is cleared (§4.6.1, §7.1) — no queued or in-flight `TMMA`/`TMEMLD`/`TMEMZ` survives a reset.
- **The copy engine's command FIFO and line buffers are cleared** and every warp's outstanding-copy counter is zeroed (§4.6.2, §8) — no queued or in-flight `CPASYNC` descriptor survives a reset.
- **Every warp's copy shape register (§2.7, §3) is cleared to 0**, both on reset and on every kernel launch, so a `CPASYNC` issued before the kernel's first `CPSHAPE` faults (cause `0xB`) rather than inheriting a previous kernel's shape.
- **Every warp's per-warp TMEM base register (§2.5, §3) is cleared to 0**, both on reset and on every kernel launch — so a binary that never issues `TMEMBASE` resolves TMEM rows exactly as the literal `imm12`, bit-identical to the pre-`TMEMBASE` model.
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

### 7.1 Tensor Memory (TMEM)

A dedicated **SM-global** output memory backs the tensor core (§2.2, §4.6.1) — one address space shared by every resident warp, distinct from the per-lane GPRF.

- **Geometry: 32 banks (columns) × 32-bit × `tmem_rows` rows** (config-driven, default 512 rows = 64 KB; `SimConfig::validate()` rejects `tmem_rows > 4096`, the range spanned by the 12-bit `imm12` row index, §2.2). The default 512 rows is two M10Ks per bank at the native ×32 word depth (see the FPGA resource budget), i.e. **twice** the accumulator area the recommended 64×128 matmul SM tile occupies — 8 warps × 32 rows each (§9.1). **The doubling buys each warp two accumulator regions**, so a warp can run an epilog out of one parity's already-retired rows while the array accumulates the next SM tile into the other; a single-parity kernel simply leaves the upper half unused. Column ↔ lane is a **fixed 1:1 map** for every TMEM↔GPRF/SMEM movement — column `c` always corresponds to GPRF/SMEM lane `c`.
- **Effective-row resolution and clamp.** Every TMEM op's row is the base-relative `effective_row = (tmem_base[warp] + imm12) & 0xFFF` (§2.2, §2.5), computed once per instruction at issue. A multi-row op then sweeps `effective_row + i` (the 16 `TMMA` accumulate rows) **without re-wrapping** — the wrap is applied once to `(base + imm12)`, not to the sweep. Any resolved row `≥ tmem_rows` (whether from the base, a large literal, or a sweep that runs off the end) is **clamped, not faulted**: a write (`TMMA`/`TMEMLD`/`TMEMZ`) to an out-of-range row is silently dropped, and a `TMEMRD` from one returns all-zero columns. This mirrors the shared-memory scratchpad and lookup table — the clamp is a defined, fault-free boundary, not undefined behavior.
- **Sole writer: the tensor orchestrator.** `TMMA` **accumulates** (`+=`, wrapping INT32) into its 16-column output half; `TMEMLD` and `TMEMZ` **overwrite** a full row. All three retire through the orchestrator's single FIFO in strict arrival order (§4.6.1) — TMEM has no other write path, and in particular has **no** presence on the writeback arbiter (§4.7).
- **Sole reader: `TMEMRD`.** It is the *only* instruction that reads TMEM, and the only TMEM op that does not enter the orchestrator's FIFO. It is also **ungated** (§4.3): it issues at any outstanding-tensor count, so ordering it against the issuing warp's own queued writes is a **software contract**, not a hardware guarantee. A `TMEMRD` of a row targeted by any of the issuing warp's own not-yet-retired `TMMA`/`TMEMLD`/`TMEMZ` ops returns an **UNPREDICTABLE** value; the discipline is an explicit `TWAIT` (full, or a wait-group threshold that provably retires those rows — §4.3, §2.5). Reading a **different** row while writes to other rows are in flight is fully defined, and is already exercised cross-warp today (one warp reads its rows while another's `TMMA`s stream into theirs). *Model-vs-hardware divergence, stated explicitly* (the same caveat shape as §5.7's read-during-write note): the functional model applies every TMEM effect in program order at issue, so a kernel that violates this contract still produces correct values in simulation. **The spec text is the contract, not the functional model's behavior** — the timing model carries a same-warp hazard checker (`tmemrd_hazard_violations`, fatal by default) precisely because nothing else can see the violation.
- **RTL obligation — 1R1W banks.** Each TMEM bank must service **one orchestrator write and one `TMEMRD` read per cycle to *different* rows** (a simple-dual-port BRAM, the same zero-cost configuration the scratchpad's banks use, §5.7). This was already implied by cross-warp traffic — one warp reading while another's tiles retire — but with `TMEMRD` ungated it is load-bearing for *same-warp* read/compute overlap. A simultaneous read and write of the **same** row may return anything, which is exactly the `UNPREDICTABLE` above.
- **No TMEM→SMEM path.** Unlike the GPRF/SMEM `SHLD`/`SHST` pair, there is no store-out instruction from TMEM to shared memory — the only way data leaves TMEM is `TMEMRD` to the GPRF, followed (if needed) by an ordinary `SW`/`SHST`.
- **Zeroed on `CTRL.RESET` / kernel launch** (§6.6).
- **No fault path — clamp-tolerant, mirroring the scratchpad (§5.7) and `LookupTable`.** A `TMMA`/`TMEMLD`/`TMEMZ` targeting an out-of-range row is silently dropped (no write occurs, no fault, no stall); a `TMEMRD` from an out-of-range row returns all-zero columns.
- **Cross-warp races are the program's responsibility**, exactly as for the shared-memory scratchpad (§5.7): the orchestrator's single FIFO guarantees a *warp's own* TMEM writes retire in the order it issued them, but says nothing about interleaving with another warp's writes to the same rows. The `TWAIT` + `BARRIER` idiom (§2.5, §9.1) is the software mechanism for a safe cross-warp producer/consumer handoff; there is no hardware tensor barrier.
- **Overflow: wrapping INT32 accumulate.** See the per-tile headroom analysis in §2.2 (~8,192 chained `TMMA`s, `K` ≈ 131,072, before overflow risk on a given element).

> *Simulator note.* Modeled as a flat, SM-global `tmem[tmem_rows][32]` array (`FunctionalTensorMemory`) with `load_row`/`read_row`/`accumulate_row`/`zero_row`/`reset` — global rather than per-warp, unlike the old `FunctionalAccumulatorFile` it replaces.

---

## 8. Scoreboard

- Tracks in-flight writes to the register file via a **pending bit** per (warp, register) pair, plus **one outstanding-tensor counter per warp** (width bounded by `tensor_fifo_depth`) that replaces the old per-warp accumulator pending array, plus **one outstanding-copy counter per warp** (8-bit, bounded by `copy_fifo_depth`, §4.6.2). All three live in one double-buffered scoreboard state value.
- **Set pending (GPRF):** on instruction issue, the destination register is marked pending for the issuing warp. `TMEMRD` marks its GPRF `rd` pending like any ordinary ALU-path op; `TMMA`'s `rd`-field register (§2.2, §4.4) is a RAW **source**, so it is checked, not marked.
- **Outstanding-tensor counter:** incremented by 1 at issue for every `TMMA`/`TMEMLD`/`TMEMZ` (the three TMEM-writing ops, §2.2/§2.2.1); decremented by 1 by the tensor orchestrator's **backward completion wire** (§4.6.1) when that op's TMEM write commits. A same-cycle increment (a new tensor op issuing) and decrement (an older one completing) for the same warp compose correctly in the staged `next_` counter value — both are ordinary writes to the same double-buffered field. The counter saturates at `tensor_fifo_depth` by construction: the tensor-FIFO occupancy gate (§4.3) caps total in-flight ops before the counter could overflow.
- **Outstanding-copy counter:** the exact peer of the above for the copy engine (§2.7, §4.6.2) — incremented by 1 at issue for every `CPASYNC`, decremented by 1 by the engine's **backward completion wire** when that descriptor's last scratchpad write commits. Same-cycle increment/decrement compose in the staged `next_` value the same way, and the counter is bounded by `copy_fifo_depth` via the copy-FIFO occupancy gate (§4.3). It gates exactly one instruction: `CPWAIT`.
- **Clear pending (GPRF):** when the writeback arbiter selects a unit and the write commits to the register file (not when the unit's buffer becomes valid — only on actual commit).
- **Issue-time check covers GPRF source operands (RAW) and the GPRF destination register (WAW), plus one counter-driven tensor gate:** for 2-operand instructions, rs1 and rs2 must not be pending; `TMMA`'s `rd`-field source is checked the same way. An instruction's GPRF destination register `rd` must not already be pending: because execution-unit latencies are asymmetric (§4.6), two outstanding writes to the same `rd` could retire out of program order, so issue stalls until the earlier write commits. **`TWAIT imm` is ineligible while the counter is `> imm`** and issues once the counter is `≤ imm` (`imm` is the unsigned 12-bit wait threshold; `imm = 0` is a full producer-side drain) — the counter's **only** issue gate. `TMEMRD` is **not** gated on it (§4.3): it issues like any ALU-path op, which makes the outstanding-tensor counter, consulted through `TWAIT`, the **only** mechanism that orders a warp's own TMEM reads against its own TMEM writes. Reading a row a same-warp op still has queued is `UNPREDICTABLE` (§7.1). `TMMA`/`TMEMLD`/`TMEMZ` themselves need **no** scoreboard-ordering check against each other or against TMEM state — the orchestrator's single FIFO retires every warp's TMEM writes in the order they were issued, by construction (§4.6.1, §7.1).
- **Load destinations:** marked pending on load issue; cleared when the owning warp's load gather buffer (§5.2.1) asserts its writeback to the writeback arbiter and the 32-lane write commits to the register file. A fully-coalesced load resolves its gather buffer in a single extraction (hit) or on the single fill (miss); a multi-line load resolves it incrementally as each unique line's transaction hits and/or its MSHR fill returns, each populating the slots for the lanes grouped onto that line. In either case the scoreboard does not clear until all 32 slots are valid and the arbiter commits the packet.
- **Minimum read-after-write latency:** 1 cycle after scoreboard clear (write commits → scoreboard clears → next scheduler cycle the warp becomes eligible → operand collect reads committed value). Warp-switching hides this gap.
- **Panic interaction:** when a panic is triggered, the scoreboard state is abandoned (not explicitly cleared). The `CTRL.RESET` path handles full cleanup before the next kernel launch.

---

## 9. LLM Inference Support

### 9.1 Core Compute

- The **weight-stationary tensor core** (§2.2, §4.6.1) is the primary matmul kernel: INT8 × INT8 multiply with INT32 accumulate, one 16×16×16 tile (4096 MACs) per `TMMA`. Steady state, back-to-back `TMMA`s sustain **256 MAC/cyc** (512 int-ops/cyc) — the full array — versus the ~64 MAC/cyc realistic single-issue ceiling of the earlier per-lane accumulate-instruction design.
- **Single-warp saturation.** Because `TMMA` issue is asynchronous and multi-outstanding (§2.2, §4.6.1), a single warp can keep the array continuously fed by chaining `TMMA`s into the orchestrator FIFO — full tensor throughput no longer depends on warp count to hide latency the way the earlier per-instruction accumulate design did.
- **Per-warp output regions: the set-once base idiom.** `TMMA`'s TMEM row is a base-relative literal (§2.2) — a compile-time immediate resolved through the per-warp TMEM base register. Warps that own **distinct** output regions therefore set the base **once** (a single `warp_id`-selected `TMEMBASE`, e.g. `case w: TMEMBASE(rows_per_warp·w)`) and then run **one shared kernel body** using base-relative literals `0…rows_per_warp−1`. This replaces the older idiom of duplicating the whole loop body across `num_warps` `warp_id` arms with a distinct literal row baked into each arm — the set-once base collapses the arms to one, freeing the instruction memory the duplication consumed. The single `warp_id` switch that sets the base is inter-warp divergence (allowed); the shared body that follows stays intra-warp uniform.
- **Recommended matmul SM tile: 64×128, cooperatively staged (`matmul_shared_kernel.c`).** Fixing the accumulator area at 256 TMEM rows (8,192 INT32 — one parity of the default 512-row TMEM, §7.1) and minimizing waste-weighted perimeter `M_t·w_A + N_t·w_B` (DRAM line-waste `w_A = 1` via full-line A staging, `w_B = 1` at `N_t ≥ 128`) is optimized at `N_t = 2·M_t` → **`M_t × N_t = 64 × 128`, `K_s = 64`**, arithmetic intensity `AI_eff = M_t·N_t/(M_t·w_A + N_t·w_B) = 8192/192 = 42.7` MAC/DRAM-byte (~35 at the K=768 bench shape once C write-through traffic is counted), versus 32 for the older half-line-A tile (`w_A = 2`) and ~10 for the 128×32 tile. The resident warps form an **`n_blocks × m_bands` grid** — `n_blocks = min(num_warps, 4)` output-column blocks, `m_bands = num_warps / n_blocks` row bands (a **2×4** grid at the default 8 warps) — and warp `w` owns grid cell `(w / n_blocks, w % n_blocks)`, a **32(M) × 32(N)** sub-tile = 1,024 accumulators in TMEM rows `32w…32w+31` (set-once base `32w`; 8 warps × 32 rows fill one 256-row parity; the upper 256 rows are the second parity and are unused by this single-parity form). The scratchpad is split into two independently ping-ponged regions with **decoupled parities**: an A region (2 parities × 8,192-B **super-strips** of 64 M-rows × 128 K-columns) and a B region (2 parities × 8,192 B of `n_blocks` B strips) — 32 KB, **exactly full** at 8 warps. **A is staged in whole 128-B lines once per two K_s=64 rounds** (round `2j` consumes the super-strip's low 64 K-columns, round `2j+1` the high 64), so each A line is fetched once (`w_A = 1`); B keeps its per-round cadence. Staging runs on the **copy engine** (§2.7, §4.6.2), not the SIMT path: every move is a 2D-strided read of the row-major source into the §2.2 grouped-swizzled layout, i.e. exactly one `CPASYNC` TILE descriptor per 16-row destination group — A `{R = 16, L = 128, S = K}` per M-row-group (`L = 64` for the ragged tail), B `{R = 16, L = N_t, S = N}` per k-tile group, 4 of each per round at the default geometry. The descriptors are round-robined across the warps (the same cooperative partition the former per-lane staging passes used), so each strip is still fetched from DRAM once per SM tile rather than once per warp — averaging 96 DRAM lines/round (32 A + 64 B). The `R = 16` granularity is deliberate: it zeroes the descriptor's group term `(r >> 4)·(L/16)·256`, so the kernel's own 2,048-B group stride is preserved at every `n_blocks` without a second descriptor shape. (The pre-engine cooperative load + `SHST` staging is retained behind the kernel's `MM_SIMT_STAGE` build toggle as the A/B correctness oracle; both builds write byte-identical scratchpad contents, which is the practical check that the §2.7.2 TILE address function equals the hand-written staging walk.) Each round runs the **wait_group double-buffer pattern**: it issues batch `r`'s 16 TMMAs behind batch `r-1` already in the orchestrator FIFO, then `TWAIT imm12 = 16` (`gpu_twait_group(16)`, the per-round batch size) retires batch `r-1` while batch `r` streams, so the array never drains empty at a round boundary. Because both per-warp counters (`TWAIT`'s and `CPWAIT`'s) observe only the issuing warp while the A/B parities are staged and read cooperatively, a round needs a per-warp copy wait plus **two** `__syncthreads()`: a **`CPWAIT`** atop the round (this warp's round-`r` descriptors have landed in the scratchpad), the **visibility barrier** immediately after it (promotes those per-warp facts to "every warp's round-`r` staging is complete" before any warp's batch-`r` TMMA reads it — the §5.7 `CPWAIT` → `BARRIER` → read promotion), and a **drain barrier** after the `TWAIT` (promotes each warp's "my batch `r-1` is done" to the global "all batch `r-1` done" that staging needs before overwriting the parity batch `r-1` was reading — a super-strip staged on round `2j` is first read on round `2j+2`, and the drain barrier there covers all batches ≤ `2j-1`). The write-after-read argument is unchanged by the move to asynchronous staging: a descriptor's scratchpad writes strictly follow its enqueue (§4.6.2), and every staging `CPASYNC` is issued after the drain barrier, so "enqueued after the drain barrier" bounds the engine's writes exactly as "issued after the drain barrier" bounded the `SHST`s. **Cross-tile software pipeline.** The *last* round's staging slot has no next round to stage for the current tile, so it stages the *next* `(m,n)` tile's round-0 A super-strip 0 + round-0 B — overlapping the current tile's `TMEMRD` epilog and eliminating the array-idle bubble at the SM-tile boundary. This is safe only because the A/B parity sequence is made **globally continuous across tiles**: a per-tile phase (toggled A by `S&1`, B by `R&1`, for `S = ceil(K/128)` super-strips and `R = K/64` rounds) folded into the existing per-tile band/strip offset registers guarantees the parities the next tile's round 0 reads were last read *within this tile* at batch ≤ `R-2`, which this last round's drain barrier has globally drained (without continuity an odd `S` or `R` — e.g. `K = 384`, `S = 3` — would restart the next tile on the parity the in-flight final batch is still reading, corrupting it). Because the cross-tile stage runs *before* the epilog under the last round's drain barrier, the next tile needs **no prologue barrier**: its round-0 visibility barrier is the first barrier after all cross-tile staging and supplies the ordering (a cold prologue seeds only tile 0; each tile's own `TMEMZ` is ordered after its epilog `TMEMRD`s by program order and before its batch-0 `TMMA`s by FIFO order, needing no barrier). `K % 64 == 0` is the contract; when `K % 128 == 64` the trailing super-strip is staged as a 64-K tail round — the same descriptor with `L = 64`, which spans tile slots 0–3 of each group and, because the engine writes whole rows under its own port grant, stages at bank-conflict degree 1 rather than the degree 2 the equivalent SIMT half-line pass reached (§4.6.2) — and at `K = 64` every round is a last round (the pipeline degenerates to strict per-tile double-buffering across the two parities). `num_warps` must partition the grid (`num_warps % n_blocks == 0`, i.e. one of `{1, 2, 3, 4, 8}`).
- **Split-K remains available for shared-region accumulation.** When warps instead accumulate different slices of the reduction (K) dimension into the *same* TMEM output rows, they share one base and synchronize before the epilog with the `TWAIT` (producer flush) + `BARRIER` idiom (§2.5), so every producer's writes are visible before any consumer's `TMEMRD`.
- **GEMV is inefficient by design in v1.** A matrix-vector product has `N = 1` (one output row) against the tensor core's fixed 16-row tiles, wasting most of the array — accepted for Phase 1 (§10); variable `N` is the future fix.
- Weights and activations are quantized to INT8 via post-training quantization (GPTQ, AWQ, absmax, zero-point).
- Inter-layer rescaling is integer multiply-and-shift.

### 9.2 Nonlinear Function Approximation

- Implemented via the **SFU** (§2.3): a single `SFU` instruction per element evaluates a piecewise-linear approximation (exp/reciprocal/rsqrt/SiLU/GELU/sigmoid/tanh/sin/cos/log2), replacing the former ~8–10-instruction two-`TLOOKUP` + interpolate software idiom. Raw `TLOOKUP` (funct3 = 0) remains for arbitrary user tables. The evaluator bypasses the data cache and is fed from a host-loaded segment-table BRAM; interpolation happens in the unit's DSP stage (§2.3.1), not in software.
- Table BRAM: parameterizable size (default 4 KB = 1024 × 32-bit `(base, slope)` entries) plus 16 function descriptors, host-loaded before kernel launch as one 1040-word image (§2.3.3).
- Partitioning is a **per-workload image**, not a fixed layout: `tools/sfu_tablegen.py` emits a LLaMA-class image (EXP2NEG/RECIP/RSQRT/SILU at 128 segments each, SIN/LOG2 at 64, 384 entries spare for RAW user tables), a GPT-class image (GELU/TANH variant), and an all-functions bringup image (a test artifact that fills all 1024 entries).
- Covers softmax (`EXP2NEG` + the `RECIP_NORM` denominator epilog), RMSNorm/LayerNorm (`RSQRT` directly on the raw INT32 sum-of-squares), SwiGLU (`SILU`), GELU-family FFNs, gating (`SIGMOID`/`TANH`), and optional in-kernel RoPE (`SIN`/`COS`). kernel_cc exposes the unit as `gpu_sfu()` plus named per-function intrinsics (see `resources/kernel_cc_programming_model.md`).
- **Measured (workload benches, default config).** Porting the softmax_row bench replaced its per-element iterative `divu` with `EXP2NEG` plus a `RECIP_NORM` multiply/shift epilog: scheduler backend-stall cycles fell 67%, but total cycles rose 8.7% (2408 → 2618) because the requantization epilog is MUL-bound — `mul_busy_cycles` went 0 → 1219 (~47% of the run) on the 4-lane multiply unit. The requant path, not the nonlinearity itself, is now the measured per-element serial bottleneck (the quantitative case for a warp-reduce / fused-requant follow-up proposal). layernorm_lite: +2.7% cycles; fused_linear_activation: +0.4% (its epilog swapped 1:1, instruction for instruction). The win at bench scale is **accuracy, not cycles**: the ported benches previously used crude 256-entry direct-indexed tables (8-bit index, no interpolation); the SFU path is the bit-exact PWL evaluator (softmax max probability error ≤ 2e-3 on real captured rows; RSQRT bit-exact against an ideal integer pipeline; `RECIP_NORM` row-scale error ≤ 3e-5 where a fixed-point reciprocal reaches 5% — see `project-plans/warmly-saturating-otter-accuracy.md`).

### 9.3 Practical Constraints

- Memory bandwidth is the dominant bottleneck for inference. A 1B-parameter INT8 model requires ~1 GB of weight storage.
- Realistic FPGA demo targets: 100M–300M parameter models.

---

## 10. Phase 1 Exclusions

The following features are explicitly deferred:

| Feature                          | Reason for deferral                                                   |
|----------------------------------|-----------------------------------------------------------------------|
| Floating point                   | Integer-only is sufficient for quantized inference                    |
| Multiple SMs / inter-SM fabric   | Single SM first; multi-SM is a scaling exercise                       |
| Most hardware-triggered panic sources | Phase 1 panic is primarily software-driven (EBREAK). The functional model additionally raises the illegal-instruction panic (cause `0x2`), the warp-divergence contract panics (causes `0x3`–`0x6`), the memory/fetch/alignment faults (`0x7`–`0x9`), the tensor operand-alignment fault (`0xA`), and — with the copy engine — the illegal-descriptor fault (`0xB`); see §4.8.3. The remaining cause codes in `0x01`–`0xFF` (e.g., watchdog timeout) stay reserved for future hardware faults |
| Variable tile height (`N`)       | v1 fixes `N = 16` (square tiles only) — `TMMA` always streams a full 16-row activation tile, even for GEMV-shaped (`N = 1`) workloads (§9.1). A variable-`N` `TMMA` variant is future work |
| Reuse-resident-weights flag      | A flag to skip the weight stream when consecutive `TMMA`s share weights (halving SMEM traffic) is reserved in the funct space but not implemented in v1 (§2.2). `TMEMBASE` was placed in `custom-2 funct3 = 0x1`, deliberately leaving `custom-0 funct3 = 0x7` reserved for this flag |
| Register-operand `TMEMBASE`      | `TMEMBASE` is immediate-only in v1 (§2.5). A register-operand form (`TMEMBASE rs1`) would need operand collection and a base-pending issue gate (the base would no longer be resolvable at issue in program order); deferred. Bases used in practice are small literals well inside `imm12` |
| Asynchronous global→SMEM copy engine | **Implemented through `swiftly-ferrying-osprey` Phase 3** — the §2.7 ISA (encodings, execute semantics, cause `0xB`) and kernel_cc intrinsics landed with Phase 2; the timing-model engine landed with Phase 3, covering §3 (params), §4.3 (issue gates), §4.6/§4.6.2 (the unit), §5.3.4/§5.6 (transport share and sizing), §5.7 (write-port grant), §6.5/§6.6, §8 (outstanding-copy counter), §11 Principle 7, and Appendix B.3 (counters). **The kernel conversions land with Phase 4** — no shipping kernel issues `CPASYNC` yet, so the engine is present but idle and every bench is cycle-identical to the pre-engine baseline. A fixed-function 2D-strided global→SMEM mover — `CPSHAPE`/`CPASYNC`/`CPWAIT` (§2.7), the engine (§4.6.2), its id-range share of the memory transport (§5.3.4), and its scratchpad write-port grant and ordering contract (§5.7). The original motivation — `SHLD` starvation under the tensor streamer's ownership window — is **gone** (the operand staging buffer collapsed that window, §4.6.1/§5.7, and the store side was already covered by dual-port banks). The **current** motivation is different and measured: staging is ~71% of issue-port occupancy on `matmul_shared_cc` (11,235 instructions issued over 15,823 cycles, only 512 of them `TMMA`), and its concurrency is capped by the cache's four MSHRs (`mshr_stall_cycles` = 2,731, 17%). Offloading it frees issue bandwidth for future epilog work and gives staging its own outstanding-read budget. Specified in §2.7, §4.6.2, §5.3.4, §5.7 (plan: `project-plans/swiftly-ferrying-osprey.md`). Descriptor expressiveness stays deliberately narrow — no transpose/im2col/gather mode, no SMEM→global or TMEM direction, no multicast, and no coherence fence against same-launch SIMT global stores; computed operands stay on the preserved SIMT staging path |

---

## 11. Design Principles

1. **Parameterize everything.** Warp count, pipeline depths, cache size, execution unit widths — retarget by changing parameters, not rewriting RTL.
2. **Decouple stages with FIFOs/buffers.** Fetch ↔ decode, decode ↔ schedule, address generation ↔ cache — no single slow stage blocks the whole pipeline.
3. **Uniform execution unit interfaces.** Valid-in / valid-out with warp tags. The scheduler is agnostic to pipeline depths.
4. **Hide latency via warp switching.** Multiple resident warps cover memory, multiply, and divide latency — or, for the tensor core specifically, a single warp chaining asynchronous `TMMA`s can saturate the array without relying on warp switching at all (§4.6.1, §9.1).
5. **FPGA-friendly structures.** DSP slices for multiply, BRAMs for storage, avoid associative matching and multi-ported structures.
6. **Fail loud.** EBREAK panics the entire SM with full diagnostic capture. No silent failure modes — software bugs produce actionable halt state rather than corrupt output.
7. **Synchronous pipeline discipline.** Every cross-stage edge is either a *registered forward* edge (the consumer reads the producer's committed state one cycle later — every forward data path: fetch→decode, scheduler→operand-collector→unit→writeback-arbiter, coalescing→cache, cache→memory-interface) or a *combinational-backward control* edge (a same-cycle back-pressure or redirect signal, asserted by the downstream stage and read by the upstream one within the cycle — decode-busy back to fetch, the writeback stall, the branch redirect, the cache and memory-interface stalls). There are no combinational-forward data edges: no stage's output reaches another stage's input within the same cycle. This is what makes the timing model a faithful synchronous-logic model and what lets a back-pressure stall freeze a whole stage by gating its register flip. The discipline is specified in detail for the C++ timing model in `resources/timing_discipline.md` and `resources/cpp_coding_standard.md`. The tensor core's three new cross-stage wires conform to this same discipline: the orchestrator's **per-warp counter-decrement** on completion is a REGISTERED backward wire (modelled on the load gather buffer's `next_release_` / the `DivideUnit`'s `next_drain_`, §4.6.1), read by the scoreboard the cycle it fires; the **SMEM streamer ownership grant** between the orchestrator and the `SharedMemoryUnit` is a REGISTERED `Reg<bool>` handshake in both directions (§5.7) — the streamer observes the `SharedMemoryUnit`'s *committed* stream-port-busy state (`current_stream_port_busy()`, the read-port occupancy under dual-port banks) and vice versa — closed against the one remaining same-cycle acquisition tie by a combinational-backward acquire wire (`next_smem_acquire`, §5.7) that the `SharedMemoryUnit`'s load-pop gate reads, exactly the backward stall/control-wire shape this principle prescribes; and the **tensor-FIFO occupancy read** the scheduler uses for issue backpressure (§4.3) is the same committed-state-plus-in-flight-accounting shape as the existing LDST FIFO gate. The copy engine's three cross-stage edges (§4.6.2) conform by cloning the same shapes: its **per-warp counter-decrement** on completion is a REGISTERED backward wire read by the scoreboard the cycle it fires (§8); its **SMEM write-port grant** against the `SharedMemoryUnit` is a REGISTERED `Reg<bool>` handshake over committed state (`current_write_port_busy()`), closed against the same-cycle acquisition tie by a combinational-backward acquire wire (`next_smem_write_acquire`, §5.7); and its **share of the memory transport** is a committed read of the response FIFO's head plus one combinational-BACKWARD read of the shared read-request slot's this-cycle claim (`next_read_request_staged`, §5.3.4) — a busy/stall signal from a downstream resource, the same shape as the memory interface's own request stall, carrying no data. None introduce a combinational-forward data edge.

---

## Appendix A: Resolved Questions

All architectural questions have been resolved. This appendix records the resolution of each item for traceability.

- ~~Custom ISA extensions~~ → Resolved: VDOT8 signed INT8×4 dot-product accumulate using custom-0 opcode, accumulating into a dedicated per-lane accumulator register file (§2.2, §7.1); plus the MOV_G2A/MOV_A2G accumulator moves (§2.2.1). **Superseded:** VDOT8/MOV_G2A/MOV_A2G are deleted in favor of a 16×16 weight-stationary systolic tensor core (`TMMA.LO`/`TMMA.HI`, `TMEMLD`, `TMEMRD`, `TMEMZ`, `TWAIT`) fed from shared memory and accumulating into SM-global Tensor Memory (§2.2, §2.2.1, §2.5, §7.1).
- ~~Accumulator storage for VDOT8~~ → Resolved: a dedicated 16-entry per-lane accumulator register file (§7.1) with its own ports, so VDOT8 reads only rs1/rs2 from the GPRF and the operand collector is a uniform single-cycle gather (§4.4). **Superseded:** replaced by SM-global Tensor Memory (32 banks × `tmem_rows`, default 128, §7.1) — not per-lane, and not GPRF-adjacent; the tensor core's operand-collector impact is instead the `rd`-field source mux for `TMMA` (§4.4).
- ~~Weight-stationary dataflow and tile dimensions~~ → Resolved: `C[N×16] = A[N×K] · B[K×16]` with `K = M = tensor_array_dim = 16` fixed by the array size; v1 fixes `N = 16` (square tiles only, variable `N` deferred, §10). Weight tile loads via row broadcast with per-row enables (16 cycles); double-buffered weights give bubble-free back-to-back tiles via a diagonal wavefront buffer switch (§2.2, §4.6.1).
- ~~TMEM geometry and addressing~~ → Resolved: SM-global (not per-warp), 32 banks × 32-bit × `tmem_rows` (default 512 = 64 KB, validated ≤ 4096 for the 12-bit immediate), fixed column↔lane 1:1 map, sole writer the tensor orchestrator, sole reader `TMEMRD` (§7.1).
- ~~Immediate-only TMEM row addressing — kernel consequence~~ → Resolved and **superseded by base-relative addressing.** Both operand-collector reads are still consumed by the SMEM bases, so `TMMA`'s TMEM row is a compile-time literal — but it is now resolved through a 12-bit **per-warp TMEM base register** written by `TMEMBASE` (`custom-2 funct3 = 0x1`, §2.5): `effective_row = (tmem_base[warp] + imm12) & 0xFFF`, wrap-once-then-clamp (§2.2, §7.1). Per-warp output regions use the **set-once base idiom** — one `warp_id`-selected `TMEMBASE` followed by a single shared kernel body of base-relative literals — collapsing the older warp_id-duplicated code arms; split-K into shared rows (`TWAIT` + `BARRIER`) remains available (§9.1). A register-operand `TMEMBASE` is deferred (§10).
- ~~Tensor-op orchestration model~~ → Resolved: async, multi-outstanding — no per-warp serialization limit. A single FIFO (`tensor_fifo_depth`, default 128) holds every TMEM-writing op (`TMMA`/`TMEMLD`/`TMEMZ`) from all warps in arrival order and is the sole TMEM writer, so a warp's own TMEM writes retire in program order by construction with no extra scoreboard ordering. Issue backpressures on FIFO occupancy (cloned from the LDST FIFO gate). Completion is asynchronous, decrementing a per-warp outstanding-tensor counter via a backward wire; `TWAIT` gates the issuing warp on its own counter for producer-side drain / cross-warp handoff via `TWAIT` + `BARRIER`, and is the *only* gate on that counter — `TMEMRD` (the only TMEM op outside the FIFO's ordering guarantee) issues ungated and orders against the warp's own writes by software `TWAIT` discipline alone (§2.2, §2.5, §4.3, §4.6.1, §7.1, §8).
- ~~SHLDA/SHSTA disposition~~ → Resolved: **deleted, not retargeted**. `SHLDA`'s `custom-2 funct3=0x3` slot becomes `TMEMLD` (routed to `TENSOR`, not `LDST`); `SHSTA`'s `custom-3 funct3=0x3` slot becomes reserved/illegal — there is no TMEM→SMEM store path (§2.4, §2.2.1, §7.1).
- ~~Instruction buffer depth~~ → Resolved: parameterizable, default 3 entries per warp (§4.2).
- ~~Instruction memory architecture~~ → Resolved: preloaded BRAM, no cache (§4.1).
- ~~External memory interface~~ → Resolved: Avalon-MM behind modular wrapper (§5.6).
- ~~Thread block / kernel launch~~ → Resolved: CSR-based host interface with DMA program loading (§6).
- ~~Program loading interface~~ → Resolved: DMA from external memory (§6.1, §6.2, §6.7).
- ~~Interrupt and exception handling~~ → Resolved: no exceptions; ECALL marks warp inactive, EBREAK triggers whole-SM panic with diagnostic capture, host polls STATUS.DONE and STATUS.PANIC (§6.5).
- ~~Coalescing granularity~~ → Resolved: minimum-line-request (leader-election) coalescing — one request per unique 128-byte line touched, issued one per cycle (§5.2).
- ~~MSHR design details~~ → Resolved: parameterizable count (default 4), stall on exhaustion, same-line duplicate detection with secondary-chain merging (§5.3.1), separate fill paths for load and store misses (§5.3.1).
- ~~Writeback arbiter policy~~ → Resolved: fixed-priority — variable-latency load gather buffers win the port over fixed-latency units; fixed-vs-fixed contention is prevented at issue by the scheduler's binding writeback bitmap; single-cycle parallel write to all 32 banks (§4.7).
- ~~Register file forwarding~~ → Resolved: no forwarding; scoreboard prevents reads of pending registers; 1-cycle gap after clear is acceptable (§4.7, §8).
- ~~Lookup-table instruction~~ / ~~special function unit~~ → Resolved: unified `SFU` in the custom-1 opcode space (funct3 = 0 raw `TLOOKUP`, funct3 = 1 PWL `SFU`), a dedicated 5-stage PWL evaluator over a host-loaded segment-table + descriptor image, `ceil(32/num_sfu_lanes)+5`-cycle warp latency (21 @ 2 lanes), §2.3.
- ~~VDOT8 overflow behavior~~ → Resolved: wrapping (2's complement), consistent with RV32I convention; software manages range (§2.2). **Superseded:** TMEM accumulation is likewise wrapping INT32; the headroom analysis is now per-tile (~8,192 chained TMMAs, `K` ≈ 131,072, §2.2).
- ~~VDOT8 encoding details~~ → Resolved: R-type in custom-0, funct7=0000000, funct3=000 (§2.2). **Superseded:** the tensor core uses five I-type instructions in custom-0 selected by `funct3` (`TMMA.LO`=0x0, `TMMA.HI`=0x1, `TMEMRD`=0x2, `TMEMZ`=0x3, `TWAIT`=0x4), plus `TMEMLD` in the freed custom-2 `funct3=0x3` slot (§2.2, §2.2.1).
- ~~DSP slice packing for VDOT8~~ → Resolved: left as an FPGA-synthesis implementation detail (physical mapping, not architecture); see the §2.2 note. There is no separate "FPGA Implementation Notes" document. **Superseded:** the same deferral applies to the 16×16 systolic array's 256 INT8 multipliers (§2.2).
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
- tensor orchestrator FIFO ordering (starts and completions strictly in FIFO/arrival order, ≤ 1 completion per cycle) and the pinned first-tile-fill (33 cycles from idle) / steady-state (16 cycles/tile) timing constants (§4.6.1)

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
- `tensor_mma_count`, `tensor_tile_cycles`, `tensor_fifo_occupancy_histogram`, `tensor_fifo_full_stall_cycles`, `tensor_stream_smem_blocked_cycles`, `twait_stall_cycles`
- `shared_mem_stores_during_stream` (§5.7; `SHST` drains overlapped with an active tensor stream under dual-port banks)
- Copy engine (§2.7, §4.6.2, §5.7): `copy_descriptors_completed`, `copy_rows_written`, `copy_line_reads`, `copy_engine_busy_cycles`, `copy_mem_wait_cycles` (engine has work but is waiting on line reads), `copy_fifo_full_stall_cycles` (issue blocked by `WAIT_COPY_FIFO_FULL`), `cpwait_stall_cycles`, `copy_write_port_blocked_shst_cycles` (`SHST` pops withheld while the engine owns the write ports — the priority-inversion watch counter)
- `setrpc_issued`, `divergent_branches`, `join_switches`, `join_merges`, `join_nops`, `divergence_stack_peak` (§2.6; full semantics and the pass-instrumented-but-uniform nuance in `trace_and_perf_counters.md` §5.3)

They may be checked by tests when explicitly called out, but they are not the core performance contract. (These replace the deleted `accum_stats` / `accum_writeback_preempted_cycles` counters from the earlier VDOT8/ACCUM design.)
