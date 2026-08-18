# Decode unit + instruction buffer RTL bring-up: the front end's first half lands (`deftly-decoding-dipper`)

**Status: CLOSED OUT 2026-08-18 — every deliverable landed; P45 PARKED RED by
user decision with the exploration window OPEN.** Current numbers, verdicts and
the full campaign walk live in `resources/project_status.md`; the ladder debt is
tracked in `UNTESTED.md`. Summary of the closing state:

- **Landed.** The four remaining unit-local `op` encodings (LDST / TENSOR /
  COPY / SYSTEM) plus the widened `ALU_CLS_SPECIAL` sub-op carrying `CSR`, in
  `dispatch_pkg` and spec §4.5; `decode_unit` (the flat combinational decode
  map, the pending slot, the registered `busy_q`, no fault role);
  `instr_buffer` (8 × 3 shift-style per-warp FIFOs producing the two-deep
  head face); `decode_cluster` (the composition, whose fetch-side face is the
  instruction-stream injection point the follow-on effort needs); and the
  `alu_unit` identity-CSR read path. Spec gaps closed in place: §4.2's
  two-deep head face and its rationale, `FENCE` in §4.5's ALU routing set, and
  §4.8.3's illegal-instruction source-zeroing rule.
- **Verification, three tiers.** An exhaustive RTL-vs-sim decode equivalence
  gate (the full 2^32-word sweep, both X modes, on both netlists the timing
  campaign produced, zero divergences, mutation-checked for non-vacuity); an
  authored L1 directed suite at 38 cases / 19,486 assertions with a
  13-mutation catch table; and a buffer smoke suite at 11 cases / 48,055
  assertions per X mode. Full regression 760/760 (one label-skipped), RTL
  suite 545/545.
- **Fit.** P35 (ALU, reopened for the CSR path) CLOSED at +0.083 (m40c) /
  +0.091 (100 °C) with the critical path unmoved. **P45 PARKED at round 2's
  shape, still RED: −0.616 (m40c) / −0.559 (100 °C); walk −1.428 → −0.616 →
  (−0.645, reverted as flat).** Resources 0 M10K / 0 MLAB / 0 DSP exact
  throughout.
- **Two defects, both fixed.** One RTL bug — decode duplicated an instruction
  when a redirect dropped the pending entry while the fetch register held
  another warp's word — caught by the authored L1 suite, which the equivalence
  gate structurally cannot see. One simulator defect in `DecodeStage`,
  unreachable in the integrated model and found only by following the RTL
  finding across, fixed decode-side at proven zero cycle cost. Sim and RTL are
  cycle-identical on this path.
- **Named unspent levers**, for whoever resumes the timing campaign: a decode
  pipeline rank (two-cycle decode — the only identified path to closure, a
  schedule change and therefore a user decision); letting `op` read all-zero
  for `INVALID` (a sim-parity decision requiring an equivalence-TB change);
  and the `NUM_WARPS` = 4 geometry. Two candidate levers were ruled out by
  analysis rather than left unspent — form-term depth and W4-class fan-out
  replication.

Original scope as ratified by the user: decode + instruction buffer;
pure-logic decode map; CSR encoding fixed AND the ALU extended in this effort;
per-lane active masks explicitly out of scope, stubbed all-active.

> Terminology. "The decode unit" is the §4.2 decode stage: the instruction-word
> decode map, the pending-entry slot, and the backpressure bit that stalls
> fetch. "The instruction buffer" is the §4.2 per-warp FIFO between decode and
> the §4.3 issue stage — in RTL it is also the producer of `issue_cluster`'s
> two-deep head face, which is why the two land together. Fetch and the
> instruction BRAM are NOT in this effort.

---

## 1. Why this unit, and what it is worth

Every execution unit, the memory system, the tensor cluster, the scratchpad, the
copy engine and the issue→writeback spine are built. `project_status.md` names
the remaining sim-only SM logic exactly: **the front end and the control plane**
— fetch/decode + the instruction BRAM, and the host interface. This effort takes
the decode half.

Its immediate consumer already exists and is fully specified. `issue_cluster`
takes a per-warp, TWO-DEEP, REGISTERED head face (`hd0_valid_q`/`hd0_entry_q`,
`hd1_valid_q`/`hd1_entry_q`), returns a combinational `hd_pop`, and its D4
producer contract — *hd1 of a popping cycle must be hd0 of the next* — is
already asserted on every cycle of both issue-side TBs. Today that face is
TB-driven. This effort makes it real.

The second reason to build it now is the user's declared next effort: running
instructions end to end against an **artificial instruction stream injected
ahead of fetch and the instruction BRAM**. That stream has to enter the machine
somewhere, and the decode cluster's input face — the fetch→decode register — is
precisely that injection point. Shaping it deliberately here is most of what
that effort needs from this one.

## 2. The contract (pinned before any code)

Nothing below is a design choice; it is what the tree already says.

### 2.1 Output: `issue_pkg::ib_entry_t` (109 b)

`pc`, `unit`, `op`, `has_rd`, `rd`, `rs1`, `rs2`, `imm`, `predicted_taken`, and
fifteen pre-decoded class flags: `is_barrier`, `is_twait`, `is_cpwait`,
`is_tmembase`, `is_ebreak`, `is_invalid`, `is_ecall`, `shadow_setting`,
`is_tensor_writer`, `is_cpasync`, `is_cpshape`, `is_tmemrd`, `is_load`,
`is_store`, `is_shared`. `issue_pkg.sv` names each flag's decode source
inline; those comments are the specification and are to be implemented
literally.

Two entries have subtleties worth restating:

- **`rs2` carries TMMA's rd-field-as-source.** The §4.4 field mux is DECODE-side:
  for TMMA, `rs2 <= rd_field`, `has_rd = 0`. No third GPRF read port exists and
  the operand collector has no TMMA case.
- **`predicted_taken`** is decode's own bit (branch: `imm < 0`; JAL: 1; JALR: 0;
  everything else 0). The predicted TARGET is always `pc + imm`, so this bit
  reconstructs the whole §4.2 static prediction at ALU resolve.

`active_mask` is NOT in `ib_entry_t` — `issue_cluster` takes `mask_q` on its own
port. Decode never owns masks (see §7).

### 2.2 Input: the fetch→decode register

`fd_valid_q`, `fd_warp_q`, `fd_pc_q`, `fd_instr_q` — REGISTERED forward, the
sim's `FetchStage::current_output`. Backward: `busy_q`, REGISTERED, the sim's
`DecodeStage::current_busy()` — asserted when the pending slot holds an entry
the target buffer could not accept, and read by fetch as a full stall (§4.2
"Decode backpressure").

### 2.3 Redirect

`rdr_valid` / `rdr_warp`, COMBINATIONAL backward from the ALU's EX3 resolve (an
`issue_cluster` output today). In the same cycle it is asserted: the named
warp's buffer is flushed, and a pending decode entry belonging to that warp is
dropped. Per §4.8.4 point 2 this is what makes a speculatively fetched `EBREAK`
or `INVALID` in a branch shadow harmless — decode has **no fault role** and must
not gain one.

### 2.4 The golden map

`sim/src/decoder.cpp` is the reference decode map, and `gpu_architectural_spec.md`
§2 (ISA) / §4.2 / §4.8.3 is the authority behind it. Where they disagree the
spec wins and the disagreement is flagged to the user, not resolved in the RTL
(rule 1). The RTL decode map is to be bit-for-bit the sim's, illegal cases
included: reserved `funct7`, unknown CSR addresses, `SFU` `imm12[11:4] != 0`,
`SYSTEM` `imm12 ∉ {0,1}`, `JALR funct3 != 0`, `funct3 = 0x7` in custom-0 and
custom-2, everything but `funct3 = 0x2` in custom-3, and unrecognized opcodes.

## 3. Decode map: pure logic, not a control store (decided)

**Decision (user, 2026-08-17): pure combinational logic.** The reasoning, kept
here because it will be asked again at the instruction-BRAM bring-up:

1. **A control store can only replace the cheapest part of the cone.** The
   decode key is 9–13 bits (opcode[6:2], funct3, one or two funct7 bits) driving
   ~30 control bits — two LUT levels. Everything else stays in fabric either
   way: the six-way immediate mux (I/S/B/U/J plus the zero-extended `imm12` for
   TMEM rows and TWAIT/CPWAIT thresholds), the 5-bit shamt mask, register-field
   extraction with the TMMA field mux, and every legality check — each of which
   reads bits OUTSIDE the key. Widening the key to cover legality blows the ROM
   depth up; leaving legality in logic makes the ROM a hybrid whose lookup half
   saves almost nothing.
2. **The area arithmetic doesn't favor it.** Estimated whole-decoder cost is
   ~150–250 ALM of combinational logic. A ROM might remove 100–200 of them
   (≈0.5% of the 41,910-ALM device) at the cost of 2–4 M10K and — far more
   expensive — a NEW primitive class. An initialized ROM needs all four rule-2
   artifacts (behavioral model, `altsyncram`/`.mif` mapping, standalone fit
   assertion, documented power-up and read-during-write semantics), an image
   generator, and a check that the image matches the spec. That is the tree's
   highest-severity bug class bought for a rounding error of area.
3. **"Microcode" in the sequencing sense does not apply.** No instruction in
   this ISA expands to multiple µops; a control store here is a lookup table,
   not a sequencer. And the classic microcode virtue — patching decode after
   fabrication — is worthless on an FPGA.

If P45 (§6) ever measures the decoder as a surprising area or timing cost, the
ROM variant is a contained follow-up probe, not a re-plan. Recorded as a priced,
unspent lever.

## 4. Deliverables

### D1 — the missing unit-local `op` encodings (`dispatch_pkg` + spec §4.5)

`dispatch_pkg` fixes the ALU, MULTIPLY, DIVIDE and SFU `op` field maps. The
remaining four routing sets are unfixed and this is the bring-up that fixes
them, since decode is their sole producer. Proposed maps, chosen so each
consumer's unpack is a SLICE rather than logic:

- **LDST** (`LOAD`/`STORE`/`SHLD`/`SHST`) — `lsu_cluster` already wants
  `op_size_q[1:0]`, `op_signed_q`, `op_is_store_q`, `op_is_shared_q`:
  `op[1:0]` = size (`funct3[1:0]`: 00 byte / 01 half / 10 word),
  `op[2]` = unsigned (`funct3[2]`; 0 for stores and for the word-sized
  scratchpad ops), `op[3]` = is store, `op[4]` = is shared. Direct wires.
- **TENSOR** (`TMMA.LO`/`TMMA.HI`/`TMEMZ`/`TMEMLD`) — `op[1:0]` =
  `tensor_pkg::tensor_op_e` by value, `op[2]` = `tmma_hi`, so the
  `tensor_cmd_t` fields the scheduler assembles are slices. The
  `effective_row = (tmem_base + row) & 0xFFF` add stays where it already is
  (issue, off the per-warp TMEMBASE register); decode ships the RAW row in
  `imm[11:0]`, zero-extended.
- **COPY** (`CPASYNC`) — single member; `op = 0`.
- **SYSTEM** (`BARRIER`/`TWAIT`/`CPWAIT`/`TMEMBASE`/`ECALL`/`EBREAK`/`INVALID`)
  — a 3-bit class code in `op[2:0]` for trace/lockstep parity. All are
  issue-consumed except `ECALL`, and `opcol` already identifies `ECALL` as
  "the dispatched bundle whose unit is `UNIT_SYSTEM`", so no consumer reads
  this field today; it is pinned for observability and for the boundary-trace
  comparison against the sim.

Spec §4.5 gains the same four tables in the same changeset.

### D2 — `rtl/core/decode_unit.sv`

Flat `always_comb` decode of `fd_instr_q` into an `ib_entry_t`, plus:

- the **pending slot** `pend_q` (entry + target warp + valid) and its
  `busy_q` export;
- the push mux: the buffer write takes `pend_q` when valid, otherwise the
  freshly decoded entry — one registered edge from the fetch register to the
  buffer, exactly the sim's shape;
- the redirect drop: `rdr_valid && rdr_warp == pend_warp_q` clears the pending
  slot the same cycle.

No fault logic of any kind (§2.3).

### D3 — `rtl/core/instr_buffer.sv`

8 warps × depth 3 (the §4.2 default), **shift-style**: entries shift toward the
head on pop, so `hd0_*`/`hd1_*` come straight out of flops and the mux sits on
the WRITE side.

This is the load-bearing structural decision of the effort. The head face is
`_q`-named in `issue_cluster`'s port list because it must be registered, and a
pointer FIFO would put a 3:1 109-bit read mux directly in front of the
scheduler's ELIG cone — the cone whose timing campaign is open at −4.405 ns
(P43). A shift buffer puts that mux on the push path, where there is slack.
Cost is 8 × 3 × 109 = 2,616 entry flops plus per-slot write muxes.

Per-warp flush (from `rdr_*`) clears the valids. Pop is combinational-backward
and applied at the same edge; the D4 producer contract falls out of the shift
structure by construction, which is the point of choosing it.

### D4 — `rtl/core/decode_cluster.sv`

The composition: `decode_unit` + `instr_buffer`, exporting the fetch-side face
(the stream injection point), the `issue_cluster` head face, and the redirect
input. Wires only.

### D5 — the CSR fix (ALU extension)

`kernel_cc/include/gpu.h` reads `lane_id` (0xC01), `warp_id` (0xC00) and
`num_warps` (0xC02) via `csrr`, so real kernels hit this path; the sim decodes
them to `ExecUnit::ALU` with `has_rd`; **`alu_unit.sv` has no CSR path** and
`dispatch_pkg` has no code for one. Decode cannot fold the value into an
immediate because `lane_id` is lane-varying.

- **Encoding:** extend `ALU_CLS_SPECIAL`'s sub-op from the single `op[4]` bit to
  `op[6:4]` — `000` TMEMRD, `001` JOIN (both preserving today's `op[4]`
  meaning), `010` CSR — with the CSR id in `op[1:0]` (0 warp_id, 1 lane_id,
  2 num_warps). `alu_unit`'s `is_tmemrd`/`is_join` assigns widen accordingly.
- **Datapath (proposed, to be confirmed against the unit at implementation):**
  every CSR value is a CONSTANT vector — `lane_id` is the hardwired 0..31 lane
  index, `num_warps` is a localparam, `warp_id` is the bundle's own `warp` field
  broadcast — so the cheapest insertion is the EX3 writeback-data mux that
  already selects `tm_row` against `e2_res_q`: it becomes a three-way select
  whose third input is constant. That adds no EX1 result candidate and no term
  to the EX2 select network, which is where the unit's +0.113 ns of margin
  lives. Fallback if the fit disagrees: a `SEL_CSR` candidate at EX1.
- **Cost, stated up front:** this REOPENS the ALU's closed exploration window
  and owes a **P35 refit**. Its gate is unchanged — leaf ≥ 0 at 150 MHz — and
  the unit closed at +0.113, so the refit must not regress below zero. If it
  does, the fallback shape is tried before anything else is reconsidered.

`FENCE` needs no such work: decode maps it to ALU / ARITH / ADD with
`has_rd = 0` — an issue slot that does nothing, the shape `SETRPC` and `CPSHAPE`
already use — matching the sim.

### D6 — gates and collateral

- `.f` lists (`decode_unit.f`, `instr_buffer.f`, `decode_cluster.f`) + CMake
  registrations: `verilator --lint-only -Wall` and the yosys parse smoke for
  each top; smoke TBs built in BOTH X modes (`--x-assign 0` and
  `--x-assign unique`).
- **L1 directed suite** (test-author, adversarially from the spec, not from
  observed sim behavior): one arm per instruction format, every illegal arm in
  §2.4 above, the TMMA field mux, the three immediate special cases (TMEM row
  and TWAIT/CPWAIT thresholds zero-extended, shamt masked), the pending/busy
  backpressure path, redirect-drops-pending, redirect-flushes-buffer, and the
  D4 producer contract under sustained same-warp pops.
- **Randomized equivalence against `gpu_sim::Decoder`** — the gate a decoder
  deserves. Millions of random 32-bit words plus a directed corpus (every real
  benchmark's `.text`), comparing every `ib_entry_t` field against the C++
  golden map. Near-exhaustive over the legal space and essentially free to run.
  Divergences are triaged against the spec before either side is changed.
- **Timing-claims enumeration** for the test-author dispatch: decode is one
  registered edge fetch-register → buffer; `busy_q` is registered and read by
  fetch the following cycle; the redirect is same-cycle on both the buffer flush
  and the pending drop; a pop and a push in the same cycle both apply at that
  edge with the pop's shift ordered first.

### D7 — the fit probe

`rtl/synth/probes/decode_cluster/` + `synth_probe_decode_cluster.f`, **P45**, on
the remote worker per `quartus_synthesis_worker.md` (single-session poll/harvest
— the concurrent-ssh caveat recorded during the shrike campaign applies).
Expectations to be recorded before submission, so the harvest can falsify them:
0 M10K / 0 MLAB / 0 DSP, ~2.9 K flops, low-hundreds ALM, and slack comfortably
positive. Plus the **P35 ALU refit** (D5) and, if the user wants it, a **P44
recheck** with the real head-face producer replacing the TB flops — the face is
registered on both sides, so the expectation is neutrality, and confirming that
is cheap insurance for an open campaign.

### D8 — documentation (trigger table)

`gpu_architectural_spec.md` (§4.5 op tables, the CSR ALU class, and any §4.2
wording the RTL sharpens), `resources/rtl_arch.md` (three new files + the
cluster), `resources/project_status.md` (RTL Bring-Up Status row, the
Test-Yield Log entry — zero-yield included), `UNTESTED.md` (`SYNTH-PENDING`
until P45/P35 harvest, plus the exploration-window entry if the unit does not
settle in round 1).

## 5. Phasing

1. **P0 — encodings.** D1 alone: `dispatch_pkg` + spec §4.5. No RTL yet. Cheap
   to review and it fixes the interface every later phase depends on.
2. **P1 — decode + buffer.** D2, D3, D4, D6's mechanical gates. Lint, yosys,
   smoke both X modes.
3. **P2 — the equivalence gate.** The randomized/corpus comparison against
   `gpu_sim::Decoder`. Expected to be where any decode-map defect actually dies.
4. **P3 — the CSR fix.** D5, including the P35 refit submission.
5. **P4 — authored L1 + fit.** D6's directed suite, D7 submissions, D8 docs,
   harvest and closeout.

Test authoring is NOT deferred here. The settle-first rule exists for units in
active microarchitectural iteration; a decode map has one shape, its timing is
expected to close in round 1, and its L1 suite is not structure-coupled. If P45
comes back needing a reshape, the window rule re-engages and the authoring
already done is re-pinned rather than re-derived.

## 6. Risks and watch items

- **The head face vs. the open P43 campaign.** Mitigated by construction (§D3),
  but the composed recheck (D7) is what proves it.
- **The ALU refit regressing below zero** (§D5). Fallback shape pre-named.
- **A sim-vs-spec decode disagreement surfacing in P2.** Expected outcome is
  zero, but if one appears it is FLAGGED, not silently resolved — the sim is an
  implementation of the spec, not the spec.
- **Instruction-buffer depth.** 3 is the §4.2 default and the sim's; it is a
  parameter, and the composed front end may want to revisit it once fetch
  exists. Not a decision for this effort.

## 7. Explicitly out of scope

- **Fetch and the instruction BRAM.** Note for that effort: fetch needs its own
  small pre-decode (opcode + immediate sign) to compute the predicted next PC
  before decode has run, so the branch-target adder and prediction bit are
  duplicated there by design, not by accident.
- **Per-lane active masks and the reconvergence stack** (user decision). The
  end-to-end effort ties `mask_q` all-active and its artificial stream avoids
  divergent branches; the stack becomes its own bring-up. `is_ecall`,
  `shadow_setting` and the JOIN encoding are still decoded correctly here, so
  nothing about this deferral has to be undone later.
- **The panic controller** (`fl_flush` / `panic_issue_inhibit` stay provisional,
  D5-deferred in the shrike plan) and the host interface.

## 8. What the follow-on end-to-end effort will still need

Recorded here so the injection-face shaping in D4 is done against a known list,
not a guess: the decode-cluster input face driven by a stream generator; the
top-level composition of `decode_cluster` + `issue_cluster` +
`opcol_wb_cluster` + the four execution units + the LSU / scratchpad / tensor /
copy clusters; `mask_q` tied all-active; the panic and redirect faces resolved
or stubbed; and a GPRF preload path (or a stream prologue that writes the
registers it needs). Sizing that is the next planning session, not this one.
