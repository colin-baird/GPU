# Plan: Warp Divergence — Active Mask, Reconvergence Stack, and the Assembly Instrumentation Pass

## STATUS (2026-07-18): all phases complete

Phases 0-6 below have all landed: ISA + functional model (Phase 1), timing-model
control path (Phase 2), memory-path + execution-unit mask correctness (Phase 3),
the instrumentation pass and `AddGpuKernel.cmake` build integration (Phase 4),
observability counters and the Group F reference-trace suite (Phase 5), and the
full documentation sweep plus the ragged-row gemv workload demo (Phase 6,
`tests/gemv_ragged_cc/`). The full regression suite and the uniform-invariance
A/B checks are green. Notable deviations from the plan as originally written
below:

- **SETRPC's encoding was pinned to B-type**, not decided ad hoc — this
  document's own Phase-0 risk note (item 2 under "Risks / open questions")
  anticipated the choice; the resolution (B-type, native GAS PC-relative
  fixups) is recorded there. Called out here because it is easy to assume
  I-type from the "custom-0, funct3 0x5/0x6" framing alone: GAS rejects
  shifted label-difference immediates for the forward references SETRPC
  needs, so I-type was never viable.
- **The reconvergence scheme was revised mid-flight (v3, "armed-rpc").** The
  original design in "ISA semantics" below (SYNC/DIV, SETRPC *pushes*) was
  found broken during Phase-4 pass validation on two ordinary CFG shapes: a
  compare chain sharing one reconvergence block (a skipped branch's SETRPC
  still hits that branch's JOIN, unbalancing pushes/pops) and a uniform loop
  (one SYNC pushed per iteration against a single exit JOIN, overflowing the
  stack). The armed-rpc replacement — SETRPC only *arms* a pending
  reconvergence PC, only a genuinely divergent branch pushes, JOIN drains by
  address match — fixes both and is what shipped; see the in-line revision
  note under "ISA semantics" and spec §2.6 for the actual semantics.
- **No timing-side mask/stack registers.** Phase 2 as scoped below called for
  `WarpState` to gain mask + stack registers and an extended `RedirectRequest`
  payload. The shipped design keeps the mask and stack entirely
  functional-model-owned (spec §2.6): the timing model consumes
  `TraceEvent.active_mask` / `DivergenceOutcome` / `div_next_pc` and reuses
  the existing unmodified `RedirectRequest{valid, warp_id, target_pc}` wire
  for both divergence redirects. Simpler than planned, and the
  single-in-order-pass argument for why the functional model can safely own
  this state is recorded in spec §2.6's "Design decision" paragraph.
- **`--prune-uniform` shipped ON by default, not behind a flag.** Item 7 under
  "The instrumentation pass" below says to "ship conservative instrument-all
  first; add `--prune-uniform` behind a flag with A/B evidence." That
  sentence is stale: pruning became load-bearing, not optional, once
  `matmul_shared_cc` (register-bound, built at `-O1`) was instrumented —
  instrument-all's uniform `switch(warp_id)` compare chain at `-O1` blows the
  B-type ±4094-byte SETRPC→JOIN span (6664 B observed), which pruning avoids
  entirely by proving the chain uniform and emitting zero SETRPC/JOIN. With a
  real in-tree kernel depending on it to build at all, pruning shipped
  default-on (`--prune-uniform`, disable with `--no-prune-uniform`) rather
  than behind an opt-in flag.
- **The uniform-branch taint analysis gained stack-slot tracking**, beyond
  what item 7 below sketched (a plain "sources: `csrr 0xC01` and loads"
  analysis). Treating every load as tainted is safe (it never wrongly prunes
  a divergent branch) but overly conservative: it made an ordinary uniform
  value that gcc merely spilled to and reloaded from its own stack slot look
  lane-varying purely because it round-tripped through a `lw`, leaving
  branches unpruned that a real hardware designer would expect pruned. The
  shipped analysis tracks per-offset `sp`-relative stack-slot taint (a
  store's source taint marks the slot; a load from that slot inherits it),
  so a uniform value survives a spill/reload round trip while a
  lane-varying reload (a per-lane spill at a different runtime address)
  still taints correctly. See
  `tools/divergence_pass.py`'s "Register taint analysis" section.

## Context

The hardware today executes one PC per warp with all 32 lanes in lockstep. Intra-warp
divergence is a Phase-1 exclusion (`gpu_architectural_spec.md:935`), and the burden lands on
the programming model: `kernel_cc_programming_model.md:98-106` contracts that every branch
condition be warp-uniform, `gpu_select` substitutes for predication, and idioms like the
LO/HI super-tile pairing exist *only* because a lone 16×16 `TMEMRD` would leave lanes 16–31
holding garbage (doc:178-184). The contract is unenforced — gcc freely emits branches the
programmer never wrote (short-circuit `&&`/`||`, loops) — so it is both painful and fragile.

The goal: **hardware divergence support** — a per-warp 32-bit active mask plus a fixed-depth
(parameterizable) reconvergence stack — so ordinary lane-varying `if`/`for` written in
kernel_cc *just works*, with reconvergence points placed automatically by a
**post-compilation pass over gcc's generated assembly** (compile with `-S`, instrument, then
assemble/link). No compiler fork, no LLVM plugin.

### Decisions locked with the user

- **Mechanism:** per-warp active mask + fixed-depth divergence stack in `WarpState`;
  depth is a top-level parameter (design principle #1).
- **Reconvergence:** explicit **SETRPC / JOIN** instructions implementing a stack-based
  immediate-post-dominator (IPDOM) scheme — *not* hardware min-PC/PC-equality scheduling.
  Min-PC was the fallback for a world with no compiler pass; since we are willing to own an
  asm pass, SETRPC/JOIN gives simpler hardware (plain push/pop, no swap-on-PC-pass
  machinery in fetch) and reconvergence exactly at the post-dominator.
- **Placement:** a Python pass (`tools/divergence_pass.py`) over the `-S` output builds a
  per-function CFG, computes IPDOMs, and inserts SETRPC before every conditional branch and
  JOIN at its IPDOM. It instruments **all** conditional branches (uniformity is unprovable
  at asm level); hardware makes the uniform case nearly free (see § ISA semantics).
- **Compiler:** stay on `riscv64-unknown-elf-gcc` 13.2. The pass is textual and
  compiler-agnostic, so a later switch to clang (`clang-18` has the riscv32 backend +
  integrated assembler) stays a free option. A real LLVM IR pass (`-fpass-plugin`) is
  explicitly rejected for now: IR-inserted join markers do not reliably survive the stock
  RISC-V backend's block placement/tail duplication, and the verifier we'd need is 80% of
  the asm pass anyway.
- **Residual uniformity contracts** (documented + runtime-asserted, not silently UB):
  non-uniform indirect jumps (JALR with lane-varying targets), tensor ops
  (TMMA/TMEMZ/TMEMLD/TWAIT), BARRIER, and ECALL/EBREAK all require a **full** active mask.
  `-fno-jump-tables` is added to kernel builds so a `switch` on lane-varying data cannot
  become an indirect jump.

## Confirmed ground-truth constraints (load-bearing)

Surveyed in depth (three parallel read-only sweeps, 2026-07-18); all anchors verified.

**Control flow is warp-scalar everywhere:**
- One PC + one active bit per warp: `Reg<uint32_t> pc_`, `Reg<bool> active_` in
  `sim/include/gpu_sim/timing/warp_state.h:28-38`; **fetch is the sole PC writer** — keep
  fetch the sole writer of mask + stack too (single-writer discipline).
- Branches resolve on **lane 0 only**; other lanes' comparisons are computed and discarded
  (`sim/src/functional/functional_model.cpp:136-160`). The taken-mask is nearly free.
- `RedirectRequest{valid, warp_id, target_pc}` (`execution_unit.h:193-205`) carries a single
  target; ALU is the sole resolver (`alu_unit.cpp:104-129`); redirect is a COMBINATIONAL
  backward `Wire<>`; fetch applies it + flushes the warp's whole instruction buffer
  (`fetch_stage.cpp:167-214`). Branch-shadow tracker is per-warp whole-warp
  (`branch_shadow_tracker.h:48-78`).
- Scoreboard is per-warp-per-register (`scoreboard.h:13-25`) — **stays that way**: the stack
  serializes paths, so per-warp granularity remains conservative and correct. No per-lane
  scoreboard.

**All-lanes-active is baked into the memory path and one execution unit:**
- Coalescer seeds its residual mask `0xFFFFFFFFu` (`coalescing_unit.cpp:41,118`) — masked
  lanes carry garbage addresses ⇒ spurious line requests + MSHR allocations. MSHR
  `lane_mask` (`mshr.h:32`) and the gather buffer inherit whatever the coalescer seeds, so
  fixing the seed propagates automatically (`cache.cpp:163,373,534`).
- **Divergent loads hang the warp**: gather-buffer completion is `filled_count == WARP_SIZE`
  (`load_gather_buffer.cpp:189,244`; mirror at `timing_model.cpp:1190`). Must become
  popcount(active mask), latched at buffer-claim time.
- Shared-memory `bank_conflict_degree` seeds `remaining = 0xFFFFFFFFu`
  (`shared_memory_unit.cpp:24,40,55`) — phantom conflicts inflate `bram_latency + degree`.
- Divide latency = max iterations over **all 32** lanes incl. stale ones
  (`divide_unit.cpp:35-61`; spec:314). Multiply and TLOOKUP are fixed-latency — no change.
- Stores are data-free in the timing model (no lane mask, no store data —
  `coalescing_unit.cpp:156-162`, `cache.cpp:682-690`); they inherit correctness from the
  coalescer seed. No new store plumbing.
- Writeback is unmasked full-warp: `WritebackEntry.values[32]` with no lane mask
  (`execution_unit.h:178`); spec §4.7 "all 32 banks written simultaneously". Two paths of
  one branch writing the same register would clobber each other's lanes — result buffers
  and the GPRF write port need lane enables.
- `TraceEvent` has **no active-mask field** (`trace_event.h:33-81`) — the prerequisite; it
  is how the mask travels from the functional model into every timing unit.

**Warp-scoped machinery that must stay uniform-only:**
- Tensor ops read GPR operands from lane 0 only (spec:52-55; `functional_model.cpp:198-253`);
  outstanding counters are per-warp (`scoreboard.h:61-72`, `warp_scheduler.cpp:561-566`);
  TWAIT/TMEMRD interlocks key on warp id (`warp_scheduler.cpp:78-80,237-245`). Exception:
  **TMEMRD is genuinely per-lane** (`functional_model.cpp:245-249`) — masked TMEMRD is a
  *feature* (dissolves the LO/HI super-tile forcing).
- BARRIER arrival/release counts whole warps (`warp_scheduler.cpp:144-167,427-446`);
  partial-mask arrival is a deadlock machine.
- ECALL deactivates the whole warp (`functional_model.cpp:316-318`).

**Toolchain facts (verified on this machine):**
- Build is one custom command: `gcc <flags> -T ld -o elf crt0.S sources`
  (`AddGpuKernel.cmake:68-73`) — trivially split into `-S` → pass → assemble/link.
- gcc `-O2` output for `gemv_kernel.c`: 733 lines, 9 conditional branches, 18 labels,
  **zero calls** (everything inlines), and **one `jr a5` jump table** for the
  `switch(gpu_warp_id())` dispatch — so `-fno-jump-tables` is required *today* for a static
  CFG (cost: an 8-way compare chain, once per kernel — negligible).
- gcc `-O2` **duplicates epilogues** (multiple `ret` sites per function) — a divergent
  branch whose IPDOM is the virtual exit has no real reconvergence instruction. The pass
  must **unify rets** (rewrite `ret` → `j .Lret_unified`, place `JOIN; ret` there);
  otherwise a partial-mask path reaches crt0's ECALL and trips the assert.
- Free encoding space: OP_TENSOR (0x0b) funct3 0x5–0x7 reserved (`decoder.cpp:314-317`);
  `isa.h:22-25` holds the opcode constants; encodings are duplicated in
  `tests/common/tensor_isa_macros.inc` and `kernel_cc/include/gpu.h` (two sources of truth
  to keep in sync — known seam).
- Hand-written `.S` kernels bypass the pass; all are uniform today (e.g.
  `matmul_kernel.S:27,59` "divergence-free"). New divergent hand-asm uses macros.

## ISA semantics — SETRPC / JOIN and the divergence stack

> **Revision (v3, during implementation):** the original SYNC/DIV scheme in this section was
> found broken during Phase-4 pass validation — on compare chains sharing one reconvergence
> block, a path that skips another branch's SETRPC still executes that branch's JOIN
> (unbalanced pops), and a uniform loop pushes one SYNC per iteration against a single JOIN
> at exit (leak → overflow). Replaced by the **armed-rpc** scheme below: SETRPC arms a
> register instead of pushing; only *divergent* branches push; JOIN acts only on entries
> tagged with its own address. Uniform branches never touch the stack — exact uniform
> invariance and zero stack traffic on uniform code.

Per-warp state: `active_mask` (32b, reset all-ones); `armed_rpc` {valid, addr}; stack of
`DIVERGENCE_STACK_DEPTH` entries `{rpc, other_pc, other_mask, restore_mask}` (default depth
**32** — a ragged loop can park up to 31 disjoint lane groups; each live entry with
`other_mask ≠ 0` parks ≥1 lane disjoint from the active set, bounding live entries).

- **`SETRPC rpc`** — push `{SYNC, mask=active_mask, pc=rpc}`. Emitted immediately before
  every instrumented conditional branch. Encoding **locked by the Phase-0 spike**: **B-type**
  in OP_TENSOR funct3 0x5, rs1=rs2=x0, B-imm = byte offset to rpc (±4 KB, assembler-native
  pc-relative fixups — GAS rejects shifted label-difference immediates for forward refs, so
  I-type was abandoned; the decoder already extracts B-imm for branches). ±4 KB bounds the
  SETRPC→join *span* (intra-function, forward), not kernel size; the pass errors if exceeded.
- **`SETRPC`** — arms `armed_rpc = pc + sext(B_imm)`. No stack push, never redirects. The
  arm is consumed by the immediately-following conditional branch; any other instruction
  clears it (the pass guarantees adjacency).
- **Conditional branch** (unchanged encodings) — evaluated **per-lane**. Let
  `taken ⊂ active_mask`. If `taken == 0` or `taken == active_mask`: uniform — exactly
  today's behavior, no stack or mask effect. Else (divergent; panic if not armed): push
  `{rpc=armed_rpc, other_pc=branch_target, other_mask=taken, restore_mask=active_mask}`,
  set `active_mask &= ~taken`, continue at fall-through (not-taken side first).
- **`JOIN`** (I-type, OP_TENSOR funct3 0x6, no operands; placed at the IPDOM) — drain loop
  keyed on its own address A: while stack nonempty and `TOS.rpc == A`: if
  `TOS.other_mask ≠ 0` → **switch**: redirect to `other_pc` with `active_mask=other_mask`,
  clear `other_mask` in place (entry stays; the switched-to path re-executes this JOIN);
  else → **merge**: `active_mask ← restore_mask`, pop, continue draining (a loop that
  diverged in several iterations stacks several same-rpc entries). Stack empty or
  `TOS.rpc ≠ A` → **no-op** (a path that skipped another branch's SETRPC passes harmlessly
  through that branch's JOIN; empty-stack JOIN is not an error).
- **Nesting cost: 1 entry per *divergent* region only.** Uniform branches are free. Default
  `DIVERGENCE_STACK_DEPTH = 32`; overflow = simulator panic (EBREAK-style), *and* the pass
  statically checks worst-case nesting against the configured depth.
- **Timing-model home:** SETRPC/JOIN issue to the ALU (the branch-resolver home) and ride an
  **extended `RedirectRequest`** `{kind: REDIRECT|PUSH_SYNC|JOIN_SWITCH|JOIN_MERGE,
  warp_id, target_pc, mask}` on the existing COMBINATIONAL backward wire; **fetch remains
  the sole writer** of PC, mask, and stack. JOIN sets `branch_in_flight` at issue (it can
  redirect); SETRPC does not redirect (no flush). In-order ALU + one-branch-in-flight per
  warp preserves stack push/pop ordering.
- **Runtime asserts (functional model), all loud failures:** partial-mask tensor op /
  BARRIER / ECALL / EBREAK; per-lane JALR target divergence (compute all lanes' targets,
  panic on mismatch — catches the banned multi-way split); stack overflow/underflow;
  JOIN executed with an empty stack.

## The instrumentation pass — `tools/divergence_pass.py`

~400–700 lines of Python, in the repo's existing tooling idiom (pure stdlib; CTest-registered
snapshot + verifier like `lint_timing_naming.py` / `test_signal_diagram.py`).

1. Parse the `.s`: functions, labels, control transfers → basic blocks → per-function CFG.
   Opaque non-control lines (incl. `.insn` tensor ops) pass through untouched.
2. **Ret unification** per function (see ground truths).
3. IPDOM via standard post-dominator computation on the CFG + virtual exit.
4. Insert `SETRPC .Ldiv_join_k` before each conditional branch; `JOIN` at label
   `.Ldiv_join_k` placed at the IPDOM. Emitted as raw `.insn` lines (same idiom as every
   tensor op — no assembler support needed; assembler recomputes all offsets, so no fixups).
5. Static checks (hard errors): indirect jump other than `ret`/unified-JALR (jump table —
   should be impossible under `-fno-jump-tables`), `tail` cross-function jumps, worst-case
   SETRPC nesting > configured depth, SETRPC offset out of ±8 KB.
6. Verifier mode (CTest): every conditional branch is preceded by SETRPC; SETRPC/JOIN
   balanced along all CFG paths; snapshot test of instrumented output for the two example
   kernels (catches gcc asm-dialect drift on toolchain bumps).
7. Forward taint analysis (sources: `csrr 0xC01` and loads, refined during implementation
   with per-slot stack-reload tracking — see STATUS above) to prove branches uniform and
   skip instrumenting them — gemv's 9 branches are all uniform loop bounds, so this
   recovers ~zero overhead for uniform kernels. Shipped as `--prune-uniform`, **on by
   default** — see STATUS above for why "ship instrument-all first, add pruning behind a
   flag" (this bullet's original wording) did not survive contact with the `-O1`
   matmul_shared build.

**Build integration** (`AddGpuKernel.cmake`): split the single command into
(a) `gcc -S` per C source → `.s`, (b) `divergence_pass.py in.s -o out.s --max-depth N`,
(c) `gcc <flags> -T ld -o elf crt0.S out1.s out2.s…`. Add `-fno-jump-tables
-fno-optimize-sibling-calls` to `_flags`. `crt0.S` is uniform by construction
(`crt0.S:12-15`) and stays uninstrumented. Add `DIVERGE`(=SETRPC)/`JOIN` macros to
`tensor_isa_macros.inc` for hand-written divergent `.S` kernels.

## Phased implementation plan

Hard invariant threaded through every phase — **uniform-invariance**: with a full mask and
no SETRPC/JOIN in the binary, every existing kernel, reference trace, benchmark, and stat is
**bit-identical** to today. The regression suite + `bench_compare.py` (delta = 0, not
"small") are the contract gates for Phases 1–3.

**Phase 0 — Encoding + semantics spike (throwaway).** Hand-write a tiny divergent `.S`
kernel (lane-varying `if/else` via explicit `.insn` SETRPC/JOIN), assemble it, confirm GAS
accepts the `(label − .) >> 2` imm expression, and walk the stack semantics on paper against
it (incl. nested + loop-exit cases). Output: locked encodings (opcode/funct3/imm scaling)
and the SYNC/DIV micro-semantics table that Phase 1 implements.

**Phase 1 — ISA + functional model.** `isa.h` constants; decoder cases (OP_TENSOR funct3
0x5/0x6); `InstructionType::SETRPC/JOIN`; `tensor_isa_macros.inc` macros; `gpu.h` intrinsics
(for completeness/hand use). Functional model: per-warp `active_mask` + stack; per-lane
branch evaluation → taken-mask; masked GPRF writeback (`functional_model.cpp:354-359` gains
a lane guard); masked memory/TLOOKUP lane loops; `TraceEvent.active_mask`; all runtime
asserts. Done when hand-instrumented divergent kernels (if/else, early-return guard,
lane-varying loop trip count, 2-deep nesting) produce correct results functionally and every
existing functional test is untouched.

**Phase 2 — Timing model core.** `WarpState` gains mask + stack regs; extended
`RedirectRequest`; ALU computes taken-mask and resolves SETRPC/JOIN; fetch applies
push/redirect/merge (sole writer); `ResultBuffer`/`WritebackEntry` gain a lane mask and the
writeback arbiter drives per-lane enables. Branch-shadow tracker unchanged (whole-warp hold
during resolution stays conservative-correct). Done when Phase-1 kernels run in the timing
backend with plausible cycle counts and the full regression + reference-trace suite is
bit-identical on uniform workloads.

**Phase 3 — Memory-path + execution-unit mask correctness.** Coalescer residual seed ←
active mask (`coalescing_unit.cpp:41,118`); gather-buffer completion ← popcount latched at
claim (`load_gather_buffer.cpp:112-131,189,244` + `timing_model.cpp:1190`); shared-mem
conflict seed (`shared_memory_unit.cpp:24,40,55`); divide masked max
(`divide_unit.cpp:35-61`); mask-aware stats in the same change (`stats.cpp:87-136,229-262`
— histogram arrays stay `[WARP_SIZE]`-sized). Done when a divergent load/SHLD/divide
kernel retires with correct timing and uniform A/B deltas are still zero.

**Phase 4 — The pass + build integration.** `tools/divergence_pass.py` (CFG, ret
unification, IPDOM, insertion, static checks, verifier); `AddGpuKernel.cmake` three-stage
split + new flags; CTest registration (verifier + snapshot); DIVERGE/JOIN macros. Done when
`gemv_cc`/`matmul_shared_cc` build through the pass, pass their parity benches, and a new
C kernel with a lane-varying `if` runs correctly end-to-end with **zero** gpu.h changes.

**Phase 5 — Observability + reference traces.** New `WarpTraceState`/stall reason
(divergence serialization), active-lane-occupancy counter, trace events for
push/switch/merge. New hand-calculated reference-trace group (Group F or next free letter):
divergent branch push/switch/merge cycle-by-cycle, nested case, divergent-load gather
completion; annotate Group B (`timing_reference_traces.md:353+`) as the uniform-only
baseline (its scenarios remain valid — uniform branches behave identically).

**Phase 6 — Documentation + workload validation.** Full doc sweep (table below). Port one
real divergent workload (e.g. a ragged-row gemv where `rows` is not a multiple of 32 — the
guard idiom the current model forbids) as the demonstrating example. A/B the uniform
benchmark suite one final time; run the `doc-alignment-audit` skill (after-update mode)
before the final commit. Tests land with each phase (this is a feature, not a refactor —
if the multi-agent workflow is used, the test-author round applies per phase).

## Verification

- **New synthetic kernels** (`tests/synthetic/`): divergent if/else, early-return guard,
  lane-varying loop trip counts, nested 2–3 deep, divergent load + divide, masked TMEMRD
  (lanes 0–15 only), stack-overflow rejection (build-time) and panic (runtime, via hand asm).
- **Uniform-invariance:** full regression + `test_reference_traces` bit-identical after
  Phases 1–3; `python3 tools/bench_compare.py --baseline <pre-branch ref>` shows zero delta
  (clear `tools/.bench_history.db` first when the tree is dirty — known phantom-delta trap).
- **Instrumented-uniform overhead:** A/B instrumented vs uninstrumented gemv_cc /
  matmul_shared_cc; expected ≪1% (2 extra instrs per branch region; both kernels'
  branches are uniform loop bounds). This measures the price of instrument-all and decides
  whether the taint-pruning flag is worth building.
- **Ragged-row gemv** as the end-to-end payoff demo: correct results with `rows % 32 ≠ 0`,
  something today's model cannot express without host-side padding.

## Documentation updates (per CLAUDE.md trigger table)

| Doc | Action |
|-----|--------|
| `resources/gpu_architectural_spec.md` | **MODIFY** — new §: active mask, divergence stack, SETRPC/JOIN semantics, uniform-only ops contract. In-place edits: §4.2 branch handling (per-lane resolution, extended redirect), §3:314 divide (max over *active* lanes), §5.2:480 coalescer seed, §5.2.1:486-516 gather completion (popcount), §5.5:726 bank-conflict seed, §4.7:354 writeback (per-lane enables), §10:935 remove the Phase-1 exclusion row, EBREAK/ECALL uniformity, ISA table + encodings. |
| `resources/kernel_cc_programming_model.md` | **MODIFY (major)** — rewrite the uniformity contract §98-106: lane-varying `if`/`for` now supported; residual contracts (uniform indirect jumps/function pointers, tensor/BARRIER/exit under full mask, depth budget, out-of-line calls in divergent regions); `gpu_select` repositioned as an optimization; pass behavior + flags; masked-TMEMRD replacing the LO/HI forcing where applicable. |
| `resources/timing_reference_traces.md` | **MODIFY** — new divergence trace group; note on Group B remaining the uniform baseline. |
| `resources/trace_and_perf_counters.md` | **MODIFY** — new `WarpTraceState`/stall reason, divergence trace events, new `Stats` fields. |
| `resources/perf_sim_arch.md` | **MODIFY** — any new sim source files (e.g. `divergence_stack.h`), changed responsibilities (ALU, fetch, warp_state, coalescer, gather buffer). |
| `.claude/CLAUDE.md` / `AGENTS.md` | **MODIFY** — architecture summary ("no divergence handling" → describe mask/stack; also fix the already-stale "cross-warp barriers out of scope" line — BARRIER is implemented); Project Structure (`tools/divergence_pass.py`); Key References if a new doc is created. |
| `README.md` | **MODIFY** — feature list + kernel_cc quick-start note (divergence now supported; flags). |
| `resources/onboarding.md` | **MODIFY** — behavioral-reference test list (new divergence tests), kernel-authoring workflow (the pass runs automatically). |
| `UNTESTED.md` | **MODIFY (conditional)** — only if any phase lands without its targeted tests. |

## Risks / open questions

1. **Encoding placement (LOW, decide in Phase 0).** SETRPC/JOIN in OP_TENSOR funct3 0x5/0x6
   is pragmatic (slots free, decoder pattern exists) but semantically odd — they are
   control-flow, not tensor ops. Alternative: burn funct3 slots in custom-2/3. Either works;
   pick in Phase 0 and record in the spec's encoding table.
2. **SETRPC ±4 KB span reach (LOW).** B-type imm bounds the SETRPC→join span, not kernel
   size; spans are intra-function and forward, so 4 KB is generous. The pass hard-errors on
   out-of-range, so this fails loudly. (Resolved by Phase-0 spike: B-type with native GAS
   fixups; I-type label-expression immediates don't assemble for forward references.)
3. **JOIN-in-ALU timing interplay (MEDIUM).** JOIN redirects like a branch but also mutates
   mask+stack; interaction with the once-per-branch dedup (`alu_unit.cpp:86-104`) and
   writeback-stall repeat-evaluation needs care. Phase-2 reference traces are written
   *before* implementation (clean-room discipline) to pin the intended cycle behavior.
4. **gcc asm-dialect drift (MEDIUM, chronic).** The pass parses gcc 13.2 output. Snapshot
   tests + the verifier turn drift into visible CTest failures; parity benches catch
   anything functional. Compiler-agnostic parsing keeps the clang exit open.
5. **Out-of-line calls in divergent regions (MEDIUM).** Per-function instrumentation is
   self-balanced across calls, but callee nesting adds unknowable depth at the call site.
   Today everything inlines (verified: zero calls in gemv `-O2`). The pass warns on any
   `call` reachable from a divergent region; document "keep functions `always_inline`" as
   part of the residual contract.
6. **Latency-hiding regression on divergent workloads (EXPECTED, by design).** A diverged
   warp serializes its paths and hides less memory latency. Not a defect — but the new
   occupancy/serialization counters must exist (Phase 5) so it is *visible*, and the
   spec/kernel_cc doc should state the performance model plainly.
7. **TWAIT/TMEMRD across divergent regions (LOW, semantic).** Counters are warp-scoped and
   stay correct mechanically; a program issuing TMMA on one path and TWAIT on the other is
   nonsense we cannot detect cheaply. The full-mask assert on tensor ops makes the dangerous
   cases loud; document the rest.
8. **Two encoding sources of truth (LOW, pre-existing).** SETRPC/JOIN must land in
   `tensor_isa_macros.inc` *and* `gpu.h` in the same commit, like every tensor op.

## Critical files

- **Read/respect:** `warp_state.h:28-38`, `fetch_stage.cpp:40-48,104,167-214`,
  `alu_unit.cpp:86-188`, `execution_unit.h:178,193-205`, `branch_shadow_tracker.h:48-78`,
  `scoreboard.h:13-25,61-72`, `functional_model.cpp:104-359`, `decoder.cpp:253-320`,
  `isa.h:22-44`, `warp_scheduler.cpp:78-80,144-167,237-245,427-461,561-566`,
  `coalescing_unit.cpp:21-50,118,156-162`, `load_gather_buffer.cpp:50-131,189,244`,
  `shared_memory_unit.cpp:8-71,199-213`, `divide_unit.cpp:35-61`, `cache.cpp:163,190-294,
  373,534`, `timing_model.cpp:1190`, `trace_event.h:33-81`, `stats.cpp:87-136,229-262`,
  `AddGpuKernel.cmake`, `crt0.S`, `tensor_isa_macros.inc`, `gpu.h`.
- **Modify:** all of the above per phase; plus `stats.h`, `writeback_arbiter.cpp`,
  `config.h` (`DIVERGENCE_STACK_DEPTH`), `tests/synthetic/CMakeLists.txt`, docs per table.
- **Create:** `tools/divergence_pass.py`, `sim/include/gpu_sim/timing/divergence_stack.h`
  (or fold into `warp_state.h`), new synthetic divergent kernels + benches, new
  reference-trace group, Phase-0 spike kernel (throwaway).
