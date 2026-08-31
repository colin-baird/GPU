# gamely-joining-jacana — global memory reach + the GBARRIER grid-sync primitive

**Scope:** the multi-SM machine's memory/synchronization model changes from
"segmented reach, launch-boundary-only sharing" to "global reach, epoch
visibility at a cross-SM barrier." Four user decisions are locked:

1. **Epoch-sliced golden.** perf_sim models the concurrent machine as per-SM
   slices run in *epoch rotation* (a slice runs until its SM is finished or
   parked-and-drained at the grid barrier); the RTL soc machine remains the
   concurrency/timing authority. perf_sim does not model cross-SM wait cycles.
2. **Encoding:** the grid barrier takes custom-2 `funct3 = 0x7` — the last free
   slot on `BARRIER`'s own opcode (0x5B). custom-2 is now fully allocated.
3. **One flavor, heavyweight:** GBARRIER always implies full memory drain
   before release and L1 invalidation on release. No sync-only variant.
4. **§4.9 rules lift to SM scope:** warp-uniform (partial mask panics),
   issue-consumed, retired warps drop out per SM, and a fully-retired SM drops
   out of the grid join. Deadlock is a program contract; no watchdog.

Full reach itself costs no local hardware: `FlatMemory` has no per-SM
restriction and `SocTopHarness` already serves every port from one backing
store. Reach is a spec amendment (plus F2-era mapping doc changes); the
placement/replication convention is demoted to a performance policy.

---

## 1. GBARRIER — normative semantics (the contract for spec, sim, and RTL)

- **Encoding.** Opcode custom-2 (`0b1011011`, 0x5B), `funct3 = 0x7`, I-type,
  canonical form `rd = x0, rs1 = x0, imm = 0`. No operands, no result, no
  architectural register effect. Mnemonic `GBARRIER`.
- **Uniformity.** Full-warp op under the residual uniformity contract:
  execution under a partial active mask panics (`PANIC_PARTIAL_MASK_OP`),
  exactly as `BARRIER`.
- **Issue-consumed.** Decodes to `target_unit = SYSTEM`; the warp scheduler
  retires it at issue (PC advances, no dispatch, no writeback slot) and parks
  the warp (issue outcome `AT_GBARRIER`).
- **SM-local ready.** An SM is *ready* when (a) every resident (active) warp
  has arrived at GBARRIER — or the SM has zero active warps (the drop-out) —
  **and** (b) the SM is drained: the §6.5 DONE drain predicate minus
  warp-inactivity (write buffer, MSHRs and the external memory interface idle;
  SMEM store path quiescent; copy engine quiescent with zero outstanding
  copies; tensor pipeline empty with zero outstanding tensor ops). All warps
  being parked means no new work issues, so in-flight work drains naturally.
- **Release.** When *every* SM is ready (or fully retired), the machine
  releases: each SM's arrived bits clear in one atomic step per SM, and each
  SM's L1 validity is cleared (the launch-path flash-invalidate, §6.8) before
  any released warp can issue a subsequent load. Cross-SM signaling is
  REGISTERED in both directions; release latency is an unspecified small
  constant number of cycles.
- **Visibility (the epoch model).** GBARRIER divides a launch into *epochs*.
  After release, every store issued by any SM in the preceding epoch is
  visible to every SM (drain put the bytes in external memory; the invalidate
  removes L1 staleness). §5.4's cross-SM rules now hold *per epoch*: same-epoch
  overlapping cross-SM writes are UNDEFINED except under the identical-values
  carve-out; a cross-SM read of a same-epoch write returns an unspecified
  value; reads of locations no SM writes in the current epoch are safe.
- **Deadlock.** Every SM must execute the same sequence of GBARRIERs or
  terminate. A mismatch (including one warp at `BARRIER` while its siblings
  park at `GBARRIER`) hangs; that is a program error surfaced as a timeout.
- **Panic.** A §4.8.1 panic on any SM halts the whole launch, including SMs
  parked at GBARRIER (existing all-SMs rule; no new mechanism).
- **Intrinsic.** `gpu_grid_sync()` in `kernel_cc/include/gpu.h`
  (`.insn i 0x5b, 0x7, x0, x0, 0` with a `"memory"` clobber).

## 2. Work packages

- **WP0 — spec + platform docs.** Amend `gpu_architectural_spec.md` over the
  surface inventoried in this plan's prep (reach: §6.8 topology + RTL note,
  §5.4 per-port qualifier, §10 exclusion row; barrier: §6.8 sync paragraph,
  §2.5 table + a GBARRIER subsection, a new §4.9.1, §5.4 cross-SM bullet
  rewritten as epochs, §6.5 drain contract cross-referenced). Rewrite
  `aws_f2_target.md`'s committed mapping: global reach through the hardened
  crossbar, placement/replication as performance policy, the splitter reorder
  buffer promoted to required-with-widening.
- **WP1 — sim.** The GBARRIER vertical slice (isa.h → types → decoder →
  functional model → warp scheduler timing → stats/trace → intrinsic → decode
  equivalence map), plus the epoch loop: `perf_sim_backend`'s slice loop
  becomes an epoch rotation over N persistent per-SM
  (FunctionalModel, TimingModel, Stats) states sharing one `FlatMemory`.
  Behavior-preserving at `num_sms = 1` (the full regression is the contract).
- **WP2 — RTL drain observable.** `lsu_mem_if` exports transport idle
  (`rd_iss_size_q == 0 && wr_q_size_q == 0`, plus faces quiet — the
  ingredients are computed and sunk today), threaded up to `sm_top`'s status
  plane. Purely additive; closes the gap documented at `lsu_l1.sv:631`.
- **WP3 — RTL GBARRIER.** Scheduler: second arrived plane + `AT_GBARRIER`
  outcome + external release permit (the `sm_store_path_quiescent_q` sideband
  chain as the port precedent). `sm_top`: the ready reduction (all-arrived ×
  drain predicates incl. WP2's) exported; release input driving the internal
  L1 flush. `soc_top`: a small sync node (AND over per-SM ready-or-retired,
  registered release broadcast) — `soc_top` stops being wires-only.
- **WP4 — gates + harness + closeout.** A `multi_sm_gbar` diff-gate kernel
  (SM 0 writes, grid-sync, all SMs read SM 0's output — impossible before),
  in `multi_sm.manifest` through `run_kernel_diff.sh`; harness observability;
  doc closeout per the trigger table; Vivado xcku5p refit of the 2-SM soc.

**Deferred, out of scope:** the F2 reorder buffer / port splitter, the address
interleave swizzle, the URAM shared L2 (slots in behind the same flat space
later), and any `NUM_SMS > 2` / `__stack_gwarp_blocks` regrowth.

## 3. Validation posture

Tier 1 is the verifier throughout: full ctest (`check`), the rtl_e2e
compliance + backend-diff gates, the `rtl_e2e_soc_self_check` /
`rtl_e2e_soc_diff` identities (which survive the epoch model by construction —
epoch-serialized slices equal the concurrent machine on final memory for the
same reason launch-serialized slices did). RTL exploration-window rules apply
to WP3: L0 + smoke TB now, substantial authoring deferred, `UNTESTED.md`
entries carried, Test-Yield Log appended. The xcku5p Vivado fit is
informational (rule 7).
