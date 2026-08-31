# Plan: F2 Host Interface + HBM Memory Path — the RTL bring-up to a live AWS demo

## STATUS (2026-08-31): Tracks A and B built and smoke-verified; C partially built; D/E/F remain

- **Track A LANDED** (commit `8f46c65`): `avl_axi3_bridge` with the full 450 MHz CDC
  (`prim_ram_sdp_dc` + `sync_2ff` + `fifo_async` landed with it), spec §5.6.2 authored, the AXI3
  slave BFM with the A-I1/A-I2 monitors, and the two-clock smoke — all contract points in, both X
  modes green. A3 (the Vivado probe) is SYNTH-PENDING.
- **Track B LANDED** (this change): B1 `soc_csr` (the §6.1.1 map, launch FSM with the GPR-zero
  preload sweep, the hardware §6.5 join, first-fault latch, quiesce-gated reset — the whole B3
  relaunch story folded in), B2 `load_bridge`. B3's host-HBM port mux is deferred to Track C1's
  vendor wrapper (locally the bench writes the shared store directly). One export gap found:
  PANIC_PC unavailable for issue-side faults (`UNTESTED.md`).
- **Track C**: the slice-map CSRs and the bridge's remap arm are built (identity default);
  behavioral coverage of the remap shape is owed.
- **Track F**: F1 (BFM) and F2 (`cl_core` + the host-faithful bench) built; F3 is DONE through
  its top rung — the `tb/cl_core/` lifecycle chain runs FIVE launches on one powered-up instance
  (relaunch, GPR-zero witness, panic + recovery), and the DRESS REHEARSAL ran: all three flagship
  GPT-2 synthetic chains (18 / 165 / 271 launches) bit-exact through one instance over the
  CSR/load surface via `--rtl-cl`. Still owed: F4's settle-phase collateral, F5 fits, the
  real-weights chains as explicit long runs.
- **E1's local twin LANDED**: `rtl/harness/cl_core/` (`ClCoreHarness`, the persistent multi-launch
  host driver at the NUM_SMS=1 elaboration) + `tests/common/cl_launch_runner.h` + the flagships'
  `--rtl-cl` mode. The rehearsal found a second machine defect no status check could see:
  `sfu_unit`'s descriptor file was cleared by `CTRL.RESET` against §6.6's persistence clause
  (caught by the stage goldens alone). **RESOLVED by user ruling 2026-08-31**: the descriptor
  file is now a reset-less `prim_ram_mlab` (async read for the face, power-up-zero = the RAW
  decode), the whole §2.3.3 image survives reset as §6.6 states, and the CL runner loads it once
  per machine — every later SFU-using chain launch is a persistence witness. SYNTH-PENDING on
  the owed P40/P42 refits (mlab gates 0 → 9).
- **B3 BUILT** (the last unbuilt piece of our own RTL): the §6.7 HBM data window — `load_router`
  (two-window dma_pcis demux at bit 36), `host_data_bridge` (AXI4-512 ↔ AXI3-256 with the burst
  chopper and admission-screened SLVERR discard), `hbm_port_mux` (drain-driven owner mux on
  SM 0 channel 0's port; §6.7's exclusive-access rule enforced at admission). The round-trip
  smoke stages data in and extracts results through the window; the BFM's `muxed_port` monitor
  stands guard on the one-ID-in-flight property. Three review-caught arbitration/CDC defects
  fixed pre-commit (Test-Yield Log). Windows OPEN, Vivado probes SYNTH-PENDING.
- **F5 SEVEN OF EIGHT HARVESTED 2026-08-31** (xcku5p, every pre-registered assertion green on
  first submission, zero inference surprises): **the §A3 verdict is in — `avl_axi3_bridge`
  closes the fast domain at +0.476 ns against the 450 MHz HBM period** (remap arm, 0/3,266
  endpoints), and `host_data_bridge`'s burst chopper closes IN the 450 MHz domain at +0.398 —
  A-I6 made physical on the deployment fabric generation. `prim_ram_sdp_dc` maps to LUTRAM by
  attribute; soc_csr/load_bridge/load_router/hbm_port_mux census-clean (the mux is 5 FFs exact).
  **The composed `cl_core` two-clock fit is HARVESTED — F5 is COMPLETE, 8/8**: the whole F2
  custom logic routes as one netlist on the stand-in part (188,712 LUT = 87.0 % of the xcku5p,
  0 unrouted; the ~95 % pre-registered risk resolved clean), the differential census exact
  (bram 294 / dsp 564 = the soc_top round — the F2 apparatus adds zero block storage and zero
  DSP, +7,483 LUT under the unit probes' standalone sum), `axi_clk` −0.034 over 10 endpoints at
  87 % device pressure, and the slow domain's −0.683 led entirely by known SM memory-path
  families under placement spread — no F2 logic in the 5,000-path worst set. 250 MHz on the
  6×-larger VU47P is D2's SLR-pblock floorplanning question.
- **Next**: Track D (vendor CL wrapper, HDK flow) — the wrapper now reduces to the shell, the
  HBM IP + MMCM, and stock width-conversion into the data window.

## Goal

Take the multi-SM machine (`soc_top`: 8 `sm_top` instances, per-SM `mem_port_splitter`s, the
GBARRIER sync node — all built and validated) the rest of the way to a **working GPT-2 batched
decode demo on an AWS F2 instance**: real weights in HBM, host feeding prompts over PCIe, tokens
coming back, every stage verifiable against the simulator's stage goldens.

Two seams are missing, and a third is forced by hardware reality:

1. **The memory path**: per-channel Avalon→AXI3 protocol adapters with 250↔450 MHz CDC, below the
   splitters, into the VU47P's 32 hardened HBM pseudo-channel ports.
2. **The host control plane**: a CSR block (launch, status, panic readout) and a fast image-load
   path, plus host access to HBM for data and results.
3. **The relaunch story**: every current launch path gets a *fresh Verilated instance* per launch.
   On silicon there is no fresh instance — x7–x31 zero-init is block-RAM power-up state, `CTRL.RESET`
   does not exist in RTL, and the harnesses reject a second launch by contract. A GPT-2 demo is a
   chain of hundreds of launches on one powered-up FPGA, so multi-launch-per-power-up is a hard
   deliverable, not a nicety.

Everything the local tree can verify is verified **before the first paid AWS hour**: the plan's
posture is that an F2 hour is spent only on what physically cannot be checked in Verilator or on
the Vivado worker.

## Decisions taken at plan opening (user calls, 2026-08-31)

- **Full 450 MHz CDC now.** The adapters run the HBM AXI ports at 450 MHz behind per-channel async
  FIFOs from day one; the 250 MHz no-CDC variant is not built. (The ~0.55× no-CDC derate in
  `resources/aws_f2_target.md` is what this buys back.)
- **Image load = dma_pcis write window.** A carved address window on the shell's 512-bit `dma_pcis`
  decode converts host DMA bursts into the broadcast `im_*`/`tl_*` load faces. §6.7's
  DMA-from-external-memory engine is **not built for F2** (it was a DE-10 concept; in the soc it
  would need its own memory port or a mux into an SM's port). §6.7 is revised accordingly at
  implementation time.
- **Demo = GPT-2 batched decode.** Prefill + batched ×16 lockstep decode on 8 SMs, host-driven.
  Sizes the host-software track at its largest.
- **Validation = Verilator-full + one HDK sim smoke.** All new RTL of ours gets the usual local
  ladder against our own AXI BFMs; a single XSIM co-simulation smoke checks the CL top's shell
  wiring before the first AFI build. No full-demo co-sim.

## Target composition (the machine at the end)

```
AWS F2 shell (250 MHz clk_main_a0)
 ├─ ocl AXI4-Lite ────────► soc_csr        (CSR block: launch FSM, status join, panic, geometry)
 ├─ dma_pcis AXI4 512b ──► address decode
 │        ├─ HBM data window (16 GB) ──► host port mux ──► one HBM port (global reach via crossbar)
 │        └─ image-load window ───────► load_bridge (im_*/tl_* broadcast faces, burst-rate)
 └─ (sda/bar1/pcim: tied off / minimal)

 soc_top (unchanged inside)
   8 × sm_top ── 8 × mem_port_splitter ── 32 × avl_axi3_bridge ── HBM IP (32 AXI3 ports @450 MHz)
                                              │ (Avalon 250 MHz side: RAW hold, address extension)
                                              │ (CDC: cmd/wdata FIFO ►, rdata/bresp FIFO ◄)
                                              └ wr_complete ◄ BRESP
```

`sm_top` and `mem_port_splitter` are **not modified** by this plan (the one exception: if the
address-extension scheme below lands in the splitter rather than the bridge, it is a parameter-level
change at the seam, not an SM-internal one). The perf sim is untouched — the soc machine remains
the concurrency/timing authority at soc scope, and no sim counterpart is added for any new unit
(the `mem_bus_wrapper` posture: documented contract + BFM exercise).

---

## Track A — `avl_axi3_bridge`: per-channel Avalon→AXI3 adapter with CDC

One instance per (SM, channel) — 32 total — sitting between a splitter's downstream Avalon master
plane and one HBM AXI3 slave port. Upstream face: exact §5.6.1 Avalon-MM slave (the mirror of the
splitter's master), 250 MHz. Downstream face: AXI3 master, 256-bit data, 450 MHz.

### Contract points

- **A-I1 — same-address read-after-write hold (load-bearing).** §5.4's store→load guarantee
  currently rests on the f2h_sdram port's within-port same-address ordering. **AXI3 provides no
  ordering between a read and a prior write** — a read issued on AR can pass an un-completed write.
  The bridge therefore holds a read command while any write to the **same line** is outstanding
  (accepted at the bridge, BRESP not yet returned). This is precisely the hold the DRAMSim3 backend
  already models at its port (§5.6.1 "Same-address ordering in the simulator") — the RTL takes the
  same shape: the bridge's outstanding-write bookkeeping is an in-order address list (bounded by the
  splitter's `MAX_OUTSTANDING_WR` = 16 per channel), the hold is that list plus one line-address
  equality on the pending read, and a held read yields to nothing (the write it waits on is already
  downstream). An address-blind "hold on any outstanding write" variant is **rejected up front**:
  the §5.3.2 screen upstream releases a same-line read the moment its blocking write leaves the
  write queue, so write-then-read-same-line arrives at the bridge back-to-back on every
  spill-arena reload — the common case, not the corner.
- **A-I2 — single constant ARID/AWID per port.** All reads on one port use one AXI ID, so the HBM
  controller returns them **in order** (AXI same-ID rule) — which is what the splitter's I1
  (per-channel returns already in order) and its tagless ticket reorder rest on. No ID-based
  reordering exists anywhere in our logic.
- **A-I3 — burst mapping.** One 128-byte line = one INCR burst of 4 × 256-bit beats (ARLEN/AWLEN
  = 3; AXI3's 16-beat cap is far away). Same data width both sides — no width converter. Per-beat
  Avalon `byteenable` maps 1:1 onto per-beat `WSTRB`; every write remains a masked whole-line
  burst (§5.3.2's written-around stores). **HBM ECC is left OFF** so DM-pin masking keeps partial
  writes free of read-modify-write — the same sourced-semantics posture as the f2h_sdram
  byteenable clause, with a board-level litmus at bring-up (ladder step 3).
- **A-I4 — `wr_complete` = BRESP.** The pulse the splitter's outstanding-posted-write counter
  decrements on is `b_valid && b_ready`, crossed back to 250 MHz. This lands the seam's design
  intent from spec §6.8 ("BRESP on the AXI3 port is the eventual pulse source") — locally the
  harness slave models keep pulsing at final-beat commit, and the counter/drain logic above is
  untouched.
- **A-I5 — guaranteed-accept response path, no RREADY backpressure.** The response CDC FIFO is
  sized to `MAX_READ_IDS × LINE_BEATS` beats (12 × 4 = 48 × 256 b — one BRAM), so every beat every
  outstanding read can produce has a slot and `RREADY` is held high. This carries the splitter's
  existing guaranteed-accept sizing (`RESP_FIFO_LINES = MAX_READ_IDS`) through the new seam
  unchanged; real response backpressure stays out of the design.
- **A-I6 — the 450 MHz domain is FIFO-to-register only.** 450 MHz on a -2 UltraScale+ part is
  ~2.2 ns; the fast domain contains async-FIFO read sides, AXI channel registers, and nothing
  else — no decode, no comparison, no counter that can be kept at 250. The RAW hold (A-I1), the
  address extension (Track C), and all bookkeeping live on the 250 MHz side, upstream of the CDC.
- **A-I7 — idle export.** The bridge exports `idle` (both CDC FIFOs empty, no outstanding read or
  un-BRESP'd write) per channel. It joins the same three consumers the splitter's idle already
  feeds at the `soc_top` seam (both sync-node join arms and `mem_transport_idle`), and it is the
  quiesce predicate `CTRL.RESET` gates on (Track B) — in-flight AXI transactions on real HBM
  cannot be abandoned, so reset waits for the bridges, not the other way around.

### Deliverables

- **A1** `rtl/core/avl_axi3_bridge.sv` + async FIFO primitives. CDC FIFOs follow the
  `rtl/prim/` wrapper discipline (gray-coded pointers or vendor FIFO macro behind a
  `prim_fifo_async` wrapper — decided against `rtl/common/` reuse rules at implementation; Vivado
  `XPM_FIFO_ASYNC` is the likely artifact-4 citation).
- **A2** L1 collateral per settle-first discipline: directed suite + SVA over the contract points
  above, against the Track F AXI3 BFM; mutation arms for the RAW hold and the CDC pointer paths.
- **A3** Vivado probe (V-series) for one bridge: 450 MHz closure on the fast domain is the
  pre-registered timing assertion; LUT/BRAM census ×32 must fit the VU47P budget trivially.

## Track B — host control plane

### B1 — `soc_csr`: the CSR block (AXI4-Lite slave on `ocl`)

Implements §6.1 **rewritten at soc scope** (the spec section is per-SM and predates multi-SM):

| Group | Registers | Notes |
|---|---|---|
| Control | `CTRL` (START, RESET), `STATUS` (BUSY, DONE, PANIC, RESET_PENDING) | DONE = the all-SMs join: every SM's §6.5 drain terms AND every splitter idle AND every bridge idle |
| Launch config | `NUM_WARPS`, `START_PC`, `ARG0–5` | Broadcast, as today |
| Panic | `PANIC_SM`, `PANIC_WARP`, `PANIC_LANE`, `PANIC_PC`, `PANIC_CAUSE` | First fault latched with SM index (§6.8) |
| Observability | `GBAR_READY` (per-SM bit plane), `GBAR_COUNT`, `CYCLE_COUNT` (launch→DONE), per-SM DONE bit plane | The harness's hung-at-barrier diagnostic, now host-visible; CYCLE_COUNT is how hardware numbers land in `project_status.md` |
| Geometry | `ID`/`VERSION`, `NUM_SMS`, `NUM_WARPS_MAX`, `IMEM_WORDS`, SMEM geometry | Read-only straps. The harness's geometry-refusal guard (the 40 KB-kernel-vs-32 KB-scratchpad failure class) must exist on hardware too — host software refuses a mismatched kernel map |
| Address map | Slice-map registers (Track C) | Per (SM, channel, half) PC-slice base |

**The launch FSM** (inside `soc_csr`, driving the existing broadcast faces): on START from idle —
(1) GPR preload sweep over the `pl_*` face: **x7–x31 := 0 for every warp, then x1–x6 := ARGs**
(~250 pulses at NUM_WARPS = 8; this is what makes relaunch correct — §6.3's zero-init currently
holds only at power-up); (2) `lch_valid` pulse with the shared PC/mask. L1 validity clearing at
launch (§6.8) is verified present in RTL during implementation — the GBARRIER release-invalidate
apparatus is the precedent.

**`CTRL.RESET` semantics** (building §6.6 for real): (1) if not already halted, no new work is
admitted (post-DONE/post-PANIC is the normal case); (2) wait for every bridge's `idle` — reads
still in flight on real HBM will return and must be consumed, so reset is **gated on bridge
quiesce**, with a timeout status bit for a wedged bus rather than a hang; (3) assert the soc-wide
synchronous reset for N cycles (the SM's existing `rst_n` discipline covers §6.6's list); (4) run
the `zero_start` TMEM sweep. IMEM/SFU BRAMs persist across reset, per §6.6.

### B2 — `load_bridge`: the image-load window

An AXI4 slave on the dma_pcis decode that turns 512-bit write bursts into the broadcast
`im_we/im_waddr/im_wdata` and `tl_wen/tl_addr/tl_data` faces (sub-windows per target; 512-bit
beats unpacked to 16 × 32-bit face pulses — the faces are one word wide). Sizing reality: IMEM is
2048 words (8 KB) and the SFU image 1040 words, so a full program+SFU reload is ~12 KB — trivially
fast over dma_pcis bursts, and cheap enough per launch that chained launches reload freely. Writes
legal only while the machine is idle (BUSY gates the window; a write during BUSY is dropped and
sets a sticky error bit rather than corrupting a running kernel).

### B3 — host HBM access: the port mux

All 32 HBM ports are consumed by 8 SMs × 4 channels, so the host path **shares one port**: a 2:1
mux on one bridge's AXI face (SM 0, channel 0), host granted only while `STATUS.BUSY` is low —
the §6.7 "exclusive access before launch" arbitration rule, relocated. Global reach via the
hardened crossbar means one port reaches all 16 GB; PCIe (~7 GB/s) is the bottleneck, not the
single port (~14.4 GB/s), so one shared port costs nothing. The host side of the mux is stock
Xilinx IP (AXI4 512-bit → AXI3 256-bit width/protocol conversion, the `cl_hbm_axi4.sv` /
interconnect pattern from the HDK) — hand-written RTL under our contract discipline is reserved
for our own seams.

## Track C — the address map (32-bit SM addresses vs 16 GB HBM)

**The gap:** `lsu_pkg::ADDR_W` = 32 — an SM names 4 GB — while the HBM space is 16 GB (34 bits),
and spec §6.8 asserts full global reach per SM. Widening the SM's address path is invasive and
rejected. The plan's scheme:

**Per-(SM, channel, half) PC-slice remap, identity by default.** The splitter routes on
`addr[30:29]` (`CH_SEL_LSB` = 29), so each channel carries two 512 MB slices of the SM's 4 GB
(`addr[31]` selects the half). The bridge extends each slice to 34 bits via a CSR-loaded 5-bit
PC-slice base: `hbm_addr = {base[addr[31]], addr[28:0]}`. Each SM's 4 GB window is therefore
**eight independently placeable 512 MB slices**, two per channel.

- **Default = identity** (slice *i* → PC *i*, identical on every SM): the shared 32-bit address
  space holds trivially — every SM's address X is the same physical byte — at the cost of all
  traffic landing in the low 4 GB (8 PCs, 2 crossbar segments, ~115 GB/s). **This default alone
  carries the batched-decode demo**: batched ×16 decode is compute-bound (~32 ops/byte; 8 SMs peak
  ~1.2 TOPS wants ~38 GB/s), so the demo does not wait on placement tuning.
- **Locality is a host policy, per launch**: pointing SM *s*'s slices at its own segment's PCs
  (4s..4s+3) restores the committed per-segment placement and full aggregate bandwidth. Legal for
  regions the partition assigns per-SM (arenas, KV, activations) and for per-SM **replicas** of
  read-shared data (weights ×8 ≈ 1 GB — and with remap the replica sits at the *same SM-local
  address* on every SM, so no per-launch pointer swizzling is needed, an improvement on the F2
  doc's argument-pointer scheme). Regions used for **cross-SM exchange** (GBARRIER epochs, the
  batched-attention gathers) must be mapped identically across SMs; the host memory map declares
  which slices are shared vs per-SM, and host software owns that map.
- Slice-map CSRs are writable only while idle (same gate as the load window), and the host's
  physical HBM writes via dma_pcis use raw 34-bit addresses — the host runner translates through
  the same map it programmed.

Spec §6.8's "every SM addresses the full 16 GB" is **amended** to this scheme at implementation
time: reach is global at launch granularity (any slice can be pointed anywhere), 4 GB per SM
within one launch.

## Track D — shell integration (the CL, the HDK, the AFI)

- **D1** `cl_gpu_soc.sv` (name per HDK convention): instantiates the F2 shell interfaces, the HBM
  IP + its 450 MHz MMCM (the `cl_dram_hbm_dma` example is the canonical wiring), shell HBM monitor
  pass-through, the dma_pcis decode (HBM window / load window), `soc_csr` on ocl, `soc_top`, the
  32 bridges, tie-offs for unused shell faces. Clocking: `clk_main_a0` (250) is the SM/soc domain
  — the SM closed ~308 MHz on the xcku5p, so 250 carries margin even after the shell's floorplan
  slice; `axi_clk` (450) from the MMCM feeds only the bridges' fast sides and the HBM IP.
- **D2** HDK build flow: the pinned HDK Vivado version (checked against the worker's 2025.2.1 at
  implementation — VU47P device support/license on the worker is an open question; the fallback is
  building the DCP on the AWS FPGA Developer AMI, a cheap non-F2 instance), SLR pblocks (~4 SMs
  per SLR, pipelined AXI register slices on the SLR0 memory paths — latency the warp-switching SM
  hides), the 250 MHz timing recipe first (the shell's own recipe; a ~300 MHz recipe is a later,
  seed-dependent lever).
- **D3** The XSIM co-simulation smoke (the one HDK sim): CSR ID-register read over the shell BFM,
  a dma_pcis HBM write/readback, and — if runtime permits — a 1-SM store-pattern kernel. Its job
  is shell *wiring* (resets, clock hookup, monitor pass-through, address decode), not our RTL's
  behavior, which Track F owns.

## Track E — host software

- **E1** `fpga` launch runner: implements the same launch-surface the RTL launch runner implements
  (`tests/common/rtl_launch_runner.h` / `launch_sequencer.h`), over `fpga_pci` (ocl CSRs) + XDMA
  (`dma_pcis`): per launch — load window write (program + SFU image), ARG/config CSR writes, START,
  poll DONE/PANIC, on panic read the diagnostic set. External memory = HBM through the data window,
  playing the borrowed-`BackingStore` role. The flagship benches then gain `--fpga` beside `--rtl`
  with **no changes to the bench or sequencer logic** — the same chains, the same stage goldens,
  reading results back over PCIe.
- **E2** Weights/data loader: stages the GPT-2 image into HBM per the Track C slice map (identity
  first; per-segment replication as the measured-later optimization), with readback verify.
- **E3** The demo driver: prompt in, batched ×16 greedy decode out, tokens streamed to the
  terminal; per-token latency and aggregate tok/s printed against the roofline table's ceilings.
- **E4** Bring-up utilities: CSR peek/poke, HBM memtest through the data window, the ladder's
  witness-kernel checkers.

## Track F — validation (all local, before any AWS hour)

- **F1 — AXI3 slave BFM** (`rtl/tb/mem_common/` peer of `avalon_slave.h`): per-ID in-order returns,
  programmable latency + deterministic per-port skew (the splitter-reorder gate condition carried
  down a seam), programmable BRESP delay (stressing A-I1's hold window and the splitter's write
  counting), WSTRB-honoring writes into the shared `BackingStore`, and a **reordering-adversary
  mode** that maximally delays BRESP/R within the AXI ordering rules — the check that nothing above
  silently assumes more ordering than AXI gives.
- **F2 — `cl_core` Verilator composition**: the CL minus Xilinx IP (soc_csr + load_bridge +
  soc_top + 32 bridges), AXI-Lite/AXI faces exposed where the shell would attach. Verilated
  multiclock at a deterministic 5:9 edge ratio for the two domains. The new harness drives it
  **exactly as the host will** — CSR pokes and window bursts, not bare ports — so E1's host logic
  and the RTL control plane are the same validated code path.
- **F3 — the multi-launch gate (the new capability under test)**: N launches on ONE instance —
  relaunch after DONE, relaunch after PANIC + RESET, GPR-zero correctness on launch 2+ (a kernel
  that reads x7–x31 and stores them), image swap between launches, slice-map reprogramming between
  launches. Top rung: a GPT-2 flagship chain end-to-end on one instance via the F2 launch surface —
  the local dress rehearsal of the demo.
- **F4 — settle-first collateral** for `soc_csr`, `load_bridge`, `avl_axi3_bridge` per
  `rtl/CLAUDE.md`: exploration windows logged in `UNTESTED.md` while open; directed L1 + SVA +
  mutation arms at settle; every pass and every caught bug into the Test-Yield Log.
- **F5 — fits**: V-series Vivado probes on the worker for each new unit (A3 covers the bridge) and
  a composed `cl_core` fit at the two-clock constraint set — the local stand-in for the VU47P
  build's timing exposure, xcku5p being the same fabric generation at the same speed grade.

## Spec and doc obligations (trigger-table walk, due with the implementing commits)

- `gpu_architectural_spec.md`: new **§5.6.2 AXI3/HBM attach** (the bridge contract, A-I1's
  ordering derivation replacing the f2h_sdram rule, BRESP completion); §6.1 rewritten at soc scope
  + the launch FSM and GPR-zero sweep in §6.2/§6.3; §6.6 reset built (quiesce gate, timeout);
  §6.7 revised to the load-window design; §6.8 amended for the slice-map reach model; §6.4's straps
  unchanged.
- `resources/aws_f2_target.md`: the "F2-era work, out of scope" list moves into scope; roofline
  caveats updated as hardware numbers land.
- `resources/rtl_arch.md`: entries for every new file; `resources/vivado_synthesis_worker.md` if
  the flow grows a two-clock probe mode.
- `README.md` / `onboarding.md`: the `--fpga` mode and the new directory (`rtl/cl/` or similar)
  when they land. `fpga_resource_budget.md` untouched (A6 ledger; none of this enters the
  Cyclone V build).

## AWS bring-up ladder (paid time starts at step 2)

1. **Off-F2**: account/HDK setup; DCP build (worker if licensed, else Developer AMI); AFI creation
   (free); XSIM smoke (D3) green.
2. **First F2 hour**: load AFI; CSR ID/geometry reads; HBM memtest through the data window
   (includes the WSTRB partial-write litmus, A-I3).
3. **Single kernel**: image load; 1-SM-config store-pattern + identity-witness kernel; readback.
4. **Multi-SM**: the 8-SM identity witness (straps + shared space); a GBARRIER kernel; the panic
   path (EBREAK → PANIC_SM readout → RESET → relaunch).
5. **Suites**: riscv-isa compliance + synthetic suite via the `--fpga` runner; benchmark suite
   with measured numbers vs simulator into `project_status.md`.
6. **GPT-2**: prefill bit-exact vs the fixed-point reference; then the batched-decode demo (E3),
   identity slice map first, per-segment placement + replication as the measured follow-up.

Each step has a hard local prerequisite (F3's dress rehearsal before step 3; nothing is debugged
on the meter that Verilator could have caught).

## Risks and open questions

- **HBM partial-write cost** (A-I3): ECC-off + DM masking assumed free; litmus at ladder step 2.
  Fallback is the same as the Avalon clause: per-touched-run bursts, bridge-local.
- **450 MHz closure** on the bridge fast domain (A-I6 is the mitigation; F5 the early warning).
- **Worker Vivado vs HDK pin / VU47P license** (D2): resolved before any AFI work; Developer AMI
  is the fallback build host.
- **Launch-chain overhead on hardware**: per-launch CSR+DMA+poll cost over PCIe is unmeasured;
  if it dominates decode tok/s, batching more work per launch is the lever (a kernel-side call,
  out of this plan's scope — measure first at ladder step 5).
- **Slice-map complexity**: if implementation pressure argues for it, the identity-only fallback
  (no remap CSRs, 4 GB total) still carries the whole demo — the remap is severable.
- **XSIM feasibility at 8 SMs** (D3): the smoke runs a 1-SM configuration if the 8-SM sim is
  impractically slow; shell wiring is SM-count-independent.

## Out of scope

- L2 cache (deferred to low-batch decode work, per the standing verdict), the ~300 MHz timing
  recipe, URAM migration for BRAM relief, per-segment placement *tuning* beyond the demo's needs,
  the lateral-link contention measurement campaign (a number the F2 doc already flags as
  hardware-only — it gets measured incidentally at step 6, studied later), and any perf-sim
  modeling of the new seams.
