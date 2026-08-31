# Vivado probes (tier 2, Xilinx target, NOT a gate)

The Xilinx-target peer of `../probes/`. Same worker VM, same ssh alias, same
launch discipline; a different tool, a different device, and a different
standing.

**Read first:** [/resources/vivado_synthesis_worker.md](/resources/vivado_synthesis_worker.md)
(the machine, the tool, rules V1/V2) and `rtl/CLAUDE.md` rule 7 (what a result
here is worth). The operator procedure is the `vivado-fit` skill.

## What a job here answers

Quartus on the DE-10 Nano's Cyclone V A6 is the project's physical authority. A
Vivado run closes nothing and supersedes nothing. It answers two other
questions:

1. **Portability.** RTL that only one vendor's front end accepts has a vendor
   assumption in it. A second synthesizer reading the same sources finds that
   mechanically.
2. **Inference, second opinion.** "Did storage or arithmetic appear that the
   design never asked for" is the question rule 2 exists to police, and
   UltraRAM and SRL inference are classes Quartus cannot show us at all.

**Resource counts do not convert.** No ALM↔LUT ratio is stated anywhere in this
flow and none should be inferred. Register counts are the one row that should
agree across tools.

## Probes

| Probe | Top | Job dir | Assertion | Question |
|-------|-----|---------|-----------|----------|
| V1 (**ROUND 1 HARVESTED 2026-08-30 — every assertion passes; one finding, below**) | `synth_probe_alu_unit` (read from `../probes/alu_unit/`, unforked) | `vv-alu-unit` | `alu_unit/expected.json`: `impl_status == Successful` (the one hard gate), `bram_tile == 0`, `uram == 0`, `lut_mem == 0`, `dsp == 0`, `worst_setup_slack_ns >= 0`. **Measured: Successful, 0/0/0/0, +0.801 ns setup / +0.040 hold, 12,374 LUTs (all logic, 334 CARRY8) / 13,422 FFs, 4.5 min wall at 8 threads.** | THE FLOW'S REFERENCE JOB, chosen for what the unit does NOT contain: no `rtl/prim/` wrapper, no inferred RAM, no multiply, so it exercises the whole Vivado path without depending on the Xilinx primitive-mapping work a real port still owes. Then: what does the 32-lane datapath cost in CLB LUTs and registers, and does anything land in a BRAM, a DSP or an SRL that has no business there? `lut_mem` is the row to watch — the harness IS a shift chain and Vivado infers SRLs far more readily than Quartus infers MLABs. |
| V2 (**ROUND 1 HARVESTED 2026-08-30 — the whole SM builds and routes; Fmax campaign below: 258 → ~309 MHz cycle-neutral**) | `sm_top_synth` (read from `../probes/sm_top/`, unforked; the clean `rtl/sm_top.f` tree, no Quartus pins/relays/effort knobs) | `vv-sm-top` | `sm_top/expected.json`: `impl_status == Successful` (the hard gate), `uram == 0` (design rule), `bram_tile`/`dsp` at device ceilings, everything else census prose. **Measured: Successful (0 unrouted / 0 errors); 84,827 LUTs (78,644 logic, 5,744 LUTRAM, 439 SRL) / 81,435 FFs / 131 BRAM tiles (194 RAMB18 + 34 RAMB36) / 0 URAM / 282 DSP48E2 / 1,252 CARRY8; +0.441 ns setup, +0.004 ns hold at 150 MHz, 0 of 270,687 endpoints failing; 24 min wall at `VIVADO_THREADS=2`.** Device: 39 % LUT, 27 % BRAM, 15 % DSP. | Does the composition read, synthesize, place and route as one netlist under a second toolchain, on a part where routability is not the binding constraint -- and where does every wrapper land now that each carries a Xilinx attribute? Answer: yes, first corrected attempt, and every `prim_ram_sdp*` instance is in the block-RAM table, every `prim_ram_mlab` in LUTRAM, every multiply in a DSP48E2. The clean SM also closes 150 MHz here with none of the Quartus timing levers present (informational, rule 7). Findings below. |
| V3 (**ROUND 1 HARVESTED 2026-08-30 — the 2-SM machine ROUTES at 80 % LUT; every census row exactly 2x**) | `soc_top` (the top itself, no wrapper: its boundary is already functional-faces-only; `rtl/soc_top.f` = `sm_top.f` + `gbar_sync_node` + the top) | `vv-soc-top` | `soc_top/expected.json`: `impl_status == Successful` (the hard gate), `uram == 0` (design rule), `bram_tile`/`dsp` at device ceilings with 2x-the-single-SM predictions (262 tiles / 564 DSP / ~170K LUT / ~163K FF), `worst_setup_slack_ns` INFORMATIONAL at the campaign 3.2 ns constraint (read by family + count against round `base`/11a, never closed). **Measured: Successful (0 unrouted / 0 errors); 173,550 LUTs (161,254 logic, 12,296 LUTRAM+SRL, 2,524 CARRY8) / 162,594 FFs (2x −276) / 262 BRAM tiles (388 RAMB18 + 68 RAMB36 = exactly 2x131) / 0 URAM / 564 DSP48E2 (exactly 2x282); −0.502 ns setup at 3.2 ns (worst path 3.70 ns ≈ 270 MHz), 15,477 of 540,911 endpoints failing, hold +0.007; ~3 h wall at 1 thread, no physopt.** Device: 80 % LUT, 55 % BRAM, 31 % DSP. The failing families are ENTIRELY the known single-SM residuals (WB stall → GPRF write ports; coalescer slot → copy compare) shifted −0.2…−0.3 ns by congestion — no new family, nothing cross-SM; the like-for-like single-SM reference is the pre-physopt round 1b (−0.236), not the physopt −0.034. **ROUND 2 HARVESTED 2026-08-31 (`vv-soc-top-gbar` — the GBARRIER shape: the scheduler grid plane, the sm_top ready/drained exports, the sync node, transport-idle): Successful (0 unrouted); 174,280 LUTs (+730) / 162,744 FFs (+150) / 262 tiles / 564 DSP / 0 URAM — storage EXACT vs round 1, the whole grid-barrier apparatus is fabric logic; −0.578 setup (−0.076 vs round 1, inside the ±0.2 spread) / 8,406 failing endpoints, hold +0.007. Families: the known single-SM residuals still lead; ONE new small family — `u_gbar/release_q` → SM 1's instruction-buffer enables (~20 pairs, worst −0.308), the node's one-flop release broadcast crossing the die to the far SM. §4.9.1 makes release latency unconstrained, so the remedy if it ever binds is a per-SM `dont_touch` release replica in the node or one more rank at the SM boundary. This round predates the `mem_port_splitter`; that shape's re-fit is round 3.** **ROUND 3 HARVESTED 2026-08-31 (`vv-soc-top` — the splitter shape: one `mem_port_splitter` per SM, channel-dimensioned port planes, both gbar-arm folds): Successful (0 unrouted); 181,229 LUTs (83.5 %) / 170,141 FFs / 294 BRAM tiles / 564 DSP / 0 URAM / `lut_mem` 12,296 flat. The census is EXACT against the V4 standalone probe: BRAM +32 = 2 splitters × 16 RAMB36, FF +7,397 ≈ 2 × 3,759, LUT +6,949 vs 2 × 3,314 (+321 glue); every SM-internal row still 2×. Timing −1.240 at 3.2 ns (worst path 4.44 ns ≈ 225 MHz), 31,914 of 558,170 endpoints (5.7 %), hold clean — with ZERO `u_split` paths in the worst-5,000 pairs: the leaders are the same single-SM residual families pushed ~0.6–0.7 ns by congestion at 83.5 % vs 80 %. Nothing through the seam, no new family; V4's OOC-unconstrained through-path produced no composed family either.** | Does the 2-SM machine (spec §6.8 — two complete `sm_top` instances behind per-SM Avalon planes) place and route at ~78 % LUT utilization, and is every census row exactly twice the single-SM harvest? **The round-1 answer was measured on a wires-only top; since 2026-08-30 the composition also holds §4.9.1's `gbar_sync_node`, so the exact-2× reading carries the node's handful of flops beside it — measured by round 2 (storage exact, +730 LUT). The splitter shape's re-fit is the currently owed round (`/UNTESTED.md`).** This probe is the multi-SM tree's declared physical home: the A6 cannot hold two SMs, so rule 7's posture is amended for this one top by user decision (`/UNTESTED.md`). A route failure (as opposed to timing) falls back to one run at `common/clocks.xdc` for the does-it-fit answer. |
| V4 (**ROUND 1 HARVESTED 2026-08-31 — every assertion passes; the BRAM prediction hit exactly**: Successful, 16 RAMB36 = 4 per beat FIFO (the 72-bit SDP arm), 0 URAM / 0 LUTRAM / 0 DSP, 3,314 LUTs (all logic, 0 CARRY8) / 3,759 FFs, +3.785 ns setup / +0.041 hold at 150 MHz) | `mem_port_splitter` (the top itself, no wrapper: the boundary is already functional-faces-only — one Avalon slave up, `NUM_CHANNELS` masters + `wr_complete` down, `idle` out; `rtl/mem_port_splitter.f`, read directly) | `vv-mem-port-splitter` | `mem_port_splitter/expected.json`: `impl_status == Successful` (the hard gate), `bram_tile <= 16` with an exactly-16 prediction (four 48×256 `fifo_ram`/`prim_ram_sdp` beat queues at 4 tiles each; zero WITH `Synth 8-7186` in the log = the ram_style fell to flops, the wrapper-discipline finding), `uram == 0`, `lut_mem == 0` (the ticket queue is `fifo_reg`, flops by design), `dsp == 0`, `worst_setup_slack_ns >= 0` at `common/clocks.xdc`. FF/LUT census prose (~4–5K FF estimate dominated by the FIFO output paths and skids). | The splitter's L4 rung, and this unit's L4 is VIVADO-ONLY — it exists solely in the multi-SM composition, so no Quartus probe exists and no A6 ledger row moves. Does the seam's RTL survive a second front end, and does its storage land where the wrappers steer it? One structural note pre-registered: `ch_waitrequest → sk_room → up_waitrequest` is combinational clean through the unit between two OOC boundary pins, so it is unconstrained here — its timing question is only asked in the composed V3 fit, where the SM's wrapper closes the loop. |

## Standing findings from the whole-SM run (V2, 2026-08-30)

- **`prim_ram_sdp_be`'s packed-lane row is not a RAM to Vivado.** The
  behavioral branch's `logic [LANES-1:0][BYTE_W-1:0] mem_q [DEPTH]` drew
  `Synth 8-7186: attribute ram_style = "block" is ignored, object mem_q[0][3]
  is not inferred as ram due to incorrect usage` and the 32 L1 banks (32 x
  256 x 32 b) were built from flops -- absent from the block-RAM mapping table,
  present as the `3D-RAM ... 32768 registers` runtime warning. The wrapper now
  stores flat `WIDTH`-bit rows written through a byte part-select (Xilinx's own
  byte-write idiom); the Verilator testbenches prove the two texts equivalent,
  and the Quartus branch is untouched. **Grep every synthesis log for
  `Synth 8-7186`** -- it is the signature of storage silently landing in flops.
- **`tensor_pe`'s two-entry weight slot is inferred as LUTRAM.** All 256
  `w_slot_q` arrays (2 x 8 b) show in the distributed-RAM table as `Implied`,
  one `RAM32M16` each. Under Quartus they are flops; under Vivado a two-deep
  array is a memory. Harmless to the build, but it is storage outside a
  wrapper by rule 2's letter, and a `lut_mem` number for the SM includes it.
- **Reset-free flop chains are absorbed into SRLs.** Synthesis inferred 602
  `SRL16E` + 30 `SRLC32E` (439 SRL primitives remain after `opt_design`, the
  number the utilization report carries): the `pipe_delay` stage chains in
  `tensor_mem` (`u_tmem/u_acc_data`, `u_tmem/u_meta_c3`; lengths 3–9, widths
  11–20 b) are the bulk, with the rest in the tensor array, the SFU and the
  multiply unit's delay lines. Under Quartus those are flops
  (`pipe_delay.sv` carries an `AUTO_SHIFT_REGISTER_RECOGNITION OFF`
  altera_attribute, which Vivado ignores); the portable opt-out is
  `(* shreg_extract = "no" *)`, unspent -- a build does not need it, and the
  `ff` row is read against it.
- **Use-before-declaration, and a zero-count replication.** Vivado warns
  (`Synth 8-6901`) where a signal is used above its `logic` line:
  `warp_scheduler.sv` (`pk_d`, `cb_cd`, `cb_shld`, `cb_smem`) and
  `copy_engine.sv` (`row_pop`). Verilator and Quartus accept both silently;
  the fix is a declaration move. `tensor_stage.sv:686/695` replicate by
  `SLOT_W-1 = 0`, which the SV rule lets a concatenation ignore and Vivado
  does (`Synth 8-693`).
- **Threads are RAM.** The first attempt at 8 threads ran as five ~3 GB
  `vivado` processes and was OOM-killed inside technology mapping; the re-run
  at 2 threads ran as three processes of 3.7–4.5 GB with 3.9 GB to spare
  (worker doc rule V1, now with a ~4 GB-per-thread cap in `common/admit.sh`).
  Pin the whole SM at `VIVADO_THREADS=1`, launched detached (`setsid nohup`)
  because the harness's 10-minute Bash cap kills a pty-holding submit.

## The whole-SM Fmax campaign (V2 at 3.2 ns, 2026-08-30)

Informational throughout (rule 7): the question was how far the clean SM's
Fmax moves on this part without a cycle-level change. At the 150 MHz and 250
MHz constraints the SM meets timing (+0.441 / +0.049 ns) and every "worst" path
is 90–96 % route — the placer spending slack — so the campaign ran at
`sm_top/fmax.xdc` (3.2 ns, 312.5 MHz), where the ranking is real. Census by
endpoint FAMILY (start/end register groups with indices stripped) over the
5,000-endpoint summary report; levers judged by which families moved and by
the failing-endpoint count, because **placement spread between netlists is
±0.2 ns on a design this size** (round 2a moved families lever D never
touched by −0.10…−0.23). All rounds `VIVADO_THREADS=1`, two concurrent slots,
60–90 min each.

| Round | Tree | WNS @ 3.2 ns | failing / 5,000 | FF | Verdict |
|---|---|---|---|---|---|
| base | clean `vivado-xilinx-support` | −0.668 | 5,000+ | 81,583 | worst path 3.87 ns ≈ 258 MHz. Leaders: SMEM quiescence → scheduler `barrier_release` → live pick → instruction-buffer CE (9–10 LUT, 2,700 endpoints); tensor admit → `smem_acquire` → `fifo_pop` → the SMEM FIFO's LUTRAM read ADDRESS → 2,089-bit head (10 LUT, 1,950) |
| 1a | base + `VV_PHYSOPT=1` | −0.299 | 3,598 | +6 | `phys_opt_design` post-place/post-route: flattens the whole distribution. ADOPTED for the campaign (flow knob, default off) |
| 1b | base + `dont_touch = "yes"` beside every `dont_merge` / `keep` (56 sites, 12 files) | −0.236 | 1,285 | +854 | the Quartus replica banks come back (the +854 FF); both leaders fall out of the top. ADOPTED |
| 2a | 1b + `fifo_mlab` head capture off a REGISTERED ring address (v1: combinational band copies) | −0.392 | 4,671 | +99 | NEGATIVE as measured, for two reasons visible in the path: Vivado merged the equivalent band LUTs and re-derived each `dont_touch` net through a LUT1 chain (+2 levels), and each band's CE still fanned to 490 flops; everything else moved too (spread) |
| 2b | 2a + physopt | −0.280 | 2,336 | | physopt pulls 2a back but not below 1b |
| **3a** | 1b + `fifo_mlab` v2 (per-band REGISTERED occupancy predicates `eq0/eq1/ge2_x_q`, so no band LUT is equivalent to another; SMEM `FIFO_EN_REPL` 4 → 8) + physopt | **−0.034** | **63** | 82,498 | worst path 3.23 ns ≈ **309 MHz**. The acquire family and the copy-yield family are gone from the top; what remains at −0.03 is the WB stall → GPRF write port (route-bound, ~1,000 endpoints) and the issue-loop `wsel_q` → IB path at 0.000. ADOPTED = the branch's tree |
| 5a | 3a tree at **2.9 ns** (the next-ceiling census) | −0.529 @ 2.9 | 5,000+ | | worst path 3.43 ns. Ranking: SMEM quiescence → `barrier_release` → pick → IB (2,072 endpoints), tensor admit → acquire → FIFO head (995), WB stall → GPRF write ports (~900), copy → SMEM write net (168), `dp_bundle_q.unit` decode fan-out, reconv `pc+imm`. First attempt died on a full VM disk (worker doc failure table) |
| 6a | 3a + P1 (the release reads a one-cycle SAMPLE of the quiescence pin; `b8fb9b5`) | −0.198 | 812 | 82,440 | P1's target family is GONE (`wsel_q` → IB now +0.038; a smaller live term remains, tensor_drain `pre_row_q` → the TMEMRD-parity gate → IB at −0.03). Every worsened family is the WB stall → GPRF broadcast, −0.15…−0.19 uniformly: placement spread, not the lever |
| **7a** | 6a + P2 (`tensor_seq`'s start-gap TMEMZ term off the queued head, `fbb6aa6`) at **2.9 ns** | **−0.331 @ 2.9** | 3,745 | 82,485 | against 5a's −0.529: both targeted cones are GONE (the 2,072-endpoint SMEM→IB family and the 995-endpoint acquire family). Worst path 3.23 ns. Remaining tier at −0.23…−0.33: the copy yield (coalescer slot → MSHR CAM → copy window, 15 levels), the WB stall → GPRF broadcast, the TMEMRD-parity live pick term, GPRF BRAM → AGEN, the acquire residual (the FIFO's 243-load band CE), SMEM bank → tensor fill buffer |
| 8a | 7a with `dont_touch` dropped from `wb_stall_bank_q` alone (worktree A/B, 2.9 ns) | −0.526 @ 2.9 | 5,000+ | −365 | NEGATIVE: Vivado merges the fourteen RTL replicas into one and `phys_opt` replicates it less well than the designed map; the WB stall family is worse and the copy-yield family absorbs the placement shift. The stall bank keeps `dont_touch`; the family's remaining lever is RTL banding of the fixed units' stall/valid ports |
| 9a | 7a + `copy_engine`'s read-window count update split so the late yield (`line_issue`) is the final select (`40788ed`), 2.9 ns | −0.310 @ 2.9 | 4,378 | 82,545 | the targeted window-count family falls −0.306 → −0.039; the front-row walker's registers (`fr_*`) still hang off the yield at −0.30, and the placement shift surfaces the L1's payload-write family (`line_addr_q` → `ms_pay_wr_data_q`, 256 endpoints, −0.285). Kept: the lever did what it should; the residue names the next consumers |
| 9b | 9a tree with the SMEM FIFO at 16 bands (worktree A/B, 2.9 ns) | −0.320 @ 2.9 | 3,914 | +85 | the FIFO-head family moves −0.238 → −0.219 only — inside the placement spread for +24 flops. NOT adopted; 8 bands stand |
| 10a | 9a + the WB-face skid banding (`ed2c32a`), 2.9 ns | −0.408 @ 2.9 | 4,754 | 82,482 | NOT attributable on its own: every family moved −0.09…−0.24, including ones the banding never touches (coalescer → copy, `ev_ok_q` → IB) — the placement-spread signature. 11a (the committed HEAD: banding + the coalescer pre-mux) is the deciding fit for both levers |
| **11a** | the branch HEAD (all adopted levers: attributes, FIFO v2, P1, P2, copy-window split, skid banding, coalescer pre-mux), 2.9 ns | **−0.347 @ 2.9** | **3,356** | 82,508 | **the campaign's closing fit**: worst path 3.25 ns ≈ 308 MHz, the best failing-endpoint count of any 2.9 ns round. The coalescer pre-mux's verdict is clean — every `line_addr_q` → copy family is GONE; the residue is the MSHR ENTRY side of the same compare (`g_entry.line_addr_q` → copy, −0.30…−0.35), the other operand, as the structure predicts. The skid banding is a NULL on this tool (the WB stall family flat at −0.28…−0.31 across 9a/10a/11a, endpoint count −30 %) — kept, as the designed Quartus-side map, with its refit SYNTH-PENDING. Across 7a/9a/11a the WNS oscillates −0.31…−0.35: the plateau. What remains is cycle-level or architectural (the MSHR entry compare feeding the copy yield; the WB arbiter's two-level OR into 64 BRAM write ports; the TMEMRD-parity live pick term; GPRF/SMEM BRAM clock-to-out into far consumers) |
| 4a | 3a + `(* max_fanout = 256 *)` on the broadcast registers (`wb_stall_bank_q` with `dont_touch` swapped for it; `fx_valid_q`/`fxs_valid_q` in ALU/MUL/SFU; `e2_tmemrd_q`; `wq_head/tail_q`; tensor `wr_sel_q`; `fifo_mlab` pointers; four output ports) | −0.116 | 571 | +19 | NEGATIVE: the `fx_valid_q` replicas defeat the arbiter's kept two-level select (a new SFU `fx_valid_q` → GPRF family, 900 endpoints), and the attribute is ignored on output ports (`s_meta_push_q` still "not a candidate"). REVERTED |

**The campaign's close (2026-08-30):** from the clean tree's 3.87 ns worst path
(≈ 258 MHz) to 3.23 ns at the 3.2 ns point and ~3.25 ns at the 2.9 ns point
(≈ 308 MHz) — a ~20 % Fmax gain, all of it cycle-neutral except two approved
corner-case changes (the sampled barrier-quiescence read, at most one cycle of
release latency; the queued-head start gap, value-identical). Placement spread
between netlists is ±0.1–0.2 ns on this design, so rounds were judged by
family structure and failing-endpoint count, never by WNS alone. The next
levers are user calls, not mapping work.

What the rounds established about the attributes, beyond the standing finding
below:

- **`dont_touch` on a NET keeps the net, not its driver.** Equivalent
  combinational replicas (`keep`-banded enables) still merge at synthesis and
  the kept nets are re-derived through a chain of LUT1 buffers — worse than no
  attribute. A replica band survives Vivado only as **registers** (`dont_merge`
  + `dont_touch` on flops with identical D inputs are honoured), which is the
  form `fifo_mlab` v2 uses and the form the ALU's `LANE_REPL` bands always had.
- **`dont_touch` on a REGISTER also forbids `phys_opt`'s own replication** of
  it. On the stall bank that is the intent (the RTL replica map is the
  design); it is why a `max_fanout` swap was tried and measured negative.
- **The residue at 3.2 ns is not attribute work.** The WB stall → GPRF family is
  a one-LUT skid select plus the arbiter's two-level OR into 64 BRAM write
  ports across the issue area; the `wsel_q` → IB path is the scheduler's
  record-B correction feeding the live pick. The next levers are cycle-level
  (registering the quiescence term of `barrier_release`; acquiring the SMEM
  read port off the queued head only) or interface-wide (banding the units'
  stall/valid ports; pre-muxing the L1's coalescer-slot compares), and each is
  a user call — see the branch's plan notes.

## Standing finding — vendor attributes do not carry

**`(* dont_merge *)` is a Quartus attribute and Vivado ignores it silently** —
no warning anywhere in the log. Round 1 measured the consequence: 13,422 FFs
against Quartus's 17,440 for the same sources, with `lut_mem == 0` ruling out
SRL absorption. Every rank whose flops share D inputs collapses — the probe
harness's parallel input re-rank (~3.5 K flops) and the ALU's own `LANE_REPL=4`
control bands (~400).

Two things follow, and they generalize past this probe:

- **Read a Vivado LUT number against the netlist it actually measured.** The
  fan-out banding the Quartus timing campaign adopted as levers is physically
  absent here, so the two mappings are not of quite the same design.
- **The remedy was spent in the Fmax campaign (above).** Every `dont_merge`
  register bank and `keep` net in the tree now carries `dont_touch = "yes"`
  beside the Quartus spelling; Vivado honours it and Quartus ignores it. The
  rule that came out of measuring it: on a REGISTER the attribute keeps the
  replica (and forbids `phys_opt` from replicating it further); on a NET it
  keeps only the net's name — an equivalent combinational replica still
  merges and comes back as a LUT1 chain — so a band that must survive both
  tools is a band of flops.

Expect the same class for every other vendor-specific attribute and pragma in
the tree — `keep`, `preserve`, `dont_replicate`, and the `rtl/prim/` wrappers'
inference templates most of all.

## Flow

```
./submit_alu_unit.sh                                  # run as a LOCAL background task
./worker_status.sh                                    # both tools, plus free RAM
ssh quartus-vm 'tail -3 builds/vv-alu-unit/run.log'   # poll
./harvest.sh vv-alu-unit alu_unit alu_unit/expected.json
```

Environment overrides: `VV_PART` (default `xcku5p-ffvb676-2-e`), `VV_MODE`
(`ooc` default — the `VIRTUAL_PIN` analogue — or `top`), `VV_XDC`,
`VV_PHYSOPT` (`1` adds `phys_opt_design` post-place and post-route; default
`0` keeps a probe comparable with its earlier rounds), `VIVADO_THREADS`
(pins the thread count), `VV_HOST`, and a per-probe `*_JOB` so a variant fits
beside its baseline in a distinct job dir.

## Files

| File | Purpose |
|------|---------|
| `submit_common.sh` | the launcher: pty-holding ssh, per-job `flock`, staging (`sources.f` written from the given compile order), the `vv-` job-name rule. The Quartus launch discipline unchanged — see its header for what differs and why |
| `submit_<probe>.sh` | one per probe: the source list, the top, the job dir, the timeout |
| `harvest.sh` | pulls the artifact set under the job's lock with the completion marker checked, rotates one prior round aside, runs the assertion. Read-only on the worker |
| `common/build.tcl` | the flow itself — `setup.tcl` plus map/fit/sta plus the path reports collapsed into one Tcl script, because Vivado has no per-stage executables |
| `common/flow.sh` | the worker-side body: tool marker, admission, clear the prior round, run under `timeout`, write `.flow.done`. Runs inside the job's lock |
| `common/admit.sh` | rule V1: **admission control**, not a thread ladder — at most 2 Vivado flows and a free-RAM floor, then a thread count from occupancy. Can refuse (exit 9) |
| `common/harvest_remote.sh` | the harvest's worker-side half: verifies the flow completed, streams the artifact set as a tar |
| `common/parse_vivado.py` | reports → JSON → assertions, in `parse_fit.py`'s constraint vocabulary (`eq`/`le`/`ge`/`expect`) with Xilinx keys |
| `common/clocks.xdc` | the same 150 MHz constraint the Quartus flow's `clocks.sdc` carries, so both tools answer the same question |
| `sm_top/fmax.xdc` | the whole-SM Fmax campaign's 3.2 ns (312.5 MHz) over-constraint — the clock that makes the placer and router work the design so the reports rank the logic-bound paths; at 150 and 250 MHz the clean SM meets timing and every "worst" path is the placer spending slack (90–96 % route). Not a gate |
| `worker_status.sh` | symlink to `../probes/worker_status.sh`, which shows both tools' flows and free memory |
| `results/` | harvested reports (gitignored), one dir per job, one prior round kept |

## Adding a probe

The `vivado-fit` skill has the procedure. The short version: copy a submit
script, list the unit's sources in compile order (packages first), **read the
probe top from `../probes/<unit>/` rather than copying it** (a fork drifts from
the Quartus probe it is meant to be comparable to), and pre-register an
`expected.json` before the run.

**Every `rtl/prim/` wrapper carries its Xilinx attribute beside the Quartus one**
(`ram_style` / `use_dsp`), so units with wrappers map by intent; the whole SM
is probe V2. Read the synthesis log's mapping tables for the census and grep it
for `Synth 8-7186` before trusting any storage row.
