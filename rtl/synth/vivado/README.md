# Vivado probes (tier 2, the RTL tree's fit gate)

The fit-assertion probes the RTL tree is gated on: Vivado on the worker VM's
`xcku5p`, the stand-in part for the F2's VU47P. `../probes/` is the shelved
Quartus flow; it shares this flow's launch discipline and still holds the
probe tops several probes here read.

**Read first:** [/resources/vivado_synthesis_worker.md](/resources/vivado_synthesis_worker.md)
(the machine, the tool, rules V1/V2) and `rtl/CLAUDE.md` rule 7 (what a result
here is worth). The operator procedure is the `vivado-fit` skill.

## What a job here answers

A harvested result here clears or escalates a `SYNTH-PENDING` entry in
`/UNTESTED.md`. Each probe answers three questions:

1. **Does it build and route.** `impl_status == Successful` is the one hard
   assertion of every probe.
2. **Inference.** "Did storage or arithmetic appear that the design never
   asked for" is the question rule 2 exists to police: block RAM, LUTRAM,
   UltraRAM, SRL and DSP rows are pinned in `expected.json`.
3. **Timing at the F2 clocks:** 4.000 ns on `clk`, 2.222 ns on `axi_clk`.
   **Not yet pinned at the gate period:** V1 (ALU), V2 (whole SM) and V4
   (port splitter) quote slack "at 150 MHz", measured at `common/clocks.xdc`
   (6.667 ns), and V3 (`soc_top`) defaults to its 3.2 ns over-constraint.
   Each is re-pinned at 4.000 ns on its next run. A two-clock probe's
   `metrics.txt` carries one worst slack across both domains, so its
   per-domain rows are read from `<rev>.timing.rpt`'s clock summary.

What the stand-in part cannot answer is in `rtl/CLAUDE.md` rule 7.

**This file is the tree's Xilinx resource census:** the measured block RAM /
LUTRAM / SRL / DSP mapping in each probe row and in the standing-findings
sections. A `rtl/prim/` wrapper change updates every row whose census it
moves.

**Cyclone V resource counts do not convert.** Rows below that cite a Quartus
number cite the shelved flow's record; no ALM↔LUT ratio is stated anywhere in
this flow and none should be inferred. Register counts are the one row that
should agree across tools.

## Probes

| Probe | Top | Job dir | Assertion | Question |
|-------|-----|---------|-----------|----------|
| V1 (**ROUND 1 HARVESTED 2026-08-30 — every assertion passes; one finding, below**) | `synth_probe_alu_unit` (read from `../probes/alu_unit/`, unforked: its harness — input re-rank, output capture rank, shift-chain stimulus — is a measurement idiom both flows share, and a forked copy would drift) | `vv-alu-unit` | `alu_unit/expected.json`: `impl_status == Successful` (the one hard gate), `bram_tile == 0`, `uram == 0`, `lut_mem == 0`, `dsp == 0`, `worst_setup_slack_ns >= 0`. **Measured: Successful, 0/0/0/0, +0.801 ns setup / +0.040 hold, 12,374 LUTs (all logic, 334 CARRY8) / 13,422 FFs, 4.5 min wall at 8 threads.** | THE FLOW'S REFERENCE JOB, chosen for what the unit does NOT contain: no `rtl/prim/` wrapper, no inferred RAM, no multiply, so it exercises the whole Vivado path without depending on the Xilinx primitive-mapping work a real port still owes. Then: what does the 32-lane datapath cost in CLB LUTs and registers, and does anything land in a BRAM, a DSP or an SRL that has no business there? `lut_mem` is the row to watch — the harness IS a shift chain and Vivado infers SRLs far more readily than Quartus infers MLABs. |
| V2 (**ROUND 1 HARVESTED 2026-08-30 — the whole SM builds and routes; Fmax campaign below: 258 → ~309 MHz cycle-neutral**) | `sm_top_synth` (read from `../probes/sm_top/`, unforked; the clean `rtl/sm_top.f` tree, no Quartus pins/relays/effort knobs). The wrapper keeps the launch, load, Avalon, status and panic faces and drops the observability group, the boundary the Quartus probe fits, so both flows measure one netlist | `vv-sm-top` | `sm_top/expected.json`: `impl_status == Successful` (the hard gate), `uram == 0` (design rule), `bram_tile`/`dsp` at the device ceilings (480 tiles / 1,824 DSP48E2), everything else census (below). **Measured: Successful (0 unrouted / 0 errors); 84,827 LUTs (78,644 logic, 5,744 LUTRAM, 439 SRL) / 81,435 FFs / 131 BRAM tiles (194 RAMB18 + 34 RAMB36) / 0 URAM / 282 DSP48E2 / 1,252 CARRY8; +0.441 ns setup, +0.004 ns hold at 150 MHz, 0 of 270,687 endpoints failing; 24 min wall at `VIVADO_THREADS=2`.** Device: 39 % LUT, 27 % BRAM, 15 % DSP. **At 4.000 ns (`common/clocks_shell.xdc`), commit 2d7e3ebd, the tensor core as dot-product units with four activation input banks (`vv-sm-top-dp4`): 83,947 LUT / 79,162 FF / 276 DSP / 137 block-RAM tiles, +0.065 ns setup, +0.007 ns hold, routed in 10.3 min; the tensor cluster's worst path is +0.379 ns. The systolic-array SM at commit 9acecf21, same constraint (`vv-sm-top-dp-base`): 86,705 LUT / 80,826 FF / 282 DSP / 137 tiles, +0.148 ns.** | Does the composition read, synthesize, place and route as one netlist under a second toolchain, on a part where routability is not the binding constraint -- and where does every wrapper land now that each carries a Xilinx attribute? Answer: yes, first corrected attempt, and every `prim_ram_sdp*` instance is in the block-RAM table, every `prim_ram_mlab` in LUTRAM, every multiply in a DSP48E2. The clean SM also closes 150 MHz here with none of the Quartus timing levers present (informational: 6.667 ns is not the gate period). Findings below. |
| V3 (**ROUND 1 HARVESTED 2026-08-30 — the 2-SM machine ROUTES at 80 % LUT; every census row exactly 2x**) | `soc_top` (the top itself, no wrapper: its boundary is already functional-faces-only; `rtl/soc_top.f` = `sm_top.f` + `gbar_sync_node` + the top) | `vv-soc-top` | `soc_top/expected.json`: `impl_status == Successful` (the hard gate), `uram == 0` (design rule), `bram_tile`/`dsp` at the device ceilings with 2x-the-single-SM predictions (262 tiles / 564 DSP / ~170K LUT / ~163K FF), `worst_setup_slack_ns` INFORMATIONAL at the campaign 3.2 ns constraint (read by family + count against round `base`/11a, never closed). **Measured: Successful (0 unrouted / 0 errors); 173,550 LUTs (161,254 logic, 12,296 LUTRAM+SRL, 2,524 CARRY8) / 162,594 FFs (2x −276) / 262 BRAM tiles (388 RAMB18 + 68 RAMB36 = exactly 2x131) / 0 URAM / 564 DSP48E2 (exactly 2x282); −0.502 ns setup at 3.2 ns (worst path 3.70 ns ≈ 270 MHz), 15,477 of 540,911 endpoints failing, hold +0.007; ~3 h wall at 1 thread, no physopt.** Device: 80 % LUT, 55 % BRAM, 31 % DSP. The failing families are ENTIRELY the known single-SM residuals (WB stall → GPRF write ports; coalescer slot → copy compare) shifted −0.2…−0.3 ns by congestion — no new family, nothing cross-SM; the like-for-like single-SM reference is the pre-physopt round 1b (−0.236), not the physopt −0.034. **ROUND 2 HARVESTED 2026-08-31 (`vv-soc-top-gbar` — the GBARRIER shape: the scheduler grid plane, the sm_top ready/drained exports, the sync node, transport-idle): Successful (0 unrouted); 174,280 LUTs (+730) / 162,744 FFs (+150) / 262 tiles / 564 DSP / 0 URAM — storage EXACT vs round 1, the whole grid-barrier apparatus is fabric logic; −0.578 setup (−0.076 vs round 1, inside the ±0.2 spread) / 8,406 failing endpoints, hold +0.007. Families: the known single-SM residuals still lead; ONE new small family — `u_gbar/release_q` → SM 1's instruction-buffer enables (~20 pairs, worst −0.308), the node's one-flop release broadcast crossing the die to the far SM. §4.9.1 makes release latency unconstrained, so the remedy if it ever binds is a per-SM `dont_touch` release replica in the node or one more rank at the SM boundary. This round predates the `mem_port_splitter`; that shape's re-fit is round 3.** **ROUND 3 HARVESTED 2026-08-31 (`vv-soc-top` — the splitter shape: one `mem_port_splitter` per SM, channel-dimensioned port planes, both gbar-arm folds): Successful (0 unrouted); 181,229 LUTs (83.5 %) / 170,141 FFs / 294 BRAM tiles / 564 DSP / 0 URAM / `lut_mem` 12,296 flat. The census is EXACT against the V4 standalone probe: BRAM +32 = 2 splitters × 16 RAMB36, FF +7,397 ≈ 2 × 3,759, LUT +6,949 vs 2 × 3,314 (+321 glue); every SM-internal row still 2×. Timing −1.240 at 3.2 ns (worst path 4.44 ns ≈ 225 MHz), 31,914 of 558,170 endpoints (5.7 %), hold clean — with ZERO `u_split` paths in the worst-5,000 pairs: the leaders are the same single-SM residual families pushed ~0.6–0.7 ns by congestion at 83.5 % vs 80 %. Nothing through the seam, no new family; V4's OOC-unconstrained through-path produced no composed family either.** | Does the 2-SM machine (spec §6.8 — two complete `sm_top` instances behind per-SM Avalon planes) place and route at ~78 % LUT utilization, and is every census row exactly twice the single-SM harvest? **The round-1 answer was measured on a wires-only top; since 2026-08-30 the composition also holds §4.9.1's `gbar_sync_node`, so the exact-2× reading carries the node's handful of flops beside it — measured by round 2 (storage exact, +730 LUT). The splitter shape's re-fit is the currently owed round (`/UNTESTED.md`).** A route failure (as opposed to timing) falls back to one run at `common/clocks.xdc` for the does-it-fit answer. |
| V4 (**ROUND 1 HARVESTED 2026-08-31 — every assertion passes; the BRAM prediction hit exactly**: Successful, 16 RAMB36 = 4 per beat FIFO (the 72-bit SDP arm), 0 URAM / 0 LUTRAM / 0 DSP, 3,314 LUTs (all logic, 0 CARRY8) / 3,759 FFs, +3.785 ns setup / +0.041 hold at 150 MHz) | `mem_port_splitter` (the top itself, no wrapper: the boundary is already functional-faces-only — one Avalon slave up, `NUM_CHANNELS` masters + `wr_complete` down, `idle` out; `rtl/mem_port_splitter.f`, read directly) | `vv-mem-port-splitter` | `mem_port_splitter/expected.json`: `impl_status == Successful` (the hard gate), `bram_tile <= 16` with an exactly-16 prediction (four 48×256 `fifo_ram`/`prim_ram_sdp` beat queues at 4 tiles each; zero WITH `Synth 8-7186` in the log = the ram_style fell to flops, the wrapper-discipline finding), `uram == 0`, `lut_mem == 0` (the ticket queue is `fifo_reg`, flops by design), `dsp == 0`, `worst_setup_slack_ns >= 0` at `common/clocks.xdc`. FF/LUT census (~4–5K FF estimate dominated by the FIFO output paths and skids). | The splitter's L4 rung, and this unit's L4 is VIVADO-ONLY — it exists solely in the multi-SM composition, so no Quartus probe exists and no A6 ledger row moves. Does the seam's RTL survive a second front end, and does its storage land where the wrappers steer it? One structural note pre-registered: `up_waitrequest` is a registered flop (the input skid's occupancy), so `ch_waitrequest → sk_room` ends on the unit's own registers and the OOC through-path census should be empty on the next refit. |
| V5 (**HARVESTED 2026-08-31 — the F2 campaign's headline: the whole F2 custom logic ROUTES on the stand-in part.** impl Successful / 0 unrouted at 188,712 LUT = 87.0 % of the device (the pre-registered ~95 % risk resolved clean), 186,201 FF, 16,866 lut_mem; the differential census EXACT — bram_tile 294 and dsp 564, both equal to `vv-soc-top` round 3, so the F2 apparatus adds zero block storage and zero DSP, and its +7,483 LUT sits below the unit probes' ~8.7K standalone sum (deflation, nothing spilled). Timing informational: `axi_clk` −0.034 over 10 of 29,731 endpoints — the 450 MHz story holding at 87 % device pressure — and `clk` −0.683 over ~1 % of endpoints with every lead a KNOWN SM memory-path family under placement spread (coalescer→copy compare, splitter skid→pend_ids/RAW-ring CE fan-outs); no F2 control-plane or window logic anywhere in the 5,000-path worst set. Achieved slow period ~4.68 ns on a stand-in at 87 % full; the VU47P has ~6× the LUTs, so 250 MHz there is the SLR-pblock floorplanning question. 2,815 CARRY8.) | `cl_core` (the top itself, no wrapper: its boundary is already the shell-facing set; `rtl/cl_core.f` = `soc_top.f` verbatim + the F2 memory-path members + the control plane + the two dma_pcis windows + the shared-port mux + the top), NUM_SMS = 2 | `vv-cl-core` | `cl_core/expected.json`: `impl_status == Successful` (the hard gate, **with a capacity risk pre-registered** — soc_top's 83.5 % plus ~26K LUT of F2 apparatus lands near 95 % of the device, and a route failure on a stand-in part is a legitimate informative outcome, not an RTL failure), `bram_tile`/`dsp` bounded by the device ceilings and predicted EXACTLY equal to `vv-soc-top` round 3 (294 tiles / 564 DSP — the whole F2 apparatus is block-RAM- and multiply-free), `uram == 0`, `lut_mem` predicted as soc_top's 12,296 plus the 44 crossings' LUTRAM, `lut` ~207K and `ff` ~192-195K, timing INFORMATIONAL and read per domain. | Does the entire F2 custom logic read, synthesize, place and route as ONE netlist at the deployment constraint set (`common/clocks_f2.xdc`: `clk` 4.000 ns / `axi_clk` 2.222 ns + the asynchronous group)? The census half is differential: every SM-internal row must still read as `vv-soc-top` round 3, and the delta on top is the F2 apparatus — whose per-unit terms V6–V12 below measured independently, so a composed excess is attributable by differencing rather than by reading the hierarchical report cold. The `axi_clk` row is the one worth quoting: it is the composed form of V6/V7's isolated question, met at real placement distance. |
| V6 (**ROUND 1 HARVESTED 2026-08-31 — every assertion passes, and THE 450 MHz ASSERTION IS THE RESULT**: `axi_clk` **+0.476 ns at 2.222 ns, 0 of 3,266 endpoints failing**; `clk` +1.212 at 4.000 ns, 0 of 3,138; 0/0/0 BRAM/URAM/DSP, `lut_mem` 504, 803 LUTs (299 logic, 32 CARRY8) / 1,841 FFs) | `avl_axi3_bridge` (the top itself; `rtl/avl_axi3_bridge.f`, elaboration defaults = `SLICE_REMAP = 1`, the remap arm: the deployment shape, with the per-half base mux and the wider AXI address path. The `SLICE_REMAP = 0` zero-extend build is smaller and not measured) | `vv-avl-axi3-bridge` | `avl_axi3_bridge/expected.json`: `impl_status == Successful`, `bram_tile`/`uram`/`dsp` == 0, `lut_mem >= 1` (the five crossings, each a `prim_ram_sdp_dc` steered to LUTRAM), and the headline — 450 MHz on the fast domain, read per domain. | **Plan §A3's pre-registered assertion: does contract A-I6 hold PHYSICALLY** — is the `axi_clk` domain really async-FIFO port faces and AXI handshake wires, with the RAW hold ring, the admission gates, the address remap and every counter upstream in the SM domain? Answer: yes, with ~21 % of the 2.222 ns period spare and not one failing endpoint. Beside it the inference census: the five `fifo_async` crossings must be LUTRAM, and four of them are (`u_w 8×289 → RAM32M16 ×21`, `u_resp 64×256 → RAM64M8 ×37`, `u_ar`/`u_aw 4×34 → RAM32M16 ×3` each, every one `User Attribute`); `u_b` at 1 b × 16 is below primitive granularity and is flops, correctly. |
| V7 (**ROUND 1 HARVESTED 2026-08-31 — every assertion passes; both domains close**: `axi_clk` +0.398 ns at 2.222 ns, 0 of 3,301 endpoints failing; `clk` +1.346 at 4.000 ns, 0 of 4,426; 0/0/0, `lut_mem` 346, 1,102 LUTs (756 logic, 15 CARRY8) / 2,259 FFs) | `host_data_bridge` (the top itself; `rtl/host_data_bridge.f`) | `vv-host-data-bridge` | `host_data_bridge/expected.json`: same shape as V6's — `impl_status`, the three zeros, `lut_mem >= 1` (the four crossings, steered to LUTRAM), timing read per domain. | The same two-clock question on the other unit that spans the seam, but with a WEAKER PRIOR and therefore a more informative answer: V6's A-I6 pins its fast side to FIFO faces, whereas this window puts its BURST CHOPPER in the 450 MHz domain (sub-burst state machine, beat counters, 512-byte-boundary arithmetic on a 34-bit address). It meets the period with ~18 % spare — so a state machine of that shape is affordable at 450 MHz on this part, which was not a foregone conclusion. All four crossings in LUTRAM (`u_cmd 4×45`, `u_w 16×288`, `u_resp 32×258`, `u_sum 4×2 → RAM16X1D ×2`). |
| V8 (**ROUND 1 HARVESTED 2026-08-31 — the wrapper's standing assertion HOLDS**: `bram_tile` 0, `lut_mem` 296 = 37 × RAM64M8, `lut_logic` **exactly 0**, `ff` **exactly 256**, no `Synth 8-7186`) | `prim_ram_sdp_dc` (the wrapper alone; `rtl/prim_ram_sdp_dc.f`, defaults 256 × 64 — the `fifo_async` response-path shape, the largest single instance the F2 crossings ask for) | `vv-ram-sdp-dc` | `ram_sdp_dc/expected.json`: `bram_tile == 0` + `lut_mem >= 1` (the `ram_style = "distributed"` steer; a block RAM would change the read latency `fifo_async`'s show-ahead head assumes), `uram`/`dsp` == 0, `ff` ~256 as the sharpest cross-check — a count near 16,640 would be the flops-not-RAM signature. Its own XDC (`ram_sdp_dc/clocks.xdc`), since the module names its clocks `wr_clk`/`rd_clk`. | **Artifact 3 of the four this wrapper owes (rule 2), and a VIVADO artifact by design** — no consumer enters the Cyclone V build, so the A6 M10K ledger is untouched and no Quartus counterpart exists. Does `ram_style = "distributed"` hold, or does the dual-clock shape (two `always_ff` processes over one array) draw the `Synth 8-7186` refusal `prim_ram_sdp_be`'s packed-lane row drew? It holds: the mapping report tags it `User Attribute`, so the steer was the attribute and not a size heuristic, and every `fifo_async` in this campaign rests on it. **One deviation from the pre-registration:** `worst_setup_slack_ns` came back EMPTY and that is structurally correct — the wrapper contains no register-to-register path in either domain (the write port drives LUTRAM with no capture flop; the read register's source edge is `wr_clk → rd_clk`, correctly excluded by the asynchronous group), so the Intra Clock Table carries pulse-width rows only. Its real timing question is asked one level up, in `fifo_async`. |
| V9 (**ROUND 1 HARVESTED 2026-08-31 — every assertion passes**: 0/0/0/0, 515 LUTs (all logic, 17 CARRY8) / 611 FFs, +2.016 ns at 4.000 ns, 0 of 1,259 endpoints) | `soc_csr` (the top itself; `rtl/soc_csr.f`, NUM_SMS = 2) | `vv-soc-csr` | `soc_csr/expected.json`: `bram_tile`/`lut_mem`/`dsp`/`uram` ALL == 0 (no storage wrapper exists in the unit), slack a sanity gate at 250 MHz. | A CENSUS probe first, a timing probe second: the control plane declares no storage, so any RAM row is inference behind the design's back — the per-SM slice-base/limit register set being the pre-registered candidate for the `tensor_pe` `w_slot_q` class, and SRL absorption the alternative. Neither fired. Single-clock at `common/clocks_shell.xdc` (250 MHz, the shell's clk_main_a0), the gate period. |
| V10 (**ROUND 1 HARVESTED 2026-08-31 — every assertion passes**: 0/0/0/0, 204 LUTs (all logic, 3 CARRY8) / 674 FFs, +2.264 ns at 4.000 ns, 0 of 752 endpoints) | `load_bridge` (the top itself; `rtl/load_bridge.f`) | `vv-load-bridge` | `load_bridge/expected.json`: the same all-zero storage census, slack a sanity gate at 250 MHz. | Same census question. The row that could have moved is `lut_mem` by SRL ABSORPTION rather than RAM inference — a 512-bit beat register held across a multi-cycle unpack is exactly the shape Vivado pulls into SRL16E/SRLC32E (632 of them appeared across the whole SM) — and it did not: the beat register carries a reset and stays flops, accounted for in full by the 674-FF row. No `(* shreg_extract = "no" *)` is owed. The 204-LUT total is well under the 500–1,500 estimate, which over-priced the broadcast fan-out as logic when it is wires. |
| V11 (**ROUND 1 HARVESTED 2026-08-31 — every assertion passes**: 0/0/0/0, 281 LUTs (all logic) / 7 FFs, +2.587 ns at 4.000 ns, 0 of 12 endpoints) | `load_router` (the top itself; `rtl/load_router.f` — one file, no members) | `vv-load-router` | `load_router/expected.json`: the same all-zero storage census, slack a sanity gate at 250 MHz. | The campaign's simplest unit and its **census floor**: 281 LUTs for a 1:2 demux over a 512-bit face plus the 2:1 response merge is the number every other unit's LUT row is read against. 7 flops is the whole of its state — the payload is wires through it, as designed. |
| V12 (**ROUND 1 HARVESTED 2026-08-31 — every assertion passes**: 0/0/0/0, 207 LUTs (all logic, 0 CARRY8) / **exactly 5 FFs**, +1.469 ns at 2.222 ns, 0 of 3 timed endpoints) | `hbm_port_mux` (the top itself; `rtl/hbm_port_mux.f`) | `vv-hbm-port-mux` | `hbm_port_mux/expected.json`: everything zero (the node is muxes, one owner register and two synchronizers), `ff` ~5 as the sharp check, slack a sanity gate at 450 MHz. Its own XDC (`hbm_port_mux/clocks.xdc`). | The one unit that lives ENTIRELY in the fast domain, so its constraint is `axi_clk` at 2.222 ns ALONE with no clock group: its two asynchronous inputs (`bridge_idle`, `host_port_idle`) are SM/shell-domain levels whose timing contract is the internal `sync_2ff` pair, and under OOC they are unconstrained boundary ports already out of WNS — in the composed V5 fit they become real crossings that `clocks_f2.xdc`'s asynchronous group covers. Three timed endpoints is the whole intra-domain register population; everything else is combinational mux between boundary ports. `ff == 5` exactly (owner_q + two `sync_2ff` pairs) is the sharpest confirmation in the campaign that nothing was registered that the design does not register. |
| V13 (**HARVESTED 2026-11-25 at 2d7e3ebd: 9,298 LUT / 16,266 FF / 256 DSP / 33 block-RAM tiles, worst setup slack +0.571 ns at 4.000 ns, the leader a sequencer-to-TMEM reset route; the systolic shape at 9acecf21, the comparison baseline, measured 11,974 / 17,613 / 262 / 33 and +0.257 ns**) | `synth_probe_tensor_cluster` (read from `../probes/tensor_cluster/`, unforked: `tensor_core_cluster` at its default shape behind the shift-chain harness) | `vv-tensor-cluster` | `tensor_cluster/expected.json`: `impl_status == Successful` (the hard gate), `uram == 0`, `dsp == 256` (the array's multipliers and nothing else), `bram_tile <= 40` (TMEM's row-parity slices and the command queue), `ff <= 16,400` (catches tap registers leaving their DSP blocks), everything else census. Constrained at `common/clocks_shell.xdc` (4.000 ns); slack is informational. | The fast screen for a change inside the tensor cluster: what the cluster costs in LUTs, LUTRAM, registers and DSPs on this fabric, and which of its own paths lead at the gate period, without a whole-SM run. A round is read against the previous harvest of this probe, by family and failing-endpoint count. |
| V14 (**HARVESTED 2026-11-25 at d5c28a6c: 1 DSP48E2, 0 FF, 1 LUT, +3.068 ns, as predicted**) | `prim_mult8_s_p3` (the wrapper itself; `rtl/prim_mult8_s_p3.f`) | `vv-mult8-s-p3` | `mult8_s_p3/expected.json`: `impl_status == Successful`, **`dsp == 1`**, `bram_tile`/`uram`/`lut_mem` == 0, `ff` and `lut` census. **Predicted: `ff` 0, `lut` 1.** Constrained at `common/clocks_shell.xdc` (4.000 ns); the only timed paths are the DSP's internal A/B → M → P register hops, so slack is not gated. | **Artifact 3 of rule 2 for the tensor array's tap multiplier.** Does one signed 8x8 with three register stages and a separate enable on the `b` operand register pack as ONE DSP48E2 with `a_q`/`b_q` in A2/B2 (`AREG`/`BREG` = 1), `m_q` in M and `p_q` in P, leaving no fabric register? That is the standalone mapping only: which block registers carry the three ranks is the tool's choice, and inside the dot-product unit (V15, V13, V2) it uses two A/B ranks (`AREG`/`BREG` = 2) plus one of M or P, still with no fabric tap register. UG579 Table 3-4 gives each of the block's A1/A2/B1/B2/M/P registers its own clock enable, so the separate `b` enable is native in either mapping; the one fabric LUT predicted is the `en && b_en` AND feeding the b side's CE. `ff` above 0 is the finding (a register left in fabric: read which one from the synthesis log's DSP mapping report, where the `AREG/BREG/MREG/PREG` columns say what was absorbed). |
| V15 (**HARVESTED 2026-11-25 at 2d7e3ebd: 3,113 LUT / 7,026 FF / 256 DSP, +0.883 ns; the array itself 3,019 LUT / 2,026 FF, the leader an input bank to its four units' DSP inputs**) | `synth_probe_tensor_array` (read from `../probes/tensor_array/`: `tensor_array` at its default shape — SLOTS 2, four activation banks, `TENSOR_SUM_PIPE` 2 — behind the shift-chain harness, with a 4,096-flop register rank standing in for the staging buffer's weight stores, loaded row by row under a rotating one-hot enable, so plane → slot select → DSP weight register is a real register-to-register path) | `vv-tensor-array` | `tensor_array/expected.json`: `impl_status == Successful`, **`dsp == 256`** (one DSP48E2 per tap, nothing else multiplies), `bram_tile == 0`, `uram == 0`, **`ff <= 7,100`** (measured 7,026: 2,026 in the array, the rest harness; 2,048 weight registers in fabric would break it), and census on `lut`, `lut_mem` and `worst_setup_slack_ns` (no slack gate: an exploration). Constrained at `common/clocks_shell.xdc` (4.000 ns). | The dot-product-unit array alone. **(1) DSP count** — 256 exactly. **(2) Did every multiplier register pack** — the array's own fabric flops are the input stage (4 × 128 activation + 16 commit + 16 slot replicas), the valid and row-index pipes (~6 + 5 × 6), and the tree ranks (16 units × (4 × 18 + 20) = 1,472); the harness adds ~5.1 K (the 512-bit chain, the 4,096-bit plane rank, the decode, the 336-bit capture rank and the fold). An `ff` near 7.0 K means the taps' registers are inside their DSPs; every tap register left in fabric adds 8–16 flops × 256. **(3) Adder-tree LUT cost** — 16 × (8 × 17 + 4 × 18 + 2 × 19 + 20) = 4,256 adder bits, on CARRY8 chains, plus the 2,048-bit slot select (1,024–2,048 LUTs at two slots: a 2:1 bit mux, two per LUT6 where the select is shared). **(4) LUTRAM / SRL** — the design asks for none; the 6-deep row-index `pipe_delay` may be absorbed into SRLs (the known `pipe_delay` class, harmless), anything else is a finding. **(5) Which family leads at 4.000 ns** — the candidates are the activation broadcast (each input-bank bit to four units' DSP inputs), the commit/slot replica → 128-bit slot mux → the b capture register's clock enable and `B` input, and the DSP `P` → first adder levels beside the DSP column. |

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
- **The tensor array asks for no LUTRAM.** Each tap's weight register is the
  `b` operand register of its `prim_mult8_s_p3`, which maps into the tap's
  DSP48E2 (V14, V15). The V2 round-1 netlist carried a two-entry weight slot
  per multiplier (`tensor_pe`'s `w_slot_q`, 2 x 8 b), which Vivado inferred as
  256 `RAM32M16` (`Implied` in the distributed-RAM table) -- storage outside
  a wrapper by rule 2's letter -- and its `lut_mem` row below includes them.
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

### The whole-SM census (V2 round 1)

- **Block RAM, 131 tiles, every array a wrapper:** GPRF and TMEM 64 × (256×32)
  → 64 RAMB18 each; L1 data 32 × (256×32) → 32 RAMB18; scratchpad 16 × (512×32)
  → 16 RAMB18; L1 tags → 1 RAMB18; instruction image → 2 RAMB36; the `fifo_ram`
  queues the rest (address FIFO 7 RAMB36 + 1 RAMB18, fill skid 4, copy command
  2, tensor command 1).
- **DSP, 282:** the DSP48E2 has no three-per-block 8×8 mode, so each of the
  tensor array's 256 multipliers takes one block: 256 for the dot-product array
  (V15's assertion), 262 in the V2 round-1 netlist with that array's cascades;
  the multiply unit's 33×33 decomposition takes 16 (4 lanes × 4 blocks), the
  SFU 4 (2 × 2).
- **LUTRAM, 5,744:** the `prim_ram_mlab` instances plus the V2 netlist's 256
  per-multiplier weight-slot `RAM32M16` (above), which the dot-product array
  does not have; the 439 SRLs are the absorbed chains (above).
- **FF, 81,435** against the shelved Quartus count of ~92–95 K: the gap is the
  merged `dont_merge` bands (§ vendor attributes do not carry) plus the SRLs.
  LUT by cluster: `u_mem` 39,307, `u_outer` 34,405, `u_tensor` 10,993.

## The whole-SM Fmax campaign (V2 at 3.2 ns, 2026-08-30)

Informational throughout (an over-constraint, not the gate period): the question was how far the clean SM's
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
| 4a | 3a + `(* max_fanout = 256 *)` on the broadcast registers (`wb_stall_bank_q` with `dont_touch` swapped for it; `fx_valid_q`/`fxs_valid_q` in ALU/MUL/SFU; `e2_ctl_q.is_tmemrd`; `wq_head/tail_q`; tensor `wr_sel_q`; `fifo_mlab` pointers; four output ports) | −0.116 | 571 | +19 | NEGATIVE: the `fx_valid_q` replicas defeat the arbiter's kept two-level select (a new SFU `fx_valid_q` → GPRF family, 900 endpoints), and the attribute is ignored on output ports (`s_meta_push_q` still "not a candidate"). REVERTED |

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

## Standing findings from the F2 unit round (V6–V12, 2026-08-31)

Seven probes, seven first-submission passes, every pre-registered assertion met.
What the round establishes beyond the individual rows:

- **The dual-clock wrapper is not refused.** `prim_ram_sdp_dc`'s two-`always_ff`-
  over-one-array shape was the plausible next candidate for the
  `Synth 8-7186` treatment that put `prim_ram_sdp_be`'s 32 L1 banks into flops.
  It is not: V8 measures 37 × RAM64M8, `lut_logic` exactly 0, `ff` exactly 256,
  and the mapping report tags the inference **`User Attribute`** — the steer was
  the `ram_style` attribute, not a size heuristic that might go the other way at
  another geometry. **Zero `Synth 8-7186` hits across all seven logs.** Every
  `fifo_async` in the F2 tree rests on that, and V6/V7's composed numbers
  reconcile against V8's isolated one exactly (the same 37 × RAM64M8 for the
  same 64 × 256 geometry).
- **450 MHz is affordable on this part, for both fast-domain shapes.** V6's
  `avl_axi3_bridge` closes `axi_clk` at +0.476 ns with 0 of 3,266 endpoints
  failing — contract A-I6's "the fast domain is FIFO-to-register only" is now a
  *measured* claim, not just a design intent. V7's `host_data_bridge` is the
  more informative half: its burst chopper (sub-burst FSM, beat counters,
  512-byte-boundary arithmetic on a 34-bit address) is genuinely in the fast
  domain and still closes at +0.398 ns with 0 of 3,301 failing. Rule 7 stands —
  nothing here closes anything — but the deployment period was the question and
  the answer is clean on both units.
- **LUTRAM estimates should assume ~2 bits per LUT at depth ≤ 32, not 1.**
  Every `lut_mem` prediction in this round came in high because it priced
  distributed RAM at ~1 LUT/bit. `RAM32M16` carries 16 bits per 8-LUT
  primitive; `RAM64M8` carries ~7 bits per 8-LUT primitive at depth 64. The
  measured ratios are ~0.5 LUT/bit at 32 deep and ~1.16 at 64.
- **A `fifo_async` costs about 2 × WIDTH flops** (the `prim_ram_sdp_dc` read
  register plus the show-ahead head) plus ~6 × pointer width for the Gray
  pointers and their synchronizer images. V6's 1,841 FFs and V7's 2,259
  reconcile to that sum plus their SM-side state (V6's 16 × 25-bit tag ring,
  V7's 512-bit beat register).
- **Comparators go to CARRY8, not to LUTs.** V6's logic half came in at 299
  against a 1–2K estimate because the 16-entry × 25-bit line-tag ring
  comparators landed in carry chains (32 CARRY8). Price a wide compare as a
  carry chain before pricing it as LUTs.
- **A pure storage wrapper has no timed path, and an empty slack row can be
  correct.** V8's `worst_setup_slack_ns` came back empty: the write port drives
  LUTRAM with no capture flop, the one read register's source edge crosses
  domains and is correctly excluded by the asynchronous group, and both outputs
  end at unconstrained OOC ports, so the Intra Clock Table carries pulse-width
  rows only. **Distinguish this from the no-XDC failure** — check the clock
  summary: two clocks at their stated periods means the constraints were read
  and there is genuinely nothing to time; WNS `1e+30` with "Timing had been
  disabled during Placer" means no clock was defined at all.
- **Nothing infers behind the design's back in the soc-scope plane.** V9's
  control plane, V10's load window, V11's router and V12's owner mux each read
  0/0/0/0 on `bram_tile`/`uram`/`lut_mem`/`dsp`. The two pre-registered
  candidates both failed to fire: `soc_csr`'s per-SM base/limit register set did
  not collapse into distributed RAM (the `tensor_pe` `w_slot_q` class), and
  `load_bridge`'s 512-bit beat register — held across a multi-cycle unpack, the
  classic SRL16E shape — stayed flops because it carries a reset. No
  `(* shreg_extract = "no" *)` is owed anywhere in this plane.
- **The `ff` row is the campaign's sharpest instrument, and it was exact three
  times.** V12's 5 (one `owner_q` + two `sync_2ff` pairs), V8's 256 (one
  `rdata_q`), V11's 7. Where a design's register count is small and countable by
  hand, that row settles in one number whether the netlist measured is the one
  intended — which is what the ALU probe's silently-collapsed banding taught.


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
./submit.sh alu_unit                                  # run as a LOCAL background task
./worker_status.sh                                    # both tools, plus free RAM
ssh quartus-vm 'tail -3 builds/vv-alu-unit/run.log'   # poll
./harvest.sh vv-alu-unit alu_unit alu_unit/expected.json
```

`submit.sh <probe> [timeout-secs]` reads the probe's row of `probes.tsv`: the
top, the default timeout, thread count and constraint file, and the sources in
compile order (a `.f` entry expands to its list). The job dir is `vv-<probe>`
with `_` as `-`, and the harvest takes the job, the probe and its
`expected.json`. The submit blocks for the whole flow.

The whole-SM-scale probes (V2, V3, V5) default to `VIVADO_THREADS=1` and an
8 h timeout: synthesis forks a ~4 GB helper per thread (worker doc rule V1),
and none of them may launch beside a whole-SM Quartus fit. They outlive the
harness's 10-minute Bash cap, so launch them detached:
`setsid nohup ./submit.sh sm_top > <scratchpad>/vv-sm-top.log 2>&1 < /dev/null &`.

Environment overrides: `VV_PART` (default `xcku5p-ffvb676-2-e`), `VV_MODE`
(`ooc` default — the `VIRTUAL_PIN` analogue — or `top`), `VV_XDC` (a relative
path names a file in this directory), `VV_PHYSOPT` (`1` adds
`phys_opt_design` post-place and post-route; default `0` keeps a probe
comparable with its earlier rounds), `VIVADO_THREADS` (pins the thread
count), `VV_HOST`, `VV_JOB` (a job dir starting `vv-`, so a variant fits
beside its baseline), `RTL_DIR` (fits another tree's `rtl/`, a worktree at a
branch), and `VV_INDEX_ALLOW_DIRTY=1` on the harvest (records a job in
`results_index.tsv` whose provenance is dirty or missing).

## Files

| File | Purpose |
|------|---------|
| `submit.sh` | the launcher: `submit.sh <probe> [timeout-secs]` looks the probe up in `probes.tsv` and runs the `submit_common.sh` steps on it |
| `probes.tsv` | one row per probe: name (= the rev and the probe dir), top, default timeout, default `VIVADO_THREADS` and `VV_XDC` (`-` for none), and the sources relative to `rtl/` in compile order |
| `submit_common.sh` | the launch helpers: pty-holding ssh, per-job `flock`, staging (`sources.f` written from the given compile order, and `provenance.txt`: the sources' commit (from `RTL_DIR`'s tree), `flow_commit` when the checkout holding these scripts is at another commit, dirty flag, source and XDC digests, staging time), the `vv-` job-name rule. The Quartus launch discipline unchanged — see its header for what differs and why |
| `harvest.sh` | pulls the artifact set under the job's lock with the completion marker checked, rotates one prior round aside, runs the assertion, writes `results/<job>/summary.json` and upserts the job's row in `results_index.tsv`. Read-only on the worker |
| `common/build.tcl` | the flow itself — `setup.tcl` plus map/fit/sta plus the path reports collapsed into one Tcl script, because Vivado has no per-stage executables |
| `common/flow.sh` | the worker-side body: tool marker, admission, clear the prior round, run under `timeout`, write `.flow.done`. Runs inside the job's lock |
| `common/admit.sh` | rule V1: **admission control**, not a thread ladder — at most 2 Vivado flows and a free-RAM floor, then a thread count from occupancy. Can refuse (exit 9) |
| `common/harvest_remote.sh` | the harvest's worker-side half: verifies the flow completed, streams the artifact set as a tar, with `provenance.txt` when the job has one older than the round's `run.log` (a newer one is a later, refused submission's, so it is left out and the index refuses as for a missing provenance) |
| `common/parse_vivado.py` | reports → JSON → assertions against `<probe>/expected.json` (`{checks, note}`: `eq`/`le`/`ge` gates with Xilinx keys, `{}` for a key the reports must carry, a note of at most 200 characters); with `--summary`/`--index` it writes `summary.json` and the index row, refusing the index for a dirty or missing provenance unless `--allow-dirty` |
| `common/clocks.xdc` | the fallback constraint for a probe whose `probes.tsv` row selects none: 6.667 ns (150 MHz), the shelved Cyclone V target's period. Not the gate period — a gate run passes `VV_XDC=common/clocks_shell.xdc` |
| `common/clocks_f2.xdc` | the F2 DEPLOYMENT two-clock set, for the units that span the SM/HBM seam (V5, V6, V7): `clk` 4.000 ns (250 MHz, the shell's clk_main_a0) + `axi_clk` 2.222 ns (450 MHz, the HBM AXI3 ports) + `set_clock_groups -asynchronous` between them. The group is load-bearing, not tidying — the domains meet only through `fifo_async` Gray pointers and `sync_2ff` levels, and timing those synchronously floods WNS with paths false by construction. It matches ports by LITERAL NAME (`clk`, `axi_clk`); a top naming them otherwise needs its own file, because an unclocked domain does not fail — it silently vanishes from WNS |
| `common/clocks_shell.xdc` | the single-clock gate constraint: `clk` at 4.000 ns (250 MHz, the shell's clk_main_a0) alone, for units entirely in the SM/shell domain (V9, V10, V11 select it by default) |
| `ram_sdp_dc/clocks.xdc`, `hbm_port_mux/clocks.xdc` | the two per-probe constraint files, both because the shared ones cannot match their ports. The wrapper names its clocks `wr_clk`/`rd_clk` and gets BOTH at the fast 2.222 ns (it is instantiated in both crossing directions, so the probe asks the harder question of each port rather than picking one); the mux lives entirely in the fast domain and gets `axi_clk` alone with no clock group |
| `sm_top/fmax.xdc` | the whole-SM Fmax campaign's 3.2 ns (312.5 MHz) over-constraint — the clock that makes the placer and router work the design so the reports rank the logic-bound paths; at 150 and 250 MHz the clean SM meets timing and every "worst" path is the placer spending slack (90–96 % route). Not a gate |
| `worker_status.sh` | symlink to `../probes/worker_status.sh`, which shows both tools' flows and free memory |
| `results/` | harvested reports with `provenance.txt` and `summary.json` (gitignored), one dir per job, one prior round kept |
| `results_index.tsv` | tracked: one row per job, the latest harvest's verdict, commit, constraint file and headline numbers |

## Adding a probe

The `vivado-fit` skill has the procedure. The short version: add a row to
`probes.tsv`, list the unit's sources in compile order (packages first, or the
unit's `.f`), **read the probe top from `../probes/<unit>/` rather than copying it** where one exists
there, and pre-register an
`expected.json` (`{checks, note}`) before the run, with the reasons for its
numbers in the probe's row here.

**Every `rtl/prim/` wrapper carries its Xilinx steering attribute**
(`ram_style` / `use_dsp`), so units with wrappers map by intent; the whole SM
is probe V2. Read the synthesis log's mapping tables for the census and grep it
for `Synth 8-7186` before trusting any storage row.
