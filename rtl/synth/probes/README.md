# Fit-assertion probes (tier 2, remote Quartus worker)

Standalone Quartus fit/STA jobs pinning the physical cost of RTL units on
the target device (Cyclone V SE `5CSEBA6U23I7`, 150 MHz SDC), run on the
remote worker per
[/resources/quartus_synthesis_worker.md](/resources/quartus_synthesis_worker.md).
These are NOT CTests — the worker is a laptop VM with no availability
guarantee. A submitted-but-unharvested (or unsubmittable) job gets a
`SYNTH-PENDING` entry in `/UNTESTED.md`.

## Probes

| Probe | Top | Job dir | Assertion | Question |
|-------|-----|---------|-----------|----------|
| P1 | `synth_probe_mult_pack` N=3 | `rtl-mult-pack-n3` | `expected_n3.json`: DSP == 1 | does the fitter pack 3 independent signed 8x8 mults per variable-precision DSP block (the fpga_resource_budget.md assumption)? DSP==2 means 18x18-half packing only; DSP==3 means none. |
| P2 | N=48 | `rtl-mult-pack-n48` | `expected_n48.json`: DSP == 16 | packing holds at scale, no fabric spill |
| P3 | N=256 | `rtl-mult-pack-n256` | `expected_n256.json`: DSP == 86 | the full array's multiplier population |
| P4 (**STALE — RE-FIT OWED**: the unit gained a beat-bus input register stage 2026-07-31, ~+260 FF and +1 cycle of latency; see the budget's D3 note) | `tensor_array` | `rtl-tensor-array` | `tensor_array/expected.json`: DSP <= 112 (expect 86), M10K == 0, setup slack >= 0 | in-context DSP count, the ALM truth for the 256 fabric adders + ~20K FF, Fmax at 150 MHz with the 3-stage MAC pipeline (prim_mult8_s_p2 DSP in/out registers + fabric product re-register) adopted mainline |
| P5 | `synth_probe_ram_sdp` (one `prim_ram_sdp` 256x32, OUTPUT_REG=1) | `rtl-ram-sdp` | `ram_sdp/expected.json`: M10K == 1, DSP == 0, fitter Successful, setup slack >= 0 | **HARVESTED 2026-07-30: all assertions pass — 1 M10K / 0 DSP, slack +3.55 ns.** Does a 256x32 simple-dual-port array land in exactly ONE M10K at 100% fill -- not a width-paired block pair, not MLABs -- and does the block's own output register close 150 MHz? This is the per-instance unit the whole M10K audit in fpga_resource_budget.md multiplies (TMEM alone is 64 of them). A second configuration (`setup.tcl smem` -> rev `ram_sdp_smem`, job `rtl-ram-sdp-smem`, asserted by `ram_sdp/expected_smem.json`: M10K == 2, DSP == 0, slack >= 0) pins the narrowed scratchpad bank shape, 512x32 at OUTPUT_REG=0 -- one M10K cannot serve 512 rows in its x32 SDP mode, so the pair must depth-cascade; **HARVESTED 2026-08-02: all assertions pass -- 2 M10K / 0 DSP, 18 ALM / 58 regs, slack +1.719 ns**. |
| P6 | `tensor_mem` | `rtl-tensor-mem` | `tensor_mem/expected.json`: M10K == 52, DSP == 0, setup slack >= 0 | **HARVESTED 2026-07-30: 52 M10K / 0 DSP, slack +0.534 ns — 150 MHz closed.** 52, not 64: the fitter packs same-control slices (identical addr/enables within a (parity, half) group) across the x40 block boundary, 13 blocks per 16-column group. Assertion re-pinned to the fit truth. Does the full TMEM unit (64 prim_ram_sdp slices at OUTPUT_REG=0 + the RMW datapath's 16 fabric INT32 adders + ~1.5K FF of fabric capture/pipe registers) hold the 64-block count and close 150 MHz? First storage-unit fit; also the first OUTPUT_REG=0 wrapper datapoint (P5 pins the OUTPUT_REG=1 form). |
| P7 | `synth_probe_fifo_ram` (one `rtl/common/fifo_ram`, DEPTH 128 × WIDTH `tensor_pkg::TENSOR_CMD_W` = 48) | `rtl-fifo-ram` | `fifo_ram/expected.json`: M10K == 2, DSP == 0, fitter Successful, setup slack >= 0 | **HARVESTED 2026-07-31: all assertions pass — 2 M10K / 0 DSP, 106 ALM / 191 regs, slack +0.968 ns — 150 MHz closed.** Does the tensor orchestrator's command queue (`fpga_resource_budget.md` row "Tensor orchestrator FIFO") width-pair into exactly TWO M10K blocks — 48 b exceeds the block's widest x40 SDP mode, so one block cannot hold it, and three blocks or an MLAB spill would refute the ledger row — and does the show-ahead control path (read-ahead issue rule, bypass/skid admission mux, occupancy counters) close 150 MHz? Storage is trivial here; the control path is the risk. |
| P8 | `synth_probe_tensor_cmd_fe` (`tensor_cmd_fe` at its default shape: DEPTH 128, INFLIGHT_DEPTH 8, 48 b records) | `rtl-tensor-cmd-fe` | `tensor_cmd_fe/expected.json`: M10K == 2, DSP == 0, fitter Successful, setup slack >= 0 | **HARVESTED 2026-07-31: all assertions pass — 2 M10K / 0 DSP, 293 ALM / 557 regs, slack +0.734 ns — 150 MHz closed; the packed-struct port (`tensor_pkg::tensor_cmd_t`) is accepted by the Quartus frontend and the in-flight `fifo_reg` stayed in flops.** Does the orchestrator's command front-end still cost exactly the command queue's two M10K blocks — i.e. did its 8-entry in-flight queue stay in flops rather than being inferred into memory (a rule-2 violation, and the `pipe_delay`/`altshift_taps` failure mode in reverse)? Does the added control path (the take handoff between the two queues, the accepted-not-completed occupancy counter, the completion capture off the in-flight head) still close 150 MHz behind fifo_ram's show-ahead logic? And does the Quartus frontend accept a packed struct (`tensor_pkg::tensor_cmd_t`) on a module port — the tree's first synthesizable use of one? |
| P9 | `synth_probe_tensor_stage` (`tensor_stage` at its default shape: SLOTS 2, DIM 16, BANKS 16, ADMIT_DEPTH 12) — **RE-HARVESTED 2026-08-02 at the narrowed geometry: all assertions pass — 0 M10K / 0 DSP, 5,848 ALM / 10,378 regs, slack +0.339 ns** (the halved 512-b fill fan-out relaxed the prior +0.067 ns thin margin; the ALM growth is the ADMIT_DEPTH 12 queue, the 2-beat burst assembly register and the group-remap muxes) | `rtl-tensor-stage` | `tensor_stage/expected.json`: M10K == 0, DSP == 0, fitter Successful, setup slack >= 0 | **HARVESTED 2026-07-31 (third fit): all assertions pass — 0 M10K / 0 DSP, 4,598 ALM / 10,191 regs, slack +0.067 ns — 150 MHz closed, THIN margin (re-check at cluster fit). Fit 1 (-0.341) exposed the single-cycle read mux (fixed: registered one-hot select, read latency 2); fit 2 (-0.121) exposed probe-fold artifact depth (fixed: per-bit capture stage).** (1) the DUT read-out at -0.267 ns (`{a,w}_swz_q -> {a,w}_rd_data_q`) -- split into a registered one-hot SELECT stage plus a flat AND-OR MUX stage (read latency 1 -> 2, sequencer lead 1 -> 2, +82 regs); (2) the WORST path was the probe harness itself (`ctrl_q[5]/data_q[*] -> fold_q`) -- the stimulus decode is now registered and the fold pipelined. Assertions unchanged. The operand staging buffer is a flop array by decision (the 1,024-bit full-bandwidth fill read exceeds the M10K's widest x40 SDP port by ~26x in width; MLABs would mean a new rtl/prim/ wrapper for 1 KB — see the verdict in fpga_resource_budget.md). So M10K == 0 / DSP == 0 is the rule-2 assertion, and the interesting question is the READ MUX: two independent 32:1 x 128 b muxes over ~8 Kb of registers, each with the sec 2.2 XOR row un-permutation ahead of its select and a read-during-write bypass off the 1,024-bit fill return behind it. Does that close 150 MHz, and what does the buffer plus its 1,024-bit write fan-out actually cost in ALMs? A miss costs a read-out pipeline stage the stream sequencer must absorb, so the answer is wanted before the sequencer pins against this boundary. |
| P10 (**RE-FIT 2026-08-02 at the narrowed geometry: resources PASS, 133 MHz gate FAILS on placement/fan-out families — timing DEFERRED to integration-phase fit-effort work by user decision; logic paths judged reasonable**) | `synth_probe_tensor_cluster` (`tensor_core_cluster` at its default shape: CMD_DEPTH 128, SLOTS 2, ADMIT_DEPTH 12, INFLIGHT_DEPTH 20). Re-fit result: 54 M10K / 112 DSP exact, **15,052 ALM (−545 vs the 32-bank streamer)** / 36,056 regs, fitter Successful, slack **−2.375 ns vs the −0.833 gate**. The worst family is NOT the narrowing: −1.673/−1.341 are ZERO-logic-level PE→PE activation hops with ~7.8 ns of pure interconnect (PE[15][3]'s flop placed at Y2, its neighbor's DSP at Y75 — the 112/112 DSP-column scatter under this fit's placement pressure), and the −0.93..−0.87 tier is the known `w_in_data_q` beat-bus fan-out, same class. The one genuinely-new family is the §2.2 key replicas at −0.695 (was −0.279): the group remap put the key's high bits onto the write-enable compare path | `rtl-tensor-cluster` | `tensor_cluster/expected.json`: M10K == 54, DSP == 112, fitter Successful, setup slack >= 0 | **RE-FIT PENDING.** First fit: resources exact (112 DSP / 54 M10K) but slack **-1.812 ns** (hot corner), from two causes now fixed — a probe artifact (`stall` driven as a bare unregistered input fanning into the whole CE network, -1.438 ns; the stimulus is now registered and driven as a real storm) and a REAL path (`tensor_stage.w_rd_data_q -> tensor_pe.w_slot_q` at -1.497 ns, fixed by the beat-bus input register stage inside `tensor_array` — divergence D3, see the budget). Resources are the easy half and are pinned as equalities because every part has been fit alone: 52 M10K (P6) + 2 M10K (P7/P8) and 112 DSP (P4). Any other number means the fitter inferred storage behind the design's back somewhere in the orchestrator -- a rule-2 violation. **Timing is the question**, and the two watch items only exist once the six units share a placement: (1) the **sequencer -> stage combinational index leg**, measured here for the first time (`tensor_stage`'s read-out port takes its address combinationally by design, so the real path is `tensor_seq`'s beat counters and slot mux, across the module boundary, into the SELECT stage's key-mux / XOR / 5:32 decode; P9 measured that SELECT stage from a register INSIDE a lone `tensor_stage` and nothing has measured the leg that drives it); (2) **`tensor_stage`'s thin +0.067 ns margin under cluster placement pressure** -- the fitter is now also placing 256 PEs across 112 DSP blocks (three-per-block sharing scatters PE fabric) and 54 M10K, so the buffer's two 32:1 x 128 b read muxes no longer get their pick of the fabric; P9's harvest entry says "re-check at the cluster fit" for exactly this. |

| P11 (**FAILED — the datapath it measured is retired**) | `synth_probe_smem` at the single-cycle-scatter `smem_unit` | `rtl-smem` | `smem/expected.json` | Ran twice and failed twice on the SIMT scatter: the full-width form at **42,701 / 41,910 ALM (102%, unplaceable)**, and the relation-matrix + shared-crossbar redesign at **27.1 K ALM (65%) but UNROUTABLE** at placement effort 2 (peak regional interconnect 78%). Reports preserved under `results/rtl-smem-fail-{fullwidth,xbar-redesign}/`. The storage was free in both (32 M10K, 0 DSP, rule 2 held) — the refuted element is exactly the arbitrary single-cycle permutation. Superseded by P13 |
| P13a / P13b (**RETIRED 2026-08-02 at round 5 — the 32-bank scratchpad is superseded by the 16-bank phased geometry; P14 is the live campaign**) | `synth_probe_smem` at the 32-bank fixed-mapping `smem_unit` — **one run per `ENG_WRITE_CLIENT` value**, P13a `setup.tcl a` (`ENG_WRITE_CLIENT=0`, dedicated engine write ports), P13b `setup.tcl b` (`=1`, the engine as a client of the shared write network) | `rtl-smem-p13a` / `rtl-smem-p13b` | `smem/expected.json` (as it stood at 32 banks): M10K == 32, DSP == 0, fitter Successful, setup slack >= 0 | **ROUND 5 (P13b) = the campaign endpoint, run 2026-08-02, results under `results/rtl-smem-p13b/`: 11,888 ALM / 17,755 regs / 0 DSP / slack −1.114 ns — but 33 M10K: Quartus inferred the verdict sidecar's unpacked `sc_ctrl_q[4]` array (variable-index write) into a block RAM, failing `m10k == 32` and defeating the sidecar's purpose (the detector cone terminated at RAM data-in registers instead of placeable flops). The structural fix — a flat packed vector with per-slot decoded-enable writes and an explicit case read mux — ships in the narrowed scratchpad, whose campaign (P14) re-derives all pipeline terms at half the network width. Round-by-round history of this campaign: resources/project_status.md § RTL Bring-Up.** |
| P14a / P14b | `synth_probe_smem` at the 16-bank phased `smem_unit` -- 2 lane phases through a 4-stage butterfly, per-phase rows in the verdict record, flattened sidecar; one run per `ENG_WRITE_CLIENT` value, same variant scheme as P13 | `rtl-smem-n16a` / `rtl-smem-n16b` | `smem/expected.json`: M10K == 32 (16 banks x 2 depth-cascaded blocks), DSP == 0, fitter Successful, setup slack >= 0 | **ROUND 1 HARVESTED 2026-08-02 -- AREA AND RESOURCES PASS, TIMING FAILS; the response is a user decision.** P14b: **9,316 ALM (-2,572 / -21.6% vs the 32-bank endpoint)** / 15,991 regs / 32 M10K exact / 0 DSP / fitter Successful, slack **-1.416 ns**. P14a: 9,330 ALM / 15,872 regs / 32 M10K / 0 DSP, slack -2.001 -- the dedicated-port variant's 659-ALM penalty collapsed to a 14-ALM ADVANTAGE for the shared network, which also times 0.6 ns better; P14b stays the gate form. The flattened sidecar WORKED (32 M10K -- nothing RAM-inferred; the endpoint is fabric flops as intended) and the area goal is delivered. The dominant failing family (1,660 of the reported pairs, worst -1.416) is the **detector verdict cone**: push-entry lane addresses -> smem_route_detect's 32-lane disagreement + per-phase row folds -> the sidecar slots' `fast` bits (~7.4 ns asked of the push cycle). Second tier at -0.744: `pend_word_q` -> the phase-mux + write-net stage-0 segment into cut 0. **ROUND 2 HARVESTED 2026-08-02 (detector split across the sidecar arm cycle): slack -1.416 -> -0.721 ns, 9,291 ALM / 16,097 regs / 32 M10K / 0 DSP — the detector family is GONE from the violators.** What remains is the former second tier, essentially unmoved: `pend_word_q` -> phase mux -> write-net stage 0 -> cut 0 at -0.706 (routing-dominated), plus probe-scaffolding stragglers near -0.6. The questions: (a) does the halved network width close 150 MHz with the retained pipeline structure (the 32-bank shape ended at -1.114 ns); (b) does the flattened sidecar stay in fabric flops (the P13 endpoint failed exactly there); (c) does the depth-cascaded bank pair hold M10K == 32 -- FEWER means the fitter cross-block-packed the cascade (a budget-row finding), MORE is a rule-2 violation; (d) the ALM delta against the 32-bank endpoint 11,888 -- the narrowing is first an area play. P14b (the shipped-cluster config) is the gate; P14a prices the dedicated-port variant. **ROUND 2 SHIPPED 2026-08-02, RE-PROBE PENDING:** the detector is split across the sidecar's arm cycle — `smem_route_detect` emits its folds (`smem_route_partial_t`, 34 b), `smem_unit` registers them at the push edge and combines the verdict + writes the slot on the arm cycle. The fold cone now terminates in 35 flops placed beside the reductions instead of in the sidecar slots, at zero schedule cost (the head is still poppable at push+2). **ROUND 3 SHIPPED 2026-08-02, RE-PROBE PENDING:** the round-2 residual family is attacked by moving the write butterfly's first register row from AFTER stage 0 to the network INPUT — `butterfly_net` gains an `INPUT_REG` bit parameter (a rank ahead of stage 0 capturing the payload and the complete control set; latency = `INPUT_REG + $countones(PIPE_MASK)`), and `smem_unit`'s write instance runs `INPUT_REG = 1` + `PIPE_MASK = 4'b0100` in place of `4'b0101`. The failing segment becomes pend flops -> phase mux -> engine mux -> a register, and stage 0 moves into the middle segment (stages 0-2 -> cut after stage 2), which the campaign has repeatedly closed. Two rows still, one relocated: **schedule-invariant** (`WNET_LAT` still 2, elaboration-guarded; `tb_smem_unit` passes unmodified) and **flop-neutral** (an input rank registers the unrouted payload at the same width). **ROUND 3 HARVESTED 2026-08-02: the write-path family CLEARED; slack -0.831** at 9,034 ALM / 16,074 regs / 32 M10K / 0 DSP. The remaining violators are two unrelated sub-ns families -- the detector's per-phase row fold into `det_part_q.row_nonuni` (-0.749, the one real logic cone left) and routing tails INSIDE the 4 x 2,089 b decoupling FIFO (-0.59..-0.51, slot-0 control bits steering slot-1 writes -- wide-structure placement, zero-to-low logic depth). **ROUND 4 SHIPPED 2026-08-02, RE-PROBE PENDING:** two independent microsurgeries, one per family, both **schedule-invariant** (admission stays push+2; `tb_smem_unit` passes unmodified). (a) **Row-fold split** -- `smem_route_partial_t` replaces the pre-OR-reduced `row_nonuni[PHASES]` flags with the RAW per-phase hi-disagreement vectors `hi_dis[PHASES*WORD_HI_W]` (2 x 26 b), so `ROUTE_PARTIAL_W` grows 34 -> 84 and `det_part_q` by +50 flops, while the 26-input OR per phase moves out of the push cycle into `smem_unit`'s arm-cycle combine (`arm_row_uniform = (det_part_q.hi_dis == '0)`). The 32-lane two-sided reductions -- the actual expense -- stay where they are computed; only the cheap collapse crosses the rank, extending the round-2 pattern to its own residual. (b) **Pop-cone fan-out replication** -- `rtl/common/fifo_reg` gains `EN_REPL` (default 1 = today's single net, so every other instance is untouched), which stripes the entry array into that many bands of bits and gives each band its own `(* keep = 1 *)` copy of the enable cone (`push_fire_x` / `pop_fire_x` / `ins_oh_x`) derived from identical inputs -- the net-level counterpart of the `DONT_MERGE_REGISTER` register replicas in `tensor_stage`. `smem_unit` instantiates its queue at `EN_REPL = 4`, cutting the per-net entry-enable load from ~2,089 to ~522 for four copies of a small decrement and one-hot shift; storage, schedule and the FIFO contract are untouched and `fifo_reg`'s TB/SVA collateral passes unmodified. What round 4 asks the re-probe: does the last logic cone clear, and does replication actually move a routing-dominated family (the answer generalizes to every wide flopped queue in the tree). |
| P12 (**STALE — RE-FIT OWED at the 16-bank geometry, after P14 and the P9/P10 re-fits land**) | `synth_probe_tensor_smem_cluster` (`tensor_smem_cluster` at its default shape: CMD_DEPTH 128, SLOTS 2, ADMIT_DEPTH 12) | `rtl-tensor-smem-cluster` | `tensor_smem_cluster/expected.json`: M10K == 86, DSP == 112, fitter Successful, setup slack >= -0.833 | Resources are the easy half and are pinned as equalities because every part has been fit alone: **86 M10K = 54** (52 TMEM, P6, plus 2 command queue, P7/P8) **+ 32** (the scratchpad banks, P11), and **112 DSP** (P4). Anything else means storage was inferred behind the design's back -- the staging buffer, the admit / in-flight / descriptor `fifo_reg`s, the scratchpad's decoupling FIFO and every counter must stay in flops. The composition node itself adds zero: it contains no logic at all beyond an elaboration-time geometry check that produces no hardware. **Timing is the question, and this fit is the first that can ask it: the §5.7 streamer edge is now a real cross-module route.** At P10 both halves met a top-level pin there -- the tensor cluster's `smem_rd_en`/`smem_rd_addr` went to a virtual pin and its `smem_rd_data_q` came from the probe's shift register; `smem_unit` had not been fit at all. Three legs become measurable only here: (1) **fill address out** -- `tensor_stage`'s read-out port drives the address combinationally out of committed fill state, across the module boundary, into `smem_bank_array`'s per-bank row decode and the 2:1 port mux, a 15-bit address fanning to 32 blocks whose endpoints are in different placement regions by construction; (2) **fill data back** -- `strm_rd_data_q` is the bank array's registered output, 1,024 bits landing on the staging buffer's write fan-out, the widest single route in the design and one that crosses a region also holding 112 DSP; (3) **the acquisition round trip** -- `strm_port_busy_q` out of committed scratchpad state into the streamer's acquire decision and `smem_acquire` back into the load pop gate, thin at both ends by design and loop-free, but crossing the pair twice in one cycle. The gate is P10's two-tier 133 MHz form, carried over unchanged (constrained 6.667 ns, slack floor -0.833; local `clocks.sdc`). The tensor half's known residual is the global `stall` CE broadcast, deferred to full-SM floorplanning, and the scratchpad is structurally exempt from that freeze -- but what the SMEM half CAN move is **placement**: 86 M10K, 112 DSP and ~48 K registers is by a wide margin the largest thing fit on this device, and P9's staging-buffer margin was already thin before the scratchpad joined the floor |

## Flow

```
./submit_mult_pack.sh 3        # or 48 / 256; async, returns immediately
./submit_tensor_array.sh
./submit_ram_sdp.sh
./submit_fifo_ram.sh
./submit_tensor_cmd_fe.sh
./submit_tensor_stage.sh
./submit_tensor_cluster.sh
./submit_ram_sdp.sh smem   # P5 smem variant: 512x32/OUTPUT_REG=0, job rtl-ram-sdp-smem
./submit_smem.sh a         # P14a: ENG_WRITE_CLIENT=0, job rtl-smem-n16a
./submit_smem.sh b         # P14b: ENG_WRITE_CLIENT=1, job rtl-smem-n16b
./submit_tensor_smem_cluster.sh
ssh quartus-vm 'tail -2 builds/rtl-mult-pack-n3/run.log'   # poll
./harvest.sh rtl-mult-pack-n3 mult_pack_n3 mult_pack/expected_n3.json
./harvest.sh rtl-ram-sdp ram_sdp ram_sdp/expected.json
./harvest.sh rtl-fifo-ram fifo_ram fifo_ram/expected.json
./harvest.sh rtl-tensor-cmd-fe tensor_cmd_fe tensor_cmd_fe/expected.json
./harvest.sh rtl-tensor-stage tensor_stage tensor_stage/expected.json
./harvest.sh rtl-tensor-cluster tensor_cluster tensor_cluster/expected.json
./harvest.sh rtl-ram-sdp-smem ram_sdp_smem ram_sdp/expected_smem.json
./harvest.sh rtl-smem-n16a smem_n16a smem/expected.json
./harvest.sh rtl-smem-n16b smem_n16b smem/expected.json
./harvest.sh rtl-tensor-smem-cluster tensor_smem_cluster tensor_smem_cluster/expected.json
```

The tensor_array job also runs `common/report_paths.tcl` after the summary
STA: `<rev>.paths_full.rpt` (top 100 worst setup paths, node-by-node) and
`<rev>.paths_pairs.rpt` (worst path per register pair, 5000 pairs) at the
slow −40C corner, for hot-spot analysis. Harvest them with an extra rsync —
`harvest.sh` copies only the summary reports.

`harvest.sh` copies the reports into `results/<job>/` (gitignored), deletes
the remote `db/`, and runs `common/parse_fit.py` against the expected file
(exit nonzero = assertion violated). Harvested numbers replace the
geometry estimates in `/resources/fpga_resource_budget.md`
(estimate -> fit-confirmed) in the same change that records them.

Escalation: a P1/P2 result of 2-per-block means the 256-MAC array needs
128 DSP blocks on a 112-block device — a user decision (explicit 3-pack
IP wrapper, or fabric spill), not something to absorb silently.

## pe_pack bisection (2026-07-30 findings)

`pe_pack/synth_probe_pe_pack.sv` reproduces the tensor_pe operand
structure flat, with `MUX_B` / `ADD_OUT` parameters
(`quartus_sh -t setup.tcl <N> <MUX_B> <ADD_OUT>`, revision
`pe_pack_n<N>m<M>a<A>`). Results at N=256: full structure and add-only
FAIL exactly like the real array (fitter stops at 2-per-block); mux-only
FITS 112/112. **The product→32-bit-add fusion is what disqualifies cells
from the three-9x9 mode.** `MAX_BALANCING_DSP_BLOCKS` (the
`submit_mult_pack.sh <N> [cap]` option) is a measured no-op. Map-stage
never packs — the FITTER packs, and only just enough to fit; expect
denser (toward 86) only when other DSP consumers add pressure.

RESOLVED: `(* keep *)` on the wrapper's product wire (fusion barrier)
verified green on the full-structure probe (`expected_n256m1a1.json`:
112/112) and shipped in `prim_mult8_s.sv`. The real `tensor_array` fit
then passed (112 DSP / 0 M10K / 7,986 ALM / slack −4.98 ns) after a
second fix: `pipe_delay` pins its delay lines to fabric FFs
(`AUTO_SHIFT_REGISTER_RECOGNITION OFF`) because auto shift-register
replacement had inferred 15 M10K of `altshift_taps` RAM — a rule-2
violation. At that point timing (slack) was not asserted by any
expected.json and 150 MHz was waived (user decision 2026-07-30); those
`prim_mult8_s`/combinational-MAC numbers are now superseded — see
"MAC pipeline timing recovery" below, whose 3-stage pipeline is adopted
mainline and whose `tensor_array/expected.json` now asserts
`worst_setup_slack_ns >= 0`.

## MAC pipeline timing recovery (2026-07-30 findings, adopted mainline)

The tensor_array path report (report_paths.tcl) showed 100% of the worst
5000 pairs ending at psum_q: the single-cycle slot-mux -> shared-DSP
multiply -> 32-bit fabric add path (11.3 ns at slow -40C; -4.98 ns slack).
A synthesis-only copy of the real array with a pipelined PE (formerly
`array_pipe/`, since retired — folded into the mainline P4 probe below) was
iterated against fits:

- **2-stage** (prim_mult8_s_p2: DSP input + output registers): -0.243 ns
  (~145 MHz), 112/112 DSP, 0 M10K — packing survives registered DSP I/O,
  and the product register replaces the `keep` barrier. Residual path:
  DSP out-reg -> ~2.7 ns route to a far-placed adder LAB (3-per-block
  sharing scatters PE fabric) + ~1.0 ns DSP-vs-LAB clock skew + carry
  chain. OPTIMIZATION_MODE "HIGH PERFORMANCE EFFORT" measured WORSE
  (-0.400) — not a placement-effort problem.
- **3-stage** (adds a 16-bit fabric product re-register before the add):
  **+0.338 ns worst-corner setup, all four corners met incl. hold** —
  150 MHz CLOSED. 112/112 DSP, 0 M10K, 8,576 ALM, 26,138 registers
  (+4.1K FF vs 2-stage). New critical path is the isolation stage itself
  (p_q -> prod_r_q, 5.13 ns + 1.03 skew), as intended.

Latency: P=3 pipeline is feed-forward (the 1-cycle psum row hop is
untouched), so the constants shift rigidly: entry->commit 32 -> 35, tile
completion S+48 -> S+51, cadence 16 and throughput unchanged. PROVEN by
running the tensor_array oracle TB against the pipelined probe copy at
kLat=35 (same schedules, stall storms, randoms as the shipped-array TB).
The S+48/S+33 sim/spec renegotiation completed 2026-07-30 (spec sec 4.6.1
and the sim pin entry->commit 35 / tile completion S+51), and the 3-stage
pipeline was then **adopted into the shipped `tensor_pe.sv`/`tensor_array.sv`
mainline** the same day: the probe copy is retired (it is now a literal
duplicate of the real unit) and P4 above carries the timing assertion
going forward.
