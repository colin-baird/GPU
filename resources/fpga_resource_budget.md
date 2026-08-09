# FPGA Device-Resource Budget (DE-10 Nano, Cyclone V SE 5CSEBA6)

On-chip memory (M10K block) and DSP audit for the single-SM design, at the
**post-capacity-migration defaults** (TMEM 512 rows / 64 KB, SMEM 8192 words /
32 KB, L1 256 lines / 32 KB). This is the reference for "does the design still
fit the DE-10 Nano?"

> **PENDING REQUIREMENT (2026-08-03, not yet in the table):** the GPT-2 DRAMSim3 decode chain now launches `matmul_narrow` with a **40 KB scratchpad** (`shared_mem_size_words` 10,240) for its third B staging parity; the SimConfig default and every other workload stay at 32 KB. At 16 banks that is 640 words/bank — a **3-deep M10K cascade per bank, 48 M10K vs the fitted 32** — and the P14 SMEM fit closed at 512-word depth, so a refit at 640 is owed before the 40 KB configuration can be called synthesizable. The SMEM row below records the fitted 32 KB geometry and is unchanged.

> **Caveat — read first.** Every M10K count here — and every DSP-block count
> in the [DSP budget](#dsp-budget) section below — is an **estimate from
> block-geometry rules, not a Quartus fitter report.** The two M10K lines
> carrying the most estimation risk are **GPRF (64)** and **L1 (32)**, both
> port/width-driven: if either needs true dual port (which caps at ×20, so a
> ×32 structure must width-pair) it doubles, putting
> the total at **~306 blocks (≈55%)**. That still fits, and changes no sizing
> decision. The DSP estimate carries comparable risk (§ DSP budget: it assumes
> 3 packed INT8 multipliers per variable-precision block, unverified) — **back
> all of these numbers with a real synthesis run before quoting them anywhere
> load-bearing.**

> **Caveat — ALM vs ALUT, and the units logic estimates are quoted in.** Logic
> estimates here are in **combinational ALUTs** when they come from counting
> gates, and in **ALMs** when they come from a fit report. The two are not
> interchangeable and the device limit — **41,910** — is in ALMs. An ALM holds
> two ALUTs, but only where the fitter can pack a pair into one cell's shared
> inputs, so the achieved ratio is a placement result rather than arithmetic:
> the P11 scratchpad fit landed **52,148 combinational ALUTs in 42,701 ALMs**,
> a ratio of **0.82 ALM per ALUT** — nowhere near the 0.5 a naive halving
> assumes. **Convert an ALUT estimate to ALMs at ≈0.8**, and treat any estimate
> within ~20% of the device limit as a fit question, not an answer. Quartus's
> "Resource Utilization by Entity" table reports ALUTs, which is why per-unit
> numbers are in ALUTs while device-fit verdicts are in ALMs. This is the same
> estimate-risk class as the M10K and DSP caveat above, on the third axis.

## M10K block audit

The Cyclone V SE 5CSEBA6 has **≈557 M10K blocks** (5,570 Kbit ≈ 5.5 **Mbit**,
not MByte). Current per-structure estimate:

| Structure | Geometry | Logical | M10K | Block util |
|---|---|---|---|---|
| GPRF | 32 banks × 256 words × 32b, 2R1W (2 replicas) | 32 KB | 64 | 100% |
| L1 data | **256** lines × 128 B, 1024-bit extract width — instantiated in RTL as `rtl/core/l1_bank_array.sv`: 32 × `prim_ram_sdp_be #(WIDTH 32, DEPTH 256, OUTPUT_REG 1)`, one wrapper per **line word** and no other storage in the module, so a warp store's lane scatter is composed **in the array** through M10K byte enables rather than through a fabric read-modify-write merge. The shipped configuration uses the block's own output register (a two-cycle read), which is **exactly the shape P16 round 2 fit-confirmed 2026-08-05**: 1 M10K / 0 DSP / 17 ALM / 52 regs, slack +3.589 ns per instance. The in-context total is **FIT-CONFIRMED 2026-08-05 by P18 round 1** (`rtl-l1-data-array`): **exactly 32 M10K / 0 DSP** for the whole composed unit — one block per instance, no per-byte decomposition, no cross-block packing, no behind-the-back RAM inference. That round ran the banks with the output register BYPASSED, so **both configurations now stand fit-confirmed at this geometry** (P18 round 1 is what resolved the wrapper's AMBIGUITY 2 in the affirmative — byte enables survive the bypassed output register too), and the choice between them is a beat-schedule and timing decision rather than a resource one: P18 round 2 ships `OUTPUT_REG = 1` because the bypassed register's Tco plus ~2.5 ns of adverse block→fabric clock skew were the dominant launch cost on the unit's worst path family. **The shipped shape's composed fit (P18 final, 2026-08-05): 32 M10K / 0 DSP / 8,910 ALM / 6,414 regs, slack −1.711 ns — GATE CLOSED at a user-set −2.0 floor** after a five-round campaign (−5.764 → the −1.31..−1.71 noise band; every targeted cone cleared; 150 MHz closure re-opens at full-SM integration). The SM-facing unit (`rtl/core/l1_data_array.sv`) adds **no M10K and no DSP** — its state is ≈**5.8 K fabric FF** (operand record 1,310, the fill-source staging register 1,024, beat-group rank 383, mid-rank data 325, compose rank 562, the sequencer's three stage valids + three travelling beat one-hots 15, result rank 1,075, and the **compose tap rank** 1,153 — 5,847 total). The tap rank is the write-around write side's one cost here: the store merge's per-beat {line data, byte enables} products leave the unit registered, which is what deletes the `LINE_READ` second port grant and the whole-line read-back with it (**P18 owes a refit; the round-5 numbers below predate it**). That 1,024-bit staging register is the price of the overlapped-regrant schedule: a FILL extracts from the payload it is installing, and the regrant now overlaps the retiring operation's last two beats, so the payload must ride the beat pipeline instead of sitting in the operand record the successor's grant reloads. It is **not** the compose-in-fabric predecessor's line register returning — the 128-bit byte-enable accumulator and the compose's feedback arm stay deleted, and the store side still composes straight into the M10K write port. **What compose-in-array does NOT delete** is the merge itself: a beat's 8 lanes can still name arbitrary bytes of the line, so the 128-byte 8-way byte-priority select keeps its full width and simply terminates in the M10K write port instead of feeding a register back into itself. P15 measured the fabric form of the whole datapath at **9,739 ALM / 5,349 regs / slack −4.68 ns**; how much of that was the register and its loop is P18's ALM question. **Round 3 (harvested 2026-08-05) split the GATHER cone in two** — FABRIC-A keeps the word decode and the one-hot AND-OR extraction; a new FABRIC-B does the byte rotate and size/sign extend — adding a narrow **mid-rank of 330 flops** (`BEAT_LANES` extracted words and byte-select pairs, the shaping controls, the beat one-hot and valid, and the result metadata the stage overlap forces to travel) plus one steer flop, and moving the result latency to `BEATS + 3`: **8,707 ALM / 5,647 regs, slack −2.540 ns**, with the gather family cleared out of the violators. It also **deleted** the result rank's per-word 2:1 operation mux, since a LINE_READ is now expressed as an extraction whose word select is the beat's constant slice. **Round 4 (harvested 2026-08-05: 8,890 ALM / 6,438 regs, −1.314 ns, the compose family cleared) gives the STORE cone the analogous cut**: a **compose rank of 561 flops** on the same pipeline stage as the mid-rank (per beat lane a 32-bit word one-hot, a 32-bit placed word, a 4-bit byte-enable nibble and an active bit = 552, plus the 8-bit write-row copy and a store-beat valid), with the 128-byte 8-way priority merge and the array write moving into the existing FABRIC-B cycle. No new stage, no latency change, no cadence change — the price is the ordering window: a scatter's writes move to `G+3 .. G+BEATS+2` and the same-row-reader / fill turnaround grows 2 → 3 cycles. Round 5 (harvested 2026-08-05) elaboration-gated the redundant select-stage row equality and confirmed the noise-band closure — the gate-closed verdict above. Byte-enable granularity is 8 bits, giving 4 `wben` bits per 32-bit word — sub-byte stores are not a thing the ISA has, so the granularity costs nothing here. Note the width interaction: byte enables need a width that is a multiple of 8, which puts the block's ×40/×20 parity-carrying modes out of reach, so a byte-enabled structure gets 8,192 usable bits per block, not 10,240 — already true of this row's ×32 geometry, and a constraint on any future attempt to densify it | **32 KB** | 32 | **100%** |
| L1 tags | **256** sets x **17 b** (direct-mapped, 32-bit byte address - 8 index bits - 7 offset bits) — instantiated in RTL as `rtl/core/l1_tag_array.sv`: **1 x `prim_ram_sdp #(WIDTH 17, DEPTH 256, OUTPUT_REG 0)`** and no other storage in the module. 4,352 bits sits inside one block's 10,240 and inside its x32 SDP width at depth 256, so the claim is **exactly one block**, and the P19 probe asserts it as an equality in BOTH directions: more would mean a width/depth split or that the **256-bit VALID VECTOR** was inferred into RAM behind the design's back (the P13 verdict-sidecar class — its per-set write is a variable-index assignment into a packed vector), fewer would mean the wrapper's `ramstyle` pin did not hold at this width. **The valid bits are deliberately NOT in the RAM word**: block RAM has no reset (the wrapper's all-zero state is a POWER-UP property), so a valid bit inside the word makes "invalidate every line" a 256-cycle sweep contending for the write port against fills, where a fabric vector clears in one cycle. That vector plus the compare pipeline is ~**350 fabric FF** (256 valid bits + a 19-bit compare rank + a 20-bit result rank) and ~150-350 ALM, all of which must stay fabric — the M10K equality is what checks that. `OUTPUT_REG = 0` here is the opposite choice from the L1 data banks and for the opposite reason: the read's consumer is a 17-bit equality plus one AND, so a second read stage would buy margin it does not need and charge every L1 access a cycle it does. **FIT-CONFIRMED 2026-08-05 by P19, first fit: exactly 1 M10K / 0 DSP / 252 ALM / 350 regs, slack +1.176 ns — 150 MHz closed standalone** (register count matches the composition to the flop, so the valid vector provably stayed in fabric) | **0.5 KB** | **1** | ~43% |
| L1 miss + write bookkeeping | `rtl/core/l1_mshr.sv` (4 MSHR entries, no data plane) and `rtl/core/l1_pin_file.sv` (256 chain-pin bits and two query ports) — **ZERO M10K and ZERO DSP by design; this row is a FABRIC-FF ledger, and P20 asserts `m10k == 0` as its headline.** Neither unit instantiates an `rtl/prim/` wrapper, and both hold structures the fitter has previously tried to put in block RAM behind the design's back. **`l1_mshr` ≈ 8,030 FF** (was ≈13,150 before the fill side was narrowed to beats): the opaque request metadata 4 × 1,299 = 5,196 (the `l1_data_array` command record minus the operation and the row, which this unit already owns: size 2 + signed 1 + mask 32 + per-lane offsets 32×7 + payload 32×32 + tag 16), the entry-read rank 1,328 (metadata + the narrow record fields; the 1,024-bit line output is deleted with the buffers), the drain-candidate rank 1,329, line addresses 4 × 25 = 100, the external read-request slot 37, the valid/store/secondary/successor bits 32, the fill receipts 4, the allocate result 4. **The 4 × 1,024 = 4,096 flops of per-MSHR whole-line fill buffers are GONE**: a fetched line never enters this unit, its beats being staged in `l1_fill_skid`'s block RAM instead (spec §5.3.1's RTL note). The two ranks are the price of the two access shapes the sim has: a chain must drain at ONE ENTRY PER CYCLE, which is only true if the candidate travels with its whole record, and the fill path's id is chosen by the transport rather than by the file. **`l1_pin_file` ≈ 264 FF** (was 818 with the write half, 2,066 before the P20 round-2 re-representation): the chain-pin vector 256 and the two query pipelines 8. The whole write side is gone with the architecture that needed it — under write-around a write-through pins nothing (§5.3.1), so there is no write-ack pin vector, no outstanding-write queue, no cap and no ack port; §5.4's same-address ordering closes at the external port instead. The query muxes are `LINES`:1 over ONE bit. **Logic**, before the ≈0.8 ALM conversion: `l1_mshr`'s two one-hot AND-OR read paths dominate at roughly one ALUT per bit (~2,350 for the entry-read port, ~1,330 for the drain candidate), with the chain scans, encoders and decoders under 150 between them; `l1_pin_file` adds ~170 for the two 256:1 × 1-bit query muxes and ~130 for its two 8-to-256 pin write decoders — the queue's shift muxes, insertion one-hot and residual match left with the write half, as the 256 × 6 RMW read muxes had left with the count array before them. **FIT-CONFIRMED 2026-08-06 by P20 round 2, per-entity: `l1_mshr` 5,019 comb ALUT + 12,977 FF → 6,306 ALM needed; `l1_pin_file` 1,356 comb ALUT + 810 FF → 1,149 ALM** (both register compositions matched the then-current ledger to within a handful of flops). **Re-confirmed 2026-08-08 by P20 round 3 on the narrowed pair (write half deleted, data plane deleted): 0 M10K / 0 DSP / 5,421 ALM / 9,807 regs, +0.18 ns — both deletions landed on composition and the thin margin relieved.** The map report's mux-restructuring table attributes `l1_mshr`'s logic BY OMISSION — it finds only 24 LEs of classifiable muxes, because the read paths are one-hot AND-OR reductions the detector does not classify; the ~5K ALUT is the two read cones (≈3,700 bits of 4:1 one-hot at ~1–1.3 ALUT/bit) plus small control, closing the arithmetic. **The file's whole bill scales with RECORD WIDTH, not entry count: ~6 FF + ~2 ALUT ≈ 2 ALMs per `META_W` bit** (4 storage copies + up to 2 rank copies + both cones). The two levers this prices for the controller step: trimming the actual request record below the 1,299-bit placeholder saves ~200 ALM per 100 bits, and the drain-candidate rank (1,329 FF + ~1,330 ALUT) is a full second record copy bought for one-chain-drain-per-cycle throughput — folding drains through the entry-read port instead is a throughput-for-area trade the controller design can price.** The two rule-2 risks are named separately because the register count tells them apart: a shortfall of ~260 means the PIN LEDGER left the fabric (its whole-vector synchronous reset is why that should be impossible, and inference would also defeat it, since the ledger must clear in one cycle and serve two single-bit writes plus two queries per cycle), and ~5,196 means the MSHR FILE's wide records packed into MLABs or a block (which would break the two reads plus one write the ports need) | 0 | **0** | — |
| L1 fill staging skid | `rtl/core/l1_fill_skid.sv` — the in-order fill-beat queue between the transport and the data array's install port (spec §5.3.1's RTL note, §5.3.4), and the L1 control path's **first M10K**. One `common/fifo_ram #(WIDTH 260, DEPTH 16)` and therefore one `prim_ram_sdp` at 16 × 260 b: the record is `{MSHR index 2 b, beat index 2 b, beat data 256 b}` and the depth is the structural ceiling `NUM_MSHRS × LINE_BEATS` = 4 lines. **The block count is set by WIDTH, not by capacity:** the M10K's widest SDP configuration is ×40 (handbook table 2-7), so a 260-bit word needs **⌈260/40⌉ = 7 blocks** holding 16 × 40 = 640 bits each — 6% utilization, 4,160 bits spread over 71,680. That waste is the price of not paying 4,160 **flops**, which is what a `fifo_reg` here would cost and is exactly the `l1_mshr` fill-buffer win handed back; the alternative considered and rejected was an MLAB-mapped wrapper (~14 MLABs ≈ 140 ALM) which would be a new `rtl/prim/` wrapper carrying the full four-artifact obligation including handbook-sourced read-during-write semantics. **FIT-CONFIRMED 2026-08-08 by P21 (`synth_probe_l1_fill_skid`, its own probe — it cannot join P20, whose headline assertion is `m10k == 0`): exactly 7 M10K / 0 DSP / 385 ALM / 802 regs, slack +1.546 ns**, the `ramstyle` pin's first shallow-and-wide datapoint. FIFO control logic ≈ 100–200 ALM (pointers, the three-slot output path, the 4-bit range screen) | 4.2 Kb | **7** (fit) | ~6% |
| SMEM | **16 banks × 512 words × 32b** (spec §5.7's phased service geometry: the 32-lane warp is served in 2 lane phases of 16 through a 4-stage butterfly) — instantiated in RTL as `rtl/core/smem_bank_array.sv`: 16 × `prim_ram_sdp #(WIDTH 32, DEPTH 512, OUTPUT_REG 0)`, one wrapper per bank and no other storage in the module. Each bank needs **2 depth-cascaded M10K** (the block's x32 SDP mode tops out at 256 rows), so the total stays **32 M10K** — same count as the retired 32-bank shape, different reason. The per-bank pair is **FIT-CONFIRMED 2026-08-02** (`ram_sdp` smem configuration: exactly 2 M10K / 0 DSP, slack +1.719 ns — the depth cascade lands as predicted); the in-context `m10k == 32` total remains a geometry claim until the P14 fit lands (`SYNTH-PENDING`), asserted by `smem/expected.json`: FEWER than 32 means the fitter cross-block-packed the cascade or the shared read row (the TMEM 64→52 mechanism) — a finding that shrinks this row, not a failure; MORE than 32 is a rule-2 violation (fabric state inferred into RAM — the exact failure the 32-bank endpoint hit, see below). The SM-facing unit (`rtl/core/smem_unit.sv`) adds **no M10K and no DSP** — all state is fabric registers, ≈**13.7 K FF**: the SIMT decoupling FIFO is an `rtl/common/fifo_reg` at 4 × 2,089 b = **8,356 FF** (deliberately flops: 4 × 2,089 b in block RAM would burn ~53 M10K at 1.5% occupancy), and the unit's own state is ≈**5.4 K FF** (the detector split's rank accounts for 85 of them, inside the rounding of the ≈13.7 K total) — pending lane words 32 × 30 = 960, pending store data 32 × 32 = 1,024, the lane-indexed result gather 32 × 32 = 1,024, the residual mask 32, the election's gather rank 31, delivery rank 1 ≈100 and rank 2 ≈75 (serve mask, 4-bit bank + 16-wide one-hot, 9-bit row, winner position one-hot + phase one-hot + 4-bit winner XOR), the write butterfly's two register rows ≈1,360 (2 × 16 × 42 b of payload plus travelling controls — as of the P14 round-3 response one of the two is `butterfly_net`'s `INPUT_REG` rank ahead of stage 0 rather than a `PIPE_MASK` cut after it, which RELOCATES the row without resizing it: an input rank registers the unrouted payload at the same 16 × 42 b and carries the same travelling controls, so the flop cost is **net zero** and the flight time stays 2), the read butterfly's one `PIPE_MASK` row ≈520 (16 × 32 b plus controls), the capture stage and its read-alignment rank ≈72, the **flattened verdict sidecar ≈162** (4 slots × 29 b of `smem_route_ctrl_t` — one shared mode/value plus a 9-bit row and an OOB bit per phase — as a packed vector with per-slot decoded-enable writes and a case read mux, so nothing is left for RAM inference to match; 4 ready bits, mirror pointers, arm register; **plus the detector's intermediate rank, +85** — `ROUTE_PARTIAL_W` = 84 b of `smem_route_partial_t` captured at the push edge, plus the armed entry's `is_load` bit: the P14 round-2 split that stops the 32-lane fold cone from having to reach the slot registers inside the push period, plus the round-4 **row-fold split** that widened the record from 34 b to 84 b, **+50 FF**, by carrying each phase's `WORD_HI_W` = 26 b row fold RAW instead of pre-OR-reduced — the reduction moves to the arm cycle's combine and the schedule does not change. That 85-flop rank is the whole flop cost of both splits), the 2-bit `pop_phase_q` phase sequencer, the store-landing shadow and ~15 other control bits. **LOGIC AREA — the narrowing is first an area play; P14 pins it.** History in brief (full round-by-round record: `resources/project_status.md` § RTL Bring-Up): the arbitrary single-cycle 32-lane scatter was **REFUTED by P11** (42,701 ALM full-width unplaceable; 27.1 K ALM redesign unroutable); the fixed-mapping 32-bank successor closed resources but not timing across five P13 rounds, ending 2026-08-02 at **11,888 ALM / 17,755 regs / slack −1.114 ns / 33 M10K** — the endpoint's `m10k` failure was the round-5 verdict sidecar's unpacked array inferred into a block RAM, which the flattened sidecar above fixes structurally. The 16-bank rebuild retains that pipeline structure (sidecar, two-cycle election, two delivery ranks, two write-network rows + one read row) at HALF the network width — the halved butterflies, detector folds and issue fan cones are the dominant ALM and timing cones, so the expectation is a meaningful ALM drop below 11,888 and easier closure. **P14 round 1 (2026-08-02) delivered the area and resource half**: P14b 9,316 ALM (−21.6%) / 32 M10K exact (nothing RAM-inferred — the flattened sidecar held) / 0 DSP, but slack **−1.416 ns**, the dominant family being the detector fold cone into the sidecar slots. The **round-2 response splits that cone at a register rank** (the first 35 of the flops above) and cleared the detector family outright (slack −1.416 → −0.721 ns); the **round-3 response swaps the write network's stage-0 cut for an input rank** (the net-zero relocation above) and cleared the write family, landing at −0.831 ns / 9,034 ALM / 16,074 regs / 32 M10K. The **round-4 response is two independent sub-nanosecond fixes**: the **row-fold split** above (+50 FF, aimed at the −0.749 ns `det_part_q.row_nonuni` cone) and **entry-enable replication inside the decoupling FIFO** (`fifo_reg`'s new `EN_REPL` = 4 at this instance, aimed at the −0.59..−0.51 ns routing tails inside the 4 × 2,089 b array). The FIFO replication adds **no flops** — the storage, the schedule and the contract are untouched; it costs four copies of a `CNT_W` decrement and a `FIFO_DEPTH`-wide one-hot shift (a handful of ALMs) plus the `keep`ed replica nets, and cuts the per-net entry-enable load from ~2,089 to ~522. **P14b PASSED 2026-08-02 at the re-based gate** (user decision: slack floor −1.2 under the 150 MHz overconstraint, ~127 MHz achieved; final closure re-opens at full-SM floorplanning): round 4 measured **8,936 ALM (−24.8% vs the 32-bank endpoint) / 16,037 regs / 32 M10K exact / 0 DSP** — the narrowing's area goal delivered and every targeted logic cone cleared. | **32 KB** | 32 | 100% (as 16 × 2-block cascades) |
| TMEM | 32 banks × **512** rows × 32b | **64 KB** | **52** (**FIT-CONFIRMED 2026-07-30**, was 64 by per-instance geometry — see the packing note under Planned physical organization) | ~98% |
| IMEM | 2048 × 32b | 8 KB | 8 | 100% |
| SFU table | 1040 × 32b, **one shared true-dual-port BRAM** for both lanes (spec §2.3.4: "one true-dual-port BRAM36... each +2 lanes adds one BRAM36 replica") | 4 KB | 6 | ~68% |
| Reconvergence stack, FIFOs, MSHRs | — | ~36 Kb | ~12 | — |
| Tensor orchestrator FIFO | 128 entries × **48 b** RTL command records — **record width pinned 2026-07-31** as `tensor_pkg::tensor_cmd_t`: op type 2 b + warp 3 b + issue-resolved TMEM row 12 b + `tmma_hi` 1 b + two SMEM byte bases 15 b each (the sim `TensorOp`'s extra fields — the raw `imm12`, pc, raw instruction, issue cycle — are trace/debug-only and RTL omits them). `tensor_fifo_depth`, 2026-07 wait_group sizing; the old 16-deep FIFO fit in registers. The command front-end (`rtl/core/tensor_cmd_fe.sv`) wraps this queue with a second, **flop-based** queue — the 8-entry in-flight queue holding taken-but-not-completed ops, an `rtl/common/fifo_reg` at 8 × 48 b ≈ 384 FF — which adds **no** M10K and no DSP; probe `rtl-tensor-cmd-fe` (P8) **FIT-CONFIRMED 2026-07-31**: M10K still 2 / 0 DSP, 293 ALM / 557 regs, slack +0.734 ns — the in-flight queue stayed in flops (memory inference would be a rule-2 violation) and the packed-struct port is Quartus-accepted | 6 Kb | **2** (48 b exceeds the M10K's widest ×40 SDP mode, so the backing store width-pairs; probe `rtl-fifo-ram` (P7) **FIT-CONFIRMED 2026-07-31**: 2 M10K / 0 DSP, slack +0.968 ns) | — **Composition finding (P12, 2026-08-02): in the composed cluster the fitter lands this store in ONE M10K (ports unchanged at 48 b) — the unit-scale 2 (P7/P8) stands for standalone builds; the composed total is 85.** |
| Tensor operand staging buffer | 2 tile-pair slots × (256 B weight tile + 256 B activation tile) = **1 KB ≈ 8 Kb of fabric REGISTERS**, plus a three-stage read-out (index capture → registered one-hot select → 40-term AND-OR mux, two ports) and a **512-bit-wide write path** (`rtl/core/tensor_stage.sv`, spec §4.6.1: a fill read is one 16-bank row = 64 B, 8 reads per tile pair), with a 512-bit TMEMLD assembly register (`burst_hold_q`) beside it. **Deliberately not block RAM — see the verdict below.** Probe `rtl-tensor-stage` (P9) **FIT-CONFIRMED 2026-08-02 at the narrowed geometry**: 0 M10K / 0 DSP / 5,848 ALM / 10,378 regs, slack **+0.339 ns** — the halved 512-b write fan-out relaxed the prior +0.067 ns thin margin; the ALM growth (+1,250) is the ADMIT_DEPTH 12 queue, the burst assembly register and the group-remap muxes | 1 KB | **0** | — |
| **Tensor cluster (`rtl/core/tensor_core_cluster.sv`) — last FIT-CONFIRMED 2026-08-01 at the 32-bank streamer shape; STALE, RE-FIT OWED at the narrowed geometry** | The hierarchy node wiring `tensor_cmd_fe` + `tensor_stage` + `tensor_seq` + `tensor_drain` + `tensor_array` + `tensor_mem` into one synthesizable block (spec §4.6.1/§7.1/§4.3/§5.7). It adds **no storage of its own** — its only logic is the 1,024-bit 2:1 overwrite-payload mux, which now composes a TMEM row from the 2-beat TMEMLD burst ({live 512-b beat, `burst_hold_q`'s held beat}) — so its cost is the sum of the rows above plus the DSP budget's array row: **54 M10K** (52 TMEM + 2 command queue) and **112 DSP**. FF population, likewise summed from the harvested per-unit fits: ~21.7 K (`tensor_array`: the harvested 26,138, plus the ~260 FF beat-bus input register stage added 2026-07-31 — see the D3 note below — minus the ~4.7 K the 20-bit partial-sum narrowing removes) + ~4.2 K (`tensor_mem`) + ~0.6 K (`tensor_cmd_fe`) + ~9.1 K (`tensor_stage`, net of its probe's ~1.1 K of scaffolding) + the flop-only `tensor_seq`/`tensor_drain` counters and descriptor queue ≈ **35 K registers**; ALMs ≈ 7.1 K (8,576 less the ~1.5 K of carry chain the narrowing removes) + 3.1 K + 0.3 K + 4.6 K ≈ **15 K**. `tensor_cmd_fe`'s `INFLIGHT_DEPTH` is pinned at **16** here (up from the unit default 8) — 8 admit + 4 started-but-not-completed + 4 margin — which grows its in-flight `fifo_reg` from ~384 to ~768 FF and still adds no M10K. Probe `rtl-tensor-cluster` **FIT-CONFIRMED 2026-07-31** (seventh fit of the timing campaign): 54 M10K / 112 DSP exactly as pinned (rule 2 holds at cluster scale), **15,559 ALM / 36,027 registers** — both ~4% below the sum-of-parts estimates. **Timing: gated at 133 MHz (7.5 ns, two-tier policy — see the probe row below);** the 150 MHz residual is −0.661 ns, dominated by the global `stall` CE broadcast, an SM-level question deferred to full-SM floorplanning. | — | **54** — ***not additive to the total below***: these are the TMEM and orchestrator-FIFO rows above, re-totalled at the cluster boundary. The node itself adds zero blocks | — |
| Copy engine | 8 × 128 B line buffers (`copy_engine_max_inflight`, spec §4.6.2) + 16-entry command FIFO (~110b RTL descriptor records: two bases, stride, packed shape, warp; sim extras are trace-only) ≈ 8 Kb + 1.8 Kb | ~1.3 KB | ~2 | — |
| **Total** | | | **≈218** | |

**≈218 of ≈557 M10K blocks (≈39%).**

### Verdict — the operand staging buffer is FLOPS, not M10K or MLAB (2026-07-31, settled; do not re-litigate)

**Decision: a flop array.** ~8 Kb of fabric registers, CE-gated by the freeze
discipline and read out through muxes. Contract rule 2 is satisfied trivially:
no RAM, no ROM, no wide multiply, so no `rtl/prim/` wrapper is instantiated and
none is owed.

**Why the M10K form was rejected — geometry, not preference.** A fill read is a
whole aligned bank row: `shared_mem_banks × 32 b` = **512 bits landing in one
cycle** (spec §4.6.1's full-bandwidth fetch at the 16-bank geometry), and the
fill schedule is pinned with no drain slack, so the write cannot be spread
across extra cycles. The M10K's widest simple-dual-port port is **×40**
(CV-52002 Tables 2-6/2-7, quoted in the `prim_ram_sdp` header), so a 512-bit
write port would need ~13 blocks ganged **purely for width** on a structure
holding 8 Kb total — and the read
side, which must serve 128-bit tile rows on two ports at once, would need its
own gang on top. That is roughly 5% of the device's M10K population spent to
store 1 KB.

**Why MLABs were rejected.** They would mean a new `rtl/prim/` wrapper — four
artifacts, documented power-up and read-during-write semantics, its own fit
assertion — for 1 KB of storage, on the tree's least-load-bearing memory.

**What the flop form costs instead.** ~8 K registers plus two SLOTS·DIM read
muxes and the 512-bit write fan-out. **The mux, not the storage, was the
risk** — and P9's first pass confirmed it: 0 M10K / 0 DSP / 4,211 ALM /
9,966 regs, fitter Successful, but **−0.341 ns**, with the unit's own worst
path `{a,w}_swz_q → {a,w}_rd_data_q` at **−0.267 ns** (swizzle-key XOR + 32:1
select + 128-bit mux + bypass qualification in one cycle). The pre-approved
remedy was applied **2026-07-31**: the read-out is a registered one-hot SELECT
stage (5:32 decode → 40-bit one-hot) feeding a flat AND-OR MUX stage. The §2.2 un-permutation then moved to the fill WRITE path, so
no key and no XOR remain on the read side at all.

The P10 cluster fit found the remaining violating family entirely in the
CROSS-MODULE leg feeding that SELECT stage (`tensor_seq`'s counters →
`tensor_stage.w_rd_sel_q` / `w_rd_byp_q`), so a third stage was added: an
**INDEX CAPTURE** register on the port's own enable/slot/row, ahead of SELECT.
The read-out is therefore three cycles, `TENSOR_RD_LEAD` is 3, and the
sequencer's lookahead is `str_ready_next3`.

The third stage also **removed** the read-during-write bypass rather than
deepening it. The deeper read-out moves the index earlier while the MUX cycle
stays pinned to the array beat, so the fill walk and the beats that read it hold
their relative positions and no beat is muxed while its row is still on the SMEM
return bus. Deleting the bypass takes 8 × 128-bit AND-OR terms and a 3-bit key
XOR off the `w_rd_sel_q`/`w_rd_byp_q` endpoint the P10 fit was failing on, and
the §2.2 key now has no read-side consumer at all. The A-low margin is exactly
0, so the window arithmetic is re-derived from the elaborated parameters and
enforced by an elaboration-time guard in `tensor_stage.sv`; the binding term is
the fill's LENGTH (`FETCH_PER_TILE - 2`), not the read-out depth.

**The storage medium did not change and does not need to: the ×40 SDP port limit
above is unmoved by any timing result.** Net register cost of the two splits is
+82 for SELECT/MUX, +12 for INDEX CAPTURE (2 ports × {1 enable + 1 slot bit + 4
row bits}), −11 returned by the bypass deletion (2 × {1 hit + 3 sub-index bits}
plus the 3-bit read-side key copy) at the shipped shape. (P9's *worst* path, −0.341 ns, was the probe
harness's own single-cycle stimulus-decode + 350-bit fold XOR, not the design;
the harness now registers its decode and pipelines the fold.)

*(SFU table sizing: TDP caps native block width at ×20 — 512×20 is the widest
true-dual-port mode; the ×32/×40 modes are SDP-only (CV-52002 Tables 2-7/2-8,
quoted in the `prim_ram_sdp` header) — so a 32-bit-wide shared table needs
width-paired blocks, 16 of each block's bits used per pair at 512 words deep
(8,192 usable bits / 16 bits) → `ceil(1040/512) = 3` pairs = **6 M10K blocks**,
~68% filled. The alternate, non-shared reading — 2 independently-ported
lanes, each its own private ×32 single-port copy at `ceil(1040/256) = 5`
blocks — would instead total **10 blocks**. Spec §2.3.4 ("one true-dual-port
BRAM36... each +2 lanes adds one BRAM36 replica") specifies the shared
reading, used above.)*

## Why the 128 → 256 word/bank doublings cost zero blocks

The M10K geometry rules that made *that* migration free (and, by the same
arithmetic, why the later **TMEM 256 → 512** does not — see below):

- One M10K holds **10,240 bits raw / 8,192 usable** bits in its native **×32**
  configuration — i.e. **256 words × 32 bits**. (Max width is ×20 in true-dual-
  port mode — 512×20; the ×32/×40 modes are SDP-only.)
- A per-bank structure occupies **at least one block per bank**, and one block
  spans **256 words** natively at ×32.
- Before the migration, SMEM and TMEM banks each held **128 words = 4,096 bits**
  — **half** the block. They already cost one M10K per bank (the one-block-per-
  bank minimum), so the second half was simply unused.
- **Doubling either to 256 words/bank fills that unused half — zero additional
  blocks.** SMEM 16 → 32 KB and TMEM 128 → 256 rows both move from 50% to 100%
  M10K utilization at the same 32 blocks apiece. (SMEM has since narrowed to
  **16 banks × 512 words** — same 32 KB, same 32 blocks, now as a two-block
  depth cascade per bank: the same one-extra-address-bit arithmetic as TMEM's
  256 → 512 below.)
- **The L1 data array is the same story, only more so.** Its 1024-bit extract
  width forces 32 parallel blocks, each contributing 32 bits per line — so each
  128 B line consumes one word in every block. At 32 lines (4 KB) the blocks
  sat at 12% depth; growing to **256 lines (32 KB) fills all 256 words per
  block at the same 32 M10K** — the direct-mapped index widens from 5 to 8
  bits, the tag shrinks correspondingly, and no new comparators or ports are
  added. This is the whole reason the
  64×128 re-tile (which needs 24 KB SMEM and 256 TMEM rows) carries no BRAM cost
  and why the previously-planned IMEM 8 → 16 KB bump (+8 M10K) was **retired** —
  `TMEMBASE` collapsed the duplicated warp arms, so `.text` no longer overflows
  8 KB.

### Why TMEM 256 → 512 rows is *not* free (+32 M10K)

The free-doubling argument above runs out at exactly one block per bank. A
TMEM bank at 256 rows × 32b holds **8,192 bits = one M10K, 100% filled** — the
unused half is gone. Going to **512 rows × 32b = 16,384 bits** therefore needs
a **second block per bank**: TMEM **32 → 64 M10K**, the single largest line
item in the audit after GPRF, and the reason the total moved ≈190 → ≈222.
Depth-cascading two ×32 blocks per bank adds only the high address bit's
block-select mux and no extra ports, so the 1R1W obligation of spec §7.1 is
unaffected. The capacity buys per-warp accumulator **double-buffering** — two
256-row parities, so a warp's epilog can read one parity's retired rows while
the array accumulates the next SM tile into the other (spec §7.1, §9.1).

**Planned physical organization.** Those two blocks per bank are not a depth
cascade in the RTL: TMEM is built as **2 row-parity slices per bank × 32 banks
= 64 instances of `prim_ram_sdp` at 256×32**, splitting even from odd rows so
the accumulate read-modify-write (which needs 1R+1W of its own, on top of
`TMEMRD`'s read) alternates parities every drain cycle. **M10K total is
unchanged at 64** — the slices are exactly the two blocks the depth cascade
would have cost, differently addressed. A **4-way split (halves × parity) was
evaluated and rejected**: 128-row slices only half-fill an M10K, so the same
capacity would cost **128 blocks (+64)**, and the conflict-freedom it buys is
already delivered by the issue-time parity gate. Recorded as a data-driven
fallback should the gate counter ever show otherwise. The slices are
instantiated with **`OUTPUT_REG=0`** — the wrapper's internal output register
has no clock enable and would drop a datum under back-to-back reads followed
by a writeback-stall freeze — so each read path's second stage is a unit-owned
CE-gated fabric register instead: **+1,536 FF** (512-bit accumulate capture +
1,024-bit TMEMRD capture), M10K count unchanged; probe `rtl-tensor-mem` (P6)
is the fit datapoint for this form.

**FIT-CONFIRMED 2026-07-30 (P6): the unit maps to 52 M10K, not 64 — the
fitter beats the per-instance geometry by 12 blocks.** Each slice is still
its own 256×32 SDP `altsyncram` (P5's standalone 1-block figure holds), but
in context the fitter packs SAME-CONTROL instances into shared physical
blocks: within one (parity, column-half) group the 16 columns have provably
identical read/write addresses and write enables, so their 512 data bits
pack across the ×40 block boundary at `ceil(512/40) = 13` blocks per group,
4 groups = **52 blocks at ~98% fill**. DSP 0, 3,139 ALMs, 4,167 registers,
worst setup slack **+0.534 ns — 150 MHz closed**. The audit line above and
the totals use the fit number. One more mapping observation recorded in the
`prim_ram_sdp` header: the inferred mixed-port read-during-write mode came
out **"Old data"** (matching the behavioral template exactly), stronger than
the DONT_CARE default the IP parameter table describes — the wrapper's
UNDEFINED collision contract is unchanged (consumers still must not rely).


### Beat-bus input register stage (2026-07-31, adopted mainline; D3)

The cluster fit (P10) measured the cross-module beat hop
`tensor_stage.w_rd_data_q -> tensor_pe.w_slot_q` at **-1.497 ns**: the staging
buffer's fabric FFs and the DSP-column-pinned PEs are pulled apart by cluster
placement pressure, and Quartus Lite offers no floorplan control. The same
reg->PE hop closes standalone (P4, +0.338 ns), so the remedy is structural —
**one register stage on each beat bus at `tensor_array`'s own edge**
(`TENSOR_ARRAY_IN_STAGE = 1`, ~2 x 129 = ~260 FF). The cross-module hop then
terminates at the array's edge flop and the DIM-wide broadcast runs inside the
array's placement domain — the exact topology P4 measured.

Cost: ~260 FF and **+1 cycle of array latency** (`TENSOR_ARRAY_LAT` 35 -> 36,
`TENSOR_TMMA_LAT` 54 -> 55). The timing model is NOT changed to match, so this
is standing **divergence D3**, the peer of `tensor_drain`'s D2: uniform across
every TMMA and schedule-shape-preserving (the DIM-cycle cadence and both beat-run
lengths are untouched; only completion-chained quantities move, so the
TMEMZ/TMEMLD interleave bubbles go 39/41 -> 40/42). Full argument in
`rtl/core/tensor_array.sv`. **P4's fit predates this and a re-fit is owed.**

### In-array partial-sum narrowing, 32 → 20 bits (2026-07-31, adopted mainline)

`tensor_array` emits the **raw** tile product (the cross-tile `+=` is TMEM's
RMW), so every partial sum on the PE grid is a dot product of at most `DIM`
signed INT8 products: `|sum| ≤ 16 × 16,384 = 2^18`, reached exactly by an
all-(−128)·(−128) column. `TENSOR_ARRAY_PSUM_W = 2·ACT_W + clog2(DIM) = 20`
covers it (signed 19 misses by one count), so the psum ports, all 256 PE psum
registers, the de-skew triangle and the output row capture are 20 bits wide and
`out_row_data_q` is 320 bits. The widening to the spec's INT32 is a per-lane
sign-extension wired in `tensor_core_cluster` — no register, no arithmetic —
and the narrowing is **bit-exact**, verified against `execute_tmma_tile()` at
both extremes (+262,144 and −260,096).

Expected savings (geometry arithmetic, **not** a fit): 12 bits × (256 PE psum
registers + 120 de-skew stages + 16 output lanes) ≈ **−4.7 K registers** off the
array's 26,138, and 12 fewer adder bits per PE ≈ **−1.5 K ALMs** of carry chain
(2 adder bits per ALM) off its 8,576, with **no change to DSP or M10K** — the
multiply is untouched at 16 bits, so `tensor_array/expected.json`'s DSP ≤ 112 /
M10K == 0 assertions stand as written. Shortening the carry chain also relieves
the exact path `prod_r_q` was added to protect, so the +0.338 ns margin should
grow. **SYNTH-PENDING: folded into the owed re-fit above.**

## DSP budget

The 16×16 weight-stationary systolic array is the dominant DSP consumer: 256
INT8×INT8→INT32 MACs (one per PE). A Cyclone V variable-precision DSP block
packs **~3 9×9 multipliers** in INT8 mode, so the array alone needs
`ceil(256 / 3) ≈ 86` of the 5CSEBA6's **112 DSP blocks (≈77%)** — before
adding the scalar multiply unit (`num_multiply_lanes`, default 4) and the SFU
(`num_sfu_lanes`, default 2 DSP48-equivalent lanes), which push total
utilization to **≈80%+**. That is **not** a comfortable margin: it holds only
if the array's MACs actually pack 3-per-block as assumed, and it leaves
little room for the 4 multiply lanes and SFU without spilling some INT8 MACs
into ALM-based (fabric) multipliers instead of DSP blocks. DSP is a real
constraint at single-SM scale, not free headroom — see the caveat above; this
86-of-112 figure is a geometry estimate, not a Quartus fit.

### `rtl/prim/` wrapper ledger

| Wrapper | Instances | Mapping | DSP/M10K est. | Status |
|---------|-----------|---------|---------------|--------|
| `prim_mult8_s` (signed 8×8→16, combinational) | 0 shipped (retained for `rtl/synth/probes/pe_pack/`'s packing-bisection record and its own exhaustive TB; superseded in `tensor_pe` by `prim_mult8_s_p2` 2026-07-30) | inference template, `multstyle = "dsp", keep` (the `keep` is a load-bearing fusion barrier — see below) | 1 DSP multiplier / 0 M10K per instance ⇒ 86–112 blocks for 256 (fitter packs on demand) | **FIT-CONFIRMED 2026-07-30** (historical, pre-pipeline): array fit 112/112 |
| `prim_mult8_s_p2` (signed 8×8→16, 2-stage: operand + product registers, en-gated) | 256 (one per `tensor_pe` — **shipped mainline as of 2026-07-30**) | inference template, `multstyle = "dsp"`, NO `keep` — the product register is the fusion barrier and maps into the DSP output register bank | 1 DSP multiplier / 0 M10K per instance ⇒ same 86–112 blocks for 256 (3×9×9 packing preserved with registered I/O) | **FIT-CONFIRMED 2026-07-30** via the shipped `tensor_array` fit (P4): 112/112 DSP, 0 M10K |
| `prim_ram_sdp` (simple-dual-port RAM, 1W+1R, one clock; `OUTPUT_REG` selects a 1- or 2-cycle read) | 64 shipped (the `tensor_mem` row-parity slices, at `OUTPUT_REG=0` — see the packing note under Planned physical organization), **plus 32 shipped 2026-08-01** (the `rtl/core/smem_bank_array.sv` scratchpad banks, 256×32 at `OUTPUT_REG=0` — the pinned 1-M10K shape), plus 1 per `rtl/common/fifo_ram` instance (also `OUTPUT_REG=0`; 128×48 at the orchestrator command-queue shape), **plus 1 shipped 2026-08-05** (the `rtl/core/l1_tag_array.sv` tag store, **256×17 at `OUTPUT_REG=0`** — a narrower word than any other instantiation, and the first below the block's x32 SDP width, so P19's `m10k == 1` is also this wrapper's width-headroom check); the storage element every remaining banked structure (GPRF/L1 data/IMEM) is to be built from | M10K inference template (single clocked process, registered read address, optional output register), `ramstyle = "M10K"` | 0 DSP / 1 M10K per instance (256×32 SDP, 100% fill); **2** at 128×48, where the width exceeds the ×40 SDP mode | **FIT-CONFIRMED 2026-07-30** via probe `rtl-ram-sdp` (P5): 1 M10K / 0 DSP / 17 ALM / 51 regs, worst setup slack **+3.55 ns** at OUTPUT_REG=1. The 128×48 shape is **FIT-CONFIRMED 2026-07-31** via P7 (`rtl-fifo-ram`): 2 M10K / 0 DSP / 106 ALM / 191 regs, slack **+0.968 ns** |
| `prim_ram_sdp_be` (simple-dual-port RAM with per-byte write enables, 1W+1R, one clock; same `OUTPUT_REG` knob, byte size pinned to 8) | **32 shipped 2026-08-05** (the `rtl/core/l1_bank_array.sv` L1 data-array banks, 256×32 at `OUTPUT_REG=1` — one per line word, composing a warp store's lane scatter inside the array instead of through a fabric read-modify-write merge). `OUTPUT_REG=1` is the shipped configuration, which is P16's exact shape; **both settings are fit-confirmed** — P16 round 2 at `OUTPUT_REG=1` and P18 round 1 at `OUTPUT_REG=0` (AMBIGUITY 2 resolved), 1 block per instance either way, so the setting is a schedule/timing choice with no resource consequence | **Explicit `altsyncram` instantiation with `byteena_a`** (`DUAL_PORT`, `byte_size` 8, `width_byteena_a` = WIDTH/8, `ram_block_type` "M10K", `read_during_write_mode_mixed_ports` "DONT_CARE", `power_up_uninitialized` "FALSE", no init file), selected by the `PRIM_RAM_SDP_BE_ALTSYNCRAM` macro the Quartus project defines; a separate behavioral model serves Verilator and yosys. **Inference is REFUTED here** — see the P16 row: the byte-enabled inference template mapped to 4 blocks, not 1. This is the one wrapper whose artifacts 1 and 2 are different texts, so only the fit can check the mapping half | 1 M10K / 0 DSP per 256×32 instance — the claim being that byte enables cost **nothing** over `prim_ram_sdp`'s fit-confirmed 1 block | **FIT-CONFIRMED 2026-08-05** via P16 round 2 (`rtl-ram-be`): **1 M10K / 0 DSP / 17 ALM / 52 regs, slack +3.589 ns** at OUTPUT_REG=1 — identical footprint to P5's plain wrapper, so byte enables cost nothing, and the L1 data row's 1-block-per-word geometry stands at the configuration it ships. **P18 round 1 (2026-08-05) additionally confirms the bypassed form** — 32 instances at `OUTPUT_REG=0`, exactly 1 block each — so both settings are fit-confirmed and the L1 banks' move back to `OUTPUT_REG=1` in P18 round 2 changes no number in this row. Round 1 of P16 (inference) FAILED at 4 M10K (per-byte-lane decomposition — the number the L1 row would have multiplied to 128); the explicit mapping is what made it 1 |

**Probe results (Quartus Prime Lite 24.1std, 5CSEBA6U23I7, fit reports in
`rtl/synth/probes/results/`, gitignored; numbers recorded here):**

| Probe | Result | Reading |
|-------|--------|---------|
| P1 (3 inferred mults) | **3 DSP** (no packing), slack −0.99 ns | fitter does not pack when DSPs are abundant; unregistered-DSP + fold path misses 6.67 ns even at N=3 |
| P2 (48) | **48 DSP**, slack −3.7 ns | same (probe fold tree deepens the path; timing numbers here are probe-polluted) |
| P3 (256, standalone) | **fits: 112/112 DSP** (avg 2.29/block ⇒ some blocks hold 3), slack −6.3 ns | >2-per-block packing exists under resource pressure, at 100 % DSP with zero left for multiply unit/SFU |
| P4 (`tensor_array`, the real structure, pre-`keep`-fix; **also pre-input-register — re-fit owed**) | **DOES NOT FIT**: synthesis maps 256 mults → **128 blocks (2/block)**, fitter cannot place 16 of them (112 available) | in the array's operand structure the fitter achieves only 2-per-block; the 86-block geometry estimate is refuted in context |
| P5 (`synth_probe_ram_sdp`, one `prim_ram_sdp` 256×32 `OUTPUT_REG=1`) | **1 M10K / 0 DSP**, fitter Successful, slack **+3.55 ns** (17 ALM / 51 regs) | does a 256×32 simple-dual-port array actually land in **one** M10K at 100% fill (rather than a width-paired block-pair or MLABs), and does the block's own output register close 150 MHz? This is the per-instance unit the entire M10K audit above multiplies. |
| P16 (`synth_probe_ram_sdp_be`, one `prim_ram_sdp_be` 256×32 `OUTPUT_REG=1`) | **ROUND 1 HARVESTED 2026-08-05 — RESOURCE ASSERTION FAILED: 4 M10K vs 1** (0 DSP / 18 ALM / +2.799 ns, fitter Successful). **ROUND 2 (explicit `altsyncram` + `byteena_a`, with `rdcontrol_reg_b` "CLOCK0") HARVESTED 2026-08-05 — ALL ASSERTIONS PASS: 1 M10K / 0 DSP / 17 ALM / 52 regs, slack +3.589 ns.** Byte enables cost nothing over P5's plain wrapper (17 ALM / 51 regs / +3.55 ns) — the subtraction the probe existed to make. One flow-fix on the way: with `rden_b` connected, `rdcontrol_reg_b` defaults to CLOCK1 and demands a second clock (error 272006); pinned to CLOCK0 in both arms. | Quartus Prime Lite 24.1std did **not** recognize the byte-enabled inference template: the map stage decomposed the per-lane write loop into four independent 256×8 `DUAL_PORT` altsyncrams, one per byte lane (Info 276029 ×4, each WIDTH_A=8 / NUMWORDS=256, RDW mode OLD_DATA), instead of one 256×32 block with `byteena_a`. Functionally correct, physically 4× — at the L1 array's 32 instances that is 128 M10K against a 32-block row. The user-decided response is the pre-declared fallback: artifact 2 becomes an **explicit `altsyncram` + `byteena_a`** instantiation, with a separate behavioral model for the simulation frontends. Round 2 re-asks the same question of the explicit mapping; 4 blocks again would mean the selector macro never reached the wrapper. Timing is not the question here — round 1 closed with +2.799 ns of margin even at 4 blocks |
| P17 (`synth_probe_mem_cluster`, the composed `lsu_mem_if` + `mem_bus_wrapper` external-memory path) | **Pre-narrowing shape harvested 2026-08-05: all assertions pass, 0 M10K / 0 DSP / 4,634 ALM / 12,170 regs, +0.567 ns.** **NARROWING REFIT (write-around + beat-granular transport) FAILS the zero slack gate — ESCALATED 2026-08-08 after two rounds: −0.947, then −1.332 with the fan-out remedy (measured ineffective and reverted).** Resources fell as composed (3,748 ALM / 8,562 regs, −3.6 K regs vs the line-assembled shape) and `m10k == 0` held; the violating family is the read screen's comparator bank into the take term's enable/select tree. **ROUND 3 (registered screen verdict, user-decided) HARVESTED 2026-08-08 — ALL ASSERTIONS PASS: 0 M10K / 0 DSP / 3,716 ALM / 8,502 regs, +0.711 ns — 150 MHz closed standalone.** The comparator depth was the whole family; the +1 read-submission cycle is the registered divergence paid for the cut. Records in `rtl/synth/probes/README.md` P17 | does the transport's all-flops storage discipline hold under the fitter (M10K == 0 is the rule-2 assertion — six `fifo_reg` queues incl. the 4×1,056-b write queue, two 1,024-b command/fill registers, nothing instantiating a prim wrapper), and does the write-queue shift / command-register mux / burst beat mux close 150 MHz at `EN_REPL` = 1? Answer: yes on all counts — registers within 0.5% of the pre-computed composition, no remediation knob needed |
| P18 (`synth_probe_l1_data_array`, `l1_data_array` at `BEAT_LANES = 8` — 32 byte-enabled banks plus the beat-serialized lane↔line port) | **ROUND 1 HARVESTED 2026-08-05 — ALL ASSERTIONS PASS: 32 M10K / 0 DSP / 8,638 ALM / 4,196 regs, fitter Successful, slack −5.764 ns** | both authored questions answered: (a) 32 instances at `OUTPUT_REG=0` cost exactly one block each — AMBIGUITY 2 resolved in the affirmative, no P16-round-1 decomposition and no cross-block packing; (b) the line register and its feedback loop were ~1.1 K of the predecessor's 9,739 ALM (8,638 measured; register delta −1,153 ≈ the deleted line register + byte-enable accumulator), so the byte-priority select, kept at full width, is the store compose's dominant cost. Timing is the campaign's open half: the gather read cone leads, launching from the flow-through M10K read path (~9.4–9.7 ns data delay + ~2.5 ns adverse block→fabric skew). **ROUND 2 HARVESTED 2026-08-05 — ALL ASSERTIONS PASS: 32 M10K / 0 DSP / 8,876 ALM / 5,359 regs, slack −4.192 ns** (user decision: `OUTPUT_REG = 1`, beat schedule shifted one cycle — result at grant + BEATS + 2, regrant at the penultimate fabric beat so sustained throughput is unchanged). The flow-through Tco and block→fabric skew left the path as predicted (−5.764 → −4.192); the staging cost is +238 ALM / +1,163 regs against the ≈ +1,090 prediction; the worst family is the pure fabric gather cone (P15's residual). **ROUND 3 SHIPPED 2026-08-05, RE-PROBE PENDING** (user decision: take the rotate/extend rank). The fabric splits into FABRIC-A (word decode + one-hot AND-OR extraction + the whole store compose, terminating in a narrow mid-rank) and FABRIC-B (byte rotate + size/sign extend, terminating in the result rank), at +1 further cycle of port latency — result at `grant + BEATS + 3`, with the regrant point, the cadence, the array-read lifetimes and the store turnaround all unchanged. **ROUND 3 HARVESTED 2026-08-05 — ALL ASSERTIONS PASS: 32 M10K / 0 DSP / 8,707 ALM / 5,647 regs, slack −4.192 → −2.540 ns.** The gather cone is CLEARED (+288 regs / −169 ALM: the mid-rank minus the deleted result-rank muxes). The worst family became the store compose — the one full-width single-stage fabric left. **ROUND 4 SHIPPED 2026-08-05, RE-PROBE PENDING** (user decision: take the compose rank over closing at a signed −2.54 floor): the store cone gets the analogous cut — a **compose rank** of 561 flops on the SAME stage as the mid-rank, holding the per-lane decode products (word one-hot, placed word, byte enables, active bit) plus the write row and a store-beat valid, with the per-byte merge and the array write running one stage later inside the existing FABRIC-B cycle. No new stage, no latency change (`out_valid_q` still `grant + BEATS + 3`), no cadence change; the price is the ORDERING WINDOW — a scatter's writes move to `G+3 .. G+BEATS+2`, so the same-row-reader / fill turnaround grows 2 → 3 cycles and `cmd_stall` carries a third `ROW_W` equality. **ROUND 4 HARVESTED 2026-08-05 — ALL ASSERTIONS PASS: 32 M10K / 0 DSP / 8,890 ALM / 6,438 regs, slack −2.540 → −1.314 ns.** The compose rank stayed in flops (the rule-2 risk did not fire) and the compose family is cleared; the residuals are shallow clustered families led by the `cmd_stall` comparator cone (~−1.1..−1.3) with the gather cone's AND-OR half at ~−1.09 — the P14-closure profile. **ROUND 5 HARVESTED 2026-08-05 — ALL ASSERTIONS PASS: 32 M10K / 0 DSP / 8,910 ALM / 6,414 regs, slack −1.711 ns** — the closure evidence: a strictly smaller design (the redundant select-stage equality gated out) swung 0.4 ns the wrong way with the violators rotated to different shallow families, the P14 noise-band signature. **GATE CLOSED 2026-08-05 (user decision): floor −2.0** (`expected.json` asserts it; ~0.3 ns below the observed −1.31..−1.71 band; achieved ≈ 119 MHz at the worst fit); 150 MHz closure re-opens at full-SM integration; detail in the probe README P18 row. **ROUND 6 OWED (write-around write side): `LINE_READ` deleted, the compose-only SCATTER variant added, and the merge's products exported through a registered ≈1,153-flop tap — no schedule term moved, but neither the ALM nor the slack number above survives it** |
| P19 (`synth_probe_l1_tag_array`, `l1_tag_array` at 256 sets x 17-bit tags — one `prim_ram_sdp` plus a 256-bit fabric valid vector and the compare) | **HARVESTED 2026-08-05 — ALL ASSERTIONS PASS ON THE FIRST FIT: 1 M10K / 0 DSP / 252 ALM / 350 regs, slack +1.176 ns, 150 MHz closed standalone.** `l1_tag_array/expected.json`: **M10K == 1**, DSP == 0, fitter Successful, **setup slack >= 0 as a GATE** | does a 256x17 tag store land in exactly ONE block — not a width/depth split, and not two, which is what a valid vector inferred into RAM would look like — and does the shallowest unit in the LSU tree (one RAM read, one 17-bit equality, narrow control) close 150 MHz standalone? A timing failure here is a pathology to ESCALATE rather than a campaign to open: the candidates are the 256:1 valid-vector read mux's fan-out, the M10K's flow-through Tco plus block->fabric skew into the compare, and the 8-to-256 valid write decoder — and both remedies (banking the vector with a registered select; `OUTPUT_REG = 1`) are schedule changes, hence user decisions rather than mechanical fixes |
| P20 (`synth_probe_l1_mshr`, `l1_mshr` at 4 entries with 1,299-bit metadata and NO data plane, beside `l1_pin_file` at 256 sets, chain-pin only) | **ROUND 1 HARVESTED 2026-08-05 — RESOURCES PASS (0 M10K / 0 DSP / 12,598 ALM / 17,590 regs), TIMING GATE FAILS at −6.096 ns; ESCALATED.** The dominant family was the per-set counter RMW (~12.1 ns in one cycle). **ROUND 2 (user-decided remedy (a)) HARVESTED 2026-08-06 — ALL ASSERTIONS PASS, THE GATE CLOSED: 0 M10K / 0 DSP / 8,643 ALM / 16,495 regs, slack +0.058 ns** (thin margin, the P9 class — re-check at the composed-cluster fit). The write-ack pin re-represented as an in-order outstanding-set FIFO with match-on-ack: the RMW family ceased to exist (−6.096 → −0.078 in one step; the residual was probe scaffolding, the harness's monolithic metadata fold, now placed partials), schedule-invariant, `l1_pin_file` −1,248 regs, and ALM fell 12,598 → 8,643 — the RMW fabric, not the metadata paths, was the overshoot — probe README P20. **ROUND 3 OWED (write-around write side, and now the fill-side narrowing too): `l1_pin_file`'s entire write half is deleted (−554 FF and the outstanding-set queue's logic cone) and `l1_mshr` has lost its whole data plane (−4,096 FF of fill buffers, −1,024 FF of entry-read line output, and the 1,024-bit arm of its widest read cone), so the round-2 ALM/register/slack numbers no longer describe the DUT.** `l1_mshr/expected.json`: **M10K == 0** (the headline), DSP == 0, fitter Successful, **setup slack >= 0 as a GATE** | does ANY of the L1's miss bookkeeping land in block RAM? Everything in both units is deliberately fabric and there are two independent inference candidates the register composition tells apart — the PIN LEDGER's 256 × 6 variable-index read-modify-write array (the P13 verdict-sidecar shape exactly; its whole-vector synchronous reset is the argument for why inference is impossible, and the equality is what proves it) and the MSHR FILE's 4 × 1,299-bit records (a shallow-and-wide 5,196-bit MLAB/packing risk). Timing is a gate, and a failure is a **finding to ESCALATE rather than a campaign**: the deepest cone by construction is the per-set counter RMW, whose only remedy — banking the ledger with a registered high-index select — moves the query off `l1_tag_array`'s N+2 schedule and is therefore a user decision. The two DUTs share no wire (both talk only to a controller that does not exist yet), so this is deliberately not a cluster node; they are fit together because they are one changeset and one budget row **ROUND 3 HARVESTED 2026-08-08 (narrowed pair: chain-pin-only ledger, data-plane-free file) — ALL ASSERTIONS PASS: 0 M10K / 0 DSP / 5,421 ALM / 9,807 regs, +0.18 ns.** |
| P21 (`synth_probe_l1_fill_skid`, the fill staging skid: one `fifo_ram`/`prim_ram_sdp` at 16 × 260 b plus the 2-bit id-range screen) | **HARVESTED 2026-08-08 — ALL ASSERTIONS PASS ON THE FIRST FIT: 7 M10K / 0 DSP / 385 ALM / 802 regs, slack +1.546 ns** | does the 260-bit word width-slice into exactly ⌈260/40⌉ = 7 blocks with the `ramstyle` pin holding at a 16-deep shallow-and-wide shape (the MLAB-spill risk direction), and does the width-sliced read path clear 150 MHz? Yes on all counts — the ledger row above is fit-confirmed |
| P6 (`tensor_mem`, the full TMEM unit: 64 slices + RMW datapath) | **52 M10K / 0 DSP**, fitter Successful, slack **+0.534 ns** (3,139 ALM / 4,167 regs) | the whole unit closes 150 MHz through the 16 fabric INT32 adders, and the fitter packs same-control slices across the ×40 block boundary — 52 blocks, BELOW the 64-block per-instance geometry (the mult-pack story in reverse: in-context packing beat the estimate). First `OUTPUT_REG=0` datapoint. |
| P7 (`synth_probe_fifo_ram`, one `rtl/common/fifo_ram` at the command-queue shape: DEPTH 128 × WIDTH 48) | **HARVESTED 2026-07-31: all assertions pass — 2 M10K / 0 DSP / 106 ALM / 191 regs, slack +0.968 ns, 150 MHz closed** | does a 128×48 backing store width-pair into exactly **two** M10K blocks (48 b exceeds the ×40 SDP mode, so one block cannot hold it; three blocks or an MLAB spill would refute the audit row above), and — the more interesting question — does the show-ahead control path (read-ahead issue rule, bypass/skid admission mux, occupancy counters) close 150 MHz? The storage here is trivial; the control path is the risk. |
| P10 (`synth_probe_tensor_cluster`; original harvest at ADMIT_DEPTH 8 / INFLIGHT_DEPTH 16 — **RE-FIT 2026-08-02 at the narrowed geometry (ADMIT_DEPTH 12 / INFLIGHT_DEPTH 20): 54 M10K / 112 DSP exact, 15,052 ALM (−545), slack −2.375 vs the −0.833 gate — dominated by a zero-logic-level PE→PE placement pathology (7.8 ns interconnect), not narrowing logic; §2.2 key replicas −0.695 is the one new family; escalated**) | **RE-FIT CONFIRMED 2026-08-01 post-A-reuse-removal:** −0.666 ns at the 150 MHz overconstraint (gate assertion `≥ −0.833` passes, 0.167 ns margin), 54 M10K / 112 DSP exactly as pinned, 15,597 ALM / 35,983 regs (−44 regs: the deleted residency registers and comparator; timing-neutral vs the pre-removal −0.661, as expected for a pure deletion off the closed paths). **HARVESTED 2026-07-31 — GATED 133 MHz.** Campaign at 150 MHz across seven fits: −1.855 (auto-fit; a fourth attempt aborted in routing congestion, fixed by `STANDARD FIT` + aggressive routability, both now in `setup.tcl`) → −1.128 (standard effort) → **−0.661** with the fill decide/act split, the INDEX CAPTURE stage, the bypass deletion and the 20-bit psum narrowing — every microarchitectural path family eliminated; resources exactly 54 M10K / 112 DSP / 15,559 ALM / 36,027 regs, clean route. **What remains at 150 MHz is the global `stall` CE broadcast** (−0.606, ~36k enable loads on one combinational net — the §4.7 freeze contract's physical cost; the probe drives it from a flop, so the real SM's arbiter cone makes this a floor, not an artifact) plus two sub-0.3 ns fanout tails (write-crossbar key replicas −0.279, ovw-mux select −0.217). Non-stall ceiling ≈144 MHz; as-fit ceiling ≈136 MHz. **Decision 2026-07-31: the cluster is gated at 133 MHz under the 150 MHz OVERCONSTRAINT** — a control fit constrained at 7.5 ns achieved only ~7.79 ns (−0.289, slow 100 C corner) where the 6.667 ns-constrained fit achieves 7.33 ns: this fitter converges just-short of its target, so the constraint stays 6.667 ns and the gate is the assertion `worst_setup_slack_ns ≥ −0.833` (achieved period ≤ 7.5 ns), which the harvested fit passes with 0.17 ns margin. The stall-distribution design question and full 150 MHz closure (slack ≥ 0) re-open at full-SM floorplanning. Asserts M10K == 54, DSP == 112, fitter Successful | resources are the easy half — 52 (P6) + 2 (P7/P8) M10K and 112 DSP (P4), pinned as equalities so that any *other* number means the fitter inferred storage behind the design's back somewhere in the orchestrator (rule 2: the staging buffer, the three `fifo_reg` queues and every counter must stay in flops). **Timing is the question, and two paths only exist once the six units share a placement:** (1) the **sequencer→stage index leg** — `tensor_stage`'s read-out port takes its address combinationally by design, so the real path is `tensor_seq`'s beat counters and slot mux across the module boundary; the first P10 fit found EVERY violating family there, terminating in `w_rd_sel_q`/`w_rd_byp_q` (−1.128 ns at 150 MHz, −0.337 ns at 133 MHz), and the remedy applied is the **INDEX CAPTURE stage** above, which makes that leg a port hop into a flop and gives the (now bypass-free) decode cone a cycle of its own. **A refit is what says whether it worked** — this is the watch item for the next P10 harvest; (2) **`tensor_stage`'s +0.067 ns margin under cluster placement pressure** — the fitter is now also placing 256 PEs across 112 DSP blocks (whose three-per-block sharing scatters PE fabric) and 54 M10K, so the buffer's two 32:1 × 128 b read muxes no longer get their pick of the fabric. A regression there is a placement result, not a logic one. |
| P11 (`synth_probe_smem`, the retired single-cycle-scatter `smem_unit`: 32 banks × 256 × 32 b, FIFO_DEPTH 4) | **FAILED 2026-08-01 — 42,701 / 41,910 ALM (102%), fitter could not place the design.** 32 M10K worth of block bits (262,144) as expected, 0 DSP, 13,318 registers, 52,148 combinational ALUTs. The map report's per-entity table and multiplexer-restructuring statistics agree on where it went: `smem_conflict_drain` **24,276 ALUT** in 30-bit 34:1 muxes (~660 LEs each) — the per-bank elected-word selection and the per-lane full-word merge compare — and `smem_unit`'s own body **≈27.4 K ALUT**, dominated by two independent 32×32×32 b crossbars (34:1 × 32 b on `bank_wr_data`, 35:1 × 32 b on `res_data_q`, ~704 LEs each). **Response, in two steps.** The area redesign of 2026-08-01 (a static equality matrix plus one shared bidirectional crossbar) brought it to 27.1 K ALM / 65% but came back **UNROUTABLE** at placement effort 2, peak regional interconnect 78% — the arbitrary single-cycle permutation is refuted on routing as well as area. The datapath was then replaced (2026-08-02) by the **fixed bank→slot mapping**: two butterfly networks plus a word-serial drain, with the crossbars and relation matrices deleted (see the SMEM audit row). The 32-bank fixed-mapping successor then closed resources but ended its campaign (P13, retired 2026-08-02) at slack −1.114 ns; the 16-bank phased rebuild supersedes it and **P14a/P14b are the GO/NO-GO gate**; the unit stays `SYNTH-PENDING`. | the scratchpad was expected to be a **register**-heavy unit whose logic risk was timing, not area. It is the opposite: the storage is free (rule 2 held — 32 blocks, no inference outside `prim/`) and the SIMT datapath is what does not fit. Reading for the rest of the tree: **a 32-lane × 32-bank all-to-all permutation is not a mux, it is a floorplan item.** Any future unit that routes 32 lanes against 32 banks (the L1's coalescer, the GPRF's operand collect) should budget ~11 K ALUT per crossbar direction and be designed to share one network across directions from the start. The second reading is that a per-lane comparison against a per-bank SELECTED value is always the expensive form: comparing lanes to each other instead makes the comparison static and the selection 1-bit. The third, from the redesign's unroutable placement, is that shrinking such a network is not enough: **the lever is restricting what it must route.** A per-bit XOR/force family costs 5 stages of 2:1 muxing with 10 global control bits, and the mappings it cannot route fall to a serial path — which is what the shipped scratchpad does. |
| P9 (`synth_probe_tensor_stage`; original harvest at SLOTS 2, DIM 16, BANKS 32, ADMIT_DEPTH 8 — **RE-CONFIRMED 2026-08-02 at the 16-bank geometry**: 0 M10K / 0 DSP, 5,848 ALM / 10,378 regs, slack +0.339 ns) | **HARVESTED 2026-07-31 (third fit): ALL ASSERTIONS PASS — 0 M10K / 0 DSP / 4,598 ALM / 10,191 regs, fitter Successful, worst setup slack +0.067 ns — 150 MHz closed on a THIN margin (re-check at cluster fit).** First pass failed timing at −0.341 ns (TNS −1.307) from two distinct causes, both fixed: (1) the DUT's read-out at −0.267 ns (`{a,w}_swz_q → {a,w}_rd_data_q`, plus `fill_wr_is_a_q → a_rd_data_q` for the bypass qualification on the same path) → **read-out split into a registered one-hot SELECT stage and a flat AND-OR MUX stage**, +82 regs, read latency 1 → 2, sequencer lead 1 → 2; (2) the worst path was the **probe harness itself** (`ctrl_q[5]/data_q[*] → fold_q`: a single-cycle stimulus decode plus a ~350-bit fold XOR tree) → harness stimulus decode registered and the fold pipelined into four partials plus a combine. `expected.json` unchanged (M10K == 0, DSP == 0, fitter Successful, slack ≥ 0). | the **read-out path** is the question. 0 M10K / 0 DSP is the rule-2 assertion (anything else means the fitter inferred memory behind the design's back on a structure with no wrapper). The real risk is whether two independent 32:1 × 128 b muxes over an 8 Kb flop array — each with the §2.2 XOR row un-permutation ahead of its select and a read-during-write bypass off the 1,024-bit fill return folded in behind it (both since removed from the read path — see the verdict above) — close 150 MHz, plus the ALM truth for the buffer and its 1,024-bit write fan-out. Wanted BEFORE the stream sequencer pins against this boundary: a miss costs a read-out pipeline stage the sequencer must absorb. (Register count includes the probe's own 1,024-bit stimulus shifter — ~1 K flops of scaffolding above the unit's ~8 K.) |

**Bisection (2026-07-30, `rtl/synth/probes/pe_pack/`): the 32-bit adder on
the product is what blocks 3-packing.** The pe_pack probe reproduces the
PE operand structure flat: full structure (mux-b + product→32-bit-add) →
**fails exactly like the array** (fitter places 224 cells = pure 2/block,
32 unplaceable); **mux-only → fits 112/112** (the weight-slot mux is
innocent); **add-only → fails**. Reading: the fitter fuses `mult + add`
cells toward the DSP's adder/accumulator structures, which disqualifies
them from the three-9×9 mode; pure-mult cells 3-pack fine under resource
pressure. Also established: `MAX_BALANCING_DSP_BLOCKS` is a no-op for
these cells (identical results with the cap set), and map-stage does no
packing at all — **the fitter is the packer**, and it packs just enough
to fit, not maximally (so 112-under-pressure today, denser only when
other DSP consumers exist).

**RESOLVED 2026-07-30 — the fix is a `(* keep *)` synthesis barrier on
`prim_mult8_s`'s product wire**, preventing the downstream add from fusing
into the DSP cell (verified first on the pe_pack full-structure probe:
fits 112/112 where it previously left 32 cells unplaceable). That
combinational-MAC array fit (Quartus Prime Lite 24.1std, 5CSEBA6U23I7,
fitter Successful): 112/112 DSP, 0 M10K, 7,986 ALMs, 19,848 registers,
worst setup slack **−4.98 ns** against the 6.667 ns SDC ⇒ ≈86 MHz at the
slow corner — 150 MHz was waived at that point (user decision 2026-07-30).

**The recovery recipe was then fit-proven and ADOPTED MAINLINE the same
day.** DSP input registers + DSP output register (`prim_mult8_s_p2`, both
free inside the block) + one fabric product re-register before the psum
add (`tensor_pe.sv`'s `prod_r_q`) close timing at **+0.338 ns worst-corner
setup slack (all four corners met, hold included)**. The 2-stage variant
(no fabric re-register) measured −0.243 ns (≈145 MHz): the DSP→LAB product
route (~2.7 ns worst under 3-per-block sharing) plus ~1.0 ns DSP-vs-LAB
clock skew and the carry chain do not fit one cycle, and fitter effort does
not reliably recover it (−0.400 at HIGH PERFORMANCE EFFORT). Cost of the
3-stage form: +~4.1 K registers, +~1.0 K ALMs, and P=3 cycles of tile
latency (completion S+48 → S+51, entry→commit 32 → 35; cadence/throughput
unchanged — the pipeline is feed-forward, the 1-cycle psum row hop is
untouched, verified against the sim oracle TB at kLat=35). The S+48
renegotiation completed 2026-07-30 (spec §4.6.1 and the sim's
`TensorUnit::compute_completion()` pin entry→commit 35 / tile completion
S+51 via the new `tensor_mac_pipeline_depth` config knob), which unblocked
adoption; the 3-stage pipeline (`prim_mult8_s_p2` + `prod_r_q`) then landed
in the shipped `rtl/core/tensor_pe.sv`/`tensor_array.sv` the same day and
was fit-CONFIRMED directly on the shipped unit (P4, not just the
now-retired synthesis-only probe copy): **112/112 DSP, 0 M10K, 8,576 ALMs,
26,138 registers, worst setup slack +0.338 ns ⇒ 150 MHz CLOSED** at all
four corners. `tensor_array/expected.json` now asserts
`worst_setup_slack_ns >= 0`. Two standing caveats:

- The fitter packs *just enough to fit* — 112/112 today means **zero DSP
  headroom for the scalar multiply unit (~16 blocks) and SFU lanes** until
  those exist and add pressure; the 3-pack capacity (floor 86 blocks) is
  proven, so the expectation is the fitter compresses the array further
  when they land — to be re-confirmed by a combined fit at that point.
- The historical combinational-MAC numbers above (7,986 ALM / 19,848
  registers / −4.98 ns) no longer describe the shipped array; they are kept
  as the pre-pipeline baseline for comparison.

A second synthesis trap was caught and fixed by the same fit sequence:
Quartus's auto shift-register replacement converted the deeper
`pipe_delay` skew/de-skew chains into `altshift_taps`/`altsyncram` RAM
(15 M10K of inferred RAM outside `rtl/prim/` — a rule-2 violation);
`pipe_delay` now pins its delay line to fabric FFs with an
`altera_attribute` (`AUTO_SHIFT_REGISTER_RECOGNITION OFF`).

**Synthesis attributes that hold replicas apart** are the tree's other
attribute use. They cost logic rather than saving it — a few ALMs each, below
the resolution of every row above — but they are listed here so the ledger
names every attribute the design depends on:

| Site | Attribute | What it buys |
|---|---|---|
| `tensor_stage.sv`'s `fill_wr_key_x_q` | `altera_attribute` `DONT_MERGE_REGISTER ON` | one physical copy of the §2.2 key per crossbar output chunk, so each drives one mux instead of one register driving `CH_PER_FILL × CHUNK_W` LUT selects |
| `fifo_reg.sv`'s `push_fire_x` / `pop_fire_x` / `ins_oh_x` | `(* keep = 1 *)` | the net-level counterpart: `EN_REPL` copies of the entry-enable cone, one per band of the entry array, which synthesis would otherwise common-subexpression back into a single net. Only `smem_unit`'s 4 × 2,089 b decoupling FIFO overrides `EN_REPL` (= 4); every other instance elaborates at the default 1 and is unchanged |

## Headroom

At ≈229 of ≈557 M10K (≈41%), roughly three-fifths of on-chip memory is free —
ample for a second SM's worth of GPRF/caches, a larger SFU image, or the gated
Stage-3 SMEM 32 → 64 KB (+32 M10K → ~261 blocks / ≈47%) should a later
measurement show the kernel is still memory-bound. Even the worst-case GPRF/L1
port-doubling estimate (~318 blocks / ≈57%) leaves headroom. M10K is not the
binding resource, but DSP is closer to its limit (≈80%+, see DSP budget
above) — a real synthesis run should confirm DSP fit before scaling the array
or adding a second SM. **All of this is geometry-rule arithmetic; a Quartus
fit is the authority before any of it is quoted as a hardware guarantee.**
