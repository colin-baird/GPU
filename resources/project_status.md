# Project Status

> **What this document is.** The current-state synthesis of the project: shipped capabilities, flagship measured numbers, bottleneck rankings, standing caveats, and the register of verdicts (measured negatives, superseded findings, retired mechanisms). It is **rewritten in place** whenever a plan closes out or a flagship number moves — it describes *now*, never a history. Design history and the full argument behind every verdict live in the plan docs under `/project-plans/` (`archived/` once closed) and in git; architecture truth lives in [`gpu_architectural_spec.md`](gpu_architectural_spec.md).
>
> **As of:** 2026-08-01, the oriole RTL timing campaign, the A-operand reuse removal, and the full RTL-truth realignment pass (sim, spec, harnesses, and mutation gates all aligned to the pipelined microarchitecture; D1 is the sole remaining registered divergence, latent).

## Shipped Capabilities

- **Simulator + runner.** Cycle-accurate C++ performance simulator (functional + timing models) with fixed-latency and DRAMSim3 (DE-10 Nano DDR3-800) external-memory backends, structured Chrome/Perfetto tracing, and a full `Stats` counter catalog.
- **ISA, fully modeled.** RV32IM + tensor core (`TMMA.LO/HI`, `TMEMRD`, `TMEMZ`, `TMEMLD`, `TMEMBASE`, `TWAIT`), SFU/`TLOOKUP` piecewise-linear special functions, shared-memory scratchpad (`SHLD`/`SHST`) + all-warp `BARRIER`, warp divergence (`SETRPC`/`JOIN` + the automatic instrumentation pass), and the asynchronous global→SMEM copy engine (`CPSHAPE`/`CPASYNC`/`CPWAIT`).
- **kernel_cc frontend.** All benchmark kernels are CUDA-flavored C compiled via `add_gpu_kernel()`, with the spill-interleave and divergence assembly passes run automatically. Hand-written `.S` kernels survive only as A/B parity references.
- **End-to-end GPT-2 124M inference, bit-exact.** Real-weights prefill at **any prompt length T ∈ [1, 1024]** (fused single-launch attention at T=64, decomposed four-launch arm elsewhere); autoregressive greedy decode through a pinned, tile-major KV cache at **runtime depth up to 1024**; **batched lockstep decode** of up to 16 independent streams; tensor-core decode attention (`AD_TENSOR`) as the batched-path default. Every configuration is gated bit-exact against the Phase-0 fixed-point model (`tools/gpt2_model.py`), including a 200-token-prompt + 100-step free-running generation gate.
- **RTL tensor cluster landed.** The full tensor orchestrator — command front-end, operand stager, stream sequencer, drain tracker, systolic array, TMEM, composed as `tensor_core_cluster` — is landed in `/rtl/` through the L0–L4 ladder, gated at 133 MHz on the Cyclone V target (150 MHz campaign open on the global-stall broadcast; five registered cycle-level divergences await one sim-realignment pass — see § RTL Bring-Up Status).

## Flagship Measured Numbers

All numbers: 8 warps, 150 MHz fabric clock assumption, bit-exact gates passing. "Fixed" = fixed-latency backend; "DDR3" = DRAMSim3 DE-10 Nano DDR3-800. These figures are recorded in plan docs and commit bodies — no CTest pins a cycle count, so this table (not CI) is the drift-sensitive record. **All GPT-2 rows carry footnote ³ — measured before the phased 16-bank SMEM default and due a re-measure.**

| Workload | Fixed | DDR3 | Notes |
|---|---|---|---|
| Real prefill, T=64 (flagship) | **43,633,462 cyc** (~682k/token, ~220 tok/s) | 46.4M (~207 tok/s)¹ | argmax 262 (` the`) |
| Real prefill, T=200 / T=288 | 166.4M / 230.3M² | — | decomposed attention arm |
| Decode, batch-1 | ~10.31M cyc/token (~14.5 tok/s) | ~15.1M (~10.0 tok/s) | at the ~124 MB/token weight-streaming wall |
| Decode step, B=16 (tensor attention, default) | **16,853,595 cyc** (~142.4 aggregate tok/s) | 22.43M (107.00 tok/s)¹ | vs 23.54M pre-tensor-arm (1.40×) |
| Attention class within the B=16 step | ~4.46M cyc (derived; ~26% of step) | — | was 11.19M scalar (2.51×; 2.59× pre-realignment) |
| Long-run generation gate | ~1.32B cyc total | — | 200-token prompt + 100 steps, KV depth 304 |

¹ DDR3 figures predate the RTL-truth realignments (latest: the full oriole pass) and have not been re-measured: prefill was measured at *solely-steering-stork*, batch-1 at *quietly-caching-heron*, the B=16 step at finch P8. The realignments moved the fixed numbers < ±0.25% on prefill but ~+1.0% on the B=16 step. Always quote fixed and DDR3 together — the gap is real (1.35× on the B=16 step at finch P8) and widens as compute shrinks.
² Measured at finch P4, before the realignments.

³ **Every GPT-2 figure above predates the phased 16-bank SMEM default (2026-08-02: spec §5.7 rewrite; `shared_mem_banks` 32 → 16, `shared_mem_fixed_mapping` default-on) and is due a re-measure.** The micro-suite A/B against the pre-change tree bounds the expected movement: tensor-bound benches 0 … +1.9% (`matmul_shared_cc` +0.70% — the 8-read fill still fits the 16-cycle tile shadow, `tensor_tile_cycles` flat), reduction benches +8.4 / +9.6% (`softmax_cc` / `rmsnorm_cc` — every access stays fast-path; the cost is the two-phase BROADCAST delivery, 2 cycles where the 32-bank butterfly delivered in 1; a dedicated broadcast fan-out in the narrowed RTL is the recorded recovery lever), stride-1/row-aligned benches 0.00%. The `.S` matmul references moved **+43.7%** — *not* a narrowing cost: their half-line SIMT staging pass was already word-serial under the fixed datapath at 32 banks (`shared_mem_fixed_slow_accesses` = 640 in the baseline counters), and the charge flip surfaced what the legacy degree model had been hiding; the C kernels stage via the copy engine and are unaffected. The `.S`-vs-C parity-canary role is correspondingly weakened for SMEM-staging comparisons.

**Prefill T=64 progression** (each step = one closed plan): 58.8M → 54.3M (fused epilogs + M32 lm_head, *keenly-fusing-swift*) → 50.7M (copy engine, *swiftly-ferrying-osprey*) → 48.1M (4-warp `MM_MT16` lm_head, M pads to 16) → 43.76M (warp-specialized matmuls, *solely-steering-stork*; re-pinned unchanged at 43,755,231 by *firmly-braiding-finch*) → 43,780,355 (array latency S+33→S+51 realignment, +0.057%) → 43,681,312 (TMEM RMW S+51→S+54 + `TMEMRD` parity issue gate, *partitioned-sniffing-quasar* — net −0.23%) → **43,633,462** (the full RTL-truth realignment: fill decide/act, `RD_LEAD` 3, array input stage, move chain-point S+1 / completion S+2 — net −0.11%: the chain-anchored move rule recovers more than the added pipeline stages cost).

**Decode progression:** batch-1 33.63M → 10.11M cyc/token (`MM_MT16` narrow-M projections, ~3.7× per shape) → ~10.31M after the runtime-depth SMEM eviction (finch P5, +1.0% per commit `911529c` — removes the depth-96 ceiling). Batched B=16: 23.54M → 16.67M cyc/step (tensor decode attention default, finch P6/P7) → 16.84M after the first two realignments → **16.85M** after the full RTL-truth realignment (+0.077% — the move-completion +1 in TWAIT tails, nearly cancelled by the chain-anchored recovery). Batched depth caps with the Kᵀ mirror: B ≤ 4 → T=1024, B=8 → T ≤ 592, B=16 → T ≤ 288.

## Bottleneck Rankings and Next Levers

**Prefill (T=64, fixed), ranked** (post-stork profile: matmul 30.04M / attention 10.22M / LN 3.42M / lm_head 2.67M):
1. **Attention's 12 sequential near-zero-tensor per-head launches** — 851k cyc/layer on the fused T=64 arm; the clear #1 since warp specialization landed.
2. **Residual epilog serialization inside the fused matmul launches** — ~480k cyc/layer above the array floor (stork recovered ~45% of the pre-stork ~875k window; this is what remains).
3. **lm_head residual 16× ISA-floor padding** — only worth hardware for decode; on DDR3 the lm_head is already near the weight-streaming wall.
4. **LayerNorm** — ~285k cyc/layer.

**Long context (decomposed prefill):** **fused two-pass (flash) attention is the top item.** Score traffic is ~10·T² bytes per head-layer × 144 head-layers = 377.5 MB at T=512 and 1.51 GB at T=1024 — ~77M and **~308M cycles** at the measured ~4.9 B/cyc, i.e. ~30% of a T=1024 prefill (analytic: exact byte counts × a measured streaming rate, not a counter reading — no per-region DRAM-traffic counter exists). This is 2–3× the earlier ~100–150M estimate.

**Decode (B=16, DDR3):** matmul class 59.7%, attention 22.5%. Levers, in order: launch-level **scheduling overlap** (matmuls and attention are separate serialized host launches, so memory stall adds to compute instead of hiding under it — several M cyc/step of headroom needing no faster memory); **packed SIMD** (unretired — the #1 hardware lever from the 2026-07 bottleneck audit; the machine is issue-bound at ~0.66 IPC); a **second S-accumulator TMEM parity** for the tensor decode-attention arm (64 rows/warp × 8 = exactly the 512 physical rows — the recorded successor to the rejected `AD_WSPEC`). The corrected tensor-attention array floor is 1,769,472 cyc/step; the measured arm sits ~2.5× above it.

## Standing Caveats and Watch Items

- **`tensor_stage` slot allocation is pointer-based and safe only at `SLOTS = 2`.** The fill-start gate reads the slot *count* while the fill lands at the round-robin *pointer*; strict in-order claim/release makes them coincide at depth 2, but a deeper geometry can point at a busy slot while the count shows room. Sim and RTL share the structure (a violation would corrupt both identically). Growing `SLOTS` requires a free-slot scan — noted in the `tensor_stage.sv` header.
- **The Kᵀ mirror is host-maintained.** The tensor decode-attention arm streams the KV cache's transposed Kᵀ mirror block, which the *host* cache writers maintain at zero simulated cost. On real hardware that is ~147 KB/step of scattered transposed byte-stores, best folded into the qkv requant epilog. **Un-modelled — must be quoted alongside the tensor-arm win.** It also costs +50% KV-cache DRAM (the source of the batched depth caps above).
- **`real_a` alone is not a valid gate for attention-arm changes.** `gpt2_decode_batch_real_a` runs 16 identical prompts → 16 identical caches, under which even a block-diagonal (wrong) attention shape reproduces the golden. `real_b` and the distinct-prompt synth gates are the discriminating ones.
- **TMEMRD parity: two different bounds, do not conflate.** The *port* conflict is bounded at 2 consecutive same-parity cycles. The *issue deferral* is **not** — round-robin shares a period-2 rhythm with the parity alternation, so a gated `TMEMRD` can be skipped every turn until the drain window ends; it is bounded by the remaining accumulate window (≤ `array_dim` per in-flight `TMMA` drain), and costs the machine almost nothing (measured: 8 skipped turns → +3 machine cycles). Never write "at most 2 cycles" about the deferral. `tmemrd_parity_gate_cycles` is the counter; sustained growth there is the trigger to reopen 4-way banking.
- **112/112 DSP is zero headroom.** The tensor array consumes every DSP on the 5CSEBA6. Re-check at scalar-multiply-unit/SFU bring-up, when fitter pressure toward the proven 86-block floor becomes real.
- **`tools/bench_compare.py`'s hardcoded bench list predates the GPT-2 chain** — it covers none of the GPT-2 benches. Refresh before relying on it for GPT-2-affecting A/Bs.
- **LN/softmax reduction+barrier share** (*precious-tumbling-melody* pause-point #5): standing watch item — LN is 7.8% of post-stork prefill and the reduction chain ranks high among remaining hardware levers, but no plan has taken it up.
- **`gpt2_generate_real_long`** simulates ~1.2B cycles (RUN_SERIAL, 6 h timeout) — by far the slowest test; don't add more long-run default gates without asking.

## Verdict Register

One line per standing verdict; the full argument is in the owning plan doc.

| Verdict | Status | Plan | Why |
|---|---|---|---|
| TMEMRD auto-interlock (same-warp readback ordering in hardware) | **Retired** | deftly-shadowing-egret | Deleted; ordering is software's `TWAIT` obligation, enforced in-sim by a fatal hazard checker. TMEMST evaluated and rejected in the same plan. |
| `MM_SHADOW_EPILOG` same-warp epilog/compute overlap | **Measured negative** (default-off record) | deftly-shadowing-egret | Kept in-tree as a pause-point record only. |
| `AD_WSPEC` warp-specialized decode attention | **Measured negative, not built** | firmly-braiding-finch P7 | Orchestrator FIFO already full 17% of the launch; 4→8 warps buys only 1.05–1.13×; non-ping-pong form needs 768 TMEM rows > 512 physical. Successor lever: second S-accumulator parity. |
| Copy engine for flat-copy kernels (gemv/fla/mlp_forward) | **Measured negative** | swiftly-ferrying-osprey | Pre-tiled 512-B blob sources force L=16 descriptors → 8× line-read amplification; they stay SIMT. Cross-row line reuse is the prerequisite to ever convert. Boundary rule in `kernel_cc_programming_model.md`. |
| Scalar-SIMT gemv for M=1 projections | **Superseded twice** | quietly-caching-heron | Lost to M64-padded `matmul_shared` 1.45–1.56× (saturates the 4-lane multiply unit); both superseded by the `MM_MT16` M-pad-16 form (~3.7× per decode shape). |
| Narrow M-tiles "gain nothing" (lm_head) | **Inverted** | keenly-fusing-swift (finding #2; superseded post-osprey) | True while B-staging-bound; the copy engine flipped the lm_head to array-bound-on-padded-rows, unblocking `MM_MT16` (5.26M → 2.67M). |
| Row-masked TMMA below M=16 | **Superseded** | widely-weaving-wren | Lockstep batching divides the M-padding waste by B, so the sub-M=16 form buys nothing. |
| Block-diagonal batched decode attention (`Sᵀ = K·Qᵀ`, streams as columns) | **Refuted** | firmly-braiding-finch P6 | Lockstep streams have independent KV caches; the shared-K form computes garbage that identical-prompt gates can't see. Corrected form: per-(head, stream), M-padded, with `t`/`d` (never the stream index) on the output column axis. |
| Tensor-dots retirement ("at B ≥ 16 the dots aren't 1×64") | **Reversed** | firmly-braiding-finch P6 revision (restated P8) | Per (head, stream) they are 1×64 at every B; the tensor decode arm is built and default. |
| A-operand reuse in the SMEM streamer (skip the A refetch when a `TMMA`'s `a_base` equals the last fill's) | **Retired** | briskly-orchestrating-oriole | Removed from spec, sim and RTL. It matched on ADDRESS while caching CONTENT with no invalidation of any kind — not on SMEM writes, barriers or launch boundaries — so correctness rested on an unwritten software convention; the sim could not exhibit a violation (its functional model reads true SMEM at issue, making reuse timing-only there) and the harness stack was structurally blind (harness SMEM content is a pure function of address). Measured cost of removal (A/B on the tensor-heavy micro benches, DRAMSim3): on `matmul_shared_cc` at a 67% former hit rate, `tensor_stage_fetch_cycles` +51% and `tensor_stream_smem_blocked_cycles` +690 — and **total cycles identical to the digit** (20,234), with IPC, every scheduler counter and the FIFO occupancy histogram unchanged; the extra port traffic is fully absorbed by warp latency tolerance. All other benches flat. The wspec GPT-2 shapes (87.5% structural former hit rate) are untested post-removal and their A/B verdicts carry a "due a re-measure" tag. Any future reuse is **explicit weight-side** reuse in the weight-stationary array — an ISA-visible contract, not an implicit address-matched cache. |
| Spec `S+33` tile completion | **Falsified → S+55** | quasar (via RTL bring-up), then oriole | Column-flow traversal (2·array_dim) + 3-stage MAC pipeline + depth-3 TMEM RMW gave S+54; the cluster timing campaign's beat-bus input register (D3) added the last cycle. One uniform rule throughout: completion fires when the op's final TMEM write is presented — which is also what puts a TMEMZ/TMEMLD at S+2 rather than S+1. |
| 4-way (halves × parity) TMEM banking | **Rejected** | partitioned-sniffing-quasar | Half-fills M10Ks into 128 blocks (2×); with the issue gate the residual benefit is ~zero. Reopen trigger: `tmemrd_parity_gate_cycles`. |
| Diagonal-clipped M-band S launches | **Recorded, not built** | firmly-braiding-finch P8 | Not "host geometry only" — needs a C-row-pitch or row-offset kernel argument; prize 1.60× (T=512) to 1.78× (T=1024) on the S class. |
| K-transpose repack as a hardware bottleneck | **Refuted** | precious-tumbling-melody 2c | ~2% of the fused attention kernel at T=64/d=64. |
| Packed SIMD | **Open, unretired** | prefill bottleneck audit 2026-07 | #1 hardware lever on an issue-bound machine. |

## RTL Bring-Up Status

**The full tensor cluster is landed**: six units (`tensor_cmd_fe`, `tensor_stage`, `tensor_seq`,
`tensor_drain`, `tensor_array`+`tensor_pe`, `tensor_mem`) plus the `tensor_core_cluster` hierarchy
node, each brought up the L0–L4 ladder (directed TB + SVA, workload trace replay, random lockstep
cosim vs the sim's own `TensorUnit`, Quartus fit). Per-file detail: `resources/rtl_arch.md`.

| Probe | State | Fit (Cyclone V SE 5CSEBA6, Quartus 24.1std, slow-corner worst) |
|---|---|---|
| `tensor_array` (P4) | 20-bit psum datapath (|raw tile| ≤ 2¹⁸, INT32 at exit — bit-exact), 3-stage MAC, beat-bus input stage | 112/112 DSP, 0 M10K; +0.384 ns pre-psum standalone (150 MHz closed); post-psum measured in-cluster only |
| `tensor_mem` (P6) | Row-parity slices, depth-3 RMW | 52 M10K, +0.534 ns |
| `fifo_ram` (P7) / `tensor_cmd_fe` (P8) | show-ahead FIFOs / two-queue front-end | 2 M10K, +0.968 / +0.734 ns |
| `tensor_stage` (P9) | fill decide/act pipeline, write-side §2.2 crossbar (replicated key), 3-stage read-out, **no** read-during-write bypass (elaboration-guarded empty window) | 0 M10K, +0.067 ns (pre-D4 shape; re-measured in-cluster) |
| **`tensor_core_cluster` (P10)** | all six composed; ovw mux is the node's only logic | **gated 133 MHz (7.5 ns)**. 150 MHz campaign: −1.855 → −1.128 → **−0.661** across three netlist rounds; 15,559 ALM / 36,027 regs / 54 M10K / 112 DSP; standard-effort fit, clean route |

**The 150 MHz residual is the global `stall` CE broadcast** (−0.606: one combinational net into
~36k enable pins — the physical cost of the §4.7 freeze discipline) plus two sub-0.3 ns fanout
tails (write-crossbar key replicas, ovw-mux select). Verdict: **stall distribution is an SM-level
design question**, deferred to full-SM floorplanning where the 150 MHz campaign resumes; the
non-stall netlist sits at ≈144 MHz. Two-tier policy: unit probes keep the 150 MHz constraint
(shallow-cone discipline); the cluster gate is 133 MHz.

**Divergence register — RTL vs timing model** (accepted under the standing pipelining policy: the
sim assumed more work per cycle than the fabric delivers at 150 MHz; realignment happens ONCE, at
timing-loop convergence, not per fix):

| # | Divergence | Status |
|---|---|---|
| D1 | Arrival-bound TMEMZ start +1..+2 (lead passes to a resident trailing TMMA) | accepted-latent: corpus census 1,181 candidates / 0 manifestations |
| D2 | Move (TMEMZ/TMEMLD) write-present & completion +1 — the data physically cannot exist at spec's S+1 | **ADOPTED into the sim** as a two-constant split matching `tensor_seq`/`tensor_drain`: chain point `kMoveChainOffset = 1` (what the next op's order bound reads), completion `kMoveCompletionOffset = 2` (write presented, FIFO retire, `TWAIT` release). Spec §4.6.1 states both derivations. |
| D3 | Array beat-bus input register: TMMA S+54 → S+55, chain-accumulating | **ADOPTED into the sim** (`tensor_array_input_stage_depth` knob, default 1) |
| D4 | Fill decide/act split: every fill SMEM read +1; admission/take/cadence unchanged; one self-cancelling runs-ahead corner on grant re-acquisition | **ADOPTED into the sim**; the runs-ahead corner is no longer a divergence — the sim's grant window now spans the decide cycle too |
| D5 | Read-out depth 3 (`RD_LEAD` 2→3): commit S−3, descriptor P S−2 with drain offsets compensated (TMEM events keep absolute cycles) | **ADOPTED into the sim** (`tensor_stage_readout_depth` knob, default 3) — visible only through the residency lookahead's clamp, inactive at the 4-read fill |

**Realignment pass status: complete.** The **sim half**: the four adoptions above, the pinned
expectations across the Catch2 tensor suite, a regenerated
`sim/tests/data/tensor_boundary_golden.trace`, and the timing text in `gpu_architectural_spec.md`
§4.6.1/§5.7 and `timing_reference_traces.md` Group E. The **RTL half** (closed 2026-08-01): every
harness layer retargeted to the RTL-true schedule — directed TBs, SVA, lockstep references and
replay expectations, with captures consumed verbatim and all comparison shims
(`kMoveWritePresentShift`, the D3 arms, the replay chain-propagation offsets) deleted; the
`mutants/*_mut.sv` copies regenerated; the whole `^rtl_` sweep green at **229/229**, with the new
mechanical gate `rtl_mutant_drift_<unit>` (`rtl/tb/mutant_drift_guard.py`) pinning mutant copies
against future drift.

**The SMEM scratchpad cluster is the fixed-mapping successor datapath, at prototype scope**
(2026-08-01): `smem_pkg` + `smem_bank_array` (32 × `prim_ram_sdp` 32b×256 `OUTPUT_REG=0`, read
side now ONE shared row address + per-bank enables), `smem_route_detect` (the per-bit XOR/force
routability detector at the FIFO input; its verdict is registered into a 4-slot SIDECAR beside
the detector's own folds rather than widening the queue record, and each slot's ready bit gates
the pop), a read butterfly
and a 41-bit-record write butterfly (`rtl/common/butterfly_net`, merge stages valid-steered,
low-bit-first stage order = the §5.7 highest-merged-lane store winner), `smem_serial_drain` (the
word-serial slow path: one distinct word per TWO-CYCLE election with broadcast merge, split into
a gather half and a serve half with the leader word registered between them), and `smem_unit`
(occupancy `bram_latency + n` with **four** service counts, load and store no longer identical —
fast store `n = 1`, fast load `n = 2`, slow store `n = 2W + 2`, slow load `n = 2W + 3`: an
election costs two cycles, its result passes through two registered delivery ranks before it
touches the banks, and BOTH butterflies carry `PIPE_MASK` register rows — write 2, read 1, the
read cut being the +1 every load pays; a head is poppable at push+2, the sidecar's admission +1;
SIMT FIFO + both port-grant gates
+ loser-holds writeback + `store_path_quiescent_q` + the no-stall freeze exemption all carried
over; copy-engine write path behind `ENG_WRITE_CLIENT` — 1 = client of the shared write network,
the preferred form, 0 = dedicated bank-order ports). The frozen fast predicate is the sim's
`smem_fixed_mapping_fast_path()`: routable per-bit family, loads row-uniform, stores
bijective-or-row-uniform (the faithful degree-1 store check is deliberately excluded — its
collision-group row compare synthesized ~5× the detector's logic at twice the depth for a shape
worth ≤0.1% on the GPT-2 chains). Verification is deliberately **L0 + smoke only** (lint clean
across both `ENG_WRITE_CLIENT` values and both `--x-assign` modes; directed smokes for the three
new modules gated against the sim's predicate/count helpers by random sweep; the prior
L1–L3 collateral for the retired datapath is deleted, and the full ladder is rebuilt against
fit-confirmed RTL) — the agreed prototype-first sequencing: fit gate first, then the §5.7
rewrite, sim realignment and ladder rebuild. **Update 2026-08-02: the §5.7 rewrite has landed
ahead of the fit gate, at the NARROWED geometry** — the spec now specifies the phased fixed
bank→slot service at a **16-bank default** (2 lane phases, low first) and the sim's
fixed-mapping charge is default-on with the idealized phased costs (fast = 2 phase cycles,
slow = distinct words; tensor fill and `TMEMLD` burst geometry-derived); this 32-bank
prototype's round-5 pipeline terms (two-cycle election, delivery ranks, the read cut, the
admission +1) remain registered divergences the narrowed rebuild re-derives — tracked in
`UNTESTED.md`. The replay capture fixtures pin `GPU_SIM_SHARED_MEM_BANKS=32` so tier 1 stays
same-geometry.

Scope notes standing from the SMEM bring-up: the single-port fallback
(`shared_mem_dual_port=false`) is **out of RTL scope** (no parameter, no logic — sim-only, as the
spec's A/B knob); `shared_mem_bram_latency_cycles` is likewise sim-only as a knob — the RTL
realizes the default of 1 **structurally** (the capture stage is that cycle; a different
latency is another pipeline stage, not a parameter); **SIMT-face L2 replay is deferred to LD/ST bring-up** (the boundary trace
carries no SHLD/SHST stream and no producer RTL exists); the duplicate-word SHST winner
(highest-index merged lane, from the functional model's ascending lane sweep) is now **spec
text** (§5.7, landed 2026-08-02 with the phased-model rewrite, which also derives the
low-phase-first service order from it).

**L4 verdict — the single-cycle SIMT scatter datapath is FIT-REFUTED on the 5CSEBA6.** P11 ran
twice: the full-width form measured 42,701/41,910 ALM (102%, unplaceable — 24.3 K ALUTs of
30-bit leader-word muxes in the drain cell alone, ~27 K in the two 32×32×32 b crossbars); a
semantics-identical relation-matrix + single-shared-crossbar redesign (adopted, 282/282 green)
halved that to 27,104 ALM (65%), which PLACES with all 32 M10K but is UNROUTABLE at placement
effort 2 with aggressive routability (peak regional interconnect 78%). Reports:
`rtl/synth/probes/results/rtl-smem-fail-{fullwidth,xbar-redesign}/`. Even a routed fit would be
non-viable at SM level (tensor 15.6 K + scatter datapath 27 K + the unbuilt SIMT side vs 41.9 K
ALM). What places cleanly: the banks, the grants/FIFO/schedule FSM, and everything the tensor
fill / engine row-write paths use — the refuted element is exactly the arbitrary single-cycle
lane↔bank permutation. The successor — fixed bank→slot mapping with word-serial slow-path
scatters (`project-plans/surely-routing-swallow.md`) — is prototyped above. **P13 round 1
(2026-08-02): the routability question is ANSWERED — both engine-write variants place and route
cleanly** at 12,097 ALM (P13b, shared write network — 659 ALM cheaper, the confirmed form) /
12,756 (P13a), M10K == 32 exact; **timing failed round 1** (−16.3 ns, all reported failing pairs
in the slow-path election-to-bank cone), and the registered delivery stage was the fix. **Round 2
(P13b): 12,295 ALM / 13,919 regs, slack −6.76 ns** — the election cone came off the bank path;
the response was two `PIPE_MASK` rows in the write butterfly and a second delivery rank carrying
a balanced-tree winner and the last verdict. **Round 3 (P13b): 12,058 ALM / 16,782 regs / 32
M10K, slack −4.68 ns** — the write butterfly's own segments now CLOSE, and all three remaining
failing families are SOURCE cones: the election serve loop (`residual_q`/`pend_word_q` →
`residual_q`, ~10.7 ns), the read capture (`bank_rd_data_q` → `res_data_q`, ~10 ns of five routed
mux hops off the 32 M10K columns), and the issue-enable fans (`residual_q` → bank read port /
write-net cut registers, ~9.7–9.9 ns, dominated by the 32-input `|residual_q` fold). The round-4
response was one per family — the two-cycle election, ONE `PIPE_MASK` row in the read butterfly
with a capture alignment rank, and pop-registered issue bits. **Round 4 (P13b): 11,947 ALM /
17,768 regs / 32 M10K, slack −1.634 ns** — a 3 ns recovery with resources flat (111 ALM *down*
against ≈+1.1 K registers), and the failure shape collapsed from three source-cone families to
one structural item plus sub-nanosecond stragglers: the worst family (~8.1 ns) is the DETECTOR
VERDICT CONE — active-mask / lane-address bits → the disagreement folds → the verdict field of
the FIFO record's registers — with the second tier at −0.78..−0.92 in high-fanout pop-cone terms
into the 1,024 `res_data_q` registers and routing-dominated slices at the network cuts. The
round-5 response is shipped — the **verdict sidecar** (bare FIFO record, verdict registered into
a 4 × 20 b bank beside the folds, net ≈+11 FF, costing one cycle of FIFO admission) and clearing
`res_data_q` on the pop-registered `just_popped_q` — and **the round-5 P13b re-probe is the
standing gate**. P12 (composed-cluster fit) stays on hold behind it.

**The read-network cut costs +1 cycle on every scratchpad LOAD, and that is an accepted
divergence pending realignment.** It is the term that makes load and store occupancies differ for
the first time. Sim-projected cost (sim experiment, not hardware): GPT-2 prefill **+5.26%**,
softmax **+8.4%**. It joins the two-cycle election and the delivery ranks as registered
small-divergence entries the post-GO sim realignment folds into one charge model. The list now
also carries the **FIFO-admission +1** — the verdict sidecar's ready bit makes a head poppable at
push+2 rather than push+1, the sole observable the sidecar moves and one that may vanish rather
than be absorbed, since the detector is drawn to migrate into the AGEN stage at LD/ST bring-up.

Resource outlook: cluster is 38% of the device's ALMs with ~15–20k (geometry-order) still owed by
the SIMT side — ALM is the second-tightest resource after DSP. Named recovery levers if needed:
MLAB staging buffers (kills the read AND-OR muxes, needs a wrapper), RAM-backed de-skew
(measured 15 M10K when Quartus once did it uninvited), and — for the scratchpad's accepted load
+1 rather than for area — **back-to-back pops**: a second in-flight scratchpad access so a
successor's service overlaps its predecessor's capture tail, which reduces the read cut's cost to
the latency-only term instead of a full extra cycle of occupancy per load.

Simulator realignment history (current sim state): `array_latency() =
tensor_array_input_stage_depth + 2·array_dim + tensor_mac_pipeline_depth` (knobs, defaults 1 and 3)
and `tmem_rmw_pipeline_depth` (3 — odd is load-bearing) give `tmma_completion_offset()` = **S+55**,
the RTL-true tile latency; a TMEMZ/TMEMLD completes at **S+2** but hands the next op a chain point
of **S+1** (the two are distinct: the successor chains on the start schedule, the write presentation
trails it — `kMoveChainOffset` vs `kMoveCompletionOffset`); a fill is decided at cycle *k* and
reads on *k+1..k+4*, so a cold tile's start gate opens at decide+5 and the SMEM grant window is 6
cycles. Cadence is untouched at 16 cyc/tile — the latency shift is paid once per *drained run*
(+0.057% for S+33→S+51; the S+51→S+54 step plus the parity issue gate then netted −0.23%) and is
visible only in short-drained-run decode attention. The sharpest workload-visible consequence is
the move-interposed bubble: a TMEMLD between two TMMAs now costs 45 cycles against back-to-back,
up from 43 (the residency gate dominates there, so the chain/completion split does not reach it);
consecutive moves execute and complete on consecutive cycles rather than every other cycle. The warp scheduler's structural `TMEMRD` parity issue gate (outcome
`TMEM_PORT_PARITY`, counter `tmemrd_parity_gate_cycles`) keeps `TMEMRD` a fixed 1-cycle execute
op.

Open: everything else in the SM (scalar datapath, scheduler, LD/ST, SFU, copy engine) is
sim-only — the scratchpad's SIMT push, engine write, and writeback edges are TB-driven until
those units land; the DSP-headroom re-check is owed at scalar-multiply/SFU bring-up; the
stall-distribution decision and the 150 MHz cluster campaign re-open at full-SM floorplanning.

## RTL Test-Yield Log

Evidence base for the settle-first test-authoring policy (`rtl/CLAUDE.md` § Test-authoring
timing). One row per test authoring/update pass — **zero-yield passes are logged too** — plus one
row per RTL bug found by any gate, naming the gate that caught it. The log answers: do authored
tests find bugs, and what fraction of bugs do they find that nothing else did?

| Date | Unit | Event | Detail | Bugs found (gate that caught each) |
|---|---|---|---|---|
| — | — | — | (no entries yet — policy adopted 2026-08-02; the first entries land with the SMEM ladder rebuild after the P13 fit gate) | — |

## Key Real-Weights Gates

Opt-in (skip without `models/gpt2/artifacts/`). Most have always-on synth counterparts in CI (`gpt2_prefill_cc_synth*`, `gpt2_decode_batch_synth*`, and `gpt2_decode_gen_synth` for the decode-step machinery); `gpt2_decode_step_cc_bench` and `gpt2_generate_cc_bench` are real-only, and the t200/t288 reference gates have no synth counterpart.

| CTest | Gates |
|---|---|
| `gpt2_prefill_cc_real` (flagship) | 12-layer prefill, last-token int32 logits bit-exact, argmax 262 |
| `gpt2_prefill_real_ref_t200` / `_t288` | Arbitrary-length prefill vs `gpt2_model.py gen-ref` (driver `tools/gpt2_prefill_ref.py`) |
| `gpt2_decode_step_real` | One decode step, all 111 stage gates bit-exact |
| `gpt2_decode_batch_real_a` (B=16) / `real_b` (B=2, rotated prompt) | Batched decode vs `decode_logits_i32.bin`; `real_b` + distinct-prompt synth gates are the ones that discriminate attention-arm bugs |
| `gpt2_generate_real_study` / `_short` / `_long` | Arbitrary-prompt generation; `_long` = 200-token prompt + 100 steps, ids and every step's int32 logits row bit-exact (~1.2B cycles) |

Attention-arm oracles: `--no-tensor-attn` (scalar decode-attention oracle), `--no-wspec-matmul` (data-parallel matmul oracle), `--decomposed-attn` (decomposed-vs-fused prefill A/B at T=64, +3.0%), `MM_SIMT_STAGE` (SIMT-staging vs copy-engine oracle), `GPT2_NO_FUSE=1` (unfused epilog chain).
