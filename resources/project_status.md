# Project Status

> **What this document is.** The current-state synthesis of the project: shipped capabilities, flagship measured numbers, bottleneck rankings, standing caveats, and the register of verdicts (measured negatives, superseded findings, retired mechanisms). It is **rewritten in place** whenever a plan closes out or a flagship number moves — it describes *now*, never a history. Design history and the full argument behind every verdict live in the plan docs under `/project-plans/` (`archived/` once closed) and in git; architecture truth lives in [`gpu_architectural_spec.md`](gpu_architectural_spec.md).
>
> **As of:** 2026-07-30, commits `969e704` (TMEM RMW sim realignment) and `23d6052` (tensor_mem RTL).

## Shipped Capabilities

- **Simulator + runner.** Cycle-accurate C++ performance simulator (functional + timing models) with fixed-latency and DRAMSim3 (DE-10 Nano DDR3-800) external-memory backends, structured Chrome/Perfetto tracing, and a full `Stats` counter catalog.
- **ISA, fully modeled.** RV32IM + tensor core (`TMMA.LO/HI`, `TMEMRD`, `TMEMZ`, `TMEMLD`, `TMEMBASE`, `TWAIT`), SFU/`TLOOKUP` piecewise-linear special functions, shared-memory scratchpad (`SHLD`/`SHST`) + all-warp `BARRIER`, warp divergence (`SETRPC`/`JOIN` + the automatic instrumentation pass), and the asynchronous global→SMEM copy engine (`CPSHAPE`/`CPASYNC`/`CPWAIT`).
- **kernel_cc frontend.** All benchmark kernels are CUDA-flavored C compiled via `add_gpu_kernel()`, with the spill-interleave and divergence assembly passes run automatically. Hand-written `.S` kernels survive only as A/B parity references.
- **End-to-end GPT-2 124M inference, bit-exact.** Real-weights prefill at **any prompt length T ∈ [1, 1024]** (fused single-launch attention at T=64, decomposed four-launch arm elsewhere); autoregressive greedy decode through a pinned, tile-major KV cache at **runtime depth up to 1024**; **batched lockstep decode** of up to 16 independent streams; tensor-core decode attention (`AD_TENSOR`) as the batched-path default. Every configuration is gated bit-exact against the Phase-0 fixed-point model (`tools/gpt2_model.py`), including a 200-token-prompt + 100-step free-running generation gate.
- **RTL bring-up begun.** The tensor-core systolic array and TMEM are landed in `/rtl/`, timing-closed at 150 MHz on the Cyclone V target, with the simulator realigned to RTL-true latencies (see § RTL Bring-Up Status).

## Flagship Measured Numbers

All numbers: 8 warps, 150 MHz fabric clock assumption, bit-exact gates passing. "Fixed" = fixed-latency backend; "DDR3" = DRAMSim3 DE-10 Nano DDR3-800. These figures are recorded in plan docs and commit bodies — no CTest pins a cycle count, so this table (not CI) is the drift-sensitive record.

| Workload | Fixed | DDR3 | Notes |
|---|---|---|---|
| Real prefill, T=64 (flagship) | **43,681,312 cyc** (~683k/token, ~220 tok/s) | 46.4M (~207 tok/s)¹ | argmax 262 (` the`) |
| Real prefill, T=200 / T=288 | 166.4M / 230.3M² | — | decomposed attention arm |
| Decode, batch-1 | ~10.31M cyc/token (~14.5 tok/s) | ~15.1M (~10.0 tok/s) | at the ~124 MB/token weight-streaming wall |
| Decode step, B=16 (tensor attention, default) | **16,840,601 cyc** (~142.5 aggregate tok/s) | 22.43M (107.00 tok/s)¹ | vs 23.54M pre-tensor-arm (1.40×) |
| Attention class within the B=16 step | ~4.46M cyc (derived; ~26% of step) | — | was 11.19M scalar (2.51×; 2.59× pre-realignment) |
| Long-run generation gate | ~1.32B cyc total | — | 200-token prompt + 100 steps, KV depth 304 |

¹ DDR3 figures predate the two RTL-truth realignments and have not been re-measured: prefill was measured at *solely-steering-stork*, batch-1 at *quietly-caching-heron*, the B=16 step at finch P8. The realignments moved the fixed numbers < ±0.25% on prefill but ~+1.0% on the B=16 step. Always quote fixed and DDR3 together — the gap is real (1.35× on the B=16 step at finch P8) and widens as compute shrinks.
² Measured at finch P4, before the realignments.

**Prefill T=64 progression** (each step = one closed plan): 58.8M → 54.3M (fused epilogs + M32 lm_head, *keenly-fusing-swift*) → 50.7M (copy engine, *swiftly-ferrying-osprey*) → 48.1M (4-warp `MM_MT16` lm_head, M pads to 16) → 43.76M (warp-specialized matmuls, *solely-steering-stork*; re-pinned unchanged at 43,755,231 by *firmly-braiding-finch*) → 43,780,355 (array latency S+33→S+51 realignment, +0.057%) → **43,681,312** (TMEM RMW S+51→S+54 + `TMEMRD` parity issue gate, *partitioned-sniffing-quasar* — net −0.23%: the gate hands issue slots to other warps on an issue-bound machine).

**Decode progression:** batch-1 33.63M → 10.11M cyc/token (`MM_MT16` narrow-M projections, ~3.7× per shape) → ~10.31M after the runtime-depth SMEM eviction (finch P5, +1.0% per commit `911529c` — removes the depth-96 ceiling). Batched B=16: 23.54M → 16.67M cyc/step (tensor decode attention default, finch P6/P7) → 16.84M after the two realignments. Batched depth caps with the Kᵀ mirror: B ≤ 4 → T=1024, B=8 → T ≤ 592, B=16 → T ≤ 288.

## Bottleneck Rankings and Next Levers

**Prefill (T=64, fixed), ranked** (post-stork profile: matmul 30.04M / attention 10.22M / LN 3.42M / lm_head 2.67M):
1. **Attention's 12 sequential near-zero-tensor per-head launches** — 851k cyc/layer on the fused T=64 arm; the clear #1 since warp specialization landed.
2. **Residual epilog serialization inside the fused matmul launches** — ~480k cyc/layer above the array floor (stork recovered ~45% of the pre-stork ~875k window; this is what remains).
3. **lm_head residual 16× ISA-floor padding** — only worth hardware for decode; on DDR3 the lm_head is already near the weight-streaming wall.
4. **LayerNorm** — ~285k cyc/layer.

**Long context (decomposed prefill):** **fused two-pass (flash) attention is the top item.** Score traffic is ~10·T² bytes per head-layer × 144 head-layers = 377.5 MB at T=512 and 1.51 GB at T=1024 — ~77M and **~308M cycles** at the measured ~4.9 B/cyc, i.e. ~30% of a T=1024 prefill (analytic: exact byte counts × a measured streaming rate, not a counter reading — no per-region DRAM-traffic counter exists). This is 2–3× the earlier ~100–150M estimate.

**Decode (B=16, DDR3):** matmul class 59.7%, attention 22.5%. Levers, in order: launch-level **scheduling overlap** (matmuls and attention are separate serialized host launches, so memory stall adds to compute instead of hiding under it — several M cyc/step of headroom needing no faster memory); **packed SIMD** (unretired — the #1 hardware lever from the 2026-07 bottleneck audit; the machine is issue-bound at ~0.66 IPC); a **second S-accumulator TMEM parity** for the tensor decode-attention arm (64 rows/warp × 8 = exactly the 512 physical rows — the recorded successor to the rejected `AD_WSPEC`). The corrected tensor-attention array floor is 1,769,472 cyc/step; the measured arm sits ~2.5× above it.

## Standing Caveats and Watch Items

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
| Spec `S+33` tile completion | **Falsified → S+54** | quasar (via RTL bring-up) | Column-flow traversal (2·array_dim) + 3-stage MAC pipeline + depth-3 TMEM RMW; one uniform rule: completion fires when the op's final TMEM write is presented. |
| 4-way (halves × parity) TMEM banking | **Rejected** | partitioned-sniffing-quasar | Half-fills M10Ks into 128 blocks (2×); with the issue gate the residual benefit is ~zero. Reopen trigger: `tmemrd_parity_gate_cycles`. |
| Diagonal-clipped M-band S launches | **Recorded, not built** | firmly-braiding-finch P8 | Not "host geometry only" — needs a C-row-pitch or row-offset kernel argument; prize 1.60× (T=512) to 1.78× (T=1024) on the S class. |
| K-transpose repack as a hardware bottleneck | **Refuted** | precious-tumbling-melody 2c | ~2% of the fused attention kernel at T=64/d=64. |
| Packed SIMD | **Open, unretired** | prefill bottleneck audit 2026-07 | #1 hardware lever on an issue-bound machine. |

## RTL Bring-Up Status

| Unit | State | Fit (Cyclone V SE 5CSEBA6, Quartus 24.1std) |
|---|---|---|
| `core/tensor_array.sv` (+ `tensor_pe`, `tensor_pkg`) | Mainline: column-flow systolic array with the 3-stage MAC pipeline (`prim/prim_mult8_s_p2` + fabric re-register); entry→commit 35 | **150 MHz closed**: 112/112 DSP, 0 M10K, 8,576 ALMs, 26,138 regs, worst-corner setup slack +0.338 ns, all four corners met incl. hold (`expected.json` asserts ≥ 0) |
| `core/tensor_mem.sv` | 2 row-parity SDP slices × 32 columns over `prim/prim_ram_sdp`; depth-3 accumulate RMW; `TMEMRD` loses arbitration (defense-in-depth behind the sim's issue gate) | 52 M10K / 0 DSP / +0.534 ns worst corner (standalone unit probe; fitter packs same-control slices below the 64-block geometry estimate) |

Simulator realignment to RTL truth: `array_latency() = 2·array_dim + tensor_mac_pipeline_depth` (knob, default 3) and `tmem_rmw_pipeline_depth` (3 — odd is load-bearing: it puts the RMW's read and write on opposite parity slices) give `tmma_completion_offset()` = **S+54**. Cadence is untouched at 16 cyc/tile — the +21-cycle latency shift is paid once per *drained run*, so it is nearly free at prefill shapes (+0.057% for the S+33→S+51 step; the S+51→S+54 step plus the parity issue gate then netted −0.23%) and visible only in short-drained-run decode attention (~+3.4% compounded on that class). The warp scheduler's structural `TMEMRD` parity issue gate (outcome `TMEM_PORT_PARITY`, counter `tmemrd_parity_gate_cycles`) resolves the remaining port contention at issue, keeping `TMEMRD` a fixed 1-cycle execute op.

Open: everything else in the SM (scalar datapath, scheduler, LD/ST, SFU, SMEM, copy engine) is sim-only; the DSP-headroom re-check is owed at scalar-multiply/SFU bring-up.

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
