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

All numbers: 8 warps, 150 MHz fabric clock assumption, bit-exact gates passing. "Fixed" = fixed-latency backend; "DDR3" = DRAMSim3 DE-10 Nano DDR3-800. These figures are recorded in plan docs and commit bodies — no CTest pins a cycle count, so this table (not CI) is the drift-sensitive record. **Footnote ⁶ rows are current on the beat-serialized L1 line-port default (2026-08-03); the T=200 / T=288 row (²·³) and the attention-class sub-row (⁴) still owe re-measures on the current defaults.**

| Workload | Fixed | DDR3 | Notes |
|---|---|---|---|
| Real prefill, T=64 (flagship) | **44,646,726 cyc** (~697.6k/token, ~215 tok/s)⁶ | **45,637,598** (~210 tok/s)⁷ | argmax 262 (` the`) |
| Real prefill, T=200 / T=288 | 166.4M / 230.3M²·³ | — | decomposed attention arm |
| Decode, batch-1 | **10,712,963 cyc/token** (~14.0 tok/s)⁶ | **11,225,528** (~13.4 tok/s)⁶ | within ~5% of the matmul DRAM wall |
| Decode step, B=16 (tensor attention, default) | **17,494,805 cyc** (~137.2 aggregate tok/s)⁶ | **18,664,554** (~128.6 aggregate tok/s)⁶ | vs 23.54M pre-tensor-arm |
| Attention class within the B=16 step | **4,585,798 cyc/step** (26.6% of the ⁴-era step)⁴ | — | was 11.19M scalar; owes a re-measure on the current defaults |
| Long-run generation gate | ~1.32B cyc total | — | 200-token prompt + 100 steps, KV depth 304 |

¹ These DDR3 figures predate the RTL-truth realignments (latest: the full oriole pass) and have not been re-measured: batch-1 was measured at *quietly-caching-heron*, the B=16 step at finch P8. The realignments moved the fixed numbers < ±0.25% on prefill but ~+1.0% on the B=16 step. Always quote fixed and DDR3 together — the gap is real (1.35× on the B=16 step at finch P8) and widens as compute shrinks.
² Measured at finch P4, before the realignments.

³ **The T=200 / T=288 figures above predate the phased 16-bank SMEM default (2026-08-02: spec §5.7 rewrite; `shared_mem_banks` 32 → 16, `shared_mem_fixed_mapping` default-on) and are due a re-measure.** The micro-suite A/B against the pre-change tree bounds the expected movement: tensor-bound benches 0 … +1.9% (`matmul_shared_cc` +0.70% — the 8-read fill still fits the 16-cycle tile shadow, `tensor_tile_cycles` flat), reduction benches +8.4 / +9.6% (`softmax_cc` / `rmsnorm_cc` — every access stays fast-path; the cost is the two-phase BROADCAST delivery, 2 cycles where the 32-bank butterfly delivered in 1; a dedicated broadcast fan-out in the narrowed RTL is the recorded recovery lever), stride-1/row-aligned benches 0.00%. The `.S` matmul references moved **+43.7%** — *not* a narrowing cost: their half-line SIMT staging pass was already word-serial under the fixed datapath at 32 banks (`shared_mem_fixed_slow_accesses` = 640 in the baseline counters), and the charge flip surfaced what the legacy degree model had been hiding; the C kernels stage via the copy engine and are unaffected. The `.S`-vs-C parity-canary role is correspondingly weakened for SMEM-staging comparisons.

⁵ Re-measured 2026-08-03 with the `matmul_narrow` wspec build as the DRAMSim3 default (*narrowly-steering-wren*): batch-1 DDR3 step 15,505,874 → 14,341,722 (−7.5%), B=16 DDR3 step 22,890,319 → 21,726,167 (−5.1%), bit-exact; then batch-1 14,341,722 → **11,159,238** (−22.2%) with the third-B-parity full-overlap loop at a **40 KB scratchpad** (narrow launches request `shared_mem_size_words` 10,240; the SimConfig default stays 8,192; B=16 re-measured at 40 KB: step 21,726,167 → **18,543,683** (−14.6%; matmul class −25.7%, share 57.1% → 49.7% — attention is now co-dominant at B=16)). The fixed-backend numbers are unchanged — the fixed backend keeps the data-parallel `MM_MT16` build by backend-aware selection (the shapes' merits invert with memory latency).

⁴ Re-measured 2026-08-02 on the 16-bank SMEM default (fixed backend, 8 warps), discharging footnote ³ for every row that carries it: prefill T=64 43,633,462 → 44,390,601 (+1.7%, and its DDR3 arm 46.4M → 51,470,536), batch-1 decode 10.31M → 10,577,624 (+2.6%), B=16 step 16,853,595 → 17,213,885 (+2.1%), all bit-exact. The movement is where the micro-suite A/B predicted it — the elementwise/reduction classes, not the tensor-bound matmul. The T=200 / T=288 rows still owe theirs.

⁶ Re-measured 2026-08-03 on the beat-serialized L1 line-port default (`line_port_beat_lanes` 32 → 8, *evenly-beating-curlew*: every lane↔line crossing — hit/fill extraction, secondary drain, store compose — pays 4 unconditional beats on one shared network), all gates bit-exact; this discharges the ⁴/⁵ marks on the rows that now carry ⁶. Fixed arms (same-tree attribution against current pins): prefill 44,390,601 → 44,646,726 (**+0.58%**), batch-1 10,577,624 → 10,712,963 (**+1.28%**), B=16 step 17,213,885 → 17,494,805 (**+1.63%**). DDR3 decode arms against the fresh wren/40 KB pins: batch-1 11,159,238 → 11,225,528 (**+0.59%**), B=16 18,543,683 → 18,664,554 (**+0.65%**) — the DDR3 arms move less than fixed because the port serialization partially hides behind memory latency. Prefill DDR3: the prior pins (the 47.0M oriole re-pin, the stale 51.5M table value) predate parts of the wren/40 KB follow-on, so a same-tree one-beat baseline was measured for attribution — 45,647,349 → 45,870,752 (**+0.49%**). Cost shape (micro-suite A/B): within ±1% everywhere except the fully-scattered `embedding_gather` **+20.2%** — the accepted worst case, where the bottleneck migrates from the MSHRs onto the port. The T=200 / T=288 rows still owe their re-measure (now also on this default).

⁷ Re-measured 2026-08-06 on the **write-around L1 default** (write-through + no-write-allocate, adopted via *briefly-bypassing-bittern* → *neatly-detouring-dunlin*: a store miss with no in-flight same-line fill bypasses the cache — compose-only port pass, masked bytes to the write buffer, per-beat byte enables at the port; the write-ack pin is deleted and §5.4's store→load ordering closes at the port): real prefill T=64 DDR3 45,870,752 → **45,637,598** (−0.51%), bit-exact (0 of 50,257 logit mismatches, argmax 262). Synth-flagship A/B vs the pre-adoption tree (DRAMSim3): `gpt2_prefill_cc` −2.7%, `gpt2_decode_gen_cc` −5.9%, `gpt2_decode_batch_cc` −3.74% (step cycles −9.85%); micro-suite movers `matmul_shared_cc` −22.9% and `embedding_gather_cc` −23.9%; the one regression is `softmax_cc` +1.4%. The mechanism is external-read bandwidth plus MSHR MLP (store misses stop consuming MSHRs; external reads fall up to −93%), not locality. Every other row of this table — the fixed prefill arm, both decode rows, T=200/T=288 — still carries pre-adoption pins and owes a re-measure on this default.

**Prefill T=64 progression** (each step = one closed plan): 58.8M → 54.3M (fused epilogs + M32 lm_head, *keenly-fusing-swift*) → 50.7M (copy engine, *swiftly-ferrying-osprey*) → 48.1M (4-warp `MM_MT16` lm_head, M pads to 16) → 43.76M (warp-specialized matmuls, *solely-steering-stork*; re-pinned unchanged at 43,755,231 by *firmly-braiding-finch*) → 43,780,355 (array latency S+33→S+51 realignment, +0.057%) → 43,681,312 (TMEM RMW S+51→S+54 + `TMEMRD` parity issue gate, *partitioned-sniffing-quasar* — net −0.23%) → 43,633,462 (the full RTL-truth realignment: fill decide/act, `RD_LEAD` 3, array input stage, move chain-point S+1 / completion S+2 — net −0.11%: the chain-anchored move rule recovers more than the added pipeline stages cost) → 44,390,601 on the 16-bank SMEM default (+1.7%) → **44,646,726** on the beat-serialized L1 line-port default (+0.58%).

**Decode progression:** batch-1 33.63M → 10.11M cyc/token (`MM_MT16` narrow-M projections, ~3.7× per shape) → ~10.31M after the runtime-depth SMEM eviction (finch P5, +1.0% per commit `911529c` — removes the depth-96 ceiling) → 10.58M on the 16-bank SMEM default (+2.6%) → **10.71M** on the beat-serialized line-port default (+1.28%) → DDR3 arm 15.51M → 14.34M (*narrowly-steering-wren* wspec narrow matmul + staging lookahead, DRAMSim3-only default; fixed arm unchanged) → 11.16M (third B parity, 40 KB) → **11.23M** on the line-port default (+0.59%). Batched B=16: 23.54M → 16.67M cyc/step (tensor decode attention default, finch P6/P7) → 16.84M after the first two realignments → 16.85M after the full RTL-truth realignment (+0.077% — the move-completion +1 in TWAIT tails, nearly cancelled by the chain-anchored recovery) → 17.21M on the 16-bank SMEM default (+2.1%, the elementwise/reduction classes) → **17.49M** fixed / **18.66M** DDR3 on the beat-serialized line-port default (+1.63% / +0.65% vs the 40 KB DDR3 pin 18.54M). Batched depth caps with the Kᵀ mirror: B ≤ 4 → T=1024, B=8 → T ≤ 592, B=16 → T ≤ 288.

## Bottleneck Rankings and Next Levers

**Prefill (T=64, fixed), ranked** (post-stork profile: matmul 30.04M / attention 10.22M / LN 3.42M / lm_head 2.67M):
1. **Attention's 12 sequential near-zero-tensor per-head launches** — 851k cyc/layer on the fused T=64 arm; the clear #1 since warp specialization landed.
2. **Residual epilog serialization inside the fused matmul launches** — ~480k cyc/layer above the array floor (stork recovered ~45% of the pre-stork ~875k window; this is what remains).
3. **lm_head residual 16× ISA-floor padding** — only worth hardware for decode; on DDR3 the lm_head is already near the weight-streaming wall.
4. **LayerNorm** — ~285k cyc/layer.

**Long context (decomposed prefill):** **fused two-pass (flash) attention is the top item.** Score traffic is ~10·T² bytes per head-layer × 144 head-layers = 377.5 MB at T=512 and 1.51 GB at T=1024 — ~77M and **~308M cycles** at the measured ~4.9 B/cyc, i.e. ~30% of a T=1024 prefill (analytic: exact byte counts × a measured streaming rate, not a counter reading — no per-region DRAM-traffic counter exists). This is 2–3× the earlier ~100–150M estimate.

**Decode (B=16, DDR3):** matmul class 49.7% (post-wren third parity; was 59.7%), attention ~25% — the two are now co-dominant. Levers, in order: launch-level **scheduling overlap** (matmuls and attention are separate serialized host launches, so memory stall adds to compute instead of hiding under it — several M cyc/step of headroom needing no faster memory); **packed SIMD** (unretired — see the mix profile below); a **second S-accumulator TMEM parity** for the tensor decode-attention arm (64 rows/warp × 8 = exactly the 512 physical rows — the recorded successor to the rejected `AD_WSPEC`). The corrected tensor-attention array floor is 1,769,472 cyc/step; the measured arm sits ~2.5× above it.

**Decode instruction-mix profile (B=16, fixed, 2026-08-02).** Measured with the `issued_by_type` / `issued_alu_*` histograms and `GPU_SIM_MIX_DUMP=1` (§ Trace & Perf Counters). Whole step: 26,139,293 issues over 34,427,769 cycles, **IPC 0.759**, tensor array busy 59.8%. The single most important result is that *the step is not uniformly issue-bound* — it splits into three regimes, and instruction-count levers only pay in two of them:

| Class | Share of step | IPC | Array busy | Scheduler idle | Bound by |
|---|---|---|---|---|---|
| `matmul_shared_mt16` | 50.7% | 0.755 | **93.6%** | 23.6% | the systolic array — near roofline |
| `attention_decode_tensor` | 26.6% | 0.633 | 46.4% | 32.3% | mixed: instruction stream + `TWAIT`/barrier serialization starving the array |
| elementwise (2 requant epilogs, LN, resid) | 22.7% | **0.917** | 0% | 3–5% | the issue port, ~1:1 with instruction count |

Mix of the whole step: `ALU_R` 34.6% + `ALU_I` 26.6% = **61.2% plain ALU**, `BRANCH` 6.2%, `LUI` 6.1%, `TMMA` 4.5%, `LOAD` 4.1%, `SETRPC` 3.6%, `MUL` 3.2%, `STORE` 1.8%; `JOIN` 1.0%. Within the ALU bins the largest single ops are `add` 30.1% (R+I), `sll` 7.9%, `and` 7.3%, `or` 4.0%. Reading that per class:

- **Elementwise (22.7%, issue-saturated).** 73.7% of its issues are ALU, and **35.6% of all its issue slots are shift/mask/or/xor** — pure sub-word pack/unpack around INT8/INT16 data that arrives 4-per-`lw` (loads are only 6.2% of the class). This is the packed-SIMD target, and here instruction count converts to cycles almost 1:1.
- **Attention (26.6%).** 26.2 issues per `TMMA`; `SETRPC`+`JOIN` alone are 7.2% of the class. Its 54% array idle is what an instruction-count lever would recover.
- **Matmul (50.7%) is array-bound, not issue-bound.** Its inner loop spends 44 of every 52 issue slots on operand-address formation (per 8 `TMMA`s: 8 `LUI` + 8 `ADDI` + 8 `ADD` for the SMEM tile bases, plus a 10-instruction `slli`/`and`/`xor` swizzle chain), because `TMMA`'s `imm12` is fully consumed by the TMEM row (spec §2.2) and both SMEM operand bases must be materialized in GPRs. Ugly, but at 93.6% array occupancy removing all of it buys ≤ 7%. **Do not spend ISA budget here on the strength of the mix alone.**

**Correction to the standing "issue-bound at ~0.66 IPC" line:** that is the *prefill* audit's finding and does not transfer to decode as a whole. At B=16 decode, the ~50% of the step that dominates is array-bound, and the issue-bound fraction is the ~23% elementwise tail plus part of attention. Sizing any instruction-count lever against the whole step overstates it by roughly 2×.

**External memory bandwidth by phase (2026-08-02).** Bytes = `(external_memory_reads + external_memory_writes) × 128` (both directions move whole lines); GB/s at the 150 MHz fabric assumption; "%peak" is against the DE-10 Nano DDR3-800 ×32 ceiling of **3.2 GB/s = 21.3 B/cycle** (`sim/configs/dram/DDR3_4Gb_x16_800.ini`: tCK 2.5 ns, 32-bit bus).

| Phase | Backend | Traffic | B/cycle | GB/s | % peak | writes | L1 hit |
|---|---|---|---|---|---|---|---|
| Prefill T=64 | fixed | 278.6 MB | 6.27 | 0.94 | 29% | 20.4% | 67.5% |
| Prefill T=64 | DDR3 | 283.1 MB | 5.50 | 0.83 | 26% | 19.2% | 67.6% |
| Decode step, batch-1 | fixed | 169.4 MB | 16.02 | 2.40 | 75% | 7.0% | 56.2% |
| Decode step, batch-1 | DDR3 | 169.4 MB | 10.93 | 1.64 | **51%** | 7.0% | 56.2% |
| Decode step, B=16 | fixed | 240.7 MB/step | 13.98 | 2.10 | 66% | 12.4% | 50.1% |

Prefill is compute-dense — it demands under a third of the DDR3 ceiling, which is why its fixed→DDR3 gap is small (44.4M → 51.5M, +16%). Decode is the opposite: batch-1 moves **169 MB/token** (1.27× the 124 MB INT8 weight set — the re-read amplification over a pure stream) and the `matmul_shared_mt16` kernel alone demands 2.75 GB/s, 86% of peak. Batching is what breaks that: B=16 moves 240.7 MB/step = **15.0 MB/token**, an 11.3× amortization of the same weight stream.

**The DDR3 shortfall is memory-level parallelism, not DRAM peak.** On the batch-1 DDR3 arm, `matmul_shared_mt16` achieves 1.77 GB/s — 55% of the ceiling — while read latency rises 17 → 47.3 cycles. Average line reads in flight (Little's law: `ext_rd / cycles × rd_lat`) is **4.11**, against a structural budget of 12 (`num_mshrs` 4 + `copy_engine_max_inflight` 8), with `mshr_stall_cycles` at only 8.4% — the cache's miss parallelism is not what is short. Filling the 12-line budget would push reads toward the DRAM ceiling (21.3 B/cyc) rather than today's 11.1, though latency and concurrency are coupled (the 47.3 cycles already includes queuing), so 1.9× is an upper bound that would land lower in practice. **The isolated sweep below shows the budget itself is not the constraint** — 2–4 outstanding reads already saturate this DRAM — so the reachable headroom has to come from keeping the engine issuing, not from a deeper budget.

**The memory penalty is real, and it lands as tensor-array idle.** Fixed → DDR3 on the batch-1 step costs +4,928,250 cycles, and `matmul_shared_mt16` alone accounts for +4,851,096 of it (8,719,471 → 13,570,567, +55.6%) — essentially the whole penalty. Array-busy cycles are near-constant across the two backends (8,161,075 → 8,599,361: the same tensor work), so the extension is **array idle**, which grows 558,396 → 4,971,206 cycles (6.4% → **36.6%** of the kernel). The scheduler issues nothing at all on **51.0%** of the kernel's cycles under DDR3 vs 23.6% fixed. This kernel is not absorbing memory latency behind warp switching.

**Where the starvation enters is *not* the stager.** `tensor_stage_start_stall_cycles` — the array wanting to start a tile whose operands are not yet resident — is **0.9% → 1.1%**, and `tensor_fifo_full_stall_cycles` is **0 on both backends**. The array idles because the orchestrator FIFO is *empty*: no warp is issuing `TMMA`. The warp-side stall counts show where they are instead (absolute warp-cycles, fixed → DDR3): **`CPWAIT` 2,575,756 → 11,546,609 (×4.5)**, **parked at `BARRIER` 4,179,629 → 11,031,866 (×2.6)**, while scoreboard RAW/WAW is nearly flat at 9,797,136 → 10,736,775 (+10%). So the copy engine's latency reaches the array through the *warps* — they block at `CPWAIT` on staging, and the post-staging `BARRIER` then parks every other warp behind the slowest — not through the stager's start gate. The barrier is what removes latency tolerance: 8 warps cannot cover for one another when they all synchronize on the same staging boundary. One lever follows: restructure staging so compute overlaps it instead of barriering against it. (Raising the engine's outstanding-read depth was the other candidate; the isolated sweep below retracts it.) *(Counter caveat: the per-warp stall counters are incremented once per active warp per cycle in a first-match-wins scan, and inactive/retired warps are skipped, so their denominator is active warp-cycles, not `cycles × num_warps` — read the absolute counts and the fixed-vs-DDR3 deltas, not a share of 8 warps.)*

The other decode kernels run at 0.5–1.0 lines in flight and are latency-bound, not bandwidth-bound.

**Copy-engine outstanding-read depth is NOT a bandwidth lever — verdict, measured; this retracts the lever suggested above.** Measured on `tests/copy_bw_cc`, a probe that streams global→SMEM through the copy engine with **no consumer** (no array, no SIMT loads, no epilog), so achieved bandwidth is bounded by the engine's budget and DRAM rather than by a downstream unit's drain rate — a matmul cannot answer this question because there the array paces the fetcher. Sweeping `copy_engine_max_inflight` against the global row stride (DDR3, 150 MHz, 256 descriptors × 16 rows × 128 B, read B/cycle and % of the 21.3 B/cyc peak):

| stride | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| 128 B (contiguous) | 10.85 (51%) | **18.48 (87%)** | 18.48 (87%) | 18.48 (87%) | 18.48 (87%) | 18.48 (87%) | 18.48 (87%) |
| 512 B | 10.53 (49%) | 17.49 (82%) | **17.96 (84%)** | 17.96 (84%) | 17.29 (81%) | 17.29 (81%) | 17.29 (81%) |
| 2048 B | 9.12 (43%) | 14.42 (68%) | **17.83 (84%)** | 17.64 (83%) | 15.99 (75%) | 15.99 (75%) | 15.99 (75%) |
| 8192 B | 7.62 (36%) | 12.52 (59%) | **17.73 (83%)** | 17.52 (82%) | 17.51 (82%) | 17.51 (82%) | 17.51 (82%) |

Three results. **(1) Saturation is at 2–4 outstanding line reads** — 2 when contiguous, 4 once strided — so the shipped default of 8 already carries 2–4× margin and raising it can buy nothing. **(2) The achievable ceiling is ~87% of theoretical peak** (82–84% strided), not 100%; that gap is DRAM overhead, not a design deficiency. **(3) Past saturation, extra depth is neutral at best and negative at mid strides** — 512 B and 2048 B lose 3–11% going from 4 to 16 outstanding (17.83 → 15.99 at stride 2048), consistent with more interleaved streams thrashing open rows. Latency meanwhile grows exactly as Little's law demands at fixed throughput (10.5 → 50.9 cycles at stride 128), and `lines_in_flight` plateaus near 7–8 regardless of budget, so a budget above ~16 is not even reachable. **Consequence for the decode finding above:** the batch-1 matmul's 11.1 B/cyc at 4.11 lines in flight is well *below* what 4 outstanding reads deliver here (17.8), so its shortfall is that the engine is idle or bursty — the `CPWAIT`/`BARRIER` structure — not that its budget binds. Only the staging-overlap lever survives.

**Why the matmul's DDR3 bandwidth is short: burstiness, not pattern, stores, or depth.** The staging descriptors are, for both operands, **16 rows × 128 contiguous bytes at a stride of `k` (A) or `n` (B)** — `mm_stage_a_auto` / `mm_stage_b` in `mm_common.h`, shape `GPU_CP_SHAPE_PACK(16, L, TILE)` with `L = 128`. At the decode shapes that stride is 768–3072 B, so each descriptor is 16 separate cache lines, one per strided row. Four candidate explanations, measured against the isolated probe:

- **Access pattern: mostly exonerated.** The probe at stride 2048 reaches 17.65 B/cyc (83% of peak) with the same 16×128 geometry. Strided-ness costs ~4 points versus contiguous, not the observed shortfall.
- **Stores: exonerated.** Sweeping concurrent write traffic against the read stream, reads lose **3.0% at a 4.9% write share** — the matmul's own share is 5.7%. Writes do not depress the *total* ceiling either: at a ~50/50 mix total bandwidth **rises** to 19.60 B/cyc (91.9% of peak) versus 18.48 (86.6%) for reads alone, so the DRAM handles the mix better than a pure read stream and stores simply take a proportional share of the bus.
- **Outstanding-read depth: exonerated** (see the sweep above — 2–4 saturates, the default is 8).
- **Burstiness: this is it.** The `copy_inflight_histogram` on the real kernel is sharply **bimodal — 41% of cycles with *nothing* in flight and 34% at the full budget of 8** (`copy_engine_busy_cycles` 61.6%). The isolated probe at the same stride and budget is unimodal by comparison: 5% idle, 58% at full. Mean occupancy when non-zero is **6.43 in the kernel vs ~6.9 in the probe** — so *while it is running* the kernel's fetcher is nearly as saturated as the probe. Essentially the entire deficit is the dead time: `11.12 / (1 − 0.41) = 18.8 B/cyc`, which lands at the probe's supply ceiling.

The dead time is structural, not incidental. In the data-parallel form each round runs `BARRIER_drain` → stage round r+1 → **`MM_STAGE_WAIT()`, which is `gpu_cp_wait()` — a *full* drain to threshold 0** → `BARRIER_vis` → issue TMMAs. The engine bursts through the round's descriptors, drains to empty, and then idles until the next round boundary while the array consumes and the warps sync. Under the fixed backend that burst is short enough to hide; at 47-cycle DRAM latency it sits on the critical path between the two barriers. **This diagnosis was acted on by *narrowly-steering-wren* (2026-08-03) — see "What the restructure achieved" below — which removed the wait-side mechanism completely and thereby exposed a second, previously hidden dead-time term the histogram could not separate: the steering/issue serial window.**

**Can the fetcher ever saturate? Static derivation.** Three measured quantities settle it. (1) *Work per staged tile:* the array runs 16 cycles per `TMMA` (`tensor_array_dim`), so the decode step's 482,688 matmul `TMMA`s have a hard array floor of **7,723,008 cycles**. (2) *Bytes per staged tile:* the same launches read 1,178,886 lines = **150.9 MB**, i.e. 2.442 lines = **312.6 B per `TMMA`**. (3) *What saturating DRAM costs:* 2–4 outstanding line reads, a bandwidth-delay product of `17.1 B/cyc × 47.3 cyc / 128 B` = **6.3 lines** against a budget of 8 — already satisfied.

Divide (2) by (1): keeping the array 100% fed needs `312.6 / 16` = **19.54 B/cyc**. The measured achievable rate at this stride and write share is **17.1 B/cyc**. **19.54 > 17.1, so 100% array occupancy is arithmetically impossible on this DRAM** — the tile's intensity is below what DDR3-800 ×32 can supply. The ceiling is:

| | cycles | array occupancy | vs dp baseline |
|---|---|---|---|
| Data-parallel `MM_MT16` (DDR3, bursty) | 13,570,567 | 63.4% | — |
| `matmul_narrow` wspec + 1-round lookahead (2 parities, 32 KB) | 12,406,415 | 69.4% | 1.094× |
| **Shipped: + third B parity, full overlap (40 KB SMEM, measured)** | **9,223,931** | **84.9%** | **1.471×** |
| Fetcher 100% busy at 17.1 B/cyc (the *former* target — see below) | 8,824,410 | 87.5% | 1.54× |
| Fixed-latency backend (dp form, measured) | 8,719,471 | 93.6% | 1.56× |
| Array floor (infinite bandwidth) | 7,723,008 | 100% | 1.76× |

The 8.82M row was this table's original target: a perfectly overlapped fetcher lands within 1.2% of the fixed-latency schedule (that schedule demands 17.31 B/cyc and DDR3 supplies ~17.1). **The wren restructure proved that row unreachable by staging overlap alone** — see the achieved-vs-target accounting below.

The tile geometry is already at the optimum, in both directions. Shrinking `N_t` 128 → 64 to free scratchpad is self-defeating: bytes/MAC scales as `1/M_t + 1/N_t`, so A traffic per `TMMA` doubles and the required rate rises to ~23 B/cyc, **above the 21.3 B/cyc DRAM peak**. Growing `M_t` 16 → 32 drops the requirement to ~10 B/cyc, comfortably suppliable — but at decode's M it doubles the `TMMA` count for the same useful work, giving a 15.4M-cycle array floor, worse than the 8.8M bandwidth-bound target. Narrow M is simultaneously what makes decode fast on the array and what makes it DRAM-hungry.

**What the restructure achieved — and what it refuted (*narrowly-steering-wren*, 2026-08-03, shipped).** The staging overlap was built on a new warp-specialized narrow-M execution shape (`kernel_cc/examples/matmul_narrow.c`: warp 0 steers the whole 16×128 tile — all descriptors, all TMMAs A-tile-major with structural 7/8 A-staging reuse — warps 1–3 drain the previous tile's epilog off a TMEM parity ping-pong; zero round-loop barriers), with the steering loop pipelined one staging stage ahead: `gpu_twait()` full drain → enqueue round r+1's descriptors → `gpu_cp_wait_group(D)` → issue round r. Two SMEM parities suffice for exactly this depth and no more (staging r+2 would target the parity batch r is reading — deeper lookahead requires a third parity), and a threshold-form `TWAIT` is unsound at the hoisted enqueue point (batch r is unissued there, so no nonzero threshold proves batch r−1 retired). It is the **DRAMSim3 default** for the decode projections and both lm_heads; under the fixed backend the data-parallel `MM_MT16` build remains the default because the merits invert (narrow is −36% *worse* there at decode shapes — the per-round drain is pure loss when fetch is free), and `--no-wspec-matmul` forces the dp oracle everywhere.

Measured (decode step, DDR3): matmul class **13,570,567 → 12,406,415 (−8.6%)**, step 15,505,874 → **14,341,722** (−7.5%); B=16 matmul class −8.6%, step −5.1%. The wait-side mechanism is fully dead — `cpwait` warp-stalls fell 15.2M → 7K — **but `copy_inflight_histogram` bin 0 moved only 41% → 37% and engine duty 61.6% → 66.3%, refuting the claim above that "essentially the entire deficit is the dead time" removable by queuing ahead.** With descriptors always queued, the engine idles because the *round period* exceeds the fetch time: per round (micro-bench accounting, qkv shape) fetch ≈ 546 cyc < array ≈ 569 cyc, plus a ~270-cycle **steering-warp serial window** (32 TMMA issues + descriptor/cursor algebra + ~214 cyc of scoreboard stall, fully exposed because the 3 fleet warps are parked at the tile barrier and can hide nothing). The 19.54 > 17.1 "engine is the bottleneck" premise does not hold per-round in this shape. Residual decode-matmul levers were then re-ranked and the top one taken (2026-08-03, follow-on, shipped): **the third B parity + 40 KB scratchpad** unlocks the full-overlap steering loop — `cp_wait_group(D)` → issue batch r *while r−1 drains* → `twait_group(32)` (sound only because issue precedes it) → enqueue staging r+2 into the ring slot r−1 last read (mod-3 B ring cursor, never reset across tiles; A keeps 2 parities — its super-strip cadence already carries the 2-round distance). Measured: matmul class **12,406,415 → 9,223,931 (−25.7%)** at 150 MHz, **8,805,547** at 133 MHz — both within 1% of the derived walls (max(array span, DRAM) ≈ 600/569 cyc/round); step 14.34M → **11.16M** (−22.2%, 13.4 tok/s). Per round: period 839 → 631, array occupancy 84.9%, engine duty 90.5%, per-round `twait` drain 382 → 14. The kernel now sits within ~5% of its DRAM wall at 150 MHz and is array-bound at 133. Remaining levers, in order (re-ranked 2026-08-03 after the `tensor_stream_smem_blocked` investigation): **(1)** the last ~60 cyc/round of steering serial window (one engine-unqueued issue window per tile from the cross-tile slot's full `cp_wait()` — the recorded refinement is splitting the cross-tile B onto round R−2's slot); **(2)** ~10 cyc/round of array-span inflation with known causes (TMEMZ zeroing ~5.3, `tensor_stage_start_stall` ~4.8); **(3)** nothing else until DRAM. **`tensor_stream_smem_blocked_cycles` is exonerated — it was never a stall.** The counter counts cycles the streamer *holds its SMEM ownership grant* (the window in which SIMT `SHLD` pops would be blocked — a footprint, not a suffering; see `trace_and_perf_counters.md`). Its ~319 cyc/round is the exact arithmetic footprint of 32 fills × (8 bank-row reads + ~2 decide/acquire) at the 16-bank geometry with the A-streamer reuse retired (every `TMMA` refetches A), which is why it is invariant across arms, backends, and loop shapes — it is a pure function of `TMMA` count × bank geometry. It blocks nothing in the engine-staged kernels (they issue no SIMT SMEM accesses during the stream; `shared_mem_stores_during_stream` = 0), and its true cost to the array is the `tensor_stage_start_stall_cycles` ~4.8 cyc/round already counted in (2) — the fills fit inside the 16-cycle tile shadows. **Hardware ask recorded:** 40 KB SMEM at 16 banks is 640 words/bank = a 3-deep M10K cascade per bank = **48 M10K vs the fitted 32**, and the P14 SMEM fit closed at 512-word depth — the RTL refit is owed before this default can be called synthesizable (see `fpga_resource_budget.md`).

**Dropping the fabric clock to 100 MHz does not pay for itself — verdict, measured.** A slower fabric shortens DRAM latency *measured in cycles* (47.3 → 30.5, tracking the 100/150 ratio) and raises the per-cycle bandwidth ceiling (21.3 → 32 B/cyc), and the counters confirm the mechanism works: `matmul_shared_mt16`'s array occupancy recovers 63.4% → **78.4%** and its cycles fall 13,570,567 → 10,980,095 (−19.1%). But the cycle saving is far short of what the longer cycle costs. Break-even requires cycles to fall by `1 − 100/150 = 33.3%`:

| Workload (DDR3) | 150 MHz | 100 MHz | cycles | wall clock |
|---|---|---|---|---|
| Prefill T=64 | 47,005,545 cyc / 313.4 ms | 45,410,557 cyc / 454.1 ms | **−3.4%** | **+44.9%** |
| Decode step, B=1 | 15,505,874 cyc / 103.4 ms | 12,774,680 cyc / 127.8 ms | **−17.6%** | **+23.6%** |

Prefill is compute-bound and barely moves; decode recovers half its memory penalty and still loses. The bound is stronger than the table: at 100 MHz even a **perfect** memory system — taking the fixed-latency backend's 10,577,624-cycle step as an optimistic floor — gives 105.8 ms/token, still worse than the 103.4 ms the 150 MHz machine achieves today against real DDR3. So there is **no memory-side argument for a lower fabric clock**; the clock is a timing-closure decision and its throughput cost is close to linear. Reproduce with `--fpga-clock-mhz` on the prefill / decode-step benches (README § CLI flags).

**Write traffic is line-granular.** The write-through L1 emits a full 128 B line per drained write-buffer entry, so the elementwise kernels — which write INT8/INT16 rows — spend 32–42% of their external traffic on writes (`layernorm_full` 41.7%, `resid_add16` 31.6%) against a 5.7% write share in the weight-streaming matmul. Unquantified as amplification: no counter records bytes actually stored, so this is the write-side traffic, not a measured waste factor.

## Standing Caveats and Watch Items

- **`tensor_stage` slot allocation is pointer-based and safe only at `SLOTS = 2`.** The fill-start gate reads the slot *count* while the fill lands at the round-robin *pointer*; strict in-order claim/release makes them coincide at depth 2, but a deeper geometry can point at a busy slot while the count shows room. Sim and RTL share the structure (a violation would corrupt both identically). Growing `SLOTS` requires a free-slot scan — noted in the `tensor_stage.sv` header.
- **The Kᵀ mirror is host-maintained.** The tensor decode-attention arm streams the KV cache's transposed Kᵀ mirror block, which the *host* cache writers maintain at zero simulated cost. On real hardware that is ~147 KB/step of scattered transposed byte-stores, best folded into the qkv requant epilog. **Un-modelled — must be quoted alongside the tensor-arm win.** It also costs +50% KV-cache DRAM (the source of the batched depth caps above).
- **`real_a` alone is not a valid gate for attention-arm changes.** `gpt2_decode_batch_real_a` runs 16 identical prompts → 16 identical caches, under which even a block-diagonal (wrong) attention shape reproduces the golden. `real_b` and the distinct-prompt synth gates are the discriminating ones.
- **TMEMRD parity: two different bounds, do not conflate.** The *port* conflict is bounded at 2 consecutive same-parity cycles. The *issue deferral* is **not** — round-robin shares a period-2 rhythm with the parity alternation, so a gated `TMEMRD` can be skipped every turn until the drain window ends; it is bounded by the remaining accumulate window (≤ `array_dim` per in-flight `TMMA` drain), and costs the machine almost nothing (measured: 8 skipped turns → +3 machine cycles). Never write "at most 2 cycles" about the deferral. `tmemrd_parity_gate_cycles` is the counter; sustained growth there is the trigger to reopen 4-way banking.
- **112/112 DSP is zero headroom.** The tensor array consumes every DSP on the 5CSEBA6. Re-check at scalar-multiply-unit/SFU bring-up, when fitter pressure toward the proven 86-block floor becomes real.
- **`tools/bench_compare.py` silently drops benches.** `gpt2_decode_batch_cc` emits `cycles`/`issued_instructions` where `SUMMARY_METRICS` expects `total_cycles`/`total_instructions_issued`, so its row vanishes from the delta table with no SKIP or FAIL (the history DB stores both sides correctly — recover numbers there); and `BENCHMARK_SPECS` carries 18 of the sweep's 25 entries despite its keep-in-sync comment. Fix the metric map and the specs sync before relying on it for full-suite A/Bs.
- **`gpt2_decode_batch_cc`'s text-mode `cycles` is a whole-process total** that includes the gate cross-check re-runs (3,478,617 at the adoption sweep); the measured workload is prefill 2,038,638 + steps 354,209 = **2,392,847** — quote the latter as the flagship baseline.
- **`dramsim3_write_commit_latency_tck` is now a first-order latency knob.** With §5.4 ordering closed at the port, a read behind an overlapping outstanding write waits the full synthetic commit window (~30 tCK ≈ 11 fabric cycles), where the constant previously only timed a pin release. Exposure is bounded by `external_read_order_hold_cycles` (≈388 across the prefill chain); sustained growth there is the trigger to calibrate the constant against real controller behavior.
- **Five cache test fixtures re-declare the same mem-response scaffolding** (`test_cache*.cpp` ×3, `test_line_port_beats.cpp`, `test_memory_boundary_trace.cpp`); every `L1Cache` signature change edits all five. Extract a shared `cache_fixture.h` at the next test-touching pass.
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
| A-operand reuse in the SMEM streamer (skip the A refetch when a `TMMA`'s `a_base` equals the last fill's) | **Retired** | briskly-orchestrating-oriole | Removed from spec, sim and RTL. It matched on ADDRESS while caching CONTENT with no invalidation of any kind — not on SMEM writes, barriers or launch boundaries — so correctness rested on an unwritten software convention; the sim could not exhibit a violation (its functional model reads true SMEM at issue, making reuse timing-only there) and the harness stack was structurally blind (harness SMEM content is a pure function of address). Measured cost of removal (A/B on the tensor-heavy micro benches, DRAMSim3): on `matmul_shared_cc` at a 67% former hit rate, `tensor_stage_fetch_cycles` +51% and `tensor_stream_smem_blocked_cycles` +690 — and **total cycles identical to the digit** (20,234), with IPC, every scheduler counter and the FIFO occupancy histogram unchanged; the extra port traffic is fully absorbed by warp latency tolerance. All other benches flat. The wspec GPT-2 shapes (87.5% structural former hit rate) were re-pinned post-removal (2026-08-03, real-weights T=64, DRAMSim3): wspec 47.01M vs data-parallel 51.47M end-to-end — the wspec win stands at −8.68% total / −9.5% on the layer GEMMs it touches, and the re-measure tag is closed. Any future reuse is **explicit weight-side** reuse in the weight-stationary array — an ISA-visible contract, not an implicit address-matched cache. |
| Spec `S+33` tile completion | **Falsified → S+55** | quasar (via RTL bring-up), then oriole | Column-flow traversal (2·array_dim) + 3-stage MAC pipeline + depth-3 TMEM RMW gave S+54; the cluster timing campaign's beat-bus input register (D3) added the last cycle. One uniform rule throughout: completion fires when the op's final TMEM write is presented — which is also what puts a TMEMZ/TMEMLD at S+2 rather than S+1. |
| 4-way (halves × parity) TMEM banking | **Rejected** | partitioned-sniffing-quasar | Half-fills M10Ks into 128 blocks (2×); with the issue gate the residual benefit is ~zero. Reopen trigger: `tmemrd_parity_gate_cycles`. |
| Diagonal-clipped M-band S launches | **Recorded, not built** | firmly-braiding-finch P8 | Not "host geometry only" — needs a C-row-pitch or row-offset kernel argument; prize 1.60× (T=512) to 1.78× (T=1024) on the S class. |
| K-transpose repack as a hardware bottleneck | **Refuted** | precious-tumbling-melody 2c | ~2% of the fused attention kernel at T=64/d=64. |
| Packed SIMD | **Open, unretired** | prefill bottleneck audit 2026-07 | #1 hardware lever on an issue-bound machine. |
| `FixedLatencyMemory` port-occupancy modeling (close the D1/D2/D3 mem-transport divergences) | **Rejected — divergences accepted flatly** | LSU stage-1 closeout 2026-08-05 | The fixed backend is a latency calibration stand-in, not the optimization target (DRAMSim3 is, and it now carries the fabric-port beat model — next row). RTL vs fixed-backend divergences stand as measured and shape-asserted: write ack L−7 cycles early (ack-at-acceptance); write throughput 1 burst/(LINE_BEATS+1) cycles vs 1/cycle; read return 1 line/LINE_BEATS cycles vs 1/cycle. Bounded lockstep arms remain the exact-comparison gate; fixed-backend absolute numbers carry the known gap. Reopen trigger: a workload decision that hinges on fixed-backend write/return bandwidth. |
| DRAMSim3 fabric-port beat occupancy (§5.6.1 in the sim's DDR3 backend) | **Adopted mainline** 2026-08-05 | fabric-port audit 2026-08-05 | The DRAMSim3 backend now models the 256-bit port's one-beat-per-cycle discipline: write bursts hold the outbound port `chunks_per_line` (4) cycles pushing one chunk/cycle into the CDC FIFO, read commands cost one cycle, read/write never post concurrently, queued reads issue strictly before queued writes (the §5.6 wrapper arbitration — previously the sim's request FIFO was strictly in-order), and fills stream back over 4 readdatavalid beats with delivery (and the latency stat) on the final beat. Client acceptance guarantees unchanged (internal command queues = the wrapper's `waitrequest` hold). Measured cost: GPT-2 short flagships +0.49% (prefill T=64) / +1.35% (decode-gen 6 steps) / +0.70% (decode-batch 2×2); kernel micro-suite within ±2%, worst +2.8% (`fused_linear_activation_cc`), with `gemv_cc` −2.3% and `embedding_gather` −1.8% from the added read priority. Slight pessimism registered: the return path carries one extra CDC cycle beyond the strict RTL minimum. The posted-write ack anchor (30 tCK DRAM-commit vs RTL ack-at-acceptance, §5.6.1) is deliberately untouched — still owed at LSU realignment. |
| Compose-in-fabric L1 store scatter (`line_port_net`'s write fabric) | **Superseded → compose-in-array via M10K byte enables** | LSU stage-1 kickoff 2026-08-05 | Stores land in the L1 data array through byte-enable writes (`prim_ram_sdp_be`, P16) instead of read-modify-write through the scatter fabric — **Shipped 2026-08-05** as `l1_data_array` + `l1_bank_array`, retiring `line_port_net`. What the array actually removes is the 1,024-bit line register, the 128-bit byte-enable accumulator and the merge's feedback loop; the per-byte 8-way priority select is **not** removed — a beat's 8 lanes can still name arbitrary bytes of the line. **P18 round 1 (2026-08-05) measured the answer: 8,638 ALM vs the 9,739 baseline (−11.3%)** — the loop was ~1.1 K, the select is the dominant cost, and the earlier ~3.5–4.5K ALM projection is refuted. The gather read cone survives as the campaign's worst family, launching from the flow-through M10K read (slack −5.764 ns); **round 2 harvested 2026-08-05** (banks back to `OUTPUT_REG = 1`, beat schedule shifted a cycle): 8,876 ALM / 5,359 regs, slack −4.192 ns, the flow-through family cleared and the pure fabric gather cone left as the worst. **Round 3 harvested 2026-08-05** — the fabric split into FABRIC-A (word routing) and FABRIC-B (byte shaping) across a 330-flop mid-rank: 8,707 ALM / 5,647 regs, slack −2.540 ns, the gather cone CLEARED and the store compose left as the worst family. **Round 4 harvested 2026-08-05** — the store cone gets the analogous cut across a 561-flop compose rank (per-byte merge + array write in the FABRIC-B cycle; no latency or cadence change; the same-row/fill turnaround grows 2 → 3 cycles): 8,890 ALM / 6,438 regs, slack −1.314 ns, the compose family CLEARED and the rank held in flops. Residuals are the P14-closure profile (the stall comparator cone ~−1.1..−1.3, the AND-OR half ~−1.09); round 5 elaboration-gated the redundant select-stage store term and landed −1.711 — a smaller design 0.4 ns worse, the placement-noise-band closure signature — so the **campaign is CLOSED at a user-set slack floor of −2.0** (five rounds, −5.76 → −1.31..−1.71 band, every targeted cone cleared; final shape 32 M10K / 8,910 ALM / 6,414 regs, result at grant+BEATS+3, 3-cycle same-row/fill turnaround) (probe README P18). |
| Single-cycle 32-lane L1 lane↔line datapath | **Retired → beat-serialized network is the default** | evenly-beating-curlew | `line_port_beat_lanes` default 8: every lane↔line crossing (hit/fill extraction, secondary drain, store compose) pays 4 unconditional beats on one shared network, matching the AGEN cadence. Measured cost: real-weights flagships +0.49…+1.63% (both backends; the synthetic flagship benches up to +2.5%), micro-suite within ±1% except the fully-scattered `embedding_gather` +20% (bottleneck migrates off the MSHRs onto the port, `mshr_stall` 16.4K → 9.3K). Rationale: the P11-class full-width crossbar is fit-refuted (~11K ALUT per direction); the P15 probe measures the whole beat-serialized network — both directions plus state — at 9,739 ALM. 32 retained as the one-beat regression anchor (bit-identity pinned by `test_line_port_beats.cpp`). |
| Write-allocate store misses | **Superseded → write-around ADOPTED 2026-08-06** | briefly-bypassing-bittern → neatly-detouring-dunlin | A store miss with no in-flight same-line fill bypasses the cache: compose-only line-port pass, masked bytes straight to the write buffer, per-beat byte enables at the port. A store onto an in-flight fill still chains (chain primaries are always loads). The write-ack pin, `max_outstanding_writes` and the ack-pairing apparatus are deleted; §5.4 closes via the cache-side read screen plus the port's same-address ordering — modeled in the DRAMSim3 wrapper at the port (the experiment's wedge was exactly the unmodeled port contract: a race non-monotonic in buffer depth, unsizeable away). Measured (DRAMSim3 A/B vs the pre-adoption tree): prefill −2.7%, decode_gen −5.9%, decode_batch −3.74%; matmul family −5…−23% (synthetic shapes overstate — the shipping wspec chain is −1.05%); one regression `softmax_cc` +1.4%; real-mode prefill bit-exact at 45,637,598. The win is bandwidth + MSHR MLP, never locality loss. RTL follow-on LANDED 2026-08-08 (write side + fill-beat streaming together): the superseded write-ack apparatus is deleted from the RTL, the read screen + port ordering close §5.4, and the fill path streams beats through an M10K skid — see RTL Bring-Up Status; all five fit gates including the composed transport are closed (P17 round 3: registered read-screen verdict, +0.711). |
| Write-buffer depth as a store-throughput lever | **Measured negative** | briefly-bypassing-bittern (depth sweep) | Depths 1–64, both policies: past depth 2 no bench moves more than ±0.7%, non-monotonic (noise); eliminating all 112,651 real-chain write-buffer stall cycles at depth 32 is worth 0.09% — the stalls are covered by warp switching (design principle 4). Depth 1 is genuinely bad (`embedding_gather_cc` +15.9%). Keep `write_buffer_depth = 4`. |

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
| `prim_ram_sdp_be` (P16) | byte-enable SDP RAM — explicit `altsyncram` + `byteena_a` mapping (inference refuted: 4× per-byte-lane split) | round 2: **1 M10K / 0 DSP / 17 ALM, +3.589 ns** — byte-for-byte the P5 footprint, byte enables free |
| `l1_mshr` + `l1_pin_file` (P20) | the miss file (4 entries, 1,299-bit opaque request metadata, **metadata only — no data plane**: fills stream past it as beats and it records only the receipt) beside the chain-pin ledger (256 chain-pin bits, two query ports on the tag array's N+2 schedule; the write-ack half was deleted with the write-around adoption) | Rounds 1–2 (2026-08-05/06) closed the ORIGINAL shape's gate at +0.058 ns after deleting the per-set counter RMW (round-1 fail at −6.096). **ROUND 3 HARVESTED 2026-08-08 on the narrowed architecture — ALL ASSERTIONS PASS: 0 M10K / 0 DSP / 5,421 ALM / 9,807 regs, slack +0.18 ns.** The write-ack deletion (−554 regs) and the fill-data-plane deletion (fill buffers + entry-read line rank) landed on composition; the thin +0.058 margin relieved. Timing-closed at bring-up on the narrowed architecture |
| **`lsu_mem_cluster` (P17)** | `lsu_mem_if` + `mem_bus_wrapper` — the composed external-memory path, now fully beat-granular in both directions: no write acks (ordering closes at the port per §5.4/§5.6.1), the masked write queue ({line addr, 4 × (256 b data + 32 b BE)}) with a head-hold beat presenter, the read-ordering screen, and per-beat fill presentation (no line assembly anywhere) | Pre-narrowing shape closed at +0.567; the narrowing refit failed the zero gate twice on the read screen's comparator cone (−0.947 plain; −1.332 with a fan-out remedy, measured ineffective and reverted). **ROUND 3 (user-decided: the screen verdict REGISTERED — the five-way any-match OR flopped, verdict-head coherence via clear-on-pop, one warm-up cycle per read head with writes barred from stealing the port) HARVESTED 2026-08-08 — ALL ASSERTIONS PASS: 0 M10K / 0 DSP / 3,716 ALM / 8,502 regs, +0.711 ns — 150 MHz closed standalone.** The +1 read-submission cycle is the registered divergence paid for the cut (realignment at controller convergence). In the same round: `mem_bus_wrapper`'s `avl_writedata` is state-qualified, fixing a pre-existing hold-rule violation (a write take moving the data bus under a held read command) caught by the shared Avalon-BFM hold check |
| **`l1_data_array` + `l1_bank_array` (P18)** | compose-in-array L1 data path: 32 byte-enabled banks under the beat-serialized lane↔line port (GATHER / SCATTER / beat-sourced install-only FILL riding the scatter write window; LINE_READ deleted — the write-through record is the compose TAP, and a compose-only scatter variant serves write-around store misses), four-stage beat pipeline, row-comparator RDW rule generalized to any writer; result at grant+BEATS+3, one op per BEATS, 3-cycle same-row turnaround | **gated at a −2.0 slack floor** (user decision at the five-round campaign close). **NARROWING REFIT HARVESTED 2026-08-08 — ALL ASSERTIONS PASS: 32 M10K / 0 DSP / 9,108 ALM / 6,411 regs, −1.712 ns**, inside the established −1.31..−1.71 noise band; the tap rank's +1,153 flops net to +198 ALM against the deleted fill line source. 150 MHz closure re-opens at full-SM integration |
| `l1_tag_array` (P19) | 256 × 17-bit tags in one `prim_ram_sdp`, fabric valid vector (one-cycle invalidate), one-equality fill-priority stall, verdict at N+2 | **ALL PASS on the first fit: 1 M10K / 0 DSP / 252 ALM / 350 regs, +1.176 ns — 150 MHz closed standalone** |
| `l1_fill_skid` (P21) | the L1 fill staging skid: 16 × 260 b in-order beat queue (`fifo_ram`/`prim_ram_sdp`, depth = the structural ceiling NUM_MSHRS × LINE_BEATS) with the §5.3.4 id-range screen; the only place a fetched line rests between the Avalon pins and the banks, and it rests there as beats | **ALL PASS on the first fit (2026-08-08): 7 M10K / 0 DSP / 385 ALM / 802 regs, +1.546 ns — 150 MHz closed standalone**; the ceil(260/40) width-slice landed exactly, the `ramstyle` pin's first shallow-shape datapoint |

**LSU stage 2 — the L1 data cache's parts, built ahead of their controller, now on the
narrowed quarter-line data plane.** The miss/write layer between the Avalon pins and the banks
was rebuilt 2026-08-08 (write-around write side + fill-beat streaming, executed together): a
fetched line now moves as four 256-bit beats end to end and **never exists at full 1,024-bit
width anywhere** — the wrapper presents read returns per beat, the new `l1_fill_skid` (16 × 260 b
in M10K, the structural-ceiling depth) parks them, and `OP_FILL` installs them through the same
write window a scatter uses; miss drains replay back out of the banks through the ordinary GATHER
path. On the write side the store record is the compose rank's own per-beat {data, byte-enable}
products tapped straight to the masked write queue (LINE_READ deleted along with its extra port
crossing), a write-around store miss is a compose-only scatter, and the write-ack apparatus —
pin-file write half, ack queues, ack synthesis, `MAX_OUTSTANDING_WRITES` — is deleted outright:
§5.4's store→load ordering closes via the transport's read screen plus the f2h port's own
same-port overlapping-address ordering guarantee (TRM-sourced, cited in `mem_bus_wrapper`'s
header with the per-beat/all-zero byteenable legality). Net ≈ −8.8 K flops for ~7 M10K. Five
standalone units — `l1_bank_array`+`l1_data_array` (P18, floor gate held on refit), `l1_tag_array`
(P19, +1.176), `l1_mshr`+`l1_pin_file` (P20 round 3, +0.18), `l1_fill_skid` (P21, +1.546 first
fit) — are siblings a cache controller will wire; every unit including the composed transport (P17,
round 3: registered screen verdict, +0.711) is timing-closed at its gate. Registered divergences open at the
controller step: the MSHR entry read costs a cycle; the drain candidate publishes one cycle
behind the file; primary MSHR release moves to drain completion (wider `MSHR_FULL` window);
deferred fills install in order behind a pinned head (sim installs out of order — rare,
deadlock-free); install-then-replay adds ≈ +6–9 cycles to a primary's data delivery; the fill
path to the install grant is cycle-neutral vs the assembled-line shape; and every read
submission pays one screen-verdict warm-up cycle (the registered read-ordering screen — the sim
screens combinationally, cache-side). Spec §5.3.1 was
redefined with the streaming: EVERY install sets the chain pin (the primary is the first member
of its own chain), because with the fill buffers gone the pin is what keeps a just-installed
line from being evicted before its own drain reads it — load-bearing for data correctness, a
first-class SVA target at settle.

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

**The SMEM scratchpad cluster implements the architectural 16-bank phased datapath**
(narrowed 2026-08-02 from the 32-bank prototype, retaining its pipeline structure): `smem_pkg` +
`smem_bank_array` (16 × `prim_ram_sdp` 32b×512 `OUTPUT_REG=0` — two depth-cascaded M10K per
bank, read side ONE shared row address + per-bank enables), `smem_route_detect` (the per-bit
XOR/force routability detector at the FIFO input, folding t/bank disagreement over all 32 lanes
— one verdict per access, controls shared across phases — with PER-PHASE row/OOB folds; its
29-bit verdict is registered into a 4-slot SIDECAR beside the folds, now a flat packed vector
with per-slot decoded-enable writes and a case read mux so nothing is left for RAM inference to
match, and each slot's ready bit gates the pop), a 16-position read butterfly and a
42-bit-record write butterfly (`rtl/common/butterfly_net` at 4 stages, merge stages
valid-steered, low-bit-first stage order), `smem_serial_drain` (word-serial slow path, one
distinct word per TWO-CYCLE election with broadcast merge), and `smem_unit` (the phased fast
path: a `pop_phase_q` one-hot shift register issues the low 16 lanes first then the high 16
through the shared networks — the §5.7 service order that makes the highest-merged-lane store
winner hold across phases, recorded in the header as an ordering commitment; occupancy
`bram_latency + n` with fast store `n = 2`, fast load `n = 3`, slow store `n = 2W + 2`, slow
load `n = 2W + 3`; both butterflies carry register rows — write 2 (an `INPUT_REG` rank ahead of
stage 0 plus one `PIPE_MASK` cut after stage 2), read 1 (a cut after stage 1), the read
cut being the +1 every load pays; a head is poppable at push+2, the sidecar's admission +1;
SIMT FIFO + both port-grant gates + loser-holds writeback + `store_path_quiescent_q` + the
no-stall freeze exemption all carried over; copy-engine write path behind `ENG_WRITE_CLIENT` —
1 = client of the shared write network, the preferred form, 0 = dedicated bank-order ports).
The fast predicate is the sim's `smem_fixed_mapping_fast_path()` verbatim: routable per-bit
family shared across phases, loads per-phase row-uniform, stores bijective-or-per-phase-row-
uniform (the degree-1 store check remains deliberately excluded — its collision-group row
compare synthesized ~5× the detector's logic at twice the depth for a shape worth ≤0.1% on the
GPT-2 chains). The tensor streamer narrowed in the same changeset: 512-b fill port, 8-read
fills (B rows then A) inside the 16-cycle tile shadow, a 10-cycle grant window, a 2-beat
`TMEMLD` burst assembled through a 512-b hold register, `ADMIT_DEPTH` 12. Verification remains
**L0 + smoke** under the open settle-first window (lint clean across both `ENG_WRITE_CLIENT`
values and both `--x-assign` modes; directed smokes gated against the sim's predicate/count
helpers; replay fixtures now capture at the architectural 16-bank default — the 32-bank pin is
removed); the full ladder rebuild waits on the P14 fit gate and sim realignment.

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
scatters (`project-plans/surely-routing-swallow.md`) — is prototyped above. **The 32-bank P13 timing-closure campaign is RETIRED (2026-08-02), five rounds, endpoint
recorded.** Round 1 answered the routability question — both engine-write variants place and
route cleanly (P13b, the shared write network, 659 ALM cheaper than P13a's dedicated ports) —
and rounds 2–5 were successive structural responses to the failing-path families: the
registered delivery stage (−16.3 → −6.76 ns), two write-butterfly `PIPE_MASK` rows + a second
delivery rank (→ −4.68), the two-cycle election + the read-butterfly row + pop-registered
issue bits (→ −1.634), and the verdict sidecar + `res_data_q` clear-on-pop. The **round-5
endpoint** (results under `rtl/synth/probes/results/rtl-smem-p13b/`): **11,888 ALM / 17,755
regs / 0 DSP / slack −1.114 ns — and 33 M10K**: Quartus inferred the sidecar's unpacked
`sc_ctrl_q[4]` array (variable-index write) into a block RAM, failing `m10k == 32` and
defeating the sidecar's purpose — the detector cone terminated at RAM data-in registers
instead of placeable flops, and the round's worst families ran through it. The campaign's
datapath is superseded by the 16-bank phased geometry, so the endpoint stands as the recorded
32-bank verdict rather than being iterated further; its two durable lessons ship in the
narrowed build (the flattened sidecar, and the retained pipeline structure whose cones all
halve in width). **P14a/P14b — the same probe at the narrowed geometry, jobs
`rtl-smem-n16{a,b}` — are the standing GO/NO-GO gate** (150 MHz slack ≥ 0, m10k == 32 as 16
two-block depth cascades, and the ALM delta vs 11,888 as the narrowing's primary measure).
**Round 1 (2026-08-02): area and resources PASS, timing FAILS.** P14b **9,316 ALM — a 2,572
(−21.6%) drop from the 32-bank endpoint, the narrowing's primary goal delivered** — 15,991
regs, 32 M10K exact (the flattened sidecar stayed in fabric flops; the bank-pair depth
cascade is separately fit-confirmed at 2 M10K by the ram_sdp smem configuration), 0 DSP,
fitter Successful, slack **−1.416 ns**. P14a 9,330 ALM / −2.001 ns — the dedicated-port
variant's old 659-ALM penalty is now a 14-ALM advantage FOR the shared network, which also
times 0.6 ns better, so P14b remains the gate form and the a-variant question is settled
harder than before. The dominant failing family (1,660 reported pairs, worst −1.416) is the
**detector verdict cone** — push-entry lane addresses → the 32-lane disagreement + per-phase
row folds → the sidecar slots' `fast` bits, ~7.4 ns asked of the push cycle; the second tier
(−0.744) is the `pend_word_q` → phase-mux → write-net stage-0 → cut-0 segment.
**Round-2 response (user-approved, shipped): split the detector across the sidecar's arm
cycle.** `smem_route_detect` now emits its FOLDS (`smem_route_partial_t`, 34 b — the two
per-bit disagreement masks, the per-phase row-uniformity flags, the control values and the
per-phase shared row/OOB) rather than the verdict they imply; `smem_unit` registers them at
the push edge into `det_part_q`, a rank of 35 flops the fitter places against the reductions
themselves, and does the combine (`routable`/`row_unif`/`fast_load`/`fast_store`, plus the
direction select) on the ARM cycle, writing the slot and setting its ready bit at that same
edge. **The cost is zero on the schedule**: the sidecar's ready bit already trailed by one
cycle, so the split spends slack the admission distance contained — the head is still
poppable at push+2, `tb_smem_unit`'s expectations are untouched, and the only added state is
those 35 flops. **Round 2 harvested 2026-08-02: slack −1.416 → −0.721 ns** at 9,291 ALM /
16,097 regs / 32 M10K — the detector family is gone from the violators; the residual is the
former second tier, essentially unmoved: `pend_word_q` → phase mux → write-net stage 0 →
cut 0 at −0.706 (routing-dominated), plus probe-scaffolding stragglers near −0.6.
**Round-3 response (user-approved, shipped and harvested 2026-08-02): move the write
network's first row from AFTER stage 0 to the network INPUT.** `butterfly_net` gains an
`INPUT_REG` bit parameter — a register rank ahead of stage 0 capturing the payload and the
complete control set (at that position no stage has consumed any of it, so it is the cuts'
own travel-with-payload discipline at the position "before stage 0"), with latency becoming
`INPUT_REG + $countones(PIPE_MASK)`; `smem_unit` runs its write instance at `INPUT_REG = 1` +
`PIPE_MASK = 4'b0100`, its read instance unchanged at `INPUT_REG = 0` + `4'b0010`. The
residual segment becomes pending flops → phase mux → engine mux → a register, and stage 0
joins stages 1–2 in the middle segment — the shape the campaign has repeatedly closed. **The
swap is SCHEDULE-INVARIANT and flop-neutral**: `WNET_LAT` is still 2 (now
`WNET_INPUT_REG + f_mask_ones(WNET_PIPE_MASK)`, elaboration-guarded at 2), so the
store-landing shadow, capture timing, the four service counts, `store_path_quiescent_q` and
the engine client's "a presented row lands on the bank ports two cycles later" contract are
all unchanged and `tb_smem_unit` passes untouched; an input rank registers the unrouted
payload at the same width as the cut it replaces. **Round 3 harvested 2026-08-02: the
write-path family is CLEARED; slack −0.831** at 9,034 ALM / 16,074 regs / 32 M10K / 0 DSP.
What is left are two unrelated sub-nanosecond families — the detector's per-phase row fold
into `det_part_q.row_nonuni` (−0.749, the last real logic cone) and routing tails INSIDE the
4 × 2,089 b decoupling FIFO (−0.59..−0.51: a head control bit through the pop gate into the
entry-flop shift enables, wide-structure placement with essentially no logic depth).
**Round-4 response (user-approved, shipped 2026-08-02, re-probe pending): two independent
microsurgeries, both schedule-invariant.** (1) **The row-fold split**, extending round 2's
pattern to its own residual: `smem_route_partial_t` drops the pre-OR-reduced `row_nonuni`
flags for the RAW per-phase hi-disagreement vectors `hi_dis` (`PHASES × WORD_HI_W` = 2 × 26
b), so `ROUTE_PARTIAL_W` grows 34 → 84 b and `det_part_q` by **+50 flops**, while the
26-input OR per phase moves OUT of the push cycle into the arm cycle's combine
(`arm_row_uniform = (det_part_q.hi_dis == 0)`). The expensive part — the 32-lane two-sided
reduction per high-word bit — stays where it is computed; only the cheap collapse crosses
the rank. (2) **Entry-enable replication in the decoupling FIFO**: `rtl/common/fifo_reg`
gains `EN_REPL` (default 1 = the single net it has always had), which splits the entry array
into that many bands of bits and gives each band its own `keep`-held copy of the whole enable
cone (`push_fire_x` / `pop_fire_x` / `ins_oh_x`) derived from identical inputs — the net-level
counterpart of the `DONT_MERGE_REGISTER` register replicas in `tensor_stage`. `smem_unit`
instantiates its queue at `EN_REPL = 4`, cutting the per-net entry-enable load from ~2,089
to ~522; storage, schedule and contract are untouched, `fifo_reg`'s SVA and TBs pass
**unmodified**, and every other `fifo_reg` instance elaborates at the default and is
unchanged. Neither fix moves admission off push+2. **Round 4 harvested: both target families cleared;
−1.137 at 8,936 ALM (−24.8% vs the 32-bank endpoint) — the worst family (the untouched E1
gather) swung 0.4+ ns on unchanged logic, placing the campaign inside the fitter's noise
band. GATE CLOSED at round 4 (user decision 2026-08-02): the scratchpad gates at a slack
floor of −1.2 under the 150 MHz overconstraint (~127 MHz achieved), the cluster's two-tier
shape — the round-4 result passes all assertions, the P14 fit verdict is HARVESTED, and
final 150 MHz closure re-opens at full-SM floorplanning.** The companion fits: P9 green
(+0.339 ns); P10 resources exact at 15,052 ALM (−545) with timing **deferred to
integration-phase fit-effort work by user decision** (the violators are interconnect and
fan-out families — a zero-logic-level PE→PE hop paying 7.8 ns of interconnect, the stall CE
broadcast — with the worst logic-bearing path the §2.2 key replicas at −0.695, shallow);
**P12 harvested 2026-08-02: 85 M10K / 112 DSP exact, 23,226 ALM composed (762 below the
standalone sum), fitter Successful, timing informational (−2.834 ≈ 105 MHz as fit) per the same deferral — violators: an intra-PE DSP placement hop (−2.613, the P10 class) and the cross-unit grant round trip (−2.564: `fill_active_q` → acquire wire → pop gate → FIFO enables, the first genuinely composed family; floorplan proximity or a registered grant handoff are the eventual options if it leads at full-SM closure).
The 85 is a packing finding, re-pinned: composition lands the 128×48 command queue in ONE
M10K (ports unchanged) — the TMEM 64→52 mechanism class. The narrowed-geometry fit campaign
is COMPLETE**; the settle-first window's remaining condition is the one-time sim
realignment, after which the full ladder rebuild is the next work item.

**Registered scratchpad divergences vs the sim's idealized phased charge (sim n = fast ? 2 :
W), re-derived at the narrowed geometry.** The fast STORE now converges exactly (RTL n = 2 =
the sim's two phase cycles — the divergence the narrowing dissolved). What remains: the
read-network cut's **+1 on every load** (fast load n = 3; sim-projected at 32 banks: GPT-2
prefill +5.26%, softmax +8.4% — re-projection owed at realignment), the slow path's
**two-cycle election + two delivery ranks** (slow store 2W+2, slow load 2W+3 vs the sim's W),
and the **FIFO-admission +1** (head poppable at push+2 — the sidecar's ready bit; the entry
most likely to vanish outright, since the detector is drawn to migrate into the AGEN stage at
LD/ST bring-up). The post-P14 sim realignment folds the survivors into one charge model.

**The L1 data array (`l1_data_array` + `l1_bank_array`, probe P18) is built ahead of its cache
controller** (2026-08-05): 32 `prim_ram_sdp_be` byte-enabled banks, one per line word, under the
beat-serialized lane↔line port that carries GATHER / SCATTER / FILL / LINE_READ on one command
port. It supersedes `line_port_net`, whose compose-in-fabric store side is deleted with it —
stores now merge each beat's lanes into per-bank {word, byte-enable} pairs and write them
straight into the array, so the 1,024-bit line register, the 128-bit byte-enable accumulator and
the merge's feedback loop are gone, while the per-byte 8-way priority select itself survives at
full width (a beat's 8 lanes can still name arbitrary bytes of the line). The array's mixed-port
read-during-write is `DONT_CARE` for the SAME row only, and the unit makes that case
*unreachable* rather than unlikely: reads happen only on grant cycles, writes only on a fill's
grant cycle or a store's compose-stage cycles, and `cmd_stall` refuses a fill, or a reader whose
row equals an in-flight store's, until every one of that store's writes has been accepted. **P18 round 1
harvested 2026-08-05 — all assertions pass: 32 M10K / 0 DSP / 8,638 ALM / 4,196 regs, slack
−5.764 ns.** The resource half settles both authored questions: `byteena_a` survives the bypassed
output register (`OUTPUT_REG = 0`, exactly 1 block per bank — `prim_ram_sdp_be` AMBIGUITY 2
resolved in the affirmative), and against P15's compose-in-fabric baseline (9,739 ALM / 5,349
regs / −4.68 ns) the loop deletion bought only ~1.1 K ALM — the register delta (−1,153) is the
line register + byte-enable accumulator almost exactly, so the full-width priority select, not the
feedback loop, is the store compose's dominant cost. The timing half is the campaign's open
question: the worst family was the gather read cone launching from the banks' flow-through read
path (~9.4–9.7 ns data delay plus ~2.5 ns adverse block→fabric skew — the price of the bypassed
output register's Tco and the 32-block gather placement). **Round 2 shipped and HARVESTED
2026-08-05 — all assertions pass: 32 M10K / 0 DSP / 8,876 ALM / 5,359 regs, slack −5.764 →
−4.192 ns.** The flow-through launch family and its skew are gone from the violators; the staging
cost landed at +238 ALM / +1,163 regs (≈ the +1,090 prediction); the worst family is now the pure
fabric gather cone (`bg_off_q`/`bg_fill_q` → decode → AND-OR → rotate → extend → `out_data_q`) —
P15's residual, marginally improved. **Round 3 shipped 2026-08-05, re-probe pending** — the user call between the
rotate/extend rank and a signed pre-integration slack floor (the P14 precedent) landed on the
rank, so the fabric now splits in two: FABRIC-A (`G+2+b`) keeps the shared word decode, the
32-way one-hot AND-OR extraction over the line source and the **whole store compose including the
array write**, terminating in a narrow 330-flop **mid-rank**; FABRIC-B (`G+3+b`) does the per-lane
byte rotate and size/sign extend off that rank into the result rank. The result lands at
`grant + BEATS + 3` — three cycles over the sim — uniformly for all four operations, while the
regrant point (`G+BEATS`), the one-operation-per-`BEATS` cadence, the array-read and
`fill_line_q` lifetimes, the row-qualified store turnaround and the read-during-write argument are
all unchanged: FABRIC-B holds no arbitrated resource, so it moved the latency and not the
cadence. The round's hazard class is the **stage overlap** — the successor's first FABRIC-A beat
and the retiring operation's last FABRIC-B beat are the same cycle, so everything the shaping
stage and the result rank read (the published op/mask/tag included) travels in the mid-rank
rather than being taken from the beat-group rank the successor already owns. Two simplifications
fell out: a LINE_READ is expressed as an extraction whose word select is the beat's constant
slice, deleting the result rank's 1,024 per-word operation muxes, and its shaping controls are
staged as the identity, so FABRIC-B carries no operation-dependent path. **Round 3 HARVESTED
2026-08-05 — all assertions pass: 32 M10K / 0 DSP / 8,707 ALM / 5,647 regs, slack −4.192 →
−2.540 ns. The gather cone is CLEARED** (no extraction-path family in the violators; +288 regs /
−169 ALM = the mid-rank minus the deleted result-rank muxes). The worst family is now **the store
compose** — `bg_off_q`/`bg_size_q` → word decode + byte-enable generation → the per-byte 8-way
priority select → the banks' write-port registers — the one full-width single-stage fabric left.
**Round 4 shipped 2026-08-05, re-probe pending** — the user call between the analogous cut and
closing the campaign at a signed −2.54 floor (~109 MHz as-built; the P14 precedent floor was
−1.2) landed on the cut, so the store cone now splits the same way the gather cone did.
FABRIC-A produces only the per-lane compose products (the shared word decode, byte placement,
byte-enable generation) and terminates in a **compose rank** on the same pipeline stage as the
mid-rank: per beat lane a 32-bit word one-hot, a 32-bit placed word, a 4-bit byte-enable nibble
and an active bit, plus the write-row copy and a store-beat valid — **561 flops**. FABRIC-B now
carries both directions' second half, the gather's rotate/extend into the result rank and the
store's 128-byte 8-way priority merge into the banks' write port. Latency, cadence, the regrant
point and the array-read lifetimes are all unchanged; what moves is the **ordering window**. A
scatter's array writes are now at `G+3 .. G+BEATS+2`, so the store is outstanding across three
stages — select, FABRIC-A and compose, each holding its own row — `cmd_stall` gains a third
`ROW_W` equality, and the same-row-reader / fill turnaround **grows 2 → 3 cycles**, expiring at
store-`G+BEATS+3`, exactly the cycle the store publishes its completion pulse. That is the
round's accepted cost; store→store stays bubble-free at full cadence and different-row readers
still overlap a store's writes freely. **Round 4 HARVESTED 2026-08-05 — all assertions pass:
32 M10K / 0 DSP / 8,890 ALM / 6,438 regs, slack −2.540 → −1.314 ns. The compose family is
CLEARED and the compose rank held in fabric flops** (the round's rule-2 risk — 552 bits of
per-lane product under a variable-index read — did not fire). The residuals are the P14-closure
profile: shallow families clustered within ~0.25 ns, led by the `cmd_stall` comparator cone
(command-register/`bg_row_q` row bits → three `ROW_W` equalities → `grant` → the 32 banks'
enable/address registers, ~−1.1..−1.3 across corners) with the gather cone's AND-OR half at
~−1.09. **Round 5 (in progress): the pre-registered free microsurgery for the leading family** —
elaboration-gate the select-stage store-pending term, which is subsumed by the beat-group term on
every grantable cycle at `BEATS ≥ 2` and load-bearing only at `BEATS == 1` (where the one-beat TB
pins it): one fewer `ROW_W` equality in the stall cone, zero schedule cost, behavior-identical at
the shipped shape. **Round 5 HARVESTED 2026-08-05 — all assertions pass: 32 M10K / 0 DSP /
8,910 ALM / 6,414 regs, slack −1.711 ns — and the number is the closure evidence:** a strictly
smaller design swung 0.4 ns the wrong way, with the violators rotated to a different set of
shallow families (the fill-source 2:1, the compose merge, the gather AND-OR off the M10K
outputs) and the targeted stall cone gone from the top — the P14 placement-noise-band signature.
Every targeted cone across the five rounds is cleared (the flow-through launch, the gather cone,
the store compose, the stall comparator); the observed fit-to-fit band is −1.31..−1.71. **GATE
CLOSED 2026-08-05 (user decision): the unit gates at a slack floor of −2.0 under the 150 MHz
overconstraint** (achieved ≈ 119 MHz at the worst observed fit; `expected.json` asserts the
floor), and 150 MHz closure re-opens at full-SM floorplanning/integration per the P10/P12/P14
two-tier pattern. **With the gate closed and all fits harvested the unit's microarchitecture is
SETTLED:** the settle-first window closes, and the next owed work items are the full ladder
rebuild (directed L1 suite, SVA, mutation arms, L3 lockstep against the sim's line-port model)
and the one-time sim realignment (latency +3 cycles, the 3-cycle same-row/fill turnaround, and
the open §5.3.2 write-through staging LINE_READ charge). Round-2 design record
(user call
between the two +1-cycle remedies): the banks
return to `OUTPUT_REG = 1` —
P16's fit-confirmed shape, so both settings now stand fit-confirmed and the choice is a schedule
one — and the beat schedule shifts a cycle to pay for the second read stage. The array read is
issued at grant and stands at grant+2; the select stage runs grant+1 … grant+BEATS; fabric beat
*b* runs at grant+2+*b*; the result landed at **grant + BEATS + 2** (round 3's cut moved it to
BEATS + 3). Sustained throughput is
unchanged at one operation per BEATS cycles, which moves the regrant to the **penultimate** fabric
beat, so the successor's array read overlaps the retiring operation's last two beats and lands
exactly when it stops needing the line. The overlap is what the round costs: the operand record is
reloaded a cycle before the retiring operation's final beat, so the operation controls, the store
write row and the result mask/tag now ride the beat-group rank, and a FILL's extraction source is
staged into a 1,024-bit register — ≈ +1,090 fabric flops, the round's one resource regression.
**Two registered divergences stand** — this round is where both took their current form, and
rounds 3 and 4 each moved one of them: latency, now **BEATS + 3** against the timing model's
BEATS (select stage, bank output register, FABRIC-A/FABRIC-B cut), and the store turnaround, now
**three cycles and row-qualified** — a fill or a same-row reader behind a store waits until every
one of that store's compose writes has been accepted, a different-row reader and a following
store pay nothing, where the sim has no turnaround at all. The alternative (strict
`rd_en`/`wr_en` exclusion, no row comparator) would charge those cycles to every load behind a
store; the comparator buys the smaller divergence at the price of a candidate critical family in
the `cmd_stall` cone.
Detail: `rtl/synth/probes/README.md` and `resources/rtl_arch.md`.

**The L1 tag array (`l1_tag_array`, probe P19) is the second LSU stage-2 unit, likewise built
ahead of its cache controller** (2026-08-05): one direct-mapped tag per set, one valid bit per
set, one lookup port, one install port, and the §5.3 fill-priority arbitration between them. The
tag STORE is a single `prim_ram_sdp #(WIDTH 17, DEPTH 256, OUTPUT_REG 0)` — 17 bits is the
32-bit address minus 8 index and 7 offset bits, and the width is derived from the geometry
parameters so the two L1 units cannot drift apart. The VALID BITS are deliberately outside the
RAM, in a fabric `logic [LINES-1:0]` vector, because block RAM has no reset: a valid bit in the
RAM word would make "invalidate every line" a 256-cycle sweep contending with fills for the write
port, where a fabric vector clears in one cycle. The cycle contract maps §5.3's wording onto a
synchronous RAM without weakening it: a lookup presented on cycle N issues its tag read AND
samples its valid bit at the edge ending N — both therefore see the state at the START of N, the
spec's own phrase — while the compare runs during N+1 and the registered verdict is published at
N+2, one lookup accepted per cycle in order with no occupancy. The fill-priority refusal is ONE
`SET_W` equality (`cmd_stall = ins_valid_q && (cmd_set_q == ins_set_q)`): because an install is a
single-edge write and a lookup past that edge holds its tag in the RAM's read register, the
compare stage needs no term of its own — the structural difference from `l1_data_array`'s
three-stage `cmd_port_conflict`, where a scatter has writes outstanding across three stages. The
refusal travels as a **combinational backward** wire rather than a registered retry response, and
that is load-bearing: §5.3 charges the racing command "one cycle later" and the timing model
charges the same, where a registered retry would be read at N+1 and re-presented at N+2. The
write-first bypass — answering a same-set lookup from the install's registered tag, no RAM read
and no retry — is cheap, available, and forbidden by §5.3 in as many words, because §5.3.1's
registered MSHR file is safe only while no command reaches `find_chain_tail` on a fill cycle.
**Two things are flagged rather than decided.** (1) **A spec silence:** there is no cache
invalidate operation anywhere in the spec, and neither §5.3/§5.3.1 nor the host interface says
whether L1 contents survive a kernel launch, so the unit clears validity on reset and nowhere
else and carries no invalidate port; the §5.3 RTL note records the silence and `UNTESTED.md`
carries it as an open question. (2) **A registered divergence:** the sim resolves a tag lookup in
the cycle the command is consumed, where the RTL publishes two cycles later — whether that
becomes a cycle of L1 hit latency is a cache-controller question, decided at the controller step
rather than absorbed here. Verification is **L0 + smoke** under an open settle-first window.
**P19 HARVESTED 2026-08-05 — all assertions pass on the first fit: exactly 1 M10K / 0 DSP /
252 ALM / 350 regs, slack +1.176 ns, 150 MHz closed standalone** (the `slack ≥ 0` gate held; the
register count matches the predicted composition to the flop, so the valid vector provably
stayed in fabric and the P13 variable-index inference risk did not fire). The unit is
timing-closed and fit-confirmed at bring-up — no timing campaign needed.


Resource outlook (updated 2026-08-02 from the P12 composed fit): the tensor + scratchpad
composition measures **23,226 ALM = 55.4% of the device**, with the entire SIMT side
(fetch/decode, scheduler/scoreboard, GPRF operand collection, ALU/mul/div/SFU lanes, LD/ST +
L1, copy engine, host interface) still owed at ~15–20K geometry-order against the remaining
18,684 — i.e. **91–103% on paper, feasible only at the optimistic end and only with the
narrowing discipline as a standing SIMT design rule**: no full-width lane↔bank crossbars
(the P11 lesson — ~11K ALUT per crossbar direction; the L1 side now has its measured answer
in the P18 compose-in-array data array, 8.6K ALM as built — the fabric loop was only ~1.1K
of the P15 baseline's 9.7K, so the beat-serialized select networks are the standing cost —
leaving operand collect as the remaining danger shape), phased 16-wide service
wherever an existing multi-cycle cadence hides it (the AGEN pattern), and LD/ST designed to
the 16-bank geometry from day one. The
scratchpad precedent cuts both ways: its geometry estimate ran ~50% light at first fit, and
the narrowing then beat that fit by 25%. Registers are not binding (51.5K of ~167K).
ALM is the second-tightest resource after DSP, and integration-phase fit effort /
floorplanning is mandatory at the projected ≥88% utilization. Named recovery levers if needed:
MLAB staging buffers (kills the read AND-OR muxes, needs a wrapper), RAM-backed de-skew
(measured 15 M10K when Quartus once did it uninvited), and — for the scratchpad's accepted load
+1 rather than for area — **back-to-back pops**: a second in-flight scratchpad access so a
successor's service overlaps its predecessor's capture tail, which reduces the read cut's cost to
the latency-only term instead of a full extra cycle of occupancy per load.

Simulator realignment history (current sim state): `array_latency() =
tensor_array_input_stage_depth + 2·array_dim + tensor_mac_pipeline_depth` (knobs, defaults 1 and 3)
and `tmem_rmw_pipeline_depth` (3 — odd is load-bearing) give `tmma_completion_offset()` = **S+55**,
the RTL-true tile latency; a TMEMZ completes at **S+2** with chain point **S+1**, and a TMEMLD's
burst of B = `128/(shared_mem_banks*4)` reads (**2** at the 16-bank default) completes at
**S+B+1** with chain point **S+B** — the chain point is completion−1 for both move classes (the
successor chains on the start schedule, the write presentation trails it); a fill is decided at
cycle *k* and reads on *k+1..k+8* (8 = one 64-B bank row per cycle over both 256-B tiles), so a
cold tile's start gate opens at decide+9 and the SMEM grant window is 10 cycles of the 16-cycle
tile shadow. Cadence is untouched at 16 cyc/tile — the latency shift is paid once per *drained run*
(+0.057% for S+33→S+51; the S+51→S+54 step plus the parity issue gate then netted −0.23%) and is
visible only in short-drained-run decode attention. The sharpest workload-visible consequence is
the move-interposed bubble: a TMEMLD between two TMMAs costs **50** cycles against back-to-back
at the 16-bank geometry (B + F + 40 = 2 + 8 + 40, pinned in `test_tensor_orchestrator`);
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
| 2026-08-02 | smem_* + tensor streamer | TB/harness update pass for the 16-bank narrowing (mechanical re-derivation of all smoke/directed/replay/lockstep expectations at the new geometry; one sanctioned smoke case added: cross-phase duplicate-store winner in the high phase, guarding the winner-tree `SEL_W`→`LANE_W` widening) | 266/268 `rtl_` green on completion | 1 RTL bug: the narrowed streamer's SMEM grant released early vs the sim on mixed move+TMMA streams (**gate: L3 lockstep**, `rtl_lockstep_tensor_cluster` — nothing else caught it: all directed TBs, SVA and all 76 replays were green over the same code). Also 2 harness-contract gaps fixed (driver could fire a take mid-burst; the stage model lacked the §2.2 group remap) — harness bugs, not RTL. Root cause of the RTL bug: `tensor_stage`'s TMEMLD non-overlap block armed off the admit-queue PUSH, which a head-bypassed admit suppresses — the follow-on fill decided one cycle early, observable only at burst > 1. Instructive corollary: the L1 contract model (`tensor_stage_model.h`) carried the IDENTICAL push-keyed arm, so the directed suite was structurally blind to it — a shared-error class only an independent reference (the L3 lockstep against the sim, or L1 authored from the spec per the ladder's design) can catch. Model + mutant copy fixed in the same changeset |
| 2026-08-02 | smem_unit (32-bank endpoint) | — (not an authoring pass; logged as a gate-caught bug) | — | 1 RTL bug: the verdict sidecar's unpacked `sc_ctrl_q[4]` array was inferred into a block RAM, violating rule 2 and defeating the sidecar (**gate: Quartus fit**, P13 round-5 report — no simulation tier can see it). Fixed structurally in the narrowed build (flat packed vector + decoded-enable writes) |
| 2026-08-02 | butterfly_net / smem_unit | TB update pass for the P14 round-3 input-rank swap: `tb_butterfly_net`'s piped write variant re-parameterized to the shipped shape (`INPUT_REG = 1` + `PIPE_MASK = 4'b0100`), so the standing equivalence scenario now pins `INPUT_REG` as exactly one rank that changes nothing else; `tb_smem_unit` deliberately NOT touched — the swap is schedule-invariant, so any expectation change there would have been a design violation | 268/268 `rtl_` green, `tb_smem_unit.cpp` unmodified | **none** |
| 2026-08-02 | line_port_net | Smoke TB authoring at bring-up (11 directed + randomized cases against an independent C++ reference model, both `--x-assign` modes, gather/scatter/regrant/priority shapes; settle-first window open — the full ladder waits on the store-side architecture decision, `UNTESTED.md` entry carried) | `rtl_tb_line_port_net_x0`/`_xunique` green; round-2 rank landed with expectations unchanged (schedule-invariant) | **none** (RTL); 1 TB-side blind spot — the one-lane-drain case initially could not distinguish a beat-count mutation — found and fixed by the authoring pass's own mutation check before delivery |
| 2026-08-05 | prim_ram_sdp_be | Directed TB authoring at wrapper bring-up (full-word writes, per-lane and mixed byte-enable patterns, write-then-read, both `OUTPUT_REG` values, the documented mixed-port RDW contract only — UNDEFINED corners untested by design; both `--x-assign` modes; semantics sourced from CV-52002 / UG-01068, two ambiguities documented in the header rather than resolved) | 8 new CTests green; 284/284 `rtl_` green on completion | **none** |
| 2026-08-05 | prim_ram_sdp_be | — (not an authoring pass; logged as a gate-caught bug) | — | 1 RTL bug: the byte-enabled inference template is **not recognized** by Quartus 24.1std — the per-lane write loop decomposed into 4× 256×8 per-byte altsyncrams (4 M10K vs the asserted 1; would be 128 vs 32 at the L1 data array) (**gate: Quartus fit**, P16 — rule 2's artifact-1/2 mismatch class; no simulation tier can see it: TB and lint were fully green over the same code). Remediation (explicit `altsyncram` + `byteena_a`) escalated per the wrapper's pre-declared decision point. **Round 2 (user-approved explicit mapping) fit 2026-08-05: ALL ASSERTIONS PASS — 1 M10K / 0 DSP / 17 ALM / +3.589 ns, byte-for-byte the P5 footprint (byte enables are free).** One further flow bug on the way, also Quartus-caught (A&S error 272006, no simulation tier can see it): with `rden_b` connected, `rdcontrol_reg_b` defaults to CLOCK1 and demands a second clock — pinned to CLOCK0 in both arms |
| 2026-08-05 | lsu_mem_if / lsu_mem_cluster | Composed smoke TB authoring at bring-up (transport + wrapper against the shared Avalon slave model, 5 scenario families: slot admission and metadata/data pairing, write staging→burst→ack with address pairing, `wr_req_stall` fill/hold, read-over-write priority at the Avalon face, interleaved storms; both `--x-assign` modes; settle-first window open, P17 authored not yet run) | 9,576 assertions × 2 modes green; 296/296 `rtl_` on completion | **none** |
| 2026-08-05 | lsu_mem_if (L3 + L2 harness authoring) | Lockstep vs the sim's `FixedLatencyMemory` object (calibrated BFM fixed mode, DELAY = L−7 from the derived structural depth N=8; bounded arms exact cycle-for-cycle green, unconstrained arms shape-assert the registered divergences) + memory-stream L2 replay (golden + matmul fixtures, id/address-pairing mutation gates) | 307/307 `rtl_`, 513/513 full `check` on completion | **none** (RTL) — the three measured sim-vs-RTL divergences (ack latency L−7 early; write throughput 1/5-cycle vs 1/cycle; read return 1/4-cycle vs 1/cycle) are model-gap registrations, not RTL bugs; disposition deferred to realignment. 1 harness-side contract finding by the pass itself: blind cycle-driven replay overflowed the 12-deep id queues (21 outstanding) — the §5.3.4 id-liveness hold is required client behavior, now encoded in the replay driver |
| 2026-08-05 | mem_bus_wrapper | Smoke TB authoring at bring-up (Avalon slave model written from the spec §5.6.1 contract, never from the DUT: waitrequest storms, in-order read returns with latency/gaps, deterministic beat data; write-burst shape, ack-at-final-beat-acceptance timing, id echo + whole-line reassembly, in-order mixed-traffic sweep, per-cycle hold-while-stalled and read/write-exclusion monitors; both `--x-assign` modes; settle-first window open, no fit probe yet — the composed probe with `lsu_mem_if` is the planned L4) | 4 new CTests green; full `rtl_` suite green on completion | **none** (RTL); 1 TB-side accounting bug found by the pass itself — the mixed-traffic burst-bracketing snapshot could include a prior read command's delayed acceptance; fixed with an engine-idle wait before the snapshot |
| 2026-08-05 | mem_bus_wrapper + lsu_mem_if / lsu_mem_cluster (+ prim_ram_sdp_be top-up) | **Settle authoring pass** — the window closed by the P17 fit and the flat acceptance of D1/D2/D3, so the owed rungs were authored against the settled shape: two directed L1 suites written from §5.6 / §5.6.1 and the module headers (8 wrapper scenarios, 7 transport scenarios, both `--x-assign` modes), whose timing claims are checked RELATIVE to the bus events that cause them, so they bind under `waitrequest` storms and inter-beat gaps rather than only on a quiescent bus; two SVA pairs (`mem_bus_wrapper_sva`, `lsu_mem_if_sva`) bound into the directed builds, each an independent restatement of the boundary from the port handshakes alone (shadow beat counters, a pending-id queue, issued-address and completion queues, re-derived queue occupancies); 14 L1 mutation arms + 2 baselines + 3 drift guards (the transport's mutant DUT is a copy of the COMPOSITION node, since its client face is only meaningful against a real bus); one new L2 replay arm (`write-swap`, the ack-to-issue-order pairing the two read arms structurally cannot reach) and two new L3 comparator self-checks (`dut-input-drop`, `ref-value`; the freeze-keyed arms do not apply to a boundary with no stall pin); plus three `prim_ram_sdp_be` artifact-4 cases the bring-up TB lacked (the read output moving only at a clock edge, a masked write visible to the NEXT accepted read — the tightest case the mixed-port contract does define — and neighbour-address independence) | 51 CTests in the three units' scope green; **335/335 `rtl_` green** on completion | **none** (RTL). One microarchitectural observation the pass pinned rather than found broken: `lsu_mem_if`'s arbitration is stated over queue HEADS, so a read staged while a burst is in flight goes out behind that burst AND behind the one write already handed to the wrapper's command register (the REGISTERED handoff), where spec §5.6's looser "a queued read issues strictly before starting a queued write burst" reads as though it should be one command earlier. Not a defect against the unit's own contract; the directed scenario now BOUNDS the inversion at one command, so a deeper one fails the gate. Also 1 authoring-side finding caught by the pass itself before delivery: the first draft of that scenario asserted the predicted (one-command-earlier) order and failed against the RTL — the standing reminder that a scenario written from a mental model of the microarchitecture, rather than from the contract text, states the author's guess |
| 2026-08-05 | l1_data_array / l1_bank_array | Smoke TB authoring at bring-up (15 directed + randomized cases against an independent C++ reference model carrying its own array copy, both `--x-assign` modes: gather/scatter/fill/line-read shapes, per-byte highest-lane conflict cases, sub-word size/sign corners, the `BEATS + 1` latency and `BEATS`-cadence throughput shape, the store→non-store write-turnaround refusal, back-to-back regrant chains; settle-first window open — the full ladder waits on the lane↔line timing-campaign remedy, `UNTESTED.md` entry carried) | `rtl_tb_l1_data_array_x0`/`_xunique` green; 332/332 `rtl_` on completion; TB bite-checked against three injected defects (byte-enable drop, turnaround removal, priority reversal — all caught) | **none** |
| 2026-08-05 | l1_data_array / l1_bank_array | TB update pass for the P18 round-2 schedule shift (banks to `OUTPUT_REG = 1`, result at `BEATS + 2`, regrant at the penultimate fabric beat): every timing expectation re-derived — latency, the two free regrant cycles, the row-qualified two-cycle store turnaround — plus four new directed cases the round's hazards demand (an overlapped fill/fill and scatter/fill pair proving the retiring operation's final beat runs entirely on beat-pipeline staging; two overlapped stores to different rows proving the write row rides the rank; a cross-line reader granted behind a store with no bubble beside a same-line reader refused; an unused regrant slot costing exactly one bubble), and a backward-wire probe helper that interrogates one cycle for several hypothetical commands, which is what makes the row-qualified verdict testable. `L1_CHECK` now counts one Catch2 assertion per call — the pass's own first finding, in the collateral rather than the RTL: the previous macro only reported on failure, so the suite reported **zero** assertions and a scenario body that checked nothing was indistinguishable from one that passed. Settle-first window still open (`UNTESTED.md` entry carried) | 26,145 assertions × 2 `--x-assign` modes green; **335/335 `rtl_` green** on completion; bite-checked against two injected defects that reproduce the round's exact hazards — the fill extraction source captured at grant instead of one cycle behind the record, and the scatter write row read from the operand record instead of the rank — **both caught**; two further mutations (result metadata / operation controls captured at grant rather than riding the rank) are rejected by `verilator --lint-only -Wall` outright, since they orphan the record fields they bypass | **none** |
| 2026-08-05 | l1_data_array | TB update pass for the P18 round-3 fabric split (FABRIC-A word routing + store compose -> a narrow mid-rank; FABRIC-B byte rotate/extend -> the result rank; result at `BEATS + 3`): every derived expectation re-solved off `kLatency` and a new `kResultLead = kLatency - kCadence` so the chained-stream scenarios stop hand-solving where a predecessor's result lands; the store-turnaround probes tightened from a one-sided refusal to an EQUALITY per cycle, which newly pins the cycle the turnaround expires (previously unasserted, and now the only thing separating the shipped two-cycle window from a turnaround that never ends); the overlap helper generalized to walk the retiring operation's remaining beats rather than assuming exactly one; and one new directed case for the round's hazard class — a signed-byte GATHER retiring under a LINE_READ and the mirror pair, each differing in op, size, signedness, tag and mask, with the line reads carrying legal non-zero word-aligned offsets they must ignore. Settle-first window still open (`UNTESTED.md` entry carried) | 27,965 assertions (20 cases) x 2 `--x-assign` modes x 2 DUT shapes green; **337/337 `rtl_` green** on completion; bite-checked against three injected defects reproducing the round's exact hazards — the result-rank beat one-hot taken from the beat-group rank instead of the mid-rank, and the line-read shaping bypass read live from `bg_lread_q` instead of staged as the identity, **both caught** (the second by the new case and by the gather/line-read cadence chain); the third — result metadata published from `bg_*` — is rejected by `verilator --lint-only -Wall` outright, since the mid-rank's metadata copy is then orphaned. That orphaning is a structural property worth naming: every mid-rank field has exactly one consumer, so deleting a travel step is an UNUSED error before it is a test failure | **none** |
| 2026-08-05 | l1_data_array | TB update pass for the P18 round-4 compose rank (per-lane decode products register at the FABRIC-A edge; the per-byte priority merge and the array write run one stage later, in FABRIC-B): `kStoreTurnaroundGrant` re-derived to `kBeats + 3`, so every turnaround probe in the randomized store sweep and in the store-chain scenario re-solves off it. One structural correction the constant change forced, and the pass's only finding: the window now expires exactly ON the result cycle, so the equality's grant-side half fell outside `run_and_check`'s negative-space loop and would have silently degraded to a one-sided refusal check at BOTH DUT shapes — the same-row-reader and fill probes are now asserted on the result cycle itself, which is what still pins the expiry. Plus the shifted-write-timing updates: the store-chain case's post-turnaround read (granted at store grant + BEATS + 3) still required to see every byte of the three stores behind it, and the two-overlapped-stores case re-argued — by that store's last write cycle BOTH the operand record and the beat-group rank carry the successor's row, so the write row must ride all the way to the compose rank. Settle-first window still open (`UNTESTED.md` entry carried) | 28,276 assertions (20 cases) x 2 `--x-assign` modes x 2 DUT shapes green; **337/337 `rtl_` green** on completion; bite-checked against two injected defects reproducing the round's exact hazards — the third (compose-stage) turnaround term deleted, and `wr_row` driven from `bg_row_q` instead of the compose rank's copy — **both caught** (7 and 2 failing assertions respectively); a third — the merge reading `bg_act_q` live instead of the registered `cp_act_q` — is rejected by `verilator --lint-only -Wall` outright, since it orphans `cp_act_q`. Same structural property as round 3: every rank field has exactly one consumer, so deleting a travel step is an UNUSED error before it is a test failure | **none** |
| 2026-08-05 | l1_tag_array | Smoke TB authoring at bring-up (11 directed + randomized cases against an independent C++ reference model carrying its own tag and valid arrays, both `--x-assign` modes: the registered timing shape as an equality every cycle, a 600-cycle randomized lookup/install sweep that asserts `cmd_stall` against the spec rule on every cycle and self-checks its own population, the fill-priority refusal at EVERY cycle offset the pipeline has (-1/0/+1/+2, the last two in a valid-set and an invalid-set arm), back-to-back streaming at one lookup per cycle, a refused command producing no verdict on any of six following cycles, different-set concurrency, and reset invalidation with the stored tags surviving; settle-first window open, `UNTESTED.md` entry carried) | 2,729 assertions x 2 `--x-assign` modes green; bite-checked against four injected defects — the fill-priority refusal deleted (**caught**, 3 cases), the resident tag published straight off the RAM's read register instead of the result rank (**caught**, 2 cases), the valid bit set one cycle after the tag write (**caught**, 6 cases), and the valid bit sampled in the COMPARE cycle instead of the presentation cycle (**not caught — and correctly so**). A fifth variant of the last one is rejected by `verilator --lint-only -Wall` outright, since it orphans the staged valid bit | **none in the RTL; one in the module header.** The compare-cycle-sampling bite-check refuted a claim the header made: sampling the valid bit late was documented as *wrong* ("would let it see an install the tag read did not"), when it is in fact EQUIVALENT — the two readings differ only by installs committed at edge N, which are exactly what `cmd_stall` refuses. The header now states the true reason for sampling at N (1 flop instead of `SET_W`, and the `LINES`:1 mux alone in the presentation cycle rather than in parallel with the compare cone) and names the dependency out loud: the choice is safe only because of the refusal |
| 2026-08-05 | l1_mshr / l1_pin_file | Smoke TB authoring at bring-up (two suites, 23 directed + randomized cases against independent C++ reference models that carry their own state and their own copies of every registered output, both `--x-assign` modes; settle-first window open, P20 authored and not submitted, `UNTESTED.md` entry carried). `l1_mshr`: the allocate / merge / chain / fill / release lifecycles compared on EVERY observable EVERY cycle, the registered-file rule at its tightest point (a release PRESENTED this cycle leaves `alloc_full` high this cycle — spec §5.3.1's extra `MSHR_FULL` cycle — and the freed slot is the one the next allocation takes), the id-indexed capture with the receipt NOT up on the presenting cycle and held across twelve idle cycles plus unrelated traffic (this unit's half of §5.3.3's deadlock property), the whole copy-engine id range changing nothing, two independent chains with the lowest-index head offered, and a re-allocated slot starting a FRESH chain. `l1_pin_file`: the store-miss HANDOFF walked in both directions with the pin verdict asserted on every cycle of the window, the global cap filled over several sets so the ceiling is provably global, a same-set enqueue+ack cancelling, and the unconditional ack drain asserted on every cycle of every scenario by the shared checker | 108,830 + 10,900 assertions x 2 `--x-assign` modes green; **355/355 `rtl_` green** on completion (337 -> 355: five lint, two yosys smokes, four TB entries). Bite-checked against six injected defects — the free-slot pick made non-lowest-index (**caught**, 12 assertions), `drain_last_q` always asserted (**caught**, 3), the copy-engine id range check deleted (**caught**, 3), the ack drain gated by the cap (**caught**, 3 cases including the randomized sweep), the same-set enqueue/ack cancellation deleted (**caught**, 2), and the chain term dropped from the miss query (**caught**, 5) | **none.** One authoring-side finding the pass caught in itself: the first draft's fill-capture check read the receipt AFTER the clock edge and so asserted the opposite of what it claimed — the presenting-cycle property needs the check between `present()` and `advance()`, which is the same class of error as reading a registered output as though it were combinational |
| 2026-08-06 | lsu_mem_if replay collateral (`rtl/tb/replay`) | Update pass during the write-around policy adoption: the memory boundary-trace CONFIG schema dropped its `max_outstanding_writes` field (8 → 7 fields); the replay parser realigned and the golden regenerated. No RTL logic touched | 4 `rtl_replay_lsu_mem_if` entries red → green; full `check` 562/562 on completion | 1 collateral bug: the replay parser required 8 CONFIG fields where the normative schema (`trace_and_perf_counters.md` §4) already said 7 (**gate: L2 replay CTests**, red on the schema change — harness/schema drift, not an RTL logic bug) |
| 2026-08-05 | l1_mshr | — (not an authoring pass; logged as a gate-caught bug) | — | 1 frontend-subset violation: an inline genvar declaration in a generate-for header (`for (genvar e = …)`) is rejected by Quartus Prime Lite 24.1std with error 10170 (**gate: Quartus A&S**, the P20 submission — no local tier can see it: Verilator `-Wall` and the yosys parse smoke both accept the form, which is exactly the frontend-intersection class the coding standard's subset list exists for). Fixed by declaring the genvar ahead of the `generate` region; the subset list in `rtl_coding_standard.md` now names the form |
| 2026-08-06 | l1_pin_file | TB update pass for the P20 round-2 re-representation (the write-ack pin moved from a 256 x 6 per-set count array to an in-order outstanding-set FIFO with match-on-ack). The reference model deliberately KEEPS the counter representation, so every cycle of every scenario is an equivalence check between two independent representations of one ledger. Added: the in-order ack contract (§5.6.1) modelled in the harness and asserted on EVERY ack the suite drives — the stimulus-side half of the module's "the popped head IS the acked set" invariant; three writes to ONE set interleaved with writes to others, so the residual match must look past the entry it just retired at three different depths; a same-cycle push and pop at DIFFERENT sets producing three independent per-set outcomes from one cycle; a run of same-cycle ack-and-re-enqueue cycles at ONE set across which the pin must never fall; the cap filled over 32 DISTINCT sets and drained in order (the widest residual match the unit can be asked for, on every cycle). Changed: the randomized sweep now acks strictly in order and alternates FILL and DRAIN phases — equal enqueue/ack rates leave the occupancy on a symmetric random walk that reaches neither extreme, which the old sweep's cap-coverage self-check had been passing only by RNG luck | 16,815 assertions x 2 `--x-assign` modes green; **355/355 `rtl_` green**. Bite-checked against three injected defects: the residual match run over the popped head as well (**caught**, 7 cases — the defect direction is a pin that SURVIVES its last ack, i.e. a permanent `LINE_PINNED` that nothing can release, which by §5.3.3's argument wedges any fill deferred on it); the same-cycle push term dropped from the match with the write ordering also inverted (**caught**, 2 cases); and a head-driven clear authority instead of the port (**not caught, as predicted and documented** — under legal in-order stimulus the two are indistinguishable at the ports; it is refused by the `-Wall` gate instead, which reports `wr_ack_set_q` unused) | **none.** One authoring-side finding: the same-cycle push term in the residual match and the clear-then-set write ordering are two expressions of ONE rule and either alone suffices, so the single-term bite-check is masked; the module header now says so rather than implying the term is solely load-bearing |
| 2026-08-02 | smem_route_detect / fifo_reg | TB update pass for the P14 round-4 row-fold split: `tb_smem_route_detect`'s field extraction re-derived at the widened `smem_route_partial_t` (84 b, so the port is a multi-word value read through `smem_tb::get_field`) and its restated consumer combine gained the per-phase OR-reduce that moved across the rank — **vectors and every expected verdict unchanged**, which is the split's invisibility gate. The FIFO enable replication was authored with NO test change at all: `fifo_reg`'s TBs, the `fifo_equiv` cross-check and `fifo_reg_sva` all passed unmodified at `EN_REPL` 1 and 4, and `tb_smem_unit` was likewise untouched | 268/268 `rtl_` green; `tb_smem_unit.cpp`, `tb_fifo_reg.cpp`, `fifo_reg_sva.sv` unmodified | **none** |
| 2026-08-08 | l1_pin_file / l1_mshr / l1_data_array / l1_fill_skid / mem_bus_wrapper / lsu_mem_if + lsu_mem_cluster | **Collateral realignment update pass for the L1 miss/write data-plane narrowing** (write-around's write side + the fill-side quarter-line narrowing). Re-derived onto the new shapes, not re-authored: `tb/l1_pin_file/` rebuilt chain-pin-only (8 write-ack scenarios deleted, 10 re-derived); `tb/l1_mshr/` rebuilt to the metadata-only entry read and the beat receipt (2 obligations deleted, 11 re-derived, 2 added for the reshaped ports — release-at-own-drain-completion re-derived through every chain scenario); `tb/l1_data_array/` re-derived at 20 cases held constant (LINE_READ deleted, FILL re-derived to a beat-sourced install with `fill_beat_taken` negative space on both sides, the compose tap and its compose-only variant folded into the EXISTING scatter scenarios, the turnaround probes generalized to any writer with store->fill / fill->store asserted bubble-free); the owed one-per-new-module smoke TB authored for `l1_fill_skid`; both directed memory suites and both SVA pairs re-derived (per-beat byte enables, `wr_beat_taken` as an equality with a bus acceptance, per-beat read presentation with ascending indices, the WRITE_Q head-hold record shape and its pop point, the read-ordering screen's yield clause and its two covers); L2 replay and L3 lockstep realigned to the beat-granular fill channel. **Mutation-arm delta 14 -> 12:** kept `MUT_STALL_WRITE_ONLY`, `MUT_ADDR_LIVE`, `MUT_ID_AT_ISSUE`, `MUT_WR_PUSH_IGNORES_STALL`, `MUT_META_ADDR_LIVE`, `MUT_SLOT_STAGED_LOW`; re-derived `MUT_RESP_LEAD_ONE`, `MUT_RESP_EVERY_BEAT` -> `MUT_RESP_LINE_ONLY` (the clause's two sides swapped when the response face became beat-granular), `MUT_WRITES_OVER_READS` / `MUT_PREEMPT_IN_FLIGHT` (onto `rd_eligible` / `wr_done`), `MUT_FILL_STICKY` (onto `fill_beat_valid_q`); MOVED `MUT_BEAT_STATIC` from `mem_bus_wrapper` to `lsu_mem_if`, following its target clause (the burst's beat-select mux) into the head-hold presenter; DELETED `MUT_ACK_AT_FIRST_BEAT` and `MUT_ACK_ADDR_LIVE`, whose target clause — the synthesized write completion — no longer exists (§5.6.1 posts writes). Settle-first windows stay open; no new directed suites, SVA properties or mutation arms authored beyond these re-derivations | 360/360 `rtl_` green in both `--x-assign` modes, plus `timing_naming_lint` / `no_plan_refs_lint` / `signal_diagram_ast_snapshot`; assertion counts 7,908 (pin file) + 95,515 (MSHR) + 45,710 / 33,099 (data array, two shapes) + 3,770 (fill skid) + 4,686 (wrapper directed) + 9,980 (transport directed), identical across the two X modes everywhere. Every rebuilt suite was bite-checked by its author against injected defects (9 / 13 / 7 / 4 arms respectively, all caught) | **none in the RTL.** Three collateral findings, each named by the gate that caught it. (1) **The L2 replay drove the capture's `line_addr` — which is a LINE INDEX (`L1Cache::get_line_addr` is `addr / line_size`, and §4.6.4 records that quotient) — straight onto the client face as a BYTE address.** Latent since the replay was authored and invisible while every address flowed through unmasked; the narrowed write path reassembles a burst's command address from the line field with the offset bits zeroed, which truncated it (golden: expected 2, got 0). **Gate: L2 replay CTests**, red on the realigned bus-order check. Harness bug, not RTL — the driver now scales by `cache_line_size_bytes`. (2) A **mid-pass source change** (the P17 fan-out banding of the read queue's entry enables and the write-beat presenter) landed in `lsu_mem_if.sv` after the mutant copy had been regenerated; **gate: `rtl_mutant_drift_lsu_mem_if`**, which named it immediately — the copy was regenerated and `MUT_BEAT_STATIC` re-derived onto the banded presenter. (3) Two stale doc references the pass surfaced but could not fix within its scope: `rtl/core/l1_bank_array.sv`'s port-serialization note still says the grant rule refuses a reader behind *any store* (it is now any WRITER), and the `l1_mshr` header's "a chain drains at one entry per cycle once offered" is not achievable by a strictly reactive controller given the one-cycle candidate lag — the FILE promotes at one entry per cycle, the OFFER lags one, and the controller must suppress the entry it released last cycle. Both are wording, not logic |
| 2026-08-08 | mem_bus_wrapper / lsu_mem_if / l1_fill_skid | **Consolidation-review fixes on the realigned L1 miss/write collateral.** Coverage: two mutation arms authored for the campaign's central write-side claims, which the 14 -> 12 arm reduction had left with no kill-proof — `MUT_BE_ALL_ONES` (every write beat drives full byte enables, so a written-around store miss silently widens while the burst shape, beat count, addresses and data all stay correct) and `MUT_BEAT_TAKEN_IGNORES_STALL` (the combinational-backward beat wire drops its `!waitrequest` term, so the producer advances through a REFUSED beat and loses it; indistinguishable from correct on a quiescent bus, which is why the storm scenario is its only killer). Arms 12 -> 14. Arm/scenario re-pairing: every arm now names the scenario expressing its own target clause, and the two genuinely shared pairings are stated in the CMake comment rather than left implicit (`STALL_WRITE_ONLY` + `ADDR_LIVE`, both invisible until a second request is presented while the first command is on the bus; `WR_PUSH_IGNORES_STALL` + `BEAT_STATIC`, the only scenario streaming many masked records through the queue under back-pressure). `META_ADDR_LIVE` moved onto the mixed storm, which had been unarmed and is the strongest expression of the pairing defect (deep queueing, many ids live). Four scenario names re-derived so the CTest names tell the true story. Dead collateral removed: `avalon_slave.h`'s unread `cycle()` accessor, `mbw_directed.h`'s unused `<algorithm>` / `<string>` includes, an unused `Unit`, a dead disjunct after a REQUIRE, and a structurally tautological `head_idx_q < NUM_MSHRS` check (a 2-bit field) replaced by the equality beside it that has a failure mode. `tb/l1_fill_skid/` de-duplicated against `tb/fifo_ram/`: the four cases restating `fifo_ram`'s own contract (back-to-back pops, steady-state push+pop, both occupancy-1 bypass edges) deleted and the full-depth case trimmed to the skid's structural-ceiling argument, with the header stating both the delegation and why the shared `fifo_common` harness is not mechanically reusable here (it drives `push`/`stall` and samples `full_q`/`size_q`/`pushes_q`, none of which this DUT has, and its push is unqualified where this one is screened). The show-ahead latency case is deliberately KEPT despite being generic, because the fill path's documented B+4 accounting cites the number. 13 -> 9 cases. Also regenerated the `lsu_mem_if` mutant copy against the reverted presenter and re-derived `MUT_BEAT_STATIC` onto the plain `always_ff` | **362/362 `rtl_` green** in both `--x-assign` modes (360 -> 362: the two new arms), plus `timing_naming_lint` / `no_plan_refs_lint` / `signal_diagram_ast_snapshot`; all three drift guards green; every one of the 14 arms verified to fail through `expect_tb_failure.sh` on its NAMED scenario's own assertion, with both baselines passing. `l1_fill_skid` 3,390 assertions / 9 cases (from 3,770 / 13 — the delta is the deleted duplication, not lost coverage) | **none in the RTL.** One collateral bug the pass found in itself: a re-derived Catch2 test name contained a COMMA, which Catch2 reads as a test-SPEC separator, so the CTest filter matched nothing and `expect_tb_failure.sh` correctly reported "the filter matched nothing" rather than a false pass (**gate: the mutation CTests**, red immediately). Worth keeping: the wrapper script's no-tests-ran check is what turned a silently vacuous arm into a red gate, and mutation test names must stay comma-free |
| 2026-08-08 | lsu_mem_if / mem_bus_wrapper | **Registered screen verdict + wrapper hold-fix realignment.** The read-ordering screen's five-way any-match OR is now flopped into {`screen_valid_q`, `screen_match_q`}, with `_valid` clearing on every read-queue pop, so each read head spends one WARM-UP cycle ineligible and a queued write may not take the port during it. Collateral re-derived onto the registered schedule: `lsu_mem_if_sva.sv` gains a shadow verdict register and re-states `p_read_priority` / `p_screened_read_yields` / `p_write_when_no_eligible_read` / `p_idle_when_empty` against it (the screened clause now keys on the REGISTERED verdict, and the idle clause on "neither take fires"), plus one new property, **`p_warmup_takes_nothing`** — while a head is present and its verdict is not yet in, NEITHER take may fire — and a cover for that cycle reached with a write already queued. Directed suite: the absolute read-submission constants are now PINNED where they had only been relative, which is the gap the warm-up exposed — first submission at `kReadSubmit` = 4 (queue push, warm-up, take, wrapper capture), sustained command period 2 (the warm-up of head N+1 overlaps the cycle the wrapper holds head N's command, so the +1 costs nothing in the steady state), different-line arbitration read at 4 with the write burst 6-9 (the write provably did NOT move into the warm-up cycle), and same-line write burst 4-7 with the read at 10 — the +2 being the head re-earning its verdict one cycle after the match clears. All four derived from the header's clauses before measurement and confirmed against the DUT. `kStructReadDepth` 8 -> 9 with the warm-up named in its derivation; the lockstep's BFM calibration follows to (L+1)-9 and registers **D4** (read submission +1 vs the model, which applies the same rule combinationally and upstream of this boundary); the replay's calibration follows symbolically. **Arm delta 14 -> 16**, both new arms being re-derivations of the two clauses the changes added: `MUT_VERDICT_SURVIVES_POP` (the verdict is not cleared by the pop that retires its own head, so the next head is authorized by a stale answer) and `MUT_WDATA_UNQUALIFIED` (the write data passes through unqualified by engine state, the exact defect fix (B) removes). Both mutant copies regenerated against current sources | **364/364 `rtl_` green** in both `--x-assign` modes (362 -> 364), all three drift guards green, `timing_naming_lint` / `no_plan_refs_lint` / `signal_diagram_ast_snapshot` green. Probe constants re-verified against the live DUT: `struct_read_depth` 9, `bfm_delay` 9, `read_head_latency` 18 == the sim's L+1, `first_stall_cycle` 4, write period 5, read return period 4 — the three write-side numbers unmoved, as the change predicts. All 16 arms kill on their NAMED scenario's own assertion with both baselines passing; the two new ones kill on the parked-`avl_writedata` check and on the arbitration scenario (18 spurious read commands where 2 belong) | **1 RTL bug, pre-existing, fixed by the implementer before this pass. `mem_bus_wrapper` drove `avl_writedata` as an unqualified pass-through of the producer's beat register, so a write taken while a READ command was still being refused moved the data bus under a held command — an Avalon hold-rule violation (gate: THE SHARED `avalon_slave.h` HOLD CHECK, `command changed while waitrequest held`, tripped by the smoke suite's randomized mixed-traffic storm at `wait_pct=35`).** Worth recording why it took this long to surface: the directed suite's storms are single-direction (reads-only under waitrequest, writes-only under waitrequest), and only the smoke sweep mixes both directions with refusals — the bug lives exactly in the cross term. The directed suite now pins it too, and it carries a mutation arm, so the coverage no longer depends on a randomized sweep happening to interleave the right pair |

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
