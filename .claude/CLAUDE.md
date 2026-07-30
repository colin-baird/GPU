# FPGA GPU Accelerator Project

> **Note on this file:** `CLAUDE.md` is the single source of truth; `/AGENTS.md` at the repository root is a symlink to this file. Edit this file; the other view updates automatically. Any agent prompt or document that references `/AGENTS.md` is reading this exact content.

## What This Is

A from-scratch GPU design in Verilog targeting FPGA synthesis and simulation. The goal is a single streaming multiprocessor (SM) that executes SIMT warps of 32 threads using the RISC-V RV32IM ISA with custom extensions, ultimately running quantized LLM inference (INT8×INT8 → INT32 accumulate).

The design is loosely modeled on NVIDIA SM architecture but simplified for FPGA feasibility: integer-only arithmetic, single SM. Warp-divergence support (per-warp active mask + armed-rpc reconvergence stack, SETRPC/JOIN; spec §2.6) is fully implemented — functional model, timing-model control path, and the automatic assembly instrumentation pass (`tools/divergence_pass.py`, wired into `add_gpu_kernel()` with uniform-branch pruning) — with observability counters and a ragged-row gemv demo (`tests/gemv_ragged_cc/`); see `project-plans/gently-forking-fjord.md` for the design history. A per-SM shared-memory scratchpad (banked, SHLD/SHST; spec §5.7) and an all-resident-warp BARRIER (spec §2.5, §4.9) are implemented. The project's first end-to-end inference bench (`tests/mlp_forward_cc/`) chains embedding gather → linear+SiLU → linear → RMSNorm → logits across warps in one launch via SMEM-resident A-tile-major activations; see `project-plans/calmly-chaining-crane.md` for the design history. Real GPT-2 124M prefill is now in progress (`project-plans/precious-tumbling-melody.md`): Phase 0 locked a bit-exact integer recipe (artifacts under `models/gpt2/artifacts/`, tooling in `tools/gpt2_model.py`), Phase 1 built the 256 MiB multi-launch harness (`tests/common/launch_sequencer.h`, `tests/gpt2_prefill_cc/`), and Phase 2a landed the first kernel to compute real GPT-2 math — a true mean-subtracted LayerNorm with per-channel γ/β fold (`kernel_cc/examples/layernorm_full_kernel.c`, `tests/layernorm_full_cc/`), whose `--real` mode reproduces the real layer-0 LayerNorm bit-identically to the Phase-0 model. Phase 2b then added the in-kernel causal softmax epilog (`kernel_cc/examples/softmax_causal_kernel.c`, `tests/softmax_causal_cc/`): int32 score rows → runtime row-max + causal mask → max-scaled int8 P + int32 row denominators (branchless, warp-uniform), the epilog Phase 2c's attention kernel will consume. Phase 2c then landed the attention core (`kernel_cc/examples/attention_head_kernel.c`, `tests/attention_head_cc/`): single-head causal attention (T=64, head_dim=64) chaining the computed-operand Kᵀ transpose staging, Q·Kᵀ, the inline 2b softmax, P·V, and a RECIP_NORM + per-column requant epilog in one launch — bit-exact vs `_attention_fixed` (all 12 real layer-0 heads in `--real`). Its pause-point-#1 measurement finds the K-transpose repack is a small share (~2% of the full kernel), so the computed-operand transpose is NOT a hardware bottleneck at this shape. Phase 3 then chained ONE FULL TRANSFORMER BLOCK end-to-end on real layer-0 weights (`tests/gpt2_block_cc/`): 20+ fine-grained host launches (ln1 → qkv matmul+requant → attention ×12 → proj matmul+requant → residual add → ln2 → fc1 matmul+GELU → fc2 matmul+requant → residual add), every stage bit-exact vs its Phase-0 golden and the block output (`blk0_resid2`) element-exact — reusing `matmul_shared` unchanged for the four projections (row-major weightᵀ built at load time, C as raw int32) plus two new elementwise kernels, `requant_epilog` (PLAIN + GELU) and `resid_add16` (int16 static carry). The Phase-3 perf snapshot (8 warps, ~4.0M block cycles) shows the matmuls dominate (tensor tile-cycles ~45%, twait ~17%); the LN/softmax reduction+barrier share sits in the elementwise/attention stages (pause point #5 watch-item, not triggered). **Phase 4 — the deliverable — is complete**: `tests/gpt2_prefill_cc/gpt2_prefill_cc_bench.cpp` runs the full 12-layer GPT-2 124M prefill (embedding gather via `resid_add16` → 12 blocks → ln_f → 50304-wide lm_head) and produces last-token logits **bit-exact** to the Phase-0 model, with argmax 262 (` the`) == the float model's top-1. It generalizes the block chain over a runtime layer loop (per-layer constants from the `h0..h11` manifest macros via `tests/gpt2_prefill_cc/gpt2_layer_consts.h`; shared `run_block` routine) on a 512 MiB map holding all 12 layers' + lm_head host-transposed weights resident. ZERO new kernels — the embedding reuses `resid_add16` (gathered wte int16 carry + wpe int8 delta). A synthetic-small (2-layer, d_model 128) always-run CI variant drives the same chain vs a C++ golden from the single-copy `tests/common/gpt2_stage_goldens.h` (which the four Phase-2/3 unit benches also now consume). Real prefill: originally 58.8M cycles at 8 warps (fixed backend; matmul 57% / attention 17% / epilog 16% / LN 6% / resid 4%). A follow-on software-optimization pass (`project-plans/keenly-fusing-swift.md`) fused the requant/GELU/residual epilogs into `matmul_shared`'s TMEMRD writeback (`MM_FUSE` DEFINES builds; int32-C round trips deleted, standalone epilog launches gone) and added an `MM_MT16` 16-row-sub-tile build for the last-token-only lm_head (M pads to 32, not 64): prefill is now **54.3M cycles** (848k cycles/token, ~177 tokens/s at 150 MHz), still bit-exact everywhere. Two standing findings from that effort: the TMEMRD auto-interlock forbade same-warp epilog/compute overlap — **since retired** by `project-plans/deftly-shadowing-egret.md` (the interlock is deleted; same-warp readback ordering is now software's TWAIT/wait-group obligation, enforced in-sim by a fatal hazard checker; TMEMST was evaluated and rejected in that plan) — and the M=32 lm_head was — pre-copy-engine — B-staging/LDST-bandwidth-bound (~4.9 B/cyc over 38.6 MB), so narrower M-tiles gained nothing *then* (the copy engine later inverted this verdict; see the copy-engine passage below). **Autoregressive decode + KV cache is also complete** (`project-plans/quietly-caching-heron.md`): the simulator now does END-TO-END INFERENCE — prefill the prompt, then greedy-decode 32 tokens batch-1 through a pinned per-layer KV cache (`tests/gpt2_decode_cc/`), reproducing the Phase-0 tool's fixed-point free-running trace EXACTLY (ids `262 614 286 …` = ' the year of the year of …', every step's int32 logits row bit-exact). One new kernel (`attention_decode`: variable-T single-row all-heads attention, 65k cyc/layer) plus 1-row launches of the elementwise stages; the M=1 projections + lm_head now run the `MM_MT16` narrow-M `matmul_shared` build as 4-WARP launches (M pads to 16, not 64; classic M=64 fallback below 4 warps — the 2026-07 bottleneck-audit fix: decode matmuls are array-bound on padded rows, so M 64→16 measured ~3.7× per shape; padding-to-64 had earlier beaten a scalar-SIMT gemv prototype 1.4–1.55×, which saturates the 4-lane multiply unit). Decode costs 10.11M cycles/token (~14.8 tok/s fixed; 15.05M / ~10.0 tok/s dramsim3, where batch-1 decode now sits near the ~124 MB/token weight-streaming wall; step split matmul 83.7%) — down from the pre-MT16 33.63M (3.3×). **BATCHED LOCKSTEP DECODE then took decode past that wall in software** (`project-plans/widely-weaving-wren.md`): `run_decode_step_batched` (`tests/gpt2_decode_cc/gpt2_decode_batch.h`) decodes B independent token streams per step by making rows 0..B−1 of the already-M-padded matmul A-staging buffers real — one stream's activation per row — over B stream-major KV-cache copies, so the five per-step matmul launches produce B tokens for the same cycles and the same ~124 MB weight stream. The thesis holds to the integer: over a 31-step trace the matmul class totals **415,004,657 cycles at B=1 and 415,004,657 at B=16**. Full 32-token generation at B=16 runs **1,427,055 cycles/token — 105.11 aggregate tok/s fixed (7.12×) / 85.44 dramsim3 (8.60×)**, every step bit-exact vs the existing `decode_logits_i32.bin` golden across all 16 streams and the full 50,257-column vocab (no new golden tooling — stream independence IS the gate). ZERO hardware change: the elementwise stages run the same unmodified kernel sources at a runtime row count (originally row-count DEFINES rebuilds; made a launch argument by `project-plans/firmly-braiding-finch.md` Phase 1, which deleted 26 variant ELF targets), and the one new piece of device code is a **flattened** batched `attention_decode` arm (one launch per layer covering all heads × all B streams as a single `n_head*n_stream` wave space, ~12% off the attention class; a nested stream loop would have kept the 75% warp occupancy that 12 heads over 8 warps produces). `gpt2_decode_step.h` is now the B=1 adapter over the batched routine, cycle-identical to before. Post-batching the ranking inverts: attention is the top class (44.1% at B=16) and is now real scalar-MAC work rather than launch serialization (one launch measures IPC 0.82, 61.5% scalar-MUL occupancy, zero `twait`) — cutting it further needs packed SIMD or a tensor-core form of the 1×64·64×T_cur dots (a recorded hardware pause point, not implemented). The second lever is scheduling, not DRAM: the DDR3 step is 27.37M vs a `max(compute, floor)` model's 22–24M because matmuls and attention are separate serialized host launches, so memory stall adds to compute instead of overlapping it (~5M cycles/step of headroom needing no faster memory). Row-masked TMMA below M=16 remains superseded. An asynchronous **copy engine** is now implemented end-to-end (`project-plans/swiftly-ferrying-osprey.md`): `CPSHAPE`/`CPASYNC`/`CPWAIT` (spec §2.7) drive a fixed-function 2D-strided global→SMEM mover (§4.6.2) that rides the external-memory transport as an id-range client (§5.3.4) and holds absolute priority on the scratchpad write ports (§5.7). `matmul_shared` stages its operands through it — default shape −15.2% cycles / −24.6% issued instructions, staging `SHST`s eliminated, kernel `.text` nearly halved — with the SIMT path preserved under the `MM_SIMT_STAGE` toggle as the A/B oracle. The flat-copy kernels (gemv/fla/mlp_forward) measured *worse* under the engine (pre-tiled 512-B blob sources force `L=16` descriptors → 8× line-read amplification) and deliberately stay SIMT; the measured engine-vs-SIMT boundary rule lives in `kernel_cc_programming_model.md`, and the plan records four costed engine-improvement options (cross-row line reuse being the prerequisite for ever converting them). A follow-on warp-specialization effort (`project-plans/solely-steering-stork.md`) then restructured the fused matmuls into a steering-warp/epilog-fleet pipeline — warp 0 issues every descriptor and every TMMA **A-tile-major** (87.5% streamer A-reuse vs the data-parallel 58%) into one 256-row TMEM parity while warps 1–7 run the fused epilogs from the other, one all-warp BARRIER per tile — recovering ~43–45% of the epilog window: layer matmul class −13.7%, **real prefill 48.1M → 43.8M cycles (~219 tok/s fixed, 46.4M / ~207 tok/s DDR3), bit-exact**, shipped as the shape-aware real-mode default (`--no-wspec-matmul` = A/B arm; the synthetic chain's K=128 shapes sit below the measured window boundary and stay data-parallel). Measured on real prefill, the engine cut 54.3M → 50.7M cycles — mostly the lm_head, whose bottleneck it flipped from B-staging-bound to **array-bound on padded rows** (~235/256 MACs/cyc on 3% useful work). That unblocked the previously "gains nothing" narrow-M step: the prefill lm_head launch now runs the `MM_MT16` build as a **4-warp launch** (1×4 warp grid, M pads to 16 over the last 16 ln_f rows), lm_head 5.26M → 2.67M cycles, real prefill **48.1M cycles** (752k cycles/token, ~199 tokens/s at 150 MHz), still bit-exact with argmax 262. Remaining prefill bottlenecks, ranked: epilog serialization inside the fused matmul launches (~875k/layer above the array floor; the TMEMRD-interlock/warp-specialization/TMEMST item), attention's 12 sequential near-zero-tensor per-head launches (851k/layer), the lm_head's residual 16× ISA-floor padding (only worth hardware for decode — on honest DDR3 the lm_head is already near the weight-streaming wall), and LN (273k/layer). **ARBITRARY-LENGTH PREFILL is now implemented** (`project-plans/firmly-braiding-finch.md` P1–P4, the merge of `plainly-stretching-plover.md` + `nimbly-pivoting-lyrebird.md`): the elementwise kernels take their row count at launch (P1, collapsing the `_t1`/`_tB` DEFINES zoo), the KV cache is tile-major (P2), prefill attention has a DECOMPOSED arm — host Kᵀ → `S = Q·Kᵀ` (`matmul_shared`, N = T_padN) → `softmax_causal` at runtime T → `P·V` → the one new kernel `attn_ctx_epilog` — that keeps the [T][T] scores in DRAM (P3), and the whole prefill chain now runs at **any prompt length T ∈ [1, 1024]** (P4): the host computes `T_padM` (64-granular, matmul M) and `T_padN` (128-granular, score columns), sizes a runtime `PrefillLayout` from them against the fixed 512 MiB map (T=1024 needs ~398 MB; a length that does not fit is a clean error), and every matmul runs at `T_padM` while every elementwise stage runs at the real T. Zero new kernels in P4, zero ISA/RTL/spec change in the whole plan. Padded rows are computed and never consumed; padded score columns are zeroed by the existing causal predicate. Gates: real prefill at T=200 (166.4M cycles) and T=288 (230.3M) with the last-token int32 logits row BIT-EXACT vs `gpt2_model.py gen-ref` for those exact ids (driver `tools/gpt2_prefill_ref.py`; CTests `gpt2_prefill_real_ref_t200`/`_t288`), always-run synth CI at T=160 (T_padM 192 / T_padN 256) and T=40, and the T=64 flagship unchanged to the cycle (43,755,231, bit-exact). **DECODE IS NOW RUNTIME-T TOO** (P5), so end-to-end generation is no longer capped at 96 positions: the scalar `attention_decode` arm (both the single-stream and `AD_BATCHED` builds) takes its one depth-dependent KV stride as a params word and EVICTS its per-warp int32 score/P rows from SMEM to a small DRAM scratch region — SMEM keeps only the 32-word reduction row, a constant 128 B/warp at any depth, which is what removes the ceiling — while the strided-t chunk count becomes `ceil(t_cur/32)` from arg5. `t_max` is chosen per run by the harness (`pad16(prompt + steps - 1)`) and checked against the map by `gpt2_kv_budget_fits`; the 128 MiB above the pinned cache base admits T=1024 at B ∈ {1,2,4}, 896 at B=8 and 448 at B=16 (1 GiB map growth stays out of scope). The eviction is nearly free: `attention_decode_cc_bench` +0.78% at T_cur=96 (and *faster* below it, from the runtime chunk count), the real batch-1 decode step +0.058% (10,304,274 → 10,310,210), the real B=16 step +0.027%, every other stage class cycle-identical, prefill untouched, every existing real/synth decode gate still bit-exact. The sweep now covers T_cur ∈ {1, 33, 65, 96, 512, 1024} (96 points, all bit-exact, runtime divergent branches 0), and the deliverable gate is a REAL LONG RUN: a 200-token prompt (decomposed prefill arm) generating 100 tokens at KV depth 304, with the ids AND every step's raw int32 logits row bit-exact vs `gpt2_model.py gen-ref` (`gpt2_generate_real_long`, ~1.2B simulated cycles). Zero ISA/RTL/spec change again. **P6 put batched decode attention ON THE TENSOR CORE** (`AD_TENSOR`), but NOT in the shape the source plan proposed — and the correction is the interesting part. `nimbly-pivoting-lyrebird`'s thesis was that lockstep batching supplies the array's M dimension (`Sᵀ = K·Qᵀ` with 16 streams' queries as the B columns). That form is **block-diagonal**: the streamed K operand carries no stream index, so it computes all 16 streams' scores against ONE stream's K, and lockstep streams have INDEPENDENT KV caches. The plan's own ~28.3 MB/step staging figure already counted per-stream caches and so contradicted its own matmul shape. Worse, `gpt2_decode_batch_real_a` runs 16 IDENTICAL prompts → 16 identical caches, under which the wrong shape reproduces the golden exactly — **`real_a` alone is not a valid gate for an attention-arm change**; `real_b` and the distinct-prompt synth gates are. The corrected form is **per-(head, stream), M-padded**: `S = q·Kᵀ` (A = q padded to 16 rows, one live) then `ctx = p·V`, 48 TMMA/unit, 15/16 of the array's N slots idle — a cost that is **batch-independent**, so P7's arm selection must key on T, not B. The second finding is that the output's COLUMN axis must carry `t` (resp. `d`), never the stream index: `TMEMRD` hands column `c` to lane `c`, so a stream-indexed column axis gives one useful lane per readback and serializes the softmax onto lane 0 (~4,000 instructions/unit vs the scalar arm's ~505 — a net loss), whereas `t` on the column axis keeps exactly the scalar arm's 32-lane strided-chunk softmax. That is why the KV cache grew a **third block per layer, the Kᵀ MIRROR** (`[t_tile][d_tile][16d][16t]` — same tile ordering so a t-tile range stays one flat copy-engine descriptor, transposed intra-tile mapping so the tile IS the B-operand): TMMA has no transpose mode and an on-device per-unit transpose costs more than the win. +50% cache DRAM (42.5 MB at B=16/T=96), re-deriving the batched caps to B≤4 → T=1024, B=8 → T≤592, B=16 → T≤288. The scalar arms are untouched and remain the permanent oracle. Third finding: M-padding wastes SMEM and TMEM by the same 16×, and the naive "all column groups resident" form fits no useful depth at 8 warps — fixed by ONE reusable 16-row TMEM accumulator per warp plus a two-pass-over-t structure parking scores in P5's DRAM scratch, giving a flat **48 TMEM rows and 3,712 B SMEM per warp at any depth**. **Measured, real B=16 (fixed backend, 8 warps): attention class 11,186,828 → 4,541,516 cycles/step (2.46×, 47.5% → 26.9% of the step), step 23.54M → 16.90M (1.39×), 101.94 → 142.02 aggregate tok/s**, every gate bit-exact including `real_b` and the distinct-prompt synth gates. The win is depth-dependent — 2.46× at the study depth T≈65, 2.86× at T=96 and 4.26× at T=512 on the unit bench — against a corrected array floor of 1,769,472 cycles/step (the measured arm sits ~2.6× above it). **Standing caveat: the mirror is maintained by HOST-side cache writers, so it costs zero simulated cycles; on real hardware the transposed append is ~147 KB/step of scattered byte-stores, best folded into the qkv requant epilog. That cost is un-modelled and must be quoted alongside the win.** **P7 then made it the DEFAULT** for the batched decode path: the crossover sweep found **no crossover** — the tensor arm wins at every measured point (`T_cur` 1..512 x warps 1/2/4/8, B=1 and B=16 within ~0.1x of each other: 1.26x at T=1, 1.59x at T=16, 3.01x at T=96, 4.66x at T=512), its footprint is flat in T, and its only requirement (the Kt mirror) is always present — so the rule is "on unless forced off", with **`--no-tensor-attn`** as the permanent scalar-oracle flag and both paths under CI. P7 also removed a **TMEMZ tax**: `TMMA` writes all 16 rows of a row-block but M-padding means only row 0 is ever read, so zeroing the 15 dead rows was 20.6% of the launch's array cycles; zeroing only the live row is bit-exact and worth -5.0% at T=96 / -8.7% at T=512. Real B=16 on the default path: attention **11.19M -> 4.31M cycles/step (2.59x, 47.5% -> 25.9%)**, step **23.54M -> 16.67M (1.41x)**, **101.94 -> 143.97 aggregate tok/s**. The B=1 adapter (`gpt2_decode_step.h`) deliberately stays on the looped arm to keep its cycle-identity invariant (at B=1 decode is matmul-bound; the gain would be ~5%). **`AD_WSPEC` was evaluated and NOT built — a recorded measured negative** (`MM_SHADOW_EPILOG` precedent): the orchestrator FIFO is already full 17.0% of the launch (warps out-issue the array, so wspec's issue-ahead capacity is not scarce), 4->8 warps buys only 1.05-1.13x (occupancy exhausted), the producer/consumer boundary is one 32-position column group of one unit (~130 array cycles, 576 handoffs/launch, against stork's one BARRIER per 64x128 SM tile), and the only non-ping-pong form needs 96 TMEM rows/warp = 768 > 512 physical at 8 warps. The recorded next lever is a second S accumulator parity (64 rows/warp x 8 = exactly 512). **P8 closed the plan out**: real prefill T=64 is EXACTLY 43,755,231 (untouched); the B=16 decode step is **16,669,697 cycles fixed / 22,430,085 DDR3-800 = 143.97 / 107.00 aggregate tok/s** (quote both — the fixed-vs-DDR3 gap widened 1.23x -> 1.35x exactly as predicted, since the tensor arm compresses the same K/V staging traffic into a shorter step); `run_workload_benchmarks.sh` 25/25; `bench_compare.py --baseline cee3e6d` +0.0% on all 15 covered benches. Two P8 items were RECORDED RATHER THAN BUILT, both because a stated premise was false: **diagonal-clipped M-band S launches are not "host launch geometry only"** — `matmul_shared`'s `n` is both the N extent and the C row pitch, and `softmax_causal` masks against its own row index with no row offset, so a banded form needs one of those two arguments added; the prize is 1.60x (T=512) to 1.78x (T=1024) on the S class, below the estimated ~2x. And **`tools/bench_compare.py`'s hardcoded bench list predates the whole GPT-2 chain**, so it covers none of the benches this plan changed. The FLASH-ATTENTION pause-point bar is now quantified: decomposed-prefill score traffic is ~10*T^2 bytes per head-layer = 377.5 MB at T=512 and 1.51 GB at T=1024, i.e. ~77M and **~308M cycles** at the measured ~4.9 B/cyc — **2-3x the plan's ~100-150M estimate and ~30% of a T=1024 prefill**, so fused two-pass attention is now the top long-context item. Packed SIMD stands unretired. Zero ISA/RTL/spec change once more. This also REVERSES pause point 9's retirement of the `widely-weaving-wren` tensor-dots item: its premise ("at B ≥ 16 the dots are not 1×64 anymore") was false — per (head, stream) they still are, at every B. **TENSOR-ARRAY LATENCY REALIGNED TO RTL TRUTH (2026-07-30).** RTL bring-up of the systolic array falsified the spec's pinned `S + 2·array_dim + 1` = S+33 tile-completion constant twice over: (1) it implicitly assumed a **broadcast** array whose activations reach every column in the same cycle, whereas the shipped `rtl/core/tensor_array.sv` is the standard nearest-neighbor **column-flow** array, whose activation-entry→output-commit traversal is the full `2·array_dim` = 32 cycles (tile completion S+48); and (2) closing 150 MHz on the Cyclone V needed a **3-stage MAC pipeline** (`rtl/prim/prim_mult8_s_p2.sv` + a fabric product re-register; the 2-stage form missed the SDC by −0.243 ns on the slow corner, the third stage recovered +0.338 ns at 112/112 DSPs), a rigid feed-forward `+P` that shifts every output row once — NOT once per row — giving entry→commit 35 and tile completion **S+51**. The sim now models `compute_completion(TMMA, S) = S + array_dim + array_latency()`, `array_latency() = 2·array_dim + tensor_mac_pipeline_depth` (new `SimConfig` knob, default 3), with `tmma_completion_offset()` the single constant every back-derivation of `S` from a completion cycle uses. **Cadence is untouched at 16 cycles/tile** — latency and throughput are independent here, since the double-buffered weights keep back-to-back TMMAs bubble-free regardless of `L` — so the +18-cycle shift is paid once per *drained run* of tiles, not per tile. **Measured cost is accordingly tiny and concentrated where TMMA runs are short**: real prefill T=64 43,755,231 → 43,780,355 cycles (+0.057%), still bit-exact with argmax 262; the real B=16 decode step 16,669,736 → 16,806,796 (+0.82%), all gates bit-exact, split into attention +2.82% (4,312,451 → 4,433,933 — the tensor decode arm's per-(head, stream) units are only 48 TMMA long and each ends in a TWAIT drain, so they pay the fill/drain repeatedly), matmul +0.18% (long bubble-free runs amortize it away), and epilog/LN/resid **exactly 0** (no tensor ops). The measurement is itself the headline finding: the array's latency is nearly free at prefill shapes and only becomes visible in short-run decode attention, so it does **not** disturb any existing bottleneck ranking or pause point. The former `S+48`-vs-`S+33` DIVERGENCE note in `rtl/core/tensor_array.sv` is retired. **The pipelined PE was then ADOPTED into the shipped RTL datapath the same day**: `rtl/core/tensor_pe.sv`/`tensor_array.sv` now carry the 3-stage MAC pipeline directly (the former synthesis-only `array_pipe` probe is retired — redundant with the real unit), and the P4 fit probe, run against the shipped files, CONFIRMS 150 MHz closes on real hardware: 112/112 DSP, 0 M10K, 8,576 ALMs, 26,138 registers, worst setup slack **+0.338 ns at all four corners** (`tensor_array/expected.json` now asserts `worst_setup_slack_ns >= 0`, replacing the prior waiver). The oracle TB (`rtl_tb_tensor_array_x0`/`xunique`) drives the pipelined mainline unit directly and still passes every schedule (single tile, back-to-back, gapped, signed extremes, 200 randoms, stall storms) at entry→commit 35. Remaining open item, unchanged: 112/112 DSP is zero headroom until the scalar multiply unit + SFU exist to pressure the fitter toward the proven 86-block floor. **TMEM REALIGNED THE SAME WAY, AND IT PAID FOR ITSELF (2026-07-30, `project-plans/partitioned-sniffing-quasar.md` Phases 1–2).** Bringing TMEM up as the array's destination exposed a port budget the spec had never accounted for: `TMMA` is `+=`, so the array writeback is a **read-modify-write**, and that consumes 1R + 1W of a simple-dual-port BRAM by itself — the whole budget — leaving `TMEMRD` portless. M10K TDP tops out at ×20, so more ports are unbuyable and **banking is the fix**: each of the 32 TMEM columns is now two **row-parity** SDP 256×32 slices (even rows / odd rows), physically free at the 512-row default (still 2 M10K/column, 64 total). A `TMMA`'s 16 output rows are consecutive, so the accumulate read alternates parities every cycle; the RMW's own depth is **3** (new `SimConfig::tmem_rmw_pipeline_depth`: read addr presented → RAM `q` registered → 16 wrapping-INT32 adds registered → write presented), and its being **odd** is load-bearing — it puts the RMW's read and write on opposite slices every cycle so the accumulate path never contends with itself. Completion is now stated by one **uniform rule** — *it fires the cycle the op's final TMEM write is presented* — which moves `tmma_completion_offset() = array_dim + array_latency() + tmem_rmw_pipeline_depth` from **S+51 to S+54** (`TMEMLD`/`TMEMZ` overwrite, carry no RMW, and stay `start + 1`, already consistent with the rule). The contention that remains is resolved **at ISSUE, not execute**: §7.1 pins the `TMEMRD` read to the execute stage (issue + 2) and the drain-read schedule is deterministic tens of cycles ahead, so the warp scheduler gains a structural **`TMEMRD` parity issue gate** (`TensorUnit::current_tmemrd_port_conflict()`, outcome `TMEM_PORT_PARITY`, rest reason `WAIT_TMEM_PORT`, counter `tmemrd_parity_gate_cycles`) that holds a parity-colliding candidate ineligible for that cycle and issues other work — so `TMEMRD` keeps its fixed 1-cycle execute latency with **no ALU hold, no variable writeback slot, no dispatch plumbing**, and the hardware port arbiter (accumulate wins) becomes defense-in-depth plus a standing cosim invariant. **The measured result is the surprise: the prefill flagship got FASTER. Real prefill T=64 43,780,355 → 43,681,312 cycles (−99,043, −0.23%)**, still bit-exact with argmax 262 — the gated epilog `TMEMRD`s hand their issue slots to other warps (including the wspec steering warp) on a machine that is issue-bound, and that recovers more than the +3-cycle-per-drained-run the RMW costs. The real B=16 decode step goes the other way, ~+0.20% (**`16,840,601` cycles/step**; a 2-step run averages 16,840,562.5), attention +0.53%/step — the same short-drained-run concentration the S+51 realignment found. Suite 25/25; benches with no tensor ops moved **exactly 0** cycles; the GPT-2 synth chain −0.05%..−0.19%; small tile-count benches ±1–2% seam noise; `matmul_shared_cc` reports 344 gate cycles out of 20,234 total. **The corrected finding worth carrying forward is about the two BOUNDS, which earlier drafts conflated.** The *port* conflict is bounded at **2 consecutive same-parity cycles** (abutting drain windows give the seam). The *issue deferral* is **not**: round-robin selection shares a period-2 rhythm with the parity alternation, so a gated `TMEMRD` can be skipped on every one of its turns until the drain window ends — it is bounded by the **remaining accumulate window** (≤ `array_dim` per in-flight `TMMA` drain), never unbounded, and it costs the machine almost nothing because the freed slot carries other warps' work (measured: 8 skipped turns cost +3 machine cycles total). Never write "at most 2 cycles" about the deferral. The 4-way (halves × parity) banking was evaluated and **rejected** — it would make cross-half wspec-epilog traffic fully conflict-free but half-fills M10Ks into 128 blocks (2×), and with the issue gate the residual benefit is ~zero; `tmemrd_parity_gate_cycles` is the data-driven trigger that would reopen it.

## Architecture at a Glance

- **ISA:** RV32IM + custom tensor-core extension (TMMA tile matmul, TMEMRD/TMEMZ/TMEMLD tensor-memory moves, TWAIT completion gate) and an SFU extension for nonlinear functions (SFU: hardware piecewise-linear evaluation of exp2/recip/rsqrt/SiLU/GELU/sigmoid/tanh/sin/cos/log2 over host-loaded table+descriptor images; TLOOKUP: legacy raw table read, same unit)
- **Pipeline:** Fetch → Decode → Issue (warp scheduler) → Operand Collect → Dispatch → Execute → Writeback
- **Warps:** 32 threads per warp, 4–8 resident warps per SM (parameterizable)
- **Tensor core:** 16×16 weight-stationary systolic array (INT8×INT8→INT32), fed exclusively from shared memory, accumulating into an SM-global Tensor Memory (TMEM, 32 banks × 512 rows); async multi-outstanding via an orchestrator FIFO with per-warp outstanding counters
- **Execution units:** ALU, pipelined multiply, iterative divide, LD/ST, SFU (special functions; serves TLOOKUP too), tensor orchestrator (TENSOR) — each with independent dispatch controllers
- **Memory:** Direct-mapped L1 data cache (write-through, write-allocate), MSHRs for non-blocking misses, address coalescing, external memory via Avalon-MM behind a swappable bus wrapper
- **Host interface:** CSR register block for kernel configuration, DMA engine for loading instruction and lookup table BRAMs before launch

## Key References

- **Architectural specification:** [/resources/gpu_architectural_spec.md](/resources/gpu_architectural_spec.md) — the fully specified architectural spec covering ISA, pipeline, memory system, host interface, register file, scoreboard, and all design decisions.
- **RISC-V ISA reference:** [/resources/RISCV_CARD.md](/resources/RISCV_CARD.md) — reference card for the RISC-V instruction set. The base ISA for this project is RV32IM (integer base + multiply/divide extension).
- **Performance Sim Documentation:** [/resources/perf_sim_arch.md](/resources/perf_sim_arch.md) — a single reference sheet covering every file in the simulator
- **FPGA Resource Budget:** [/resources/fpga_resource_budget.md](/resources/fpga_resource_budget.md) — M10K block + DSP audit for the DE-10 Nano Cyclone V SE 5CSEBA6 at the current defaults (geometry-rule estimates, not a Quartus fit)
- **Trace & Performance Counters:** [/resources/trace_and_perf_counters.md](/resources/trace_and_perf_counters.md) — operator-facing reference for `--trace`, `--trace-file`, the Chrome/Perfetto track layout and event schema, and the `Stats` counter catalog
- **C++ Coding Standard:** [/resources/cpp_coding_standard.md](/resources/cpp_coding_standard.md) — naming, formatting, ownership, error handling, and structural conventions for all C++ code
- **RTL Coding Standard:** [/resources/rtl_coding_standard.md](/resources/rtl_coding_standard.md) — style conventions for all SystemVerilog under `/rtl/`: the `rtl/common/` reuse rule, naming (`_q`/`_d`/`_n` suffixes), the canonical `always_ff` + synchronous active-low reset idiom (no flop macros), combinational/type/width rules, port-level REGISTERED/COMBINATIONAL classification, and formatting
- **Timing Discipline:** [/resources/timing_discipline.md](/resources/timing_discipline.md) — cross-stage signaling discipline (REGISTERED / COMBINATIONAL / READY/STALL) for the timing model, with a per-boundary inventory and the phased refactor plan
- **Timing Reference Traces:** [/resources/timing_reference_traces.md](/resources/timing_reference_traces.md) — clean-room, hand-calculated cycle-by-cycle reference traces (scoreboard conflicts, branch redirection, memory timing) derived from the spec alone, for judging timing-model fidelity. Independent yardstick: the simulator is compared against it, with sub-cycle ambiguities flagged rather than matched.
- **Quartus Synthesis Worker:** [/resources/quartus_synthesis_worker.md](/resources/quartus_synthesis_worker.md) — the remote Quartus VM (Prime Lite 24.1std, Cyclone V, SSH alias `quartus-vm` from the devcontainer) that runs fit/STA jobs for the RTL effort: provisioning chain, liveness check, job-directory convention, availability caveats
- **Untested Changes Log:** [/UNTESTED.md](/UNTESTED.md) — tracker for changes that passed regression but lack targeted test coverage
- **Onboarding Guide:** [/resources/onboarding.md](/resources/onboarding.md) — introduction to the project, codebase map, build/test/run instructions, and workflow overview for new contributors
- **Refactor Workflow:** [/resources/refactor_workflow.md](/resources/refactor_workflow.md) — phased checklist for behavior-preserving multi-step refactors (regression-as-contract, consolidation review, no test-authoring round). Distinct from `multi-agent-workflow`, which is shaped for feature additions.
- **kernel_cc Programming Model:** [/resources/kernel_cc_programming_model.md](/resources/kernel_cc_programming_model.md) — how to write kernels in CUDA-flavored C/C++ (the `kernel_cc` frontend): the `gpu.h` intrinsics, lane-varying control flow and the residual uniformity contract (indirect jumps, full-warp ops, stack depth/span limits), the tensor-core/TMEM/shared-memory model, the per-lane-stack ABI, `add_gpu_kernel()`, and the latency-hiding / register-pressure / divergence performance levers.
- **RTL Tree Contract:** [/rtl/CLAUDE.md](/rtl/CLAUDE.md) — the scoped rules for the RTL implementation effort (`rtl/AGENTS.md` is a symlink to it): Verilator as correctness authority / Quartus as physical authority, primitive-wrapper discipline, synthesizable-subset and reset/X policy, the two validation tiers (per-commit Verilator vs. asynchronous remote Quartus fit/STA), and the RTL additions to the doc trigger table. Loaded automatically when working under `/rtl/`.

## Project Structure

```
/sim/                          # Performance simulator library (C++17)
  src/                           # Decoder, stats, config, ELF loader
    functional/                  # Functional model (ISA execution, ALU, memory)
    timing/                      # Timing model (pipeline stages, execution units)
  include/gpu_sim/               # Public headers
  tests/                         # Catch2 unit tests
  configs/dram/                  # External-DRAM .ini files for the DRAMSim3 backend
/runner/                       # Backend router and executable
  src/                           # Entry point, backend abstraction, backends
  include/runner/                # Runner headers
/kernel_cc/                    # CUDA-flavored C/C++ kernel frontend (compiles to RISC-V ELF via riscv-gcc)
  include/gpu.h                  # Intrinsics: identity CSRs, CUDA aliases, tensor-core (TMMA/TMEM/TWAIT)/shared-mem/TLOOKUP/barrier
  runtime/                       # crt0.S (arg capture + per-lane stack) and gpu_kernel.ld.in (linker template)
  cmake/AddGpuKernel.cmake       # add_gpu_kernel() helper: C/C++ kernel -> ELF
  examples/                      # Worked C kernels (gemv, matmul_shared, gemv_ragged, fused_linear_activation,
                                 #   softmax_row, embedding_gather, layernorm_lite, mlp_forward, layernorm_full,
                                 #   softmax_causal, attention_head, attn_ctx_epilog, requant_epilog,
                                 #   resid_add16, gemv_scalar, attention_decode) -- the PRIMARY
                                 #   benchmark kernels
/tests/                        # Backend-agnostic test suites
  common/                        # Shared kernel .S assets (tensor_isa_macros.inc), host weight-tile
                                 #   packer (weight_tile_packer.h), host multi-launch sequencer
                                 #   (launch_sequencer.h), the elementwise runtime-row-count packed-arg
                                 #   helpers (elementwise_row_args.h), single-copy GPT-2 stage-golden math
                                 #   (gpt2_stage_goldens.h — LN row / int32 matmul / requant PLAIN+GELU /
                                 #   decode-row attention / attention ctx epilog (RECIP_NORM + per-column
                                 #   requant, the single copy attention_head_reference itself calls) /
                                 #   resid-add16 / single-head attention (with an optional AttentionHeadTrace
                                 #   capturing S / P / den / C2 for the decomposed-attention A/B); consumed by
                                 #   the Phase-2/3 unit
                                 #   benches AND the Phase-4 synthetic prefill golden) + SFU fixtures
                                 #   (sfu_bringup_image.bin, sfu_gpt2_image.bin [fid 5 == gelu_tanh, for the
                                 #   fc1 GELU stage], sfu_golden_vectors.bin — generated by tools/sfu_tablegen.py)
                                 #   + gpt2_long_prompt.txt (the committed long-prompt text the
                                 #   arbitrary-length prefill and long-generation gates tokenize)
  divergence_pass/               # Instrumentation-pass fixtures + expected snapshots (consumed by tools/test_divergence_pass.py)
  spill_interleave_pass/         # Spill-interleave-pass fixtures + expected snapshots (consumed by tools/test_spill_interleave_pass.py)
  riscv-isa/                     # Official RISC-V ISA compliance tests
  synthetic/                     # Targeted spec-edge kernels
  gemv_cc/  matmul_shared_cc/    # C (kernel_cc) PRIMARY benches (paired .S dirs are reference baselines).
                                 #   matmul_shared_cc also holds matmul_fused_params.h (the MM_FUSE fused-
                                 #   epilog contract), the MM_MT16 16-row-sub-tile variant ELF + CTests
                                 #   (project-plans/keenly-fusing-swift.md), the MM_SIMT_STAGE
                                 #   SIMT-staging A/B variant (copy-engine oracle,
                                 #   project-plans/swiftly-ferrying-osprey.md), the MM_SHADOW_EPILOG
                                 #   same-warp overlap variants (default-off, pause-point record,
                                 #   project-plans/deftly-shadowing-egret.md), and the MM_WARP_SPEC
                                 #   steering-warp/epilog-fleet variant (bench --wspec,
                                 #   project-plans/solely-steering-stork.md)
  fused_linear_activation_cc/    # C (kernel_cc) fused linear+SiLU primary bench
  softmax_row_cc/  embedding_gather_cc/  layernorm_lite_cc/   # C (kernel_cc) primary benches
  gemv_ragged_cc/                # C (kernel_cc) ragged-row gemv: warp-divergence demonstration bench
  softmax_cc/  rmsnorm_cc/       # C (kernel_cc) SFU demonstration benches (EXP2NEG + in-kernel RECIP_NORM; RSQRT)
  mlp_forward_cc/                # C (kernel_cc) end-to-end MLP-forward inference bench: gather -> linear+SiLU ->
                                 #   linear -> RMSNorm -> logits chained in one launch (first end-to-end inference bench)
                                 #   (superseded as the flagship by gpt2_prefill_cc below)
  layernorm_full_cc/             # C (kernel_cc) mean-subtracted LayerNorm (per-channel gamma/beta fold, int16 in /
                                 #   int8 out): the first kernel to compute real GPT-2 math -- synthetic bit-exact
                                 #   bench + opt-in --real mode (layer-0 ln1 on real weights vs Phase-0 golden;
                                 #   project-plans/precious-tumbling-melody.md Phase 2a)
  softmax_causal_cc/             # C (kernel_cc) in-kernel CAUSAL softmax epilog for GPT-2 attention (Phase 2b):
                                 #   int32 [t_len][t_pad_n] scores -> max-scaled int8 P (masked AND padded entries
                                 #   0) + int32 row denominators; runtime row-max + sum SMEM+BARRIER trees,
                                 #   branchless causal mask. Row count (arg5) and row STRIDE (arg4 high bits,
                                 #   SC_ARG4) are independent runtime args, so the padded score columns the
                                 #   decomposed-attention path produces are masked by the existing causal
                                 #   predicate. Synthetic-only (real validation is end-to-end via attention)
  attn_ctx_epilog_cc/            # C (kernel_cc) attention context epilog as a STANDALONE elementwise launch
                                 #   (attention_head phase 7b reading its int32 P.V accumulator C from DRAM:
                                 #   per-row RECIP_NORM + per-column requant -> int8 ctx). The ONE new kernel of
                                 #   the DECOMPOSED prefill-attention path (project-plans/firmly-braiding-finch.md
                                 #   Phase 3). Synthetic CI bench element-exact vs the single-copy stage golden
  attention_head_cc/             # C (kernel_cc) single-head causal attention (Phase 2c): int8 Q/K/V from DRAM ->
                                 #   int8 context, chaining computed-operand K^T staging, Q.K^T, inline 2b softmax,
                                 #   P.V, and the RECIP_NORM + per-column requant epilog in one launch. Bit-exact vs
                                 #   `_attention_fixed` (synthetic CI + --real: all 12 layer-0 heads vs Phase-0
                                 #   golden). Carries the pause-point-#1 K-transpose-repack measurement AND
                                 #   the --decomposed A/B gate: the same head run as the four-launch decomposed
                                 #   chain (S / softmax / P.V / attn_ctx_epilog), verified PER STAGE (S, P plus
                                 #   the padded-column-zero invariant, den, C2, ctx) against the reference the
                                 #   fused kernel is gated against -- synthetic + all 12 real layer-0 heads
  gpt2_prefill_cc/               # GPT-2 prefill (project-plans/precious-tumbling-melody.md). Phase-1 plumbing
                                 #   (512 MiB memory map gpt2_layout.h, host multi-launch sequencer, artifact
                                 #   loading; producer->consumer smoke) AND the Phase-4 FLAGSHIP DELIVERABLE
                                 #   gpt2_prefill_cc_bench: full 12-layer GPT-2 124M prefill (embedding gather ->
                                 #   12 blocks -> ln_f -> 50304-wide lm_head) producing last-token logits BIT-EXACT
                                 #   to the Phase-0 model (argmax 262 ' the'). Real mode (opt-in, skips w/o weights)
                                 #   + always-run synthetic-small end-to-end CI regression (2 layers, d_model 128).
                                 #   Per-layer constants via gpt2_layer_consts.h (h0..h11 manifest X-macro table);
                                 #   layout gpt2_prefill_layout.h. The chain infra (do_launch/run_block with a
                                 #   post-qkv hook) and the synth fixture generators are factored into shared
                                 #   headers gpt2_prefill_chain.h / gpt2_prefill_synth.h, consumed by this bench
                                 #   AND gpt2_decode_cc. ALSO hosts the DECOMPOSED prefill-attention arm
                                 #   (project-plans/firmly-braiding-finch.md Phase 3): gpt2_attn_decomposed.h
                                 #   runs one head as four DRAM-staged launches (host K^T -> S=Q.Kt via
                                 #   matmul_shared -> softmax_causal at runtime T with a padded row stride ->
                                 #   C2=P.V via a 2-warp data-parallel matmul_shared -> attn_ctx_epilog), and
                                 #   the shape-aware arm select (use_decomposed_attn) keeps the fused
                                 #   attention_head at T==64 while every other length decomposes;
                                 #   --decomposed-attn forces the decomposed arm at 64 as the A/B gate.
                                 #   ARBITRARY PROMPT LENGTH (finch Phase 4): --prompt-file=<int32 ids.bin>
                                 #   [--prompt-len=L] runs real prefill at any T in [1,1024] (the wpe extent
                                 #   kMaxSeqLen) and --seq-len=T does the same for the synth chain; the bench
                                 #   computes T_padM (64-granular matmul M) / T_padN (128-granular score
                                 #   columns), builds the runtime PrefillLayout from them and checks it against
                                 #   the fixed 512 MiB map (layout_fits; lm_c is sized for the length-independent
                                 #   kLmRows lm_head window, which is what keeps T=1024 inside the budget).
                                 #   BlockDims carries both T (elementwise rows) and t_pad_m (matmul M).
                                 #   Non-64 lengths have no committed goldens, so they are gated against the
                                 #   Phase-0 model via --ref-logits/--expect-first, driven by
                                 #   tools/gpt2_prefill_ref.py (CTests gpt2_prefill_real_ref_t200/_t288);
                                 #   always-run synth CI at T=160 and T=40 (gpt2_prefill_cc_synth_t160/_w4/_t40)
  requant_epilog_cc/             # C (kernel_cc) int32->int8 projection requant epilog (Phase 3): PLAIN
                                 #   (matmul_static+sat8; qkv/proj/fc2) + GELU (fc1 pre-GELU-Q4.11 requant,
                                 #   |x|>=16 passthrough vs gpu_gelu, post-GELU requant) modes. Synthetic CI
                                 #   bench (both modes) bit-exact vs a C++ golden (sfu_evaluate for GELU)
  resid_add16_cc/                # C (kernel_cc) int16 static residual carry add (Phase 3, V3 static16): two
                                 #   rescales shifted separately, summed in int32, sat16. Synthetic CI bench
  gpt2_block_cc/                 # GPT-2 block-0 END-TO-END bench (Phase 3): one full transformer block (real
                                 #   layer-0 weights) chained as 20+ fine-grained host launches via the launch
                                 #   sequencer (ln1 -> qkv+requant -> attn x12 -> proj+requant -> resid1 -> ln2 ->
                                 #   fc1+GELU -> fc2+requant -> resid2), every stage bit-exact vs its Phase-0
                                 #   golden. Reuses layernorm_full/attention_head/matmul_shared/requant_epilog/
                                 #   resid_add16 ELFs. REAL-ONLY (skips without weights); the Phase-3 perf snapshot
  gpt2_decode_cc/                # GPT-2 autoregressive decode (project-plans/quietly-caching-heron.md). Phase-1
                                 #   plumbing: pinned KV-cache map (gpt2_decode_layout.h: per layer K then V, int8
                                 #   head-major then TILE-MAJOR [head][t_tile][d_tile][16t][16d] under the spec 2.2
                                 #   XOR row swizzle at 0x18000000, append = four 16-B chunks at stride 256/head;
                                 #   firmly-braiding-finch P2 -- a head's 16x64 K/V block is four CONTIGUOUS 256-B
                                 #   TMMA tiles, i.e. one flat copy-engine descriptor) + host
                                 #   decode-loop harness. Runs the shared prefill chain with a post-qkv hook to
                                 #   harvest prompt K/V into the cache; all three benches resolve their prefill
                                 #   matmuls through the shared matmul_elfs() arm selection (gpt2_prefill_chain.h)
                                 #   + the narrow-M MT16 lm_head override, so the harness prefill IS the flagship
                                 #   configuration (measured cycle-identical: 43.76M) (real mode: bit-exact vs blkL_qkv goldens,
                                 #   all 12 layers; synth: vs the C++ stage golden + a stubbed 32-step loop
                                 #   skeleton verifying append/feedback bookkeeping). Phase 2: also hosts
                                 #   gemv_scalar_cc_bench (M=1 projection-path CI + the opt-in --measure
                                 #   five-shape matmul_shared-M64-vs-gemv_scalar comparison; matmul_shared won).
                                 #   Phase 3: gpt2_decode_step_cc_bench (real-only) runs prefill + ONE decode
                                 #   step (run_decode_step in gpt2_decode_step.h: embedding -> 12x[ln1 -> qkv
                                 #   -> requant(1 row) -> KV append -> attention_decode -> proj -> resid ->
                                 #   ln2 -> fc1+GELU -> fc2 -> resid] -> ln_f -> lm_head; projections+lm_head
                                 #   on the MM_MT16 build, 4-warp M-pad-16 launches, classic-M64 fallback
                                 #   below 4 warps), all 111 stage gates
                                 #   bit-exact vs the decode/ step-0 goldens, argmax 262 -> 614 == golden trace.
                                 #   Phase 4 (THE deliverable): gpt2_decode_gen_cc_bench loops run_decode_step for
                                 #   N-token greedy GENERATION -- prefill argmax g[0], then N-1 decode steps feeding
                                 #   g[k-1]@t=64+k-1 -> g[k]. Real mode (--real --steps N, default 32, SKIP 77)
                                 #   reproduces the tools/gpt2_model.py fixed free-running trace exactly (262 614
                                 #   286 262 ...), every step's int32 logits row bit-exact vs decode_logits_i32.bin;
                                 #   always-run synth mode (2 layers, d_model 128) runs the SAME step machinery WITH
                                 #   embedding feedback (synth wte/wpe) vs a C++ golden -- including the DEEP
                                 #   variant gpt2_decode_gen_synth_deep (--steps 40 --t-max 144, T_cur -> 103),
                                 #   the only always-run gate driving the full decode CHAIN past the former
                                 #   depth-96 ceiling (finch P5). No row-count ELF
                                 #   variants: the elementwise row count is a launch argument. Registered in
                                 #   run_workload_benchmarks.sh (synth). Post-MT16 real (measured, one step +
                                 #   4-step gen): 10.11M cycles/decode-token fixed (~14.8 tok/s at 150 MHz;
                                 #   was 33.63M pre-MT16, 3.3×) / 15.05M dramsim3 (~10.0 tok/s — near the
                                 #   ~124 MB/token weight-streaming wall); 32-token projection ~369M cycles
                                 #   fixed. Step split matmul 83.7% -- the M-pad pause point CLEARED in
                                 #   software; past the wall = batched streams or faster DRAM.
                                 #   BATCHED LOCKSTEP DECODE (project-plans/widely-weaving-wren.md):
                                 #   gpt2_decode_batch.h holds run_decode_step_batched (B streams per
                                 #   step, rows 0..B-1 of the already-M-padded staging buffers, one
                                 #   stream-major KV copy each, B sequential attention_decode launches,
                                 #   shared attn/rq param blocks) plus the shared DecodeBufs/DecodeModel/
                                 #   append_kv_row descriptors; gpt2_decode_step.h is now its B=1 adapter
                                 #   so the two cannot drift. gpt2_decode_prefill.h factors the real
                                 #   prefill (weight prep / embed / 12 blocks + K/V harvest into a given
                                 #   stream base / ln_f + narrow-M lm_head) shared by all three real
                                 #   decode benches. gpt2_decode_batch_cc_bench (--batch B, --steps N,
                                 #   --prefill-each, --json) runs three gates: real A (CTest
                                 #   gpt2_decode_batch_real_a, --batch 16) every stream's per-step logits
                                 #   row bit-exact vs decode_logits_i32.bin over all 50257 true-vocab
                                 #   columns; real B (gpt2_decode_batch_real_b, --batch 2) stream 1 =
                                 #   study prompt rotated by 32, gated stream-vs-solo (batch-1 re-run
                                 #   from an independent post-prefill KV copy) with a stream0 != stream1
                                 #   positive control; and the always-run synth CI (gpt2_decode_batch_synth
                                 #   / _b4 / _w2, distinct prompts per stream) gating every stream against
                                 #   the C++ golden AND its own batch-1 re-run, plus the B<tile pad-row
                                 #   invariant. Prefill is MEMOIZED BY PROMPT (identical prompts prefill
                                 #   once, then a host byte copy of the KV region; --prefill-each forces
                                 #   genuine per-stream prefills and cross-checks the replication).
                                 #   The memo path has its own always-run synth gates via --dup-prompts
                                 #   (stream s takes prompt s%2, so two streams share a group):
                                 #   gpt2_decode_batch_synth_memo (--prefill-each: independently
                                 #   prefilled same-prompt caches must be BYTE-IDENTICAL) and
                                 #   _memo_replicate (memoized: replicated streams still golden-exact).
                                 #   gpt2_decode_synth.h holds the ONE synthetic-small decode fixture
                                 #   (seeded weight/constant/embedding images + host mirrors,
                                 #   build_synth_fixture / make_layers / synth_prompt) and the ONE host
                                 #   golden trace (synth_golden_trace: prefill row + N decode steps),
                                 #   shared by all three decode benches' synth modes so their goldens
                                 #   cannot drift.
                                 #   ARBITRARY-PROMPT DEMO / LONG-RUN GATE: gpt2_generate_cc_bench
                                 #   (real-only, no new kernels) takes a file of int32 token ids instead
                                 #   of the committed study prompt. A prompt of L <= 64 is padded to the
                                 #   fused-attention prefill tile T=64 (--pad-id) and its logits read at
                                 #   row L-1 — exact, not approximate: attention is causal and every other
                                 #   stage is per-row (run_head in gpt2_decode_prefill.h takes the row);
                                 #   L > 64 prefills at T=L exactly on the DECOMPOSED attention arm
                                 #   (finch P5). KV depth is runtime, pad16(max(prefill T, L+steps-1)).
                                 #   Limits are BUDGETS, not kernel shapes: 1..1024 prompt tokens (wpe
                                 #   extent) with the prefill scratch below GPT2_KV_BASE, and the cache +
                                 #   score/P scratch fitting above it (gpt2_kv_budget_fits) — violations
                                 #   fail loudly with the numbers. Optional reference gates
                                 #   --ref-ids-file / --ref-logits-trace turn the demo into a test.
                                 #   Gates: gpt2_generate_real_study (study_tokens.bin,
                                 #   --expect-first=262 == the known argmax), gpt2_generate_real_short
                                 #   (the short-prompt pad path, ids gated vs tools/gpt2_model.py gen-ref
                                 #   via tools/gpt2_generate.py --verify), and gpt2_generate_real_long
                                 #   (finch P5's deliverable gate: prompt 200 + 100 greedy steps at KV
                                 #   depth 304, ids AND every step's int32 logits row bit-exact vs
                                 #   gen-ref; ~1.2B simulated cycles, RUN_SERIAL, 6 h timeout)
  attention_decode_cc/           # C (kernel_cc) variable-T single-row decode attention (decode Phase 2): one
                                 #   launch = one layer's all heads for the single new token, q.K dots over
                                 #   T_cur cached keys from the pinned KV cache, 2b softmax (no causal mask),
                                 #   P.V, RECIP_NORM + per-column requant. RUNTIME KV DEPTH since finch P5:
                                 #   the per-head tile-run stride is a params word and the per-warp score/P
                                 #   rows live in DRAM scratch (SMEM keeps only the 32-word reduction row),
                                 #   so T_cur reaches the wpe extent 1024. Synthetic CI bench bit-exact vs
                                 #   gpt2_golden::attention_decode_row_reference (T_cur 1/33/65/96/512/1024,
                                 #   each point sizing its own cache, real+synth head counts, multiple warp
                                 #   counts). Also builds the AD_BATCHED arm
                                 #   (project-plans/widely-weaving-wren.md Phase 2): one launch = one layer x
                                 #   all heads x all B lockstep decode streams over a FLATTENED (head, stream)
                                 #   work space, B + per-stream strides as runtime params words (one ELF per
                                 #   head count serves every B); same bench sweeps it at n_stream 1/2/3.
                                 #   AND the AD_TENSOR arm (firmly-braiding-finch "P6 revision"): same unit of
                                 #   work and same flattened sweep, both matmuls on TMMA in M-PADDED
                                 #   per-(head, stream) form -- S = q.Kt streamed from the KV cache's Kt MIRROR
                                 #   block, ctx = p.V from native V; one reusable 16-row TMEM accumulator per
                                 #   warp + a two-pass-over-t structure keep SMEM/TMEM flat in T (3,712 B and
                                 #   48 rows per warp). Gated over T_cur {1,33,65,96,103,512,1024} x warp
                                 #   counts x B {1,2,4,8,16} with DISTINCT per-stream caches (228 bit-exact
                                 #   points, runtime divergence 0). P7 made it the DEFAULT for the
                                 #   batched path (no crossover: 1.26x at T_cur 1 through 4.66x at
                                 #   T_cur 512, at every warp count and both B=1/B=16);
                                 #   --no-tensor-attn is the permanent scalar-oracle flag
  test_signal_diagram.py         # CTest-registered snapshot test for the AST signal-flow extractor
/tools/                        # Developer tooling
  bench_compare.py               # A/B benchmark comparison and history tracking
  divergence_pass.py             # Warp-divergence asm instrumentation: CFG/IPDOM SETRPC/JOIN insertion,
                                 #   uniform-branch taint pruning, static depth/span checks (runs inside add_gpu_kernel)
  test_divergence_pass.py        # Snapshot/verifier harness for the pass (CTest: divergence_pass)
  spill_interleave_pass.py       # Spill-interleave asm pass: rewrites off(sp) spills to tp-relative interleaved
                                 #   arena (coalesces uniform spills to one line); all-or-nothing bail + static
                                 #   stack-depth check (runs inside add_gpu_kernel, before divergence_pass)
  test_spill_interleave_pass.py  # Snapshot/bail/depth harness for the pass (CTest: spill_interleave_pass)
  lint_timing_naming.py          # Cross-stage accessor-naming lint (CTest: timing_naming_lint)
  pipeline_order.py              # Canonical module/pipeline ordering shared by lint and renderer
  render_signal_diagram.py       # Architecture poster renderer: emits DOT/Mermaid/draw.io/SVG/PNG
  diagram_types.py               # Module/Edge dataclasses shared by extractors and renderer
  diagram_extract_ast.py         # libclang-driven extractor (the default `--source=ast`)
  diagram_extract_md.py          # Markdown-driven extractor (cross-check via `--source=markdown`)
  sfu_tablegen.py                # SFU accuracy model + table/descriptor image + golden-vector generator
                                 #   (report / real / emit / vectors); the model IS the production tablegen
  gpt2_model.py                  # GPT-2 124M Phase-0 tool (numpy-only): safetensors loader, BPE tokenizer,
                                 #   float reference + kernel-faithful V3 fixed-point forward (SmoothQuant fold,
                                 #   int16 residual carry, SFU nonlinearities from sfu_tablegen). Subcommands:
                                 #   tokenize / float / check / quant (accuracy study) / selftest (CTest:
                                 #   gpt2_model_selftest) / emit (int8 weight blobs + gpt2_manifest.h/.bin +
                                 #   integer goldens) / verify-artifacts (round-trip gate) / decode (greedy
                                 #   autoregressive decode golden traces + step-0 stage goldens for
                                 #   project-plans/quietly-caching-heron.md) / prompt (text -> int32 id
                                 #   .bin) / detokenize (ids -> text) / gen-ref (fixed-point free-running
                                 #   greedy trace for an ARBITRARY prompt, from artifacts alone — the
                                 #   reference tools/gpt2_generate.py --verify gates against; --ids-file
                                 #   takes the prompt as raw int32 ids, --logits-out writes the prompt's
                                 #   int32 last-token logits row (the arbitrary-length prefill gate) and
                                 #   --logits-trace-out writes EVERY step's row as [steps][vocab_true]
                                 #   int32 (the long free-running generation gate)).
                                 #   Needs models/gpt2/
  gpt2_prefill_ref.py            # Arbitrary-length PREFILL gate driver: text -> ids (truncated to an
                                 #   exact --prompt-len) -> gpt2_model.py gen-ref --ids-file --logits-out
                                 #   (int32 last-token logits row + argmax) -> gpt2_prefill_cc_bench --real
                                 #   --prompt-file --ref-logits --expect-first, required bit-exact
  gpt2_generate.py               # Text-in / text-out demo driver for the arbitrary-prompt bench:
                                 #   tokenize -> gpt2_generate_cc_bench -> detokenize, printing the
                                 #   completion + prefill/decode cycle split (--text/--text-file,
                                 #   --prompt-len, --steps, --num-warps, --memory-backend, --json,
                                 #   --verify = ids vs gen-ref, --verify-logits = ids + every step's
                                 #   int32 logits row vs gen-ref --logits-trace-out)
  sfu_capture.py                 # One-time host-side capture of real-LLM special-function inputs
                                 #   (torch/MPS; deps in capture-requirements.txt; output replayed by sfu_tablegen)
  capture-requirements.txt       # Python deps for sfu_capture.py only (replay stays numpy-only)
  tensor_layout_check.py         # Tensor operand SMEM layout checker: validates the shipping Phase-C
                                 #   grouped-region + intra-tile-XOR-swizzle layout (spec 2.2) — full-line
                                 #   staging degree 1, ragged tail degree 2, C1 alignment, conflict-free
                                 #   fills, per-tile bijection (CTest: tensor_layout_check; the pre-swizzle
                                 #   layout's measured degree-8 staging is the model-drift negative control)
  matmul_shape_sweep.py          # Matmul shape-sweep benchmark helper
  roofline_matmul.py             # Roofline plot generator for the matmul benchmark
  requirements.txt               # Python deps for the AST extractor/lint (libclang>=18)
/rtl/                          # Synthesizable SystemVerilog implementation of the SM. Governed by
                               #   rtl/CLAUDE.md (rtl/AGENTS.md symlinks it): primitive-wrapper discipline
                               #   (rtl/prim/ is the only home for device primitives / RAM / DSP
                               #   inference), Verilator-clean synthesizable subset, two-tier validation
                               #   (per-commit Verilator gates; asynchronous Quartus fit/STA on the remote
                               #   synthesis worker), SYNTH-PENDING logging, and the RTL doc-trigger
                               #   additions. Style: resources/rtl_coding_standard.md. Units landed:
                               #   the tensor-core systolic array datapath (core/tensor_array.sv +
                               #   tensor_pe + tensor_pkg, standard column-flow dataflow with the
                               #   fit-proven 3-stage MAC pipeline mainline — entry->commit 35, tile
                               #   completion S+51, 150 MHz CLOSED at 112/112 DSP) over the
                               #   prim/prim_mult8_s_p2 DSP wrapper, and the TMEM unit
                               #   (core/tensor_mem.sv: 2 row-parity slices x 32 columns of
                               #   prim/prim_ram_sdp — the tree's first storage wrapper, handbook-
                               #   sourced artifact-4 semantics, fit-confirmed 1 M10K standalone —
                               #   with the depth-3 accumulate RMW datapath, TMEMRD lose-arbitration,
                               #   clamp + zero sweep; completion S+54; fit-confirmed 52 M10K in
                               #   context / 0 DSP / +0.534 ns, the fitter packing same-control
                               #   slices below the 64-block geometry estimate). common/pipe_delay
                               #   shared. Per-unit .f file lists; CMake registers rtl_lint_* /
                               #   rtl_yosys_smoke_* / rtl_tb_* CTests in BOTH --x-assign 0 and
                               #   unique builds with bound SVA from rtl/formal/ (tensor_array TB:
                               #   execute_tmma_tile oracle; tensor_mem TB: FunctionalTensorMemory
                               #   semantics; plus an array+TMEM cluster TB proving the S+54 wiring
                               #   and the gate-obeying-TMEMRD-never-stalls invariant)
/resources/
  gpu_architectural_spec.md      # Full architectural spec (the source of truth)
  RISCV_CARD.md                  # RISC-V ISA reference card
  perf_sim_arch.md               # Documentation for the simulator and runner
  fpga_resource_budget.md        # M10K block + DSP audit for the DE-10 Nano Cyclone V SE 5CSEBA6
  trace_and_perf_counters.md     # Trace generation and performance-counter reference
  cpp_coding_standard.md         # C++ style and conventions for the simulator
  timing_discipline.md           # Cross-stage signaling discipline for the timing model
  onboarding.md                  # New-contributor onboarding guide
  refactor_workflow.md           # Phased checklist for behavior-preserving refactors
  kernel_cc_programming_model.md # Writing kernels in CUDA-flavored C/C++ (the kernel_cc frontend)
  perfetto_trace_queries.sql     # Saved Perfetto SQL queries for structured traces
/project-plans/                # Phase/refactor plan docs (written by the refactor workflow)
/spreadsheet/                  # GPU.xlsx design spreadsheet
```

Build from the project root: `cmake -B build && cmake --build build -j8`

## Design Principles

1. **Parameterize everything** — warp count, pipeline depths, cache size, execution unit widths are all top-level parameters.
2. **Decouple with FIFOs/buffers** — no single slow stage blocks the pipeline.
3. **Uniform interfaces** — all execution units use valid-in/valid-out with warp tags.
4. **Hide latency via warp switching** — multiple resident warps cover memory and long-latency operation delays.
5. **FPGA-friendly** — DSP slices for multiply, BRAMs for storage, no associative matching or multi-ported structures.
6. **Synchronous pipeline discipline.** Every cross-stage signal in the timing model is either REGISTERED forward (consumer reads producer's `current_*` next cycle, +1 cycle of pipeline depth) or COMBINATIONAL backward (producer asserts mid-cycle, consumer reads same cycle). When designing any new cross-stage edge, sketch both the forward data wire and the backward stall/control wire before writing code. If a proposed design has only a forward edge with a registered "response" or "accept" slot, you've reached for a state machine where a ready/stall wire is the canonical hardware answer. The evaluate sweep runs back-to-front so backward producers run before their consumers. See [/resources/timing_discipline.md](/resources/timing_discipline.md).

## Target Workload

Quantized LLM inference: INT8 weights × INT8 activations with INT32 accumulation for matrix operations, ROM lookup tables with software interpolation for nonlinear functions (softmax, GELU, SiLU, layer norm). Realistic demo targets are 100M–300M parameter models.

---

## Agent Definitions

Agent prompts live in `.claude/agents/`. Each agent has a focused responsibility and strict boundaries on what it may and may not do.

| Agent | File | Responsibility |
|-------|------|---------------|
| **Implementation** | [`.claude/agents/implement.md`](.claude/agents/implement.md) | Writes code and updates the architectural spec. Does not test or benchmark. |
| **Validation** | [`.claude/agents/validate.md`](.claude/agents/validate.md) | Builds, runs regression suite, runs benchmarks, runs A/B benchmark comparisons. For `/rtl/` changes, runs both RTL validation tiers (synchronous Verilator gates; submit-and-poll Quartus fit/STA). Reports structured results. Does not modify code. |
| **Test Authoring** | [`.claude/agents/test-author.md`](.claude/agents/test-author.md) | Writes targeted Catch2 tests — and, for `/rtl/` changes, module testbenches and SVA properties — adversarially against the spec. Does not modify implementation code. |
| **Consolidation Review** | [`.claude/agents/consolidation-reviewer.md`](.claude/agents/consolidation-reviewer.md) | Reads recent diffs over a git range and reports duplication, dead code, and accumulated cruft. Does not modify code. Used before final commits in both workflows. |
| **Documentation Auditor** | [`.claude/agents/doc-auditor.md`](.claude/agents/doc-auditor.md) | Audits one doc section against the current code and reports severity-tagged misalignments. Read-only — returns findings, writes nothing. Dispatched by the `doc-alignment-audit` skill. |

## Orchestration Model

**Default: single-agent.** Handle user requests directly in the main conversation. Do not dispatch sub-agents unless the user explicitly asks for the multi-agent workflow (e.g., "use the multi-agent workflow", "run this through the orchestrator", "use implement/validate/test-author").

When the user invokes the multi-agent workflow, follow the `multi-agent-workflow` skill (`.claude/skills/multi-agent-workflow/SKILL.md`). It defines the implementation → validation → test-author sequence, the regression hard gate, the adversarial fix loop, decision criteria, and commit integration rules.

For **behavior-preserving multi-phase refactors** (regression-as-contract, no new behavior to test-author against), follow the lighter checklist in [`/resources/refactor_workflow.md`](/resources/refactor_workflow.md) instead. It skips the test-author / fix-loop machinery and makes consolidation review a first-class phase.

For **auditing documentation alignment** — checking the docs against the current code, either comprehensively or scoped to what changed since a git ref — follow the `doc-alignment-audit` skill (`.claude/skills/doc-alignment-audit/SKILL.md`). Like the multi-agent workflow it dispatches sub-agents (read-only `doc-auditor` instances), so invoke it only when the user asks to audit / validate / check doc alignment or to re-check docs after a code update. It reports findings into `audit_findings/`; it does not edit docs — resolutions are a separate, user-approved pass under the Documentation Sync rules.

The rules below (documentation verification, commit ownership, doc sync) apply in **both** single-agent and multi-agent modes.

### Orchestrator Responsibilities (always apply)

**Documentation verification before every commit:**
Before committing any changeset, verify every doc the **trigger table** (§ Documentation Sync) requires for the changes in the diff. This is a hard gate.

If a sub-agent reports that no spec update was needed, verify this against the trigger table before accepting it — the sub-agent may have missed a documentation obligation.

**Git commit ownership:**
- The orchestrator creates all commits. Sub-agents do not commit.
- Bundle the implementation, spec updates, and tests together in one atomic commit — docs ship in the same commit as the code that motivated them.
- After a session with major changes, ensure a commit with a clear message describing the changes exists.

**AGENTS.md ownership:**
The orchestrator owns `AGENTS.md`. Update it when:
- An agent's responsibilities or constraints change.
- A new workflow phase or decision rule is added.
- A new documentation artifact is added to the project (add it to Key References).
- The project directory structure changes (update the Project Structure map).

---

## Documentation Sync

**Documentation must always reflect the current state of the codebase. A stale document is a bug.**

This rule applies in every context — multi-agent workflow, direct implementation, and any ad-hoc change regardless of scope. If code changes, the relevant documents change in the same commit.

### Document registry

| Document | What it describes | Owner |
|----------|------------------|-------|
| `resources/gpu_architectural_spec.md` | Authoritative architecture: ISA, pipeline, memory, interfaces, all design decisions | Implementation agent (writes); orchestrator (verifies) |
| `resources/perf_sim_arch.md` | Every source file in the simulator and runner: purpose, key types, relationships | Implementation agent (writes); orchestrator (verifies) |
| `resources/trace_and_perf_counters.md` | Operator/tooling reference for `--trace`, `--trace-file`, the Chrome/Perfetto schema, and the `Stats` counter catalog | Implementation agent (writes); orchestrator (verifies) |
| `resources/onboarding.md` | Repository layout, key concepts, build/test/run instructions for new contributors | Orchestrator |
| `resources/refactor_workflow.md` | Phased checklist for behavior-preserving multi-step refactors | Orchestrator |
| `resources/kernel_cc_programming_model.md` | Writing kernels in CUDA-flavored C/C++ (the kernel_cc frontend): intrinsics, residual uniformity contract, ABI, `add_gpu_kernel()`, performance levers | Implementation agent (writes); orchestrator (verifies) |
| `README.md` | Quick-start reference: features, layout, build, run, test, benchmark instructions | Orchestrator |
| `AGENTS.md` | Project context, agent definitions, orchestration workflow, documentation rules | Orchestrator |
| `UNTESTED.md` | Changes that passed regression but lack targeted test coverage | Orchestrator |

### Trigger table — what to update and when

| Change type | Required doc updates |
|-------------|---------------------|
| New or changed architectural behavior (pipeline, ISA, memory, interfaces) | `gpu_architectural_spec.md` (in-place edit, not a changelog entry) |
| Source file added, removed, or renamed | `perf_sim_arch.md` |
| Source file with significantly changed responsibilities | `perf_sim_arch.md` |
| New/changed trace event, counter track, `WarpTraceState`/`WarpRestReason`, CLI trace flag, or `Stats` field | `trace_and_perf_counters.md` |
| New top-level directory or major restructuring of the repo | `AGENTS.md` Project Structure, `README.md` Repository Layout, `resources/onboarding.md` Repository Layout |
| New feature or capability visible to users (new CLI flags, new execution mode, new benchmark) | `README.md`, `resources/onboarding.md` if it affects workflow |
| New documentation artifact created | `AGENTS.md` Key References |
| Any change under `/rtl/` | The RTL trigger additions in `/rtl/CLAUDE.md` apply **in addition to** this table (spec for architectural behavior, `fpga_resource_budget.md` for `rtl/prim/` wrapper changes, `SYNTH-PENDING` entries in `UNTESTED.md` for changes awaiting a Quartus fit) |
| Agent prompt or workflow rule changed | `AGENTS.md` |
| New cross-stage accessor in the timing model | Lint passes (`tools/lint_timing_naming.py`, enforced via CTest target `timing_naming_lint`); signal diagram snapshot remains green (`signal_diagram_ast_snapshot`) |
| Change kept without targeted tests | Add entry to `UNTESTED.md` |
| Targeted tests committed for a logged change | Remove entry from `UNTESTED.md` |

### Direct implementation (no multi-agent workflow)

When making changes directly (outside the multi-agent workflow) — bug fixes, config changes, doc corrections, tooling changes, refactors — the same documentation obligations apply. The orchestrator is solely responsible for all updates since there is no implementation sub-agent.

**Before starting any direct change:**
- Read the relevant spec sections and source files first, and base changes on what they say.
- Identify which documents will need updating based on the trigger table above.

**Before committing a direct change:**
- Verify the build: `cmake -B build && cmake --build build -j8`.
- Walk the trigger table and confirm every applicable document has been updated.
- For macro structural changes (new directories, new major components, removed subsystems), explicitly check `README.md` and `resources/onboarding.md` — these are the most commonly forgotten.

---

## General Instructions

These apply to all agents and the orchestrator:

- **C (kernel_cc) is the target language for benchmark kernels.** Write new benchmarks and kernel changes in kernel_cc, not hand-written assembly. Poor compilation results (spills, code-size overflows, allocator misbehavior) are problems to be solved — in the toolchain passes, build flags, or source-level discipline per `resources/kernel_cc_programming_model.md` — never a reason to fall back to hand-rolled `.S`. The existing `.S` kernels remain as performance references / A-B parity canaries only; diagnose C-vs-`.S` gaps (spill counts, `unique_lines_histogram`, instruction ratios) and escalate compilation weaknesses as their own work items.
- When user instructions are ambiguous, surface the options under consideration and ask for clarification rather than silently picking one.
- Consult the documentation and implementation files before relying on any interface.
- When creating a new documentation artifact, use Markdown, place it in `./resources`, and add a pointer to the Key References section of `AGENTS.md`.
- Strictly adhere to the architectural spec. Ask before making assumptions or deviations.
- Strictly adhere to the coding standard documentation (`/resources/cpp_coding_standard.md`). Cross-stage accessors in the timing model follow the prefix / postfix / polarity rules documented in `/resources/cpp_coding_standard.md` § Cross-stage accessor naming; the rationale and per-boundary inventory are in `/resources/timing_discipline.md`.
- When creating new sources of build artifacts, update the global `.gitignore` to exclude them from tracking.
- Use `bash ./tests/run_workload_benchmarks.sh --build-dir build` as the canonical workload benchmark entry point. Benchmark automation and validation should consume its `RESULT` and `SUMMARY` lines rather than scraping individual benchmark binaries directly. It runs benchmarks **concurrently by default** (`--jobs`, default = CPU count capped at 8; `--jobs 1` for a serial sweep) — every reported number is a simulated quantity and the output order is canonical, so a parallel sweep is byte-identical to a serial one. The test suite has the same property: prefer `cmake --build build --target check` (`ctest -j`) over bare serial `ctest`.
- Use `python3 tools/bench_compare.py --baseline <git-ref>` for A/B benchmark comparisons when evaluating architectural changes. The tool builds the baseline in a temporary worktree, runs all benchmarks, computes deltas, and stores results in a local SQLite database for trend analysis. All benchmark binaries in the suite support `--json` for structured output (C-primary entries first; the hand-written `.S` reference baselines follow). Key flags: `--bench <name>` to filter, `--threshold <pct>` to control highlighting, `--history <bench>` to view trends.
