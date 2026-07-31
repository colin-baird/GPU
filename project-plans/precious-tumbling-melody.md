# GPT-2 Prefill on the SM — Phased Plan (`precious-tumbling-melody`)

## Context

The project has reached its first end-to-end inference bench (`tests/mlp_forward_cc/`:
gather → linear+SiLU → linear → RMSNorm → logits in one launch). The natural next step —
explicitly deferred as "phase 2" in `project-plans/archived/calmly-chaining-crane.md` — is a real
transformer: **GPT-2 124M with real weights**, producing next-token logits that agree with
the actual float model.

**Agreed scope (user decisions, 2026-07-22):**
- **End deliverable:** full 12-layer GPT-2 124M prefill over a fixed prompt (T=64 tokens),
  next-token logits for the last position, compared against the real float model
  (top-1/top-k agreement). Autoregressive decode + KV cache is a planned follow-on, not
  part of this effort.
- **Sequencing:** host-driven multi-launch — a C++ host loop re-launches kernels per
  layer/stage, activations round-trip through external memory. (`FlatMemory` persists
  across `init_kernel` calls; `load_program` can swap ELFs between launches.)
- **Hardware pause rule:** the architecture is not frozen. When a phase hits a hardware
  limitation (candidates listed in § Hardware pause points), pause implementation, write
  up the options with measured perf data and FPGA-budget impact
  (`resources/fpga_resource_budget.md`), and decide with the user before proceeding.

## What exists vs. what's new

| Have (reuse) | Where |
|---|---|
| INT8 tensor-core matmul w/ SMEM staging, wait-group double-buffering | `kernel_cc/examples/matmul_shared_kernel.c`, `mlp_forward_kernel.c` |
| Layer chaining, requant-pack epilog (`sat8`, mul+shift), band partitioning | `mlp_forward_kernel.c` (`mlp_layer_body`) |
| Softmax idioms: max-subtract, ×log2e requant, `EXP2NEG`, `RECIP_NORM`, in-kernel cross-lane sum | `tests/softmax_cc/softmax_kernel.c` |
| RMS-style norm (`RSQRT` on raw ssq) | `rmsnorm_kernel.c`, `layernorm_lite_kernel.c` |
| **Validated `gpt2` SFU image preset** (GELU-tanh, TANH, EXP2NEG, RECIP, RSQRT, LOG2, RECIP_NORM) + real GPT-2 activation captures (`captures/gpt2.npz`) | `tools/sfu_tablegen.py`, `tools/sfu_capture.py` |
| Weight tile packer (B-operand transposed 256-B tiles) | `tests/common/weight_tile_packer.h` |
| Raw-blob loader into external memory | `load_data()` in `sim/src/elf_loader.cpp` |
| Accuracy groundwork: "store attention P max-scaled, not normalized"; RECIP_NORM for real softmax rows | `project-plans/archived/warmly-saturating-otter-accuracy.md` |

**New builds:** true LayerNorm (mean subtraction + per-channel γ/β), in-kernel softmax with
runtime max + causal mask, attention (runtime-computed Kᵀ/V operand staging — the
"computed-operand transpose"), residual adds with rescale, host multi-launch sequencing,
real-weight quantization + golden-generation tooling, memory-map headroom for 124 MB of
weights.

## Model constants (GPT-2 124M)

vocab 50257 (pad to 50304 cols for lm_head), d_model 768, 12 layers, 12 heads,
head_dim 64, d_ff 3072, learned positional embeddings, LayerNorm (mean + γ/β, pre-norm),
GELU (tanh approx — matches SFU `gelu_tanh`), biases on all linears (preload into TMEM via
`TMEMLD` instead of `TMEMZ`). Weights ≈ 124 MB INT8. Prefill T = 64 (4 token-tiles;
per-head 64×64 INT32 scores = 128 TMEM rows of 256 — fits without score tiling; keep T a
parameter but don't build score tiling in v1).

---

## Phase 0 — Quantization study + model prep (offline tooling; de-risks accuracy)

Goal: **prove the integer recipe reproduces float GPT-2 closely enough before writing any
kernel**, and produce the artifacts every later phase consumes.

New tool `tools/gpt2_model.py` (numpy-only, style of `sfu_tablegen.py`):
1. **Load real weights** from a local `model.safetensors` (safetensors is JSON header +
   raw tensors — parseable with numpy alone; document the download step; the file itself
   is never committed — `.gitignore` it, benches skip gracefully when absent, same pattern
   as the missing-cross-compiler skip).
2. **Float reference forward** in numpy (float32) → reference logits for the fixed prompt.
   (Optional torch/HF cross-check runs on the user's laptop later — keep it a separate
   script with its own requirements, like `sfu_capture.py`. Not a blocker.)
3. **Bit-exact fixed-point forward** simulating exactly the kernel math: INT8×INT8→INT32
   matmuls, mul+shift requant with `sat8`, LayerNorm via `RSQRT`, softmax via
   `EXP2NEG`+max-scaled P, GELU via the **same PWL datapath objects `sfu_tablegen.py`
   already implements** (import them — SFU math bit-identical to hardware by
   construction).
4. **Quantization recipe** (starting point; the study validates or amends it):
   per-channel symmetric INT8 weights (per-channel scale folds into the per-column requant
   multiplier — epilog already does per-element mul+shift, per-lane multipliers loaded
   from a 32-entry table), static per-tensor activation scales calibrated from
   `captures/gpt2.npz` + prompt activations. Known risk: GPT-2 activation outliers after
   LN. Fallback ladder if top-1 agreement is poor: per-token dynamic activation scale
   (runtime max reduction — same idiom softmax needs anyway) → INT16 for the residual
   stream (scalar-side only; tensor core stays INT8).
5. **Emit artifacts:** row-major INT8 weight blobs + scale/shift/bias manifest (a generated
   C header of constants, pattern of `mlp_forward_params.h`), tokenized fixed prompt,
   **golden intermediate activations per layer + final logits** as `.bin` files (the
   bit-exact expected values benches compare against — avoids hand-writing a 12-layer C++
   golden model; per-block benches in Phases 2–3 still use small C++ goldens per project
   convention).

**Exit:** accuracy report (top-1/top-5 next-token agreement, logit KL) meeting a bar we
set from the data (target: top-1 agreement on the fixed prompt's next token and ≥90%
top-1 agreement across all 64 positions — revisit once measured). Recipe locked.

**Findings so far (2026-07-22, `tools/gpt2_model.py` WP1+WP2):**
- Real GPT-2 124M loaded, tokenized, and reproduced in float numpy (gates: NLL
  natural 2.66 vs shuffled 7.29 nats/tok; coherent greedy generations). Note: 124M's
  greedy completion of the pangram is `","` (`" dog"` ranks 5) — known-answer gates use
  top-5 membership.
- **Static per-tensor INT8 activations fail outright** on real weights: the position-0
  attention-sink token (channel magnitudes ~2980 vs <90 elsewhere) rails the residual
  scale → 93% of the stream quantizes to zero, garbage logits. Per-token power-of-2
  dynamic scaling (row absmax → LOG2 SFU → shift-only requant) recovers held-out
  last-position argmax; 31% all-position top-1 — still short of target.
- Remaining loss is per-CHANNEL LN-γ outliers (ln_f output ~96% zeros even with
  per-token scaling) → WP2b in flight: exact γ-fold smoothing (γ/d, weights absorb d),
  per-column epilog folding, separate lm_head quant, int16-static-residual variant.
- **Kernel-viability rule established:** every tensor-core matmul operand must be INT8
  (int16 would exile that matmul to the scalar path). int16 is allowed only for
  scalar-side values (residual carry, LN internals). The plan's earlier "INT16 for
  attention P / lm_head input" fallback wording is void where it touches matmul inputs.
- If per-token dynamic scaling survives into the final recipe, Phases 2–4 kernels gain a
  new required idiom: per-row absmax reduction + LOG2 + variable-shift requant on
  residual adds and LN outputs.

**Phase 0 COMPLETE (2026-07-22). Recipe locked: V3** — int16 static residual carry
(scalar-side; LN pre-shift p=16, Q=28, worst-case SSQ 2^28.75) + SmoothQuant γ-fold
smoothing (α=0.7 global, exact fold: γ/d into LN, d into consumer weight rows) +
per-column epilog folding (ctx→c_proj, GELU→c_proj) + separately quantized per-channel
lm_head (padded 50257→50304; consumers read only the true vocab — zero pad rows emit
logit 0). **No per-token dynamic anywhere; SFU set = EXP2NEG, RSQRT, RECIP_NORM, GELU.**
Held-out study prompt: 89.1% all-position top-1, 96.9% float-top1∈quant-top5,
last-position argmax match, KL 0.605, logits cos 0.968. Known residual risks: flat-
distribution near-ties can flip (in-calib paragraph last position: float ' a' 0.225 vs
' more' 0.208 flips); int16 residual rails 12% at the position-0 sink token (watch at
longer T); mid-layer attn_out/mlp_out fidelity (cos 0.6–0.8) is masked by the residual
(post_resid2 ≥ 0.976) — matters if launches get fused. Artifacts (deterministic,
sha-verified): `models/gpt2/artifacts/` — `gpt2_artifacts.bin` (164 MB: int8 [out][in]
weight blobs in pack_weight_tiles orientation, biases, all (M,s)/LN constants),
`gpt2_manifest.h` (+JSON sidecar), 111 integer-domain golden checkpoints + index,
study tokens + bit-exact int32 logits. Round-trip gate: `verify-artifacts` rebuilds the
manifest from the binary alone and reproduces the logits bit-identically. CI:
`gpt2_model_selftest` (CTest, weights-free). Tool: `tools/gpt2_model.py`
(tokenize / float / check / quant / selftest / emit / verify-artifacts).

## Phase 1 — Memory map + multi-launch harness (sim/host, no kernels)

1. Raise `external_memory_size_bytes` to 256 MB for this bench (config-only). **Keep the
   existing 64 MB map** (code/stacks/data untouched); place weights + activations + golden
   regions **above 0x0400_0000**. Verify nothing assumes memory ends at 64 MB (L1 and
   coalescer are address-agnostic; `load_data` bounds-checks against `memory().size()`).
2. Host sequencing helper (lives with the bench, e.g. `tests/gpt2_prefill_cc/launcher.h`):
   run a list of (ELF, kernel_args[]) launches — `load_program` → `init_kernel` →
   `timing.run` → poll `all_warps_inactive` — reusing one `FunctionalModel`/`FlatMemory`.
   Fresh `TimingModel` per launch keeps stats separable; aggregate cycles across launches.
3. Smoke test: two-launch toy (producer kernel writes, consumer kernel reads) to pin down
   any hidden per-launch state (L1 contents may persist — fine, it's write-through;
   confirm SMEM reset per `init_kernel` is acceptable).

**Exit:** 124 MB blob loads; two-launch smoke test passes under CTest.

**Phase 1 COMPLETE (2026-07-23).** `tests/common/launch_sequencer.h` (persistent
FunctionalModel/FlatMemory, fresh TimingModel+Stats per launch, run_launch/run_sequence);
`tests/gpt2_prefill_cc/` (gpt2_layout.h 256 MiB map — legacy 64 MB untouched, artifact
blob at 0x0400_0000, 128-B-aligned scratch above; producer/consumer/panic smoke kernels;
CTest: gpt2_launch_smoke, gpt2_launch_smoke_w3, gpt2_artifact_load w/ SKIP_RETURN_CODE 77
when weights absent). Hidden-assumption sweep: nothing in the sim breaks at 256 MiB (L1
math address-agnostic, validate() has no cap, u32 bounds fine); dramsim3 backend verified
manually. A latent timing-model defect found here (wrong-path `EBREAK` in a `ret`'s
branch shadow latching a spurious panic at 1–6 warps) was **fixed separately by the
fault-contract work** (`project-plans/soundly-trapping-shadow.md`: fault registration at
ISSUE behind the branch-shadow gate, spec §4.8) — warp-uniform `gpu_panic()` is now safe
in any position and the smoke consumer's null-base guard exercises exactly the
once-dangerous placement as a standing regression test. Still true by contract:
per-lane data panics are impossible (the divergence pass rejects lane-varying branches
to noreturn blocks) — kernels surface per-lane status words to the host instead.

## Phase 2 — New kernel building blocks (each with its own targeted bench + bit-exact C++ golden)

**2a. True LayerNorm** — `kernel_cc/examples/layernorm_full_kernel.c`, bench
`tests/layernorm_full_cc/`. One token row per warp-wave, 768 cols = 24 chunks of 32 lanes;
single pass accumulating Σx and Σx² (INT32), cross-lane/chunk reduction via SMEM+BARRIER,
mean subtract, `RSQRT(var)` Q0.31, per-channel γ (mul+shift) + β, `sat8`. Extends the
`rmsnorm_cc` idiom; no hardware ask expected.

**Phase 2a COMPLETE (2026-07-23).** `kernel_cc/examples/layernorm_full_kernel.c` +
`tests/layernorm_full_cc/` (synthetic CI bench w/ C++ golden, `_w3` adversarial variant,
opt-in `--real` mode). Real mode: layer-0 ln1 over `h0.resid` golden → **bit-exact vs
`blk0_post_ln1` across all 49,152 outputs** (136,303 cycles / 126,696 instr at 8 warps;
sink-token row correctly zeros). One token/warp/wave, two SMEM+BARRIER reductions/wave
(barrier counts uniform by construction), MULHSU signed×unsigned Q0.31 idiom documented
in kernel_cc_programming_model.md. Healthy compilation (254 instr, spill-interleave
clean, no inner-loop spills). No hardware ask; watch-item: reduction-tree cost share
once attention stacks more reductions (pause point #5).

**2b. Full in-kernel softmax w/ causal mask** — extend the `softmax_cc` pattern with
runtime row-max reduction (SMEM+BARRIER max, mirroring the existing sum reduction) and a
causal mask (positions j>i contribute zero — mask before max, keep control warp-uniform
where possible, `gpu_select` for the tail). Output **max-scaled P as INT8** (denominator
via `RECIP_NORM` folded into the P·V epilog), per the otter accuracy plan. Bench with
adversarial rows (attention-sink, flat) replayed from `captures/gpt2.npz`.

**Phase 2b COMPLETE (2026-07-23).** `kernel_cc/examples/softmax_causal_kernel.c` +
`tests/softmax_causal_cc/` (synthetic-only by design — P/den are un-checkpointed
intermediates; real validation arrives end-to-end in 2c). Bit-exact P+den across five
adversarial families (sink, flat, random full-range, short-prefix, railed). One row/warp/
wave, max tree + sum tree per row, runtime divergence 0. Toolchain finding documented in
kernel_cc_programming_model.md: gcc re-branchifies `gpu_select` with a constant-0 arm on
lane-varying predicates — materialize masks as arithmetic sign-shift ANDs instead.
274 instr, no inner-loop spills; 239,960 cyc @ 8 warps for 5×(64×64). Reduction-tree +
EXP2NEG cost share is visible (IPC 0.91) — pause point #5 watch-item for 2c profiling.

**2c. Attention core (highest risk)** — `kernel_cc/examples/attention_kernel.c`, bench
`tests/attention_cc/`, single head first, T=64:
1. QKV projection = standard banded matmul (reuse `mlp_layer_body` shape).
2. **Runtime B-operand staging:** K (and V) come out of TMEM row-major per token; the
   scores matmul needs Kᵀ in B-tile layout. Software transpose-repack: `TMEMRD` row → 32
   lanes hold 32 features → per-lane computed-address `SHST` scatter into 256-B tile
   layout (register base + immediate offset — supported). **Measure its cycle share
   immediately** — this is hardware pause point #1.
3. Q·Kᵀ per head (head_dim 64 = 4 k-tiles) → 64×64 INT32 scores in TMEM.
4. Mask + softmax epilog (2b) → INT8 max-scaled P tiles in SMEM (A-operand layout).
5. P·V (V pre-staged in B layout via the same repack) → per-head context.
6. Concat heads + output projection; `RECIP_NORM` denominator applied in the epilog.
Loop 12 heads. SMEM budget table goes in this phase's params header before coding
(Q/K/V/P/staging vs 32 KB — expect per-head processing to fit comfortably).

**Exit:** each bench bit-exact vs its C++ golden (which calls `sfu_evaluate` on the gpt2
image), and cross-checked against Phase-0 numpy fixed-point on the same inputs.

**Phase 2c COMPLETE (2026-07-23).** `kernel_cc/examples/attention_head_kernel.c` +
`tests/attention_head_cc/` (params header `attention_head_params.h`). Single head per
launch (T=64, head_dim=64), int8 Q/K/V from DRAM → int8 context; the qkv projection is
NOT part of this kernel (Phase 3 runs it as its own launch, per the plan). Pipeline in
one launch: stage Q (A-tile) + K (Bᵀ, computed-operand transpose) + V (B-tile) → Q·Kᵀ
TMMA (TMEM rows 0–127) → copy scores to SMEM → inline 2b softmax (max-scaled int8 P into
an A-tile + int32 den) → P·V TMMA (rows 128–255) → copy ctx to SMEM → RECIP_NORM +
per-column requant epilog. **Bit-exact vs `_attention_fixed`**: synthetic CI bench
(`_bench` + `_w3`, element-exact vs an in-C++ golden using `sfu_evaluate` for EXP2NEG +
RECIP_NORM) and `--real` (SKIP 77) over **all 12 real layer-0 heads** vs
`goldens/blk0_ctx.bin` (49,152 int8 values, 0 mismatches) — this also real-validates 2b's
softmax. Health: 1023 instr (< 2048 IMEM cap), spill-interleave clean (no inner-loop
spills), **runtime divergence 0**, TMEM 256/256 rows, SMEM 28 KB live peak / 32 KB.

**Pause point #1 verdict — NOT triggered.** The K-transpose repack measurement (8 warps,
synthetic): full 70,440 cyc; staging-only-with-transpose 3,278 cyc (4.7% of full);
staging-only-no-transpose 1,991 cyc. **Transpose premium = 1,287 cyc ≈ 1.8% of the full
kernel** (well under the 20% flag). Finding: the B-tile *destination* layout is identical
for Kᵀ and V-style staging (same 2-way write bank conflict from the 16-byte `k_local`
stride), so the premium is **entirely read-side** (4 stride-`HD` byte-loads + a pack per
transposed word, vs one contiguous word-load). At T=64/head_dim=64, single head, the
computed-operand transpose is NOT an attention bottleneck — no hardware discussion needed
now (revisit only if larger T / fused multi-head staging changes the ratio). The full
kernel's real costs are the reduction/barrier trees (176 barriers) and tensor waits
(twait 11,409 cyc) — the pause-point-#5 watch-item, not #1.

## Phase 3 — One transformer block end-to-end (real layer-0 weights)

Chain ln1 → attention → residual add → ln2 → MLP (GELU, d_ff 3072 = 96 output bands) →
residual, at T=64, as **fine-grained host launches** during bring-up (ln / qkv+attn /
proj+residual / ln / mlp+residual), each stage validated against Phase-0 golden
intermediates. Residual adds in INT32 with per-layer-boundary rescale (mul+shift from the
manifest). MLP reuses the `mlp_forward` body with GELU (Q4.11) instead of SiLU. Once
bit-exact, fuse launches only where profiling says the launch/round-trip overhead matters.

**Exit:** block-0 output bit-exact vs golden; first perf snapshot (cycles/token,
DRAM-bandwidth utilization vs roofline for the matmul stages).

**Phase 3 COMPLETE (2026-07-23).** `tests/gpt2_block_cc/` chains ONE full GPT-2 layer-0
block as **20 fine-grained host launches** (ln1 → qkv matmul+requant → attention ×12 →
proj matmul+requant → resid1 → ln2 → fc1 matmul+GELU → fc2 matmul+requant → resid2) via
`launch_sequencer`, and after **every** stage compares the full output buffer element-exact
vs its Phase-0 golden. **ALL 13 checked stages bit-exact**, block-0 output (`blk0_resid2`,
int16 [64][768]) matches element-exact. CTest `gpt2_block_cc_real` (SKIP 77 without weights;
real-only by design — a whole-block C++ golden would just duplicate `fixed_forward`).

Two new kernels (`kernel_cc/examples/`), each with a synthetic weights-free CI bench
(`requant_epilog_cc_bench(_w3)`, `resid_add16_cc_bench(_w3)`, registered in the workload
script), both bit-exact vs a C++ golden, runtime divergence 0:
- `requant_epilog_kernel.c` — int32→int8 projection requant, two ELFs from one source:
  PLAIN (`matmul_static`+sat8) and GELU (fc1 pre-GELU-Q4.11 requant → branchless |x|≥16
  passthrough-vs-`gpu_gelu` via sign-shift AND masks → post-GELU per-column requant).
  Elementwise, no barriers; the requant shift is a kernel ARG so its 64-bit variable-shift
  lowering prunes. Health: 154 (PLAIN) / 278 (GELU) instr, divergence 0; the GELU build has
  a few lane-varying loop-body spills from its higher live set, harmless (SFU-bound: the
  `gpu_gelu` op is the cost, ~129 k SFU busy cyc, not the spills).
- `resid_add16_kernel.c` — int16 `static16` residual carry add (178 instr, divergence 0).

**Matmul strategy — `matmul_shared` reused UNCHANGED.** It reads A and B as **plain
row-major INT8** and writes C as **raw int32**, with **M/N/K as RUNTIME args** → ONE ELF
covers all four projection shapes (no per-shape builds; the plan's "if dims are
compile-time" branch does not apply). B is the weight **transposed [in][out]** (built at
bench load time from the artifact's [out][in] blob) — this is **NOT** `pack_weight_tiles`
(that 256-B tiling is for the older gemv-style kernels; `matmul_shared` stages sub-tiles
from a row-major source itself, per `mm_stage_a`/`mm_stage_b`). At 8 warps all four shapes
satisfy its constraints: qkv (M=64,N=2304,K=768), proj (768,768), fc1 (3072,768),
fc2 (768,3072) all meet M%64==0, N%128==0, K%64==0. Supported warp counts inherit
`matmul_shared`'s {1,2,3,4,8}; the block bench validates against that set (the other kernels
handle any count). New committed asset: `tests/common/sfu_gpt2_image.bin` (the **gpt2** SFU
image — fid 5 is `gelu_tanh`; the shipped `sfu_bringup_image.bin` has the EXACT gelu at fid
5, which would NOT match the fc1 golden).

**Phase-3 perf snapshot (8 warps, fixed-latency backend, ~4.01M block cycles).** The four
matmuls dominate: qkv 12.2%, proj 4.1%, fc1 16.3%, fc2 15.4% (sum ≈48%), tensor tile-cycles
45.5% of the block, twait 17.1%. Attention ×12 is the single largest stage at 21.2%. The
elementwise epilogs are cheap (each requant/resid 1.6–4.6%; the GELU epilog 12.1%, SFU-bound
by `gpu_gelu`). LN is 3.4% each. **Pause-point #5 (reduction/barrier cost): NOT triggered.**
Barrier arrivals (16,192 total) and the reduction trees live in the LN + attention stages
(the matmuls' barriers are the cooperative-staging visibility/drain pair, not reductions);
the block is matmul/tensor-bound, not reduction-bound. No hardware wall hit — Phase 3 is a
pure kernel-composition effort, no spec change.

## Phase 4 — Full 12-layer prefill + logits (the deliverable)

`tests/gpt2_prefill_cc/`: host loop over 12 layers (per-layer weight regions already
resident — no reload), final LayerNorm, lm_head logits for the **last token only**
(768×50304 padded; ~38 MB weight read — the single biggest matmul; reuse the banded
kernel). Verify: (a) bit-exact vs Phase-0 fixed-point golden logits, (b) top-1/top-k
agreement vs float reference per the Phase-0 bar.

Benchmark integration: the real-weights bench is **opt-in** (skips without the weights
file, never in default CTest/CI); add a **synthetic-small config** (e.g. 2 layers,
d_model 128, generated weights) registered in `run_workload_benchmarks.sh` +
CTest so regressions are caught continuously. Report cycles, tokens/s at DE-10 DDR3
timing, per-stage breakdown from the trace.

**Exit:** real-weights prefill produces the float model's top-1 next token for the fixed
prompt; perf report written; follow-on plan (decode + KV cache) sketched as a new plan doc.

**Phase 4 COMPLETE (2026-07-23).** `tests/gpt2_prefill_cc/gpt2_prefill_cc_bench.cpp` runs
the full 12-layer GPT-2 124M prefill and produces last-token logits **BIT-EXACT** to the
Phase-0 model: all 50257 int32 logits match `study_logits_i32.bin` (0 mismatches) and
argmax == **262 (' the')** == the float model's top-1. Verified on both backends (T=64,
8 warps): fixed-latency **58,810,512 cycles** (919k cycles/token, 163.2 tokens/s @ 150 MHz)
and dramsim3 DDR3-800 **61,831,336 cycles** (966k cycles/token, 155.3 tokens/s) — the
honest DE-10 number is ~5% above the fixed stub (row-buffer/bus contention). Stage-class
split (fixed): matmul 57.1%, attention 17.3%, epilog 16.2%, LN 5.8%, resid 3.6%; the
50304-wide lm_head is the single biggest matmul (~10.5M cycles, ~18% of the run). Per-layer
gating (resid1 + resid2 vs the `blkL` goldens) is green for all 12 layers; ln_f is bit-exact
vs its golden.

- **ZERO new kernels** (host-orchestration phase, as scoped). The 12-block chain generalizes
  the Phase-3 `gpt2_block` launch logic into a shared `run_block` routine over a runtime
  layer loop; per-layer constants come from the `h0..h11` manifest macros via an X-macro
  table (`tests/gpt2_prefill_cc/gpt2_layer_consts.h`). The memory map is bumped to 512 MiB
  (`gpt2_layout.h`) to hold all 12 layers' + lm_head host-transposed weights resident
  (~118 MB, one-time HPS-DMA weight-prep analog) plus the activation/int32-C scratch
  (`gpt2_prefill_layout.h`; lm_head C is 12.9 MB).
- **Embedding decision (a):** a real prefill starts from token ids. The `h0.resid` golden IS
  the embedding output, and its math (`sat16(sra_round(wte_q[id]·M16_1, s16) +
  sra_round(wpe_q[pos]·M16_2, s16))`) is EXACTLY `resid_add16` (int16 carry·M16h + int8
  delta·M16a, summed, sat16). So launch 0 gathers wte/wpe rows host-side (address
  arithmetic, the HPS-DMA gather analog) and runs the existing `resid_add16` ELF with the
  `emb.M16_*`/`emb.s16` constants — bit-exact vs `h0.resid`, no new kernel.
- **lm_head:** `sep_lm` raw int32 logits (`matmul_shared` M=64/N=50304/K=768, NO requant);
  argmax taken over the TRUE 50257 vocab (pad columns emit logit 0 and are excluded).
- **Continuous regression:** a synthetic-small end-to-end config (2 layers, d_model 128 =
  2 heads, d_ff 512, vocab 256, T=64) drives the SAME launch chain (embedding skipped —
  starts from a synthetic int16 residual) and is verified against a C++ golden composed
  from the single-copy stage-golden routines factored into `tests/common/gpt2_stage_goldens.h`
  (the four Phase-2/3 unit benches were refactored to consume it — one copy, all still
  bit-exact/green). CTest `gpt2_prefill_cc_synth` (+ `_w2`) always runs and is registered in
  `run_workload_benchmarks.sh`; `gpt2_prefill_cc_real` (SKIP 77 without weights) is opt-in.
  The synth reuses the six block-stage ELFs plus two re-dimensioned variant ELFs
  (`layernorm_full_synth` / `resid_add16_synth`, same sources, `add_gpu_kernel`'s new
  `DEFINES` overriding the `#ifndef`-guarded `LN_DMODEL`/`RA_COLS`). NB: d_model=128 makes
  `num_warps=3` invalid for the N=128 matmuls (matmul_shared needs `N%(32·n_blocks)==0`,
  i.e. `N%96==0` at 3 warps), so the adversarial variant uses 2 warps (`_w2`).
- **12-layer-scale observations:** no hardware wall — a pure kernel-composition/orchestration
  effort, no spec change (pause points untriggered). Per-layer cost is flat (~4.00M cycles
  each, fixed) — the residual stream stays healthy across all 12 layers (per-layer resid1/2
  gating green), consistent with the Phase-0 note that mid-layer attn/mlp fidelity is masked
  by the residual. Runtime divergence is ~106 (fixed): a handful of LN sat8-clamp rails on
  real data across 12 layers (all correctly reconverged via SETRPC/JOIN); the synthetic
  adversarial config rails far more (~2377, all in the LN class) — real GPT-2 LN stays
  in-range. Matmul dominance (57%) confirms the pause-point-#2 requant-throughput / matmul
  ceiling as the standing hardware-lever question for any future speedup.

## Hardware pause points (pause + decide with user when hit)

1. **Computed-operand transpose** (Phase 2c step 2): if the K/V SHST repack dominates
   attention cycles → options: `TMEMST` (TMEM row → SMEM burst, dual of `TMEMLD`),
   transposed-write TMEMRD variant, or SMEM write-transpose assist. Likeliest ask.
2. **Requant epilog throughput** on the 4-lane MUL (already ranked the bottleneck in
   `matmul-kernel-ceiling-hw-knobs` memory; §9.2 measured ~47% mul-busy): options: wider
   MUL, fused requant-saturate-store assist.
3. **SMEM 32 KB** pressure in attention at larger T (fine at T=64; parameterizable knob
   exists — an FPGA budget question, not a design change).
4. **IMEM 8 KB / ~2048 instructions** per kernel: mitigated by multi-launch; escalate only
   if a single stage overflows after size tuning.
5. **Softmax/LN reduction cost** (SMEM+BARRIER trees): only if profiling shows it; a
   warp-reduce assist would be a spec addition.
6. `external_memory_size_bytes` bump is config, not hardware (DE-10 has 1 GB DDR3).

## Documentation & process

- Trigger-table obligations per phase: new benches/kernels → `README.md`, `perf_sim_arch.md`
  (new files), `kernel_cc_programming_model.md` (new idioms: computed-operand staging,
  max-scaled P, per-channel requant); any hardware change lands spec-first in
  `gpu_architectural_spec.md`. New tools documented in `AGENTS.md` Key References if they
  become standing artifacts. `UNTESTED.md` discipline throughout.
- Phases 2–4 fit the multi-agent workflow (implement → validate → test-author) if invoked;
  Phase 0–1 are tooling/infra and fine single-agent.
- Each phase commits atomically (code + docs + tests), gated on full regression.
