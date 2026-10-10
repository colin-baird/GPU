# Plan: Llama/Qwen3-class LLM bring-up on the multi-SM F2 machine — Qwen3-0.6B → 4B → 8B

## STATUS (2026-10-09): OPENED — nothing executed

Plan written at the user's request after the platform reframing: the DE-10 Nano is dropped, and the
AWS F2 node is the primary bring-up target: **6 SMs**, two per SLR, with 16 GB of HBM2e. 8 SMs are
capacity-bound on the VU47P (`resources/aws_f2_target.md`), so every partition in this plan is
designed for 6. Phase 0 (quantization
feasibility) is the first step and needs no machine changes. The open decisions are listed under
**Decisions owed** and none blocks Phase 0.

Revised the same day after the pre-bring-up architecture review: the envelope now carries the
SM's 32 B/cycle port face, the memory-level-parallelism term and the attention KV feed (batched
decode is KV-feed-bound, not compute-bound); the batch-1 chunked softmax split is exact, which
resolves Decisions owed #3; the all-reduce is priced per batch and gains a reduce-scatter lever;
host readback is ~40 MB/s mapped reads, so the device returns token ids only.

## Goal

Run a modern open-weights LLM several billion parameters in size end-to-end on the multi-SM
machine. The result is bit-exact against a fixed-point reference model in the simulator, then live
on an F2 instance: prompt in, greedy tokens out, batch-1 and batched ×16. The model is a
Llama-family architecture (RMSNorm, RoPE, SwiGLU, grouped-query attention); the recommended family
is **Qwen3**.

- **Bring-up rung:** Qwen3-0.6B. It exercises every new operator and the tensor-parallel
  decomposition at a size the cycle-accurate simulator can still run in full.
- **Primary target:** Qwen3-4B, the best capability per weight byte the machine can hold.
- **Flagship stretch:** Qwen3-8B, the largest INT8 model that fits F2's 16 GB with a KV cache.

GPT-2 124M remains the regression flagship throughout; nothing here retires it.

## Why this model, on this machine

### The machine envelope

Three properties of the machine, not the model's popularity, decide the choice. Spec §9.3 is the
argument's home, and `resources/aws_f2_target.md` § Roofline has the numbers, the measured
memory-level-parallelism table and the full per-token roofline:

1. **Batch-1 decode is bound by `min(array feed, memory-level-parallelism supply)` per SM, not
   by HBM bandwidth.** The array ingests at most 16 B of weights per cycle per SM; decode moves
   ~18.4 B/cycle through the SM's one 32 B/cycle port to sustain that (weights, activation
   re-staging, results). Weights stream only through the copy engine, whose supply is bounded by
   `outstanding × 128 B / loaded round trip`. Measured on `hbm_f2` at the plausible real
   controller latency (`hbm_ip_read_latency_axi` = 45, ~100 ns — an assumption to measure on the
   instance), 8 line buffers with 16-row descriptors supply 12.5 B/cycle (supply-bound at ~68 %
   of the feed), and 16 line buffers with 64-row descriptors supply 20.8 B/cycle (feed-bound).
   With the feed covered, decode time ≈ weight bytes / (N_SM · 16 B · f · η). The measured GPT-2
   decode kernel runs at η ≈ 0.69: 11.2M cycles per token for ~124 MB of weights on DDR3.
   **Capability per weight byte is therefore the figure of merit at batch 1.**
2. **Batched decode is bound by the weight pass plus the KV feed, not by compute.** Batching up
   to 16 streams is 16× the projection work at the same weight traffic, but attention is
   block-diagonal per (KV head, stream), and the shipped tensor decode-attention arm streams each
   KV block as the `TMMA`'s weight operand at the same 16 B/cycle, with only G of 16 rows useful.
   The attention term is KV bytes / 16 B/cycle per SM, it grows with B · T, and at B = 16 it
   overtakes the weight pass beyond T ≈ 650 / 3.4K / 6.4K (0.6B / 4B / 8B). No orientation
   escapes it (a query-stationary form moves K to the activation stream at the same rate), and
   the reserved reuse-resident-weights flag (spec §10) does not help (no two consecutive
   attention `TMMA`s share a weight tile).
3. **Capacity, not bandwidth, sets the size ceiling.** 16 GB of HBM holds the INT8 weights, the
   KV cache (plus the decode-attention Kᵀ mirror) and the activation and exchange buffers. One SM
   names a 4 GB window of eight 512 MB slices: under the placement convention (spec §6.8) 1.5 GB
   of it is private-local (three lower-half slices on its own pseudo-channel group) and 2.5 GB is
   shared (slice 0 and the upper half). A multi-GB model is therefore tensor-parallel across SMs.
   Per-SM weight shards fit inside the 1.5 GB private slices at every rung (~1.3 GB at 8B on
   6 SMs), so weight traffic stays off the crossbar's lateral links. Six SMs own 24 of the 32
   pseudo-channels (12 GB). The other 8 pseudo-channels (4 GB) belong to no SM's segment and
   are the natural home for the shared slices: exchange slots, the embedding table, inputs and
   outputs. **At 8B the KV cache, not the weights, is the capacity limit at batch 16:** B = 16,
   T = 4K needs ~2.5 GB per SM with the Kᵀ mirror (~2.1 GB without) and 15.4 GB in total, which
   does not fit. The highest B = 16 context at 8B is ≈ 2.4K with the mirror and ~3.6K without;
   4B at B = 16, T = 4K fits.

### The ladder

Configs are from memory and **Phase 0's first task is to verify each against the published
`config.json`**:

| | hidden | layers | Q / KV heads | head dim | FFN | vocab | params | INT8 bytes read per decode token | KV per token (INT8, + Kᵀ mirror) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 1024 | 28 | 16 / 8 | 128 | 3072 | 151,936 (tied) | ~0.60 B | ~0.60 GB | 56 KB (+28) |
| **Qwen3-4B** | 2560 | 36 | 32 / 8 | 128 | 9728 | 151,936 (tied) | ~4.02 B | ~4.02 GB | 72 KB (+36) |
| Qwen3-8B | 4096 | 36 | 32 / 8 | 128 | 12288 | 151,936 (untied) | ~8.19 B | ~7.57 GB (storage 8.19) | 72 KB (+36) |

Every matmul dimension is a multiple of 16, so nothing pads on the array.

**Expected throughput** below is the per-token roofline of `resources/aws_f2_target.md`
§ Roofline: 6 SMs at the shell's 250 MHz, 16 B/cycle per SM, η = 0.65 applied to both the weight
pass (with a 1.03 tile-imbalance factor) and the attention KV feed (the critical SM's share: 2 of
8 KV heads at B = 1, 22 of 128 (KV head, stream) blocks at B = 16). It assumes the copy supply
covers the ~18.4 B/cycle decode needs; at a slower real controller, scale by supply / 18.4.
Prefill is from peak MACs at 50 % utilization (the GPT-2 prefill measures ~48 % on one SM),
before the exchange cost Phase 3.2 prices. These are upper bounds, not measurements. The 6-SM
build routed at 250 MHz at −1.343 ns and is not yet closed; a ~300 MHz recipe (seed-dependent)
would scale every figure by 1.2.

| | B | decode tok/s, weights only | decode tok/s with attention, T = 512 / 1K / 4K | prefill tok/s |
|---|---|---|---|---|
| Qwen3-0.6B | 1 | 25.4 | 23.7 / 22.2 / 16.1 | ~430 |
| Qwen3-0.6B | 16 | 407 | 227 / 158 / 56 | |
| Qwen3-4B | 1 | 3.8 | 3.7 / 3.7 / 3.4 | ~50 |
| Qwen3-4B | 16 | 60.2 | 52 / 46 / 27 | |
| Qwen3-8B | 1 | 2.0 | 2.0 / 2.0 / 1.9 | ~28 |
| Qwen3-8B | 16 | 32.0 | 30 / 28 / 20 — but T = 4K does not fit; ≈ 2.4K is the B = 16 context ceiling | |

Batch-1 is weight-bound at every rung (attention ≤ 11 % of a 4B/8B step at 4K); batched
throughput falls steeply with context, most at 0.6B, where B = 16 attention passes the weight
pass at T ≈ 650.

### Why Qwen3 over the alternatives

- **Capability per byte.** Qwen3-4B is in the capability class of 7–8B models of the previous
  generation at half the bytes, and on this machine half the bytes is twice the decode speed.
- **One architecture at every rung.** Head dim is 128 everywhere, with GQA and **8 KV heads at
  every size**. The attention kernels and the 6-SM attention partition (Phase 3.1) are written
  once. The 8 KV heads do not divide evenly over 6 SMs. That is true of nearly every current GQA
  model, so it is not a reason to prefer one family over another.
- **License.** Apache-2.0 and ungated.
- **Llama-3.1-8B** is the main alternative: the most-studied INT8 W8A8 baseline, with a 128K
  vocabulary and no QK-norm. It is about half the decode speed of Qwen3-4B for comparable
  capability, and its license is gated. Keep it as the fallback if Phase 0 finds Qwen3's
  activation outliers intractable under W8A8.
- **Rejected:**
  - Qwen2.5 has QKV biases and a different head geometry per size.
  - Gemma has a 256K vocabulary, GeGLU and logit soft-capping.
  - MoE models: Qwen3-30B-A3B is ~30 GB at INT8 and does not fit. Smaller MoEs lose the batching
    gain, because streams in a batch hit different experts, so weight-tile reuse dilutes on an
    array-bound machine.
  - INT4 weights: the array consumes INT8 tiles at a fixed cadence, so INT4 buys capacity only,
    never decode speed (see Out of scope).

## Architecture delta against the GPT-2 stack

| Component | GPT-2 today | Qwen3 | Work |
|---|---|---|---|
| Normalization | LayerNorm (mean + variance), learned γ/β | RMSNorm (γ only); **plus QK-norm**: an RMSNorm per head on Q and K before RoPE | `rmsnorm_cc` exists as a bench; productize as a stage kernel and add the per-head QK-norm variant |
| Positions | learned `wpe` added at embedding | RoPE on Q and K (θ = 1,000,000), per head, after QK-norm | NEW kernel: rotate pairs with host-precomputed cos/sin tables (INT16 Q-format, per position × head_dim/2), fused into the QKV epilog if it fits |
| FFN | `c_fc` → GELU → `c_proj` | `gate`, `up` → SiLU(gate)·up → `down` | NEW epilog: two matmuls into adjacent TMEM halves, then SFU `SILU` plus a multiply and requant. FFN width 3–4.8× hidden |
| Attention | MHA, 12 heads × 64 | GQA, 16–32 Q heads over 8 KV heads × 128 | Generalize prefill and decode attention to head_dim 128 and to G = Q/KV query heads per KV head. **Batch-1 decode attention becomes a G-row tile per KV head** (G = 2 or 4), so the tensor arm applies without batching |
| Biases | everywhere | none | removal only |
| Vocab / LM head | 50,257, tied, ~38.6M params | 151,936, tied at ≤4B and untied at 8B (622M params) | LM head is 9,496 tiles × hidden: a large GEMV. It is sharded across SMs like any other column-parallel matmul. Argmax over 152K logits as a two-level reduction (per-SM, then cross-SM) |
| Tokenizer | GPT-2 BPE | Qwen2 BPE (151,643 regular + special tokens) | host-side only; reuse `tokenizers`/HF in the driver |
| Softmax context | ≤1,024 | target 4K at first; the model supports 32K+ | The fixed-point denominator (Q0.16 terms summed in int32) overflows near 32K positions. Rescale or widen when context is raised past ~16K |
| Placement | one SM, one flat ≤4 GB image | N SMs, per-SM 4 GB windows over 16 GB | tensor-parallel decomposition, functional slice map (Phase 3) |

## Phases

### Phase 0 — Quantization feasibility and the reference model (no machine changes)

The bit-exact gate only proves the machine matches our own fixed-point reference. Whether W8A8
INT8 keeps Qwen3 useful is the plan's first risk, and it is settled before any kernel work.

- **0.1** Verify the three configs. Fetch the 0.6B and 4B checkpoints (safetensors; see the
  workstation note below for 8B).
- **0.2 Float reference.** A numpy BF16/FP32 forward for the Qwen3 architecture, cross-checked
  against HF `transformers` logits on a few prompts.
- **0.3 Fixed-point reference.** Generalize `tools/gpt2_model.py` into an
  architecture-parameterized model.
  - **Reused as is:** `make_ms`/`make_ms_shared`, `quantize_perchannel_i8`, `smooth_divisors`,
    the `QuantManifest` dict, the column fold, `calibrate` and the SFU datapath classes from
    `tools/sfu_tablegen.py`.
  - **GPT-2-hardcoded and must be generalized:** the HF tensor names (Conv1D `[in,out]`
    orientation, fused QKV), LN with bias, GELU, learned `wpe`, and one KV head per Q head inside
    `fixed_forward`/`_attention_fixed`.
  - **Missing pieces:**
    - The safetensors reader `load_safetensors` accepts **F32 only** and no sharded index.
      Qwen3 ships sharded BF16, so the reader needs BF16 and the index, memory-mapped.
    - `gen-ref` has **no KV cache** and re-forwards the whole sequence every step. The GPT-2
      long run's reference half already takes ~77 min at ~11 GB RSS, so a KV-cached greedy loop
      is required before 4B.
  - **The recipe question.** The shipped GPT-2 recipe uses **static per-tensor activation
    scales** calibrated over four built-in texts (SmoothQuant α 0.7, int16 residual carry). The
    per-token dynamic norm-output mode exists only as a study option (`dyn_ln`, not shipped).
    Qwen-class outliers may need per-token dynamic quantization on some inputs. That has a
    machine cost (a per-row absmax reduction plus a per-row requant multiplier in the epilog), so
    Phase 0 must measure whether it is needed, not assume it.
  - **Calibration set.** Replace the four `CALIB_TEXTS` with a real calibration set (a few
    hundred sequences).
- **0.4 Quality gate.** WikiText-2 perplexity and a small task battery (e.g. a few hundred
  HellaSwag / ARC items) for INT8-fixed-point against BF16 at 0.6B and 4B.
  - Proposed bar: **≤ 3 % perplexity increase, ≤ 1 point task accuracy drop**.
  - Also run an outlier census per projection input (max/median channel ratio); `down_proj`
    inputs and QK-norm outputs are the usual suspects.
  - If the bar fails, levers in order: SmoothQuant α per projection; per-token dynamic
    quantization on more inputs; per-group weight scales (machine cost: the requant epilog);
    finally the Llama-3.1-8B fallback.
- **0.5 Goldens format.** Stage goldens for the new operators, the same shape as the existing
  single-copy GPT-2 stage goldens under `tests/common/`, so Phases 1–2 gate stage by stage.

**Exit:** the quality bar passes at 0.6B and 4B, the fixed-point reference is frozen, and the
goldens are emitted.

### Phase 1 — New operators as kernel_cc stage kernels (single SM, synthetic weights)

Each operator lands as a kernel_cc kernel with a workload bench in the suite, gated bit-exact
against the Phase 0 reference on synthetic weights at 0.6B dimensions:

- **1.0** Commit the SFU table image the new model needs. `tests/common/sfu_gpt2_image.bin` has no
  SILU/SIN/COS. `tools/sfu_tablegen.py` already defines a `llama` preset (EXP2NEG, RECIP, RSQRT,
  SILU, LOG2, SIN, COS, RECIP_NORM) but no `.bin` of it is committed.
- **1.1** RMSNorm stage and the per-head QK-norm variant. The template is `layernorm_full_kernel.c`
  (drop the mean and β, keep the RSQRT path). The existing `rmsnorm_cc` bench is a d=32 toy
  without γ. `LN_DMODEL`-style compile-time widths become launch args.
- **1.2** RoPE: in-register rotation from host cos/sin tables. Measure fused-into-QKV-epilog
  against standalone.
- **1.3** SwiGLU FFN: gate/up into TMEM LO/HI halves, `SILU` × up epilog, requant, `down`.
- **1.4** GQA attention:
  - prefill, head_dim 128, causal;
  - decode, as a G-row tensor tile per (KV head, stream) block at every batch size: one block
    at batch-1, B blocks at batch B. This generalizes the shipped tensor decode-attention arm.
    Keep the block-diagonal rule: distinct streams have distinct KV, so the G query rows of
    different streams never share a tile (no G·B packing, no cross-stream shared-K GEMM). The
    KV block is the `TMMA`'s weight operand, so this kernel's cost is its KV bytes at
    16 B/cycle (the envelope's attention term).
- **1.5** Large-vocab LM head GEMV and the two-level argmax. Argmax is host-side in the GPT-2
  benches today.
- **1.6 Move the host-side chain steps on device.** The GPT-2 chain does several steps on the host
  at **zero simulated cost**:
  - the embedding gather (`wte_q[id]` + `wpe_q[t]`);
  - the per-head Q/K/V split and context merge (byte copies in `run_block`);
  - the KV-cache append;
  - the Kᵀ mirror maintenance;
  - the argmax.

  On F2 none of them can stay on the host. The HBM data window is refused while the machine
  runs (`rtl/core/host_data_bridge.sv`, spec §6.7's admission gate), so every host step is a
  launch boundary; and host reads are mapped PCIe reads of order 40 MB/s, one round trip per
  word (`resources/aws_f2_target.md` § The host path). Host-side argmax alone over 152K int32
  logits would cost ~14–15 ms per stream per token — a third of a 0.6B batch-1 token, and more
  than half of a B = 16 4B step across 16 streams. **Everything the host reads per token must
  shrink to the token ids.** Each step becomes a kernel, or is folded into an epilog: KV append and head split into the QKV
  epilog, embedding gather into the first-layer prologue. Each is gated bit-exact like any other
  stage. This also makes the simulator's cycle counts honest.
- **Dimension parameterization.** The shipped kernels hardcode GPT-2 widths: `LN_DMODEL`/`RA_COLS`
  768, attention head dim 64 (`AD_HEAD_DIM`, `ACE_HD`, the fused T=64 attention head) and
  `AD_N_HEAD` 12. The matmul kernels take M/N/K at runtime under alignment rules
  (M % 64 or % 16, N % 128, K % 64), and every Qwen3 full-width dimension satisfies them.

Every kernel gets C-vs-reference spill and instruction-ratio checks. Compilation weaknesses are
fixed in the toolchain, never by retreating to `.S`.

**Exit:** each kernel bit-exact, each bench in `run_workload_benchmarks.sh`, regression green.

### Phase 2 — Qwen3-0.6B end-to-end on one SM

- Real-weights prefill and greedy decode through a runtime-depth KV cache on one SM. The INT8
  image (~0.6 GB plus KV) fits inside one 32-bit space, so no machine change is needed. Raise
  `external_memory_size_bytes` for these benches.
- New flagship benches `tests/qwen3_prefill_cc/` and `tests/qwen3_decode_cc/`, parallel to the
  GPT-2 pair.
  - The GPT-2 benches compile against one model's generated `gpt2_manifest.h`, with the per-layer
    constants token-pasted into a constexpr table. At 28–36 layers and three model sizes that
    becomes a **runtime manifest table** loaded from the emitted JSON/binary, so one bench binary
    serves every rung.
  - The GPT-2 memory map keeps the artifact blob **and** a host-transposed second copy of every
    weight. The emitter writes the launch layout once, which is mandatory at 4B. Short synthetic-weights chains are the default gates; real-weights runs carry the
  `real_long` label, are excluded from `check`, and are never default gates.
- Generated tokens must match the fixed-point reference's greedy output exactly.

**Exit:** bit-exact real-weights prefill + decode on one SM in the simulator; flagship short
chains in the suite.

### Phase 3 — Tensor parallelism across SMs (0.6B, simulator)

- **3.0 Prerequisites, all on the host/toolchain side.**
  - **The gwarp stack reservation — DONE (2026-10-09).** The linker template now reserves 64
    blocks (8 SMs × 8 warps, `kernel_cc/runtime/gpu_memory_map.h`), so every shape the RTL
    elaborates runs at full warps. Also done the same day: the attention-decode score/P scratch
    is keyed on the SM-global warp index (it was warp-local, so N SMs would have written one row
    inside a single epoch), and the divergence pass treats `sm_id`/`num_sms` as warp-uniform (a
    per-SM shard bound no longer instruments the loop that uses it).
  - **A multi-SM launch sequencer.** `tests/common/launch_sequencer.h` is single-SM, and N-SM runs
    are reachable today only through the runner's `--num-sms`. The multi-SM sequencer plays the
    same stage chain over `MultiSmMachine` and the `rtl_soc`/CL launch runners, with per-launch
    slice-map programming.
- **3.1 The decomposition (Megatron-style, integer-exact), designed for 6 SMs.** The 8 KV heads do
  not divide over 6 SMs, so the **projection partition and the attention partition are
  decoupled**. Each is balanced on its own terms.
  - **Projections are column- or row-parallel in whole 128-column matmul tiles, dealt as evenly as
    the tile count allows.**
    - QKV is column-parallel: 32 tiles at 0.6B → 6/6/5/5/5/5.
    - `o_proj` is row-parallel, producing INT32 partials.
    - `gate`/`up` are column-parallel: 3072 = 24 tiles → 4 each; 12288 = 96 tiles → 16 each.
      **4B's 9728 = 76 tiles → 13/13/13/13/12/12.**
    - `down` is row-parallel, producing INT32 partials.
    - The LM head is column-parallel over vocab (1,187 tiles → 198/197), followed by a cross-SM
      argmax.
  - **Attention is partitioned by work unit, and the KV cache lives with its unit's owner SM.**
    - **At batch B, a unit is one (KV head, stream) block** (the block-diagonal form the shipped
      batched arm already uses). There are 8B units dealt round-robin: even at B ∈ {3, 6, 9, 12,
      15}, and 22/22/21/21/21/21 at B = 16, about 3 % imbalance.
    - **At batch 1, a unit is one whole KV head**, dealt 2/2/1/1/1/1. That doubles the attention
      time on two SMs, which costs little while attention is a small share of a short-context
      decode step. It is exact against today's reference.
    - **The balanced alternative — a sequence-split (chunked) softmax — is also exact**, for the
      shipped two-pass form, with no reference-model change. In that form p is a function of the
      global row max and the score alone (`ad_column_p` in
      `kernel_cc/examples/attention_decode_kernel.c`), and the denominator and the context
      numerators are int32 sums. So the split is: pass 1 (scores and the chunk max) per chunk
      on each SM → max all-reduce (`GBARRIER`) → pass 2 (p, the int32 denominator and context
      partials) per chunk → int32 (den, ctx) all-reduce (`GBARRIER`) → the epilog on the owner.
      Integer sums are order-independent, so the result is bit-identical to the single-SM
      reference. It removes the 2/2/1/1/1/1 imbalance (the critical SM's share falls from 2/8 to
      1/6 of the heads, a third off the attention term) for +2 `GBARRIER`s per layer. By the
      envelope's roofline that is worth ~14 % at 0.6B, T = 4K (16.1 → ~18.4 tok/s) and ~3 % at 4B;
      at B = 16 the block deal is already within 3 % of balanced, so the split is a batch-1
      lever only.
  - **Moving Q/K/V from the projection owner to the attention owner** is a small all-gather
    (q + 2·kv bytes × B per layer, ~6 KB × B at 8B), so there are **three exchanges per layer**.
  - Integer addition is associative, so the reduced partials are **bit-identical** to the
    single-SM reference whatever the SM count or order. Bit-exactness against the Phase 2
    single-SM run is the gate.
- **3.2 The exchange.**
  - Two all-reduces per layer, after `o_proj` and after `down`. Each SM writes its INT32 partial
    `[B × hidden]` to an owned slot, `GBARRIER`, then every SM reads all N partials and computes
    residual + RMSNorm redundantly. Each SM reads N × B × hidden × 4 B per all-reduce, through
    its 4 MSHRs (SIMT loads, not the copy engine). That is negligible at B = 1 (~0.75 % of a 4B
    token) but **~12 % of a B = 16 step and 5–11 % of a 1K-token prefill**, and the redundant
    all-reduce + RMSNorm on every SM is the B = 16 SIMT tail (7–54 % of a 4B layer's weight
    pass).
  - **Reduce-scatter is the lever:** each SM sums only its hidden/6 slice of the N partials,
    the SMs exchange per-row partial sums of squares, and each normalizes and publishes its own
    slice. That cuts the exchange read ~5× and the redundant norm work 6×, for one extra
    `GBARRIER` per norm. Integer sums of squares are order-independent, so it stays
    bit-exact as long as the per-element norm arithmetic is unchanged. Build the all-reduce first (simplest to gate), then measure.
  - Slots are **ping-ponged by layer parity**. A §5.4 epoch forbids reading another SM's
    same-epoch writes, and the next layer's writes land in the same epoch as this layer's reads.
  - Three exchanges per layer is about 108 barriers per token at 36 layers; reduce-scatter adds
    two per layer (one per norm) and the batch-1 chunked softmax two more. Price them on the
    lockstep machine; the estimate for the base three is under 1 % of a token.
- **3.3 Placement.** A host memory map declaring per-SM slices (weight shard, KV, private arenas)
  and shared slices (exchange slots, embedding table, inputs and outputs), programmed through the
  slice-map CSRs per launch (spec §5.6.2, §6.8 placement policy).
  - **The shape (spec §6.8, and the simulator's `local` map since 2026-10-09):** slice 0 of
    every window (channel 0's lower 512 MB, where the broadcast program image's data segment,
    the stack arenas and the default bench footprint live) is **shared**, mapped identically on
    every SM to the first unowned pseudo-channel (24); the other three lower-half slices are
    **private** on the SM's own segment (1.5 GB local per SM); the upper half is shared on
    pseudo-channels 25–28. An earlier draft of this plan put the whole lower half private, which
    would have given SMs 1–5 an unloaded copy of their own `.rodata` (constants, jump tables) —
    the image is loaded once. Capacity per SM is therefore 1.5 GB private-local plus 2.5 GB
    shared; 8B's ~1.3 GB shard fits the private slices, and KV beyond them goes to shared
    slices at the lateral-link derate. At 8B the KV cache sets the batch × context ceiling
    (B = 16 reaches ≈ 2.4K positions with the Kᵀ mirror, ~3.6K without; envelope item 3).
- **3.4 Run it** under `hbm_f2` at N = 2, 3, 6 on Qwen3-0.6B. Gate: bit-exact against Phase 2
  and the reference.
**Exit:** 0.6B bit-exact at N = 2/3/6 with the slice-mapped placement; GBARRIER and exchange cost
measured.

### Phase 4 — Beyond 4 GB: the functional slice map, then 4B and 8B in the simulator

**The blocker.** The simulator's functional memory is ONE flat image under 4 GB shared by every SM
(`FlatMemory`, `uint32_t` size, `sim/include/gpu_sim/functional/memory.h`). The `hbm_f2` slice map
routes timing only, not bytes (spec §5.6, *F2 HBM path in the simulator*). The RTL harness
`BackingStore` is 32-bit addressed too. **Qwen3-4B (4.02 GB of weights before any KV) does not fit
one 32-bit space**, so 4B needs this phase as much as 8B does.

- **4.1 A functional slice map.** A 34-bit physical backing store, sparse or file-backed, with
  per-(SM, channel, half) translation `{slice_base[addr[31]], addr[28:0]}`. It applies on both the
  functional and timing paths of the sim and in the RTL harness backing store, so all three
  machines translate the same way the bridge does. The identity map must reproduce today's
  behavior bit for bit, and all existing multi-SM gates stay green on it. This is an
  architectural-behavior change in the simulator: spec §5.6 and `perf_sim_arch.md` change with it.
- **4.2 The host image builder.** Quantize and pack per-SM weight shards straight into their slices
  from memory-mapped safetensors, layer by layer, never holding the BF16 model in RAM.
- **4.3 Validation strategy at scale.** Full-depth cycle-accurate runs are hours per token at 4B.
  - **Default gates:** 1–2-layer truncated 4B/8B models, cycle-accurate at full width, plus the
    0.6B full chain.
  - **Explicit long runs only:** full-depth functional-only runs.
  - Every transformer layer is the same code at different addresses, so truncated-depth plus
    full-width coverage is the honest gate.
  - **Simulator throughput, recorded data points:**
    - one SM on DDR3 runs ~0.3M machine cycles/s, from the GPT-2 long run's ~1.3B cycles in
      ~70 min;
    - `hbm_f2` at 32 DRAM channels costs ~20 µs per machine cycle (~50K cycles/s);
    - the Verilated RTL runs ~95K cycles/s.
  - **What that means for a 4B token at 6 SMs** (~64M machine cycles from the envelope formula):
    tens of minutes on `hbm_f2`, and ~2 minutes for a 2-layer truncated gate. Re-measure at the
    start of this phase. A fixed-latency or `axi_fixed` fabric is the fast arm for functional
    gates.
- **4.4 4B in the simulator** at N = 6: truncated gates bit-exact; one full-depth
  functional long run producing the reference's greedy tokens.
- **4.5 8B in the simulator** where the workstation allows (see the note below). The B = 16
  configuration is capped at ≈ 2.4K context with the Kᵀ mirror (~3.6K without); 4B at B = 16
  runs the full 4K.

**Workstation note.** The devcontainer has 13 GB of RAM and ~26 GB of free disk. That is enough
for 0.6B and tight for 4B: the BF16 download is ~8 GB, the INT8 image 4 GB, and a 4 GB+ in-RAM
backing store unless file-backed. It is **not enough for 8B**: the BF16 download is ~16 GB and the
INT8 image ~8 GB. 8B reference runs and simulator runs belong on the F2 build host (m6i.4xlarge,
64 GB) or the F2 instance itself. Where they run is a decision for the user.

**Exit:** the functional slice map landed with identity parity; 4B bit-exact on truncated gates and
greedy-exact on one full-depth functional run.

### Phase 5 — On the F2 instance

This depends on the F2 host-interface bring-up (`project-plans/warmly-wading-whimbrel.md`,
Tracks D/E: the shell integration, the `--fpga` launch runner, the HBM data window loader), and
its multi-SM memory litmus steps (BRESP cross-port visibility and byte-disjoint writes from two
SMs into one line, ladder step 4) must pass before any multi-SM result here counts.

The host path shapes the decode loop. Host reads are mapped PCIe reads of order 40 MB/s, and the
HBM data window is closed while the machine runs (`resources/aws_f2_target.md` § The host path),
so per token the host does nothing but read B token ids after the launch chain finishes and stage
the next ids before the next one starts. Phase 1.6 is a prerequisite, not an optimization: any
per-token readback larger than the ids (logits above all) dominates the token time.

- **5.1** The 0.6B chain on hardware against the simulator's stage goldens, through the same
  sequencer as `--rtl-cl`.
- **5.2** The weight loader for multi-GB images through the HBM data window, per the Phase 3
  memory map. Staging is write-combined stores (~5.3 GB/s fabric ceiling on the window), so a
  4–8 GB image is a seconds-to-a-minute load, staged once and reused across prompts. Verify it
  on the device (a checksum kernel), not by reading it back: mapped readback at ~40 MB/s would
  take ~25 s per GB, minutes for the whole image.
- **5.3** The 4B demo driver: prompt in, greedy tokens streamed out, batch-1 and batched ×16,
  printing tok/s against the envelope table. The only per-token host read is the B token ids.
- **5.4** 8B, if Phase 4.5 allows; batched ×16 at ≈ 2.4K context at most (capacity).

**Exit:** a live Qwen3-4B generation on F2 matching the simulator token for token.

### Phase 6 — Performance, after correctness

These are levers, not commitments:
- the reduce-scatter norm exchange (Phase 3.2): ~5× less exchange read and 6× less redundant norm
  work at B = 16, for one extra `GBARRIER` per norm;
- the batch-1 chunked softmax split (Phase 3.1): exact, +2 `GBARRIER`s per layer, ~14 % at 0.6B
  T = 4K and ~3 % at 4B;
- fusing RoPE and QK-norm into the QKV epilog;
- overlapping the exchange with the next layer's weight staging;
- long-context softmax rescaling;
- kernel-side Kᵀ mirror maintenance, which is host-maintained at zero simulated cost today, a
  standing caveat.

(GQA tile packing across streams — G·B query rows sharing one KV tile — is not a lever: distinct
streams have distinct KV, so it violates the block-diagonal rule.)

The machine-side lever this plan surfaces is **a faster weight load with a variable-N `TMMA`
plus a wider SM port** (`resources/aws_f2_target.md` § Roofline). A wider array alone does not
pay: a 32×32 array draws ~37 B/cycle of operands at decode, past the SM's one 32 B/cycle port,
and at batch 1 the array's time is its weight-load cadence, not its MAC count. The lever also
raises the KV feed that bounds batched decode, since KV rides the same stream. A deeper
outstanding-read budget is its companion if the real controller latency proves long. It is
outside this plan's scope and would be its own decision, priced in port width, outstanding
reads and DSPs together.

## Decisions owed (user)

1. **Model family.** Qwen3 (recommended) or Llama-3.1/3.2. Phase 0 can run both at the 0.6B/1B
   rung if wanted.
2. **The quality bar** in 0.4 (proposed: ≤ 3 % perplexity, ≤ 1 point tasks).
3. **Batch-1 attention balance** (Phase 3.1) — now resolvable on cost alone, because both forms
   are bit-exact against today's reference with no reference-model change: the whole-head
   2/2/1/1/1/1 deal (no extra barriers) or the chunked-softmax split (+2 `GBARRIER`s per layer,
   ~14 % at 0.6B T = 4K, ~3 % at 4B). Recommended: ship the whole-head deal first, so the
   Phase 3 gate tests one partition, and add the split as a Phase 6 lever.
4. **Where the 4B/8B reference and long simulator runs live** (Phase 4 workstation note).
5. **Physical-authority re-designation** (the standing caveat in `resources/project_status.md`).
   This plan touches no RTL and does not depend on it.

## Spec and doc obligations (trigger-table walk, due with the implementing commits)

- **Phase 0:** `tools/` additions are listed in `README.md` Repository Layout; the
  `project_status.md` verdict register records the quantization quality verdict.
- **Phases 1–2:** new benches go in `README.md` and `project_status.md` (flagship table). Any new
  SFU table image goes in spec §2.3 and §9.2. `kernel_cc_programming_model.md` documents the
  attention and epilog idioms if new.
- **Phase 3:** the host memory-map convention goes in spec §6.8 (placement policy, in place) and
  `kernel_cc_programming_model.md` (multi-SM partition idioms).
- **Phase 4:** the functional slice map goes in spec §5.6 / §5.6.2 and `perf_sim_arch.md`, plus an
  `UNTESTED.md` entry until targeted tests land.
- **Every phase closeout:** rewrite `project_status.md` in place.

## Risks

- **W8A8 quality.** Qwen-family activation outliers. Phase 0 exists to retire this first.
- **Multi-GB functional memory** (Phase 4.1) touches every backend. Identity-map parity is the
  contract.
- **Validation cost.** Hours per token at 4B cycle-accurate. Truncated-depth gates are the
  mitigation; full-depth runs are explicit long runs only.
- **The 8 KV heads ↔ 6 SMs mismatch.** Resolved by decoupling attention from the projection
  partition (Phase 3.1). The residual is batch-1 attention imbalance, plus a third exchange per
  layer; the imbalance has an exact fix (the chunked softmax split) if it is ever worth two
  barriers per layer.
- **gwarp stack reservation.** Resolved 2026-10-09 (64 blocks); see Phase 3.0.
- **Host-side steps hidden in today's chain.** Embedding, head split/merge, KV append, the Kᵀ
  mirror and argmax are zero-cost host work in the GPT-2 benches. On F2 each would be a launch
  boundary plus mapped reads at ~40 MB/s (host-side argmax alone ~14–15 ms per stream per token).
  Phase 1.6 moves them on device, and until then the simulator's cycle counts flatter the chain.
- **Controller latency and memory-level parallelism.** Batch-1 decode is array-feed-bound only
  while the copy engine's outstanding reads cover the loaded round trip. At the assumed ~100 ns
  controller point the 16-buffer, 64-row-descriptor shape covers it; at twice that it reaches
  ~91 % of the feed and at four times ~68 %. The real latency is unmeasured until an instance
  hour; every decode number in the envelope inherits that assumption.
- **Batched decode is KV-feed-bound.** B = 16 throughput falls with context (0.6B: 227 → 56
  tok/s from T = 512 to 4K). The ×16 demo should quote its context length.
- **8B capacity.** At B = 16 the KV cache, not the weights, caps 8B at ≈ 2.4K context with the
  Kᵀ mirror.
- **Multi-SM memory assumptions untested on silicon.** The exchange and every epoch handoff rest
  on BRESP meaning cross-port visibility through the hardened crossbar, and byte-disjoint writes
  from two SMs into one line rest on ECC-off DM masking (spec §5.4). Both are litmus steps on the
  F2 bring-up ladder (`project-plans/warmly-wading-whimbrel.md`, step 4); a failure there blocks
  Phase 3's partitions on hardware.
- **Long-context fixed-point.** The softmax denominator overflows near 32K. Out of the first cut
  (4K context).

## Out of scope

- INT4/INT2 weights, which help capacity only on this array.
- MoE models.
- Floating point.
- A faster weight load, a variable-N `TMMA`, a wider SM port or a wider array (named as the
  follow-on lever).
- Speculative decoding.
- Contexts beyond 16K.
- Any RTL change. If Phase 5 finds a machine defect it is fixed under the F2 bring-up plan's rules.
