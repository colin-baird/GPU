# Plan: Llama/Qwen3-class LLM bring-up on the multi-SM F2 machine — Qwen3-0.6B → 4B → 8B

## STATUS (2026-10-09): OPENED — nothing executed

Plan written at the user's request after the platform reframing: the DE-10 Nano is dropped, and the
AWS F2 node is the primary bring-up target: **6 SMs**, two per SLR, with 16 GB of HBM2e. 8 SMs are
capacity-bound on the VU47P (`resources/aws_f2_target.md`), so every partition in this plan is
designed for 6. Phase 0 (quantization
feasibility) is the first step and needs no machine changes. The open decisions are listed under
**Decisions owed** and none blocks Phase 0.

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

Two properties of the machine, not the model's popularity, decide the choice. Spec §9.3 is the
argument's home, and `resources/aws_f2_target.md` § Roofline has the per-SM-count numbers:

1. **Batch-1 decode is bound by the tensor array's weight feed (16 B/cycle per SM), not by HBM.**
   Decode time ≈ weight bytes / (N_SM · 16 B · f · η). The measured GPT-2 decode kernel runs at
   η ≈ 0.69: 11.2M cycles per token for ~124 MB of weights on DDR3. **Capability per weight byte
   is therefore the figure of merit.** Batching up to 16 streams is 16× the work at the same weight
   traffic.
2. **Capacity, not bandwidth, sets the size ceiling.** 16 GB of HBM holds the INT8 weights, the
   KV cache (plus the decode-attention Kᵀ mirror) and the activation and exchange buffers. One SM
   names a 4 GB window of eight 512 MB slices, of which 2 GB is local to its own pseudo-channel
   group under the default placement. A multi-GB model is therefore tensor-parallel across SMs.
   Per-SM weight shards fit inside the 2 GB local half at every rung (~1.3 GB at 8B on 6 SMs),
   so weight traffic stays off the crossbar's lateral links. Six SMs own 24 of the 32
   pseudo-channels (12 GB). The other 8 pseudo-channels (4 GB) belong to no SM's segment and
   are the natural home for the shared slices: exchange slots, the embedding table, inputs and
   outputs.

### The ladder

Configs are from memory and **Phase 0's first task is to verify each against the published
`config.json`**:

| | hidden | layers | Q / KV heads | head dim | FFN | vocab | params | INT8 bytes read per decode token | KV per token (INT8, + Kᵀ mirror) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 1024 | 28 | 16 / 8 | 128 | 3072 | 151,936 (tied) | ~0.60 B | ~0.60 GB | 56 KB (+28) |
| **Qwen3-4B** | 2560 | 36 | 32 / 8 | 128 | 9728 | 151,936 (tied) | ~4.02 B | ~4.02 GB | 72 KB (+36) |
| Qwen3-8B | 4096 | 36 | 32 / 8 | 128 | 12288 | 151,936 (untied) | ~8.19 B | ~7.57 GB (storage 8.19) | 72 KB (+36) |

Every matmul dimension is a multiple of 16, so nothing pads on the array.

**Expected throughput** below is from the weight-feed formula with η = 0.65 for decode, and from
peak MACs with 50 % utilization for prefill. The GPT-2 prefill measures ~48 % on one SM. These are
upper bounds that exclude attention, which grows with context, so they are not measurements.

The 250 MHz column is the shell's clock recipe; the 6-SM build routed there at −1.343 ns and is
not yet closed. The 300 MHz column is the seed-dependent ceiling the fabric generation suggests:

| | batch-1 decode, 6 SM @ 250 | batch-1 decode, 6 SM @ 300 | B=16 aggregate (≤16×) | prefill, 6 SM @ 250 |
|---|---|---|---|---|
| Qwen3-0.6B | ~26 tok/s | ~31 tok/s | ≤ ~420–500 tok/s | ~430 tok/s |
| Qwen3-4B | ~3.9 tok/s | ~4.7 tok/s | ≤ ~60–75 tok/s | ~50 tok/s |
| Qwen3-8B | ~2.1 tok/s | ~2.5 tok/s | ≤ ~33–40 tok/s | ~28 tok/s |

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
  - decode, as a G-row tensor tile per KV head at batch-1 and G·B rows at batch B. This
    generalizes the shipped tensor decode-attention arm. Keep the block-diagonal rule:
    per-(KV head, stream) blocks, never a cross-stream shared-K GEMM.
- **1.5** Large-vocab LM head GEMV and the two-level argmax. Argmax is host-side in the GPT-2
  benches today.
- **1.6 Move the host-side chain steps on device.** The GPT-2 chain does several steps on the host
  at **zero simulated cost**:
  - the embedding gather (`wte_q[id]` + `wpe_q[t]`);
  - the per-head Q/K/V split and context merge (byte copies in `run_block`);
  - the KV-cache append;
  - the Kᵀ mirror maintenance;
  - the argmax.

  At 4B on F2 every one of these would be a per-layer PCIe round trip through a ~5 GB/s window.
  Each becomes a kernel, or is folded into an epilog: KV append and head split into the QKV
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
      15}, and 22/22/21/21/21/21 at B = 16, about 5 % imbalance.
    - **At batch 1, a unit is one whole KV head**, dealt 2/2/1/1/1/1. That doubles the attention
      time on two SMs, which costs little while attention is a small share of a short-context
      decode step. It is exact against today's reference.
    - The balanced alternative is to split each head's sequence into chunks across SMs and merge
      partial softmaxes. That is **not** automatically bit-exact: the fixed-point rescale of a
      partial sum by its chunk max does not commute with summation. It is adopted only if the
      measured attention share warrants it, and it needs the reference model to define the chunked
      combine first.
  - **Moving Q/K/V from the projection owner to the attention owner** is a small all-gather
    (q + 2·kv bytes × B per layer, ~6 KB × B at 8B), so there are **three exchanges per layer**.
  - Integer addition is associative, so the reduced partials are **bit-identical** to the
    single-SM reference whatever the SM count or order. Bit-exactness against the Phase 2
    single-SM run is the gate.
- **3.2 The exchange.**
  - Two all-reduces per layer, after `o_proj` and after `down`. Each SM writes its INT32 partial
    `[B × hidden]` to an owned slot, `GBARRIER`, then every SM reads all N partials and computes
    residual + RMSNorm redundantly. That is N × hidden × 4 B per token per SM: 96 KB at 8B on
    6 SMs, negligible.
  - Slots are **ping-ponged by layer parity**. A §5.4 epoch forbids reading another SM's
    same-epoch writes, and the next layer's writes land in the same epoch as this layer's reads.
  - Three exchanges per layer is about 108 barriers per token at 36 layers. Price them on the lockstep machine; the estimate is
    under 1 % of a token.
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
    slices at the lateral-link derate.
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
- **4.5 8B in the simulator** where the workstation allows (see the note below).

**Workstation note.** The devcontainer has 13 GB of RAM and ~26 GB of free disk. That is enough
for 0.6B and tight for 4B: the BF16 download is ~8 GB, the INT8 image 4 GB, and a 4 GB+ in-RAM
backing store unless file-backed. It is **not enough for 8B**: the BF16 download is ~16 GB and the
INT8 image ~8 GB. 8B reference runs and simulator runs belong on the F2 build host (m6i.4xlarge,
64 GB) or the F2 instance itself. Where they run is a decision for the user.

**Exit:** the functional slice map landed with identity parity; 4B bit-exact on truncated gates and
greedy-exact on one full-depth functional run.

### Phase 5 — On the F2 instance

This depends on the F2 host-interface bring-up (`project-plans/warmly-wading-whimbrel.md`,
Tracks D/E: the shell integration, the `--fpga` launch runner, the HBM data window loader).

- **5.1** The 0.6B chain on hardware against the simulator's stage goldens, through the same
  sequencer as `--rtl-cl`.
- **5.2** The weight loader for multi-GB images through the HBM data window, per the Phase 3
  memory map, with readback verify. Host-side staging bandwidth (~5 GB/s ceiling on the window)
  makes a 4–8 GB image a seconds-to-a-minute load. It is staged once and reused across prompts.
- **5.3** The 4B demo driver: prompt in, greedy tokens streamed out, batch-1 and batched ×16,
  printing tok/s against the envelope table.
- **5.4** 8B, if Phase 4.5 and capacity allow.

**Exit:** a live Qwen3-4B generation on F2 matching the simulator token for token.

### Phase 6 — Performance, after correctness

These are levers, not commitments:
- GQA tile packing in batched decode (G·B rows per KV head);
- fusing RoPE and QK-norm into the QKV epilog;
- overlapping the exchange with the next layer's weight staging;
- long-context softmax rescaling;
- kernel-side Kᵀ mirror maintenance, which is host-maintained at zero simulated cost today, a
  standing caveat.

The machine-side lever this plan surfaces is a **wider tensor array** (32×32 or two arrays per
SM). It would draw on the ~14× HBM headroom per SM. It is outside this plan's scope and would be
its own decision priced in DSPs.

## Decisions owed (user)

1. **Model family.** Qwen3 (recommended) or Llama-3.1/3.2. Phase 0 can run both at the 0.6B/1B
   rung if wanted.
2. **The quality bar** in 0.4 (proposed: ≤ 3 % perplexity, ≤ 1 point tasks).
3. **Batch-1 attention balance** (Phase 3.1): accept the whole-head 2/2/1/1/1/1 deal, which is
   exact today, or require the chunked-softmax merge from the start, which needs a reference-model
   change.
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
  layer.
- **gwarp stack reservation.** Resolved 2026-10-09 (64 blocks); see Phase 3.0.
- **Host-side steps hidden in today's chain.** Embedding, head split/merge, KV append, the Kᵀ
  mirror and argmax are zero-cost host work in the GPT-2 benches, and they would be per-layer PCIe
  round trips on F2. Phase 1.6 moves them on device, and until then the simulator's cycle counts
  flatter the chain.
- **Long-context fixed-point.** The softmax denominator overflows near 32K. Out of the first cut
  (4K context).

## Out of scope

- INT4/INT2 weights, which help capacity only on this array.
- MoE models.
- Floating point.
- A wider tensor array or a second array (named as the follow-on lever).
- Speculative decoding.
- Contexts beyond 16K.
- Any RTL change. If Phase 5 finds a machine defect it is fixed under the F2 bring-up plan's rules.
