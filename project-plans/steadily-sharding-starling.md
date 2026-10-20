# Plan: GPT-2 inference across N SMs (tensor-parallel, simulator first)

## STATUS (2026-10-19): EXECUTED — all eight steps landed in one change

Every GPT-2 chain runs tensor-parallel at `--num-sms=N`, bit-exact at 1/2/3/5/6 SMs on the
lockstep machine and at 2 SMs on the Verilated CL core. Measured results (8 warps per SM,
the full table is in `resources/project_status.md` § Flagship Measured Numbers):

- **Real prefill, T = 12, six SMs:** 51.0M → 10.26M cycles on fixed (5.0×) and 54.0M → 11.14M on
  `hbm_f2` (4.8×). The projections scale ~5× per layer. The decomposed attention arm went from
  4.96M (one head per launch) to 1.08M (slot rounds).
- **Real batch-1 decode step, six SMs, `hbm_f2`:** 16.8M → 5.25M (3.2×) with weights placed,
  6.03M unplaced. The elementwise one-row tail grows to ~22 % of the step and is the next lever.
- **Real B = 4 decode step, six SMs, fixed:** 17.96M → 5.39M (3.3×).

Deviations from the accepted defaults, and why:

- **N = 1 is not cycle-identical.** The kernels read `sm_id`/`num_sms` at run time instead of
  shipping multi-SM ELF variants, so every single-SM gate also checks the sharded code. The cost
  at one SM is recorded in `resources/project_status.md`.
- **The RTL check is the two-SM CL core (`--rtl-cl --num-sms=2`), not the bare `rtl_soc`
  backend.** A chain needs a persistent machine with relaunch, which only the CL core has, and
  it contains `soc_top`.
- **Placement replicates the weights per SM** instead of laying out per-SM shards: GPT-2's
  118 MB fits six times over. True shards are owed for the 4B/8B rung.
- **The decomposed arm keeps one head per launch, split over the machine, when heads < SMs**
  (measured better at long T). The fused arm, which cannot split a head, always uses rounds.

Implementation decisions recorded where the code lives: the three work-sharing idioms
(`resources/kernel_cc_programming_model.md`); the slot word (`kernel_cc/include/gpu_slot.h`);
the slice-1 weight base and the attention-slot region (`tests/gpt2_prefill_cc/gpt2_layout.h`).

The user asked for the multi-SM GPT-2 inference kernels, with the defaults below accepted and no
plan-review cycle. This is the GPT-2 rehearsal of the Qwen3 plan's tensor-parallel phase
(`project-plans/boldly-scaling-skua.md` Phase 3): every GPT-2 dimension divides evenly over 6 SMs,
so the decomposition can be gated bit-exact before a new model's operators exist.

## Decisions (user-accepted defaults, 2026-10-19)

1. **Scope:** prefill, single-stream decode and batched decode, in that order.
2. **Decomposition — tensor-parallel.** Every matmul is column-parallel in whole SM tiles: SM s
   owns a contiguous block of the output's 128-column tiles, so it reads only its own weight
   columns. With launch boundaries as the sync, row-parallel `o_proj`/`fc2` (INT32 partials and
   an all-reduce) buys nothing yet: the next stage reads the output from memory either way.
   Elementwise stages (LN, requant, residual, softmax, context epilog) deal rows over the
   SM-global warp grid. Decode attention deals its (head, stream) units over the SM-global
   warp grid. Prefill attention is dealt by head.
3. **Sync = the launch boundary.** A multi-SM launch ends at the CSR's DONE join (every SM
   drained, every posted write completed) and the next launch flash-invalidates every L1
   (spec §5.3, §6.8). That is a grid-wide barrier, so the chain needs no `GBARRIER` yet. Fusing
   stages behind `GBARRIER` is a later performance lever.
4. **SM counts gated:** N = 1, 2 and 6, plus N = 3 as the uneven-split case.
5. **Backends:** the lockstep perf sim is the main gate; one short `rtl_soc` 2-SM prefill
   differential is the RTL check.
6. **Placement is in scope.** Under `hbm_f2`'s `local` slice map, any SM-local address in
   slices 1–3 (`[0x2000_0000, 0x8000_0000)`) is on the reading SM's own pseudo-channel, and
   slice 0 is one pseudo-channel shared by every SM. Weights are read-only and each SM reads
   only its own column block, so the host places the whole transposed weight set in slice 1
   and replicates it per SM (spec §5.6.2's read-shared replication, ~120 MB × 6 for GPT-2). The
   simulator's single functional image stands for every SM's identical copy. Activations,
   the KV cache and the exchange buffers stay in the shared slices.
7. **Short runs only:** synth prefill T = 40 (one T = 160 case), real prefill T ≈ 8–16,
   decode 2–3 steps, batched B = 4 × 2 steps. Nothing long enters `check`.
8. **Done =** bit-exact against the existing goldens at every N, a measured N = 1/2/6 table
   under `hbm_f2` with placement, multi-SM entries in the workload sweep.

## Steps

1. **Multi-SM launch sequencer.** `run_launch` drives a `MultiSmMachine` when
   `config.num_sms > 1`: sibling functional models over the bench's one memory image (each
   SM's TMEM/SMEM/lookup table private and persistent across launches), one soc memory port
   per SM, the shared HBM fabric under `hbm_f2`. The launch's cycle count is the machine's.
2. **SM-aware kernels, one ELF set.** The kernels read `sm_id`/`num_sms` at run time, so every
   existing single-SM gate also exercises the sharded code at N = 1. This costs N = 1 a few
   instructions per launch instead of keeping it cycle-identical; the delta is measured and
   recorded.
3. **Prefill** at N = 1/2/3/6, synth and real, bit-exact.
4. **Decode and batched decode** at N = 1/2/6, bit-exact.
5. **Head-parallel prefill attention** (one head per SM per launch round).
6. **Placement:** lazily committed functional memory, the weight region in slice 1, `hbm_f2`
   runs at N = 1/2/6.
7. **`rtl_soc` 2-SM short-prefill differential.**
8. **Benchmarks, docs, regression, commit.**

## Out of scope

Row-parallel projections with INT32 all-reduce, `GBARRIER`-fused stages, the chunked
softmax split, and device-side KV append/argmax. These are performance levers for after
correctness, shared with the Qwen3 plan.
