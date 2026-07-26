# Prefill software optimization: fused matmul epilogs + narrow-M lm_head

**Status: COMPLETE (2026-07-24).** Follow-on to the GPT-2 prefill/decode efforts
(`precious-tumbling-melody.md`, `quietly-caching-heron.md`). Goal: recover the
prefill cycles spent outside the tensor array — the standalone requant/GELU/
residual epilog launches (19.8% of the run), the int32-C DRAM round trips, and
the 64-row-padded lm_head — by CUTLASS-style epilog fusion into
`matmul_shared` plus a 16-row-sub-tile matmul variant. Everything lands
bit-exact: every existing golden gate (synth C++ goldens, per-layer resid1/2,
ln_f, last-token logits, decode traces) stays green.

## What shipped

1. **Fused-epilog `matmul_shared` builds** (`MM_FUSE` DEFINES; source
   unchanged, three new ELFs in `tests/gpt2_prefill_cc/`):
   - `MM_FUSE=1` PLAIN: `y8 = sat8(sra_round((acc+bias[c])*M[c], sA))` int8
     store (qkv).
   - `MM_FUSE=2` GELU: the fc1 pre-GELU-Q4.11 requant → `gpu_gelu` (|x|≥16
     passthrough) → post-GELU requant chain (fc1).
   - `MM_FUSE=3` RESID: PLAIN requant as the delta, then the `resid_add16`
     static16 carry add, int16 store; the int8 delta is never materialized
     (attn-proj → resid1, fc2 → resid2).
   The epilog math runs per TMEMRD row readback in a NOINLINE epilog with a
   NOINLINE per-element core; per-column bias/M load once per tile. Contract
   in `tests/matmul_shared_cc/matmul_fused_params.h`: arg2 = param block,
   arg3 packs `M | sA<<16 | sB<<24` (shifts must be warp-uniform-provable or
   the 64-bit variable-shift lowering's branches get instrumented).
2. **`MM_MT16` matmul build** (16-row per-warp sub-tiles, SM tile
   16·m_bands × 128, `M % (16·m_bands) == 0`, num_warps ≥ 4): the last-token-
   only lm_head runs M=32 over the last 32 ln_f rows instead of M=64
   (10.54M → 7.94M cycles). Unit CTests `matmul_shared_mt16_w8/_w4` cover
   K%128==0 and the ragged K%128==64 tail; bench flag `--mt16`.
3. **Chain integration** (`gpt2_prefill_chain.h`): `ChainElfs` grows
   `mm_fplain/mm_fgelu/mm_fresid`; `run_block` uses the fused chain when set
   (17 launches/block instead of 20), with per-mode shift-range validation.
   `GPT2_NO_FUSE=1` env forces the classic chain for A/B;
   `GPT2_STAGE_CYCLES=1` prints per-stage cycles/issued/mul/sfu.
   All five prefill/decode benches pass the fused ELFs; `gpt2_block_cc`
   deliberately stays on the unfused chain as the stage-granular verifier.
   Synth shift constants re-based (qkv/proj/fc2/gelu 22→33) to sit in the
   same side-of-32 ranges as the real manifest (contract below).

## Measured results (real weights, 8 warps, fixed backend)

| | baseline | fused + MT16 | delta |
|---|---|---|---|
| prefill total | 58,810,512 | **54,302,975** | **−7.7% (1.083×)** |
| per layer | 4.004M | 3.845M | −159k |
| lm_head | 10.541M | 7.938M | −2.60M |
| cycles/token | 919k | 848k | 163.2 → **176.8 tok/s** |

Stage classes after: matmul 74.9% (now includes the fused epilogs), attention
18.7%, LN 6.3%, resid 0.2% (embedding only), epilog 0%. Fusion also deletes
~45 MB of int32-C write+read DRAM traffic per prefill (see the dramsim3
number in the perf summary appended below).

## The two hard lessons (why fusion ≠ the predicted 1.6–1.7×)

The first fused build was a net **regression** (61.09M): the epilog math as
naively compiled cost more inside the matmul than the standalone launches it
replaced. Two codegen fixes made it net-positive:

1. **The widening-multiply pitfall.** At `-O1` riscv-gcc lowers
   `(int64_t)i32 * (int64_t)i32` as a FULL 64×64 DImode multiply — 4 MUL-unit
   ops instead of the widening `mul`+`mulh` pair. On the single-slot 4-lane
   multiply unit (8-cycle occupancy per op) that doubles every requant's MUL
   pressure. Fix: force `mulh` via inline asm (`mmf_mulh32`).
   `layernorm_full_kernel.c` had already dodged this with its
   `(int64_t)c * (uint32_t)r` comment; `attention_head_kernel.c` compiles
   clean (7 static muls). Check `.s` output whenever writing 64-bit fixed-
   point math in kernel_cc.
2. **Side-of-32 shift specialization.** The branch-free generic 64-bit
   round-shift funnel costs ~18 instructions; but every fused shift is
   statically one-sided: qkv/proj/fc2 `sA` ∈ [38,42] and gelu `sB` ∈ [35,37]
   (high-word-only, ~4 ops), fc1 `sA` ∈ [28,31] and resid `s16` ∈ [20,31]
   (two-word funnel, ~9 ops). The per-mode contract ([33,63] vs [1,31]) is
   encoded in `matmul_fused_params.h` and host-asserted in `run_block`.

After both fixes the synth A/B is positive on every stage (qkv −11.5k,
proj+resid1 −9.0k, fc1+gelu −8.4k, fc2+resid2 −9.1k per layer at synth dims).

> **Follow-up:** the warp-specialization-vs-TMEMST question below has been
> resolved by a measured design study — see
> `project-plans/epilog-overlap-design-study.md` (verdict: reject warp
> specialization; TMEMST is the right assist at ~1.21× cumulative, but a
> dual-issue front end is the larger lever at ~1.35×, ~1.5× combined).

## Findings that gate further prefill speedup (recorded levers)

1. **TMEMRD auto-interlock blocks same-warp epilog/compute overlap.** The
   fused epilog still runs BETWEEN tiles — while it runs, the array idles
   (beyond the ~2k-cycle final-batch drain it hides under). Deferring the
   epilog into the next tile's round loop (true CUTLASS software pipelining,
   using 16-row sub-tiles to ping-pong TMEM rows 0–15/16–31) is impossible
   from the same warp: TMEMRD is ineligible while the warp's outstanding-
   tensor counter is nonzero (spec §4.8), and the round loop keeps 8–16 TMMAs
   in flight by design. Paths if this is ever wanted:
   - **Warp specialization** (software): dedicated epilog warps whose tensor
     counters stay zero, reading producer warps' TMEM rows via TMEMBASE, with
     barrier-count matching. Major `matmul_shared` rewrite; halves the
     compute-warp TMEM area (AI drops) — needs its own study.
   - **`TMEMST` (hardware, pause point #1's dual-of-TMEMLD):** an async
     TMEM→SMEM burst through the orchestrator FIFO would retire in program
     order with TMMAs and let the SIMT side epilog from SMEM with no
     interlock. This is now the strongest justification recorded for TMEMST.
2. **lm_head is B-bandwidth-bound, not M-pad-bound, below M=32.** MT16 at
   M=32 measured 7.94M cycles ≈ 38.6 MB of weight traffic at ~4.9 B/cyc —
   staging/LDST-limited, not array-limited. A true M=16 1×8-warp grid (N_t
   = 256) does not fit SMEM double-buffered (36 KB > 32 KB) and would gain
   ~nothing. Further lm_head cycles come only from wider LDST issue or
   top-k-aware vocab pruning (software, approximate — out while bit-exactness
   is the contract).
   **[SUPERSEDED 2026-07-26, post-copy-engine
   (`project-plans/swiftly-ferrying-osprey.md`).]** The copy engine deleted
   the ~4.9 B/cyc staging wall this verdict rested on: the M=32 lm_head then
   measured 5.26M cycles at ~235/256 MACs/cyc — **array-bound on padded
   rows**. The M=16 step this finding waved off is reachable without the
   rejected 1×8 grid: the shipping MT16 build at **num_warps=4** is a 1×4
   grid (N_t=128, M % 16), measured 2,666,322 cycles at the lm_head shape
   (1.97×). The prefill bench's real-mode lm_head launch now uses it
   (4-warp launch override, M pads to 16); real prefill 50.71M → 48.11M,
   bit-exact. Below M=16 is the ISA floor (16-row TMMA tiles) — hardware
   territory, and on honest DDR3 (~10.7 B/cyc) the M=16 lm_head already
   sits near the 38.6 MB weight-streaming wall, so row-masked TMMA pays on
   decode, not here.
3. **Attention (18.7% of the fused run) has no micro-fix left**: 86.6% issue
   occupancy, 7 static muls, SFU 4k/70k cycles. Halving it is an algorithmic
   restructure (fewer softmax passes / packed int8 stores / two rows per
   wave), unattempted here.
4. Headroom accounting vs the pre-effort prediction: the 1.6–1.7× estimate
   assumed the epilog instruction stream could overlap the matmul's ~28% idle
   issue slots. Finding #1 shows that overlap is ISA-blocked from the same
   warp, capping pure-software fusion at roughly what was achieved plus the
   attention/LN restructures.

## Perf summary (appended post-measurement)

- Fixed backend: 58,810,512 → **54,302,975** (1.083×; 176.8 tok/s @150 MHz).
- dramsim3 DDR3-800: 61,831,336 → **55,651,070** (**1.111×**; 172.5 tok/s) —
  the honest-memory win exceeds the fixed-backend one because the int32-C
  round-trip traffic is deleted; the dramsim3 premium over fixed narrows
  from +5.1% to +2.5%.
- Full regression + workload benchmarks green; every stage gate bit-exact
  (prefill logits, 4-step decode trace, block bench unfused path).
