# Sketch: GPT-2 Autoregressive Decode + KV Cache (`quietly-caching-heron`)

**Status: SKETCH ONLY — not scheduled.** This is the follow-on plan stub required by
`precious-tumbling-melody` Phase 4's exit criterion. It records the shape of the work and
the known problems so the effort can be scoped when the user green-lights it.

## Goal

Autoregressive greedy generation on the simulator: prefill the fixed prompt (done —
`gpt2_prefill_cc`), then decode N tokens one at a time with a KV cache, each step's
argmax fed back as the next input. Exit: generated token ids match the Phase-0 tool's
fixed-point greedy decode (add a `decode` subcommand to `tools/gpt2_model.py` to produce
that golden trace first — Phase 0 analog).

## Known problems (in expected difficulty order)

1. **GEMV-shaped matmuls.** Decode processes 1 token; every projection is [1×K]·[K×N]
   padded to the 16-row A-tile — the array runs at ≤1/16 utilization by design (spec §9.1
   "GEMV is inefficient by design"). First version accepts this; the measurement decides
   whether a hardware lever (narrow-N tile mode, or batching 16 decode streams) is worth
   pricing. This is the likeliest hardware-pause candidate of the effort.
2. **KV cache layout.** K must live in B-tile-consumable form and grow by one key per
   step. Appending a key = scattering one column into the 256-B tile structure (or
   keeping K row-major and re-staging the tile band each step — at T≤1024 the re-stage
   may be cheaper than clever layouts; measure before designing). V appends are row-major
   friendly. Cache lives in the 512 MiB map's scratch region (per layer:
   2 × T_max×768 int8 ≈ 1.5 MB at T_max=1024 → ~18 MB for 12 layers — fits).
3. **Causal softmax at growing T.** `softmax_causal`/`attention_head` are compile-time
   T=64. Decode needs scores [1×T_cur] — a much simpler row-softmax (no matrix), but
   variable-length reductions (uniform-guarded tail lanes, 2b idioms carry over).
4. **Per-step host loop + argmax.** Sequencer already supports it; lm_head every step is
   the dominant cost (~10.5 M cycles at prefill shape — GEMV-shaped it drops, but stays
   the big matmul). Greedy argmax host-side first; sampling out of scope.
5. **Quantization at decode positions.** V3 recipe is position-independent (static
   scales), so no new calibration is expected; verify with the Phase-0 tool's decode
   golden before building kernels (the attention-sink token is already in the prompt).

## Non-goals (this sketch)

Sampling temperatures/top-p, batch decode, prompt lengths ≠ 64, on-device layer fusion,
KV-cache quantization below int8.
