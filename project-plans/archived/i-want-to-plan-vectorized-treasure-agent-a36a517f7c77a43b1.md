# Shared Memory (Scratchpad) — Implementation Design

Per-SM NVIDIA-style 32-bank word-interleaved scratchpad. Word-only, GPR-only,
no sync, bank-conflict variable latency, reuses the AGU path via a second
decoupling FIFO. Read-only design — no code written.

(Body authored below by the planning session.)
