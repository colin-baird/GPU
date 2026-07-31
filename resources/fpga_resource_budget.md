# FPGA Device-Resource Budget (DE-10 Nano, Cyclone V SE 5CSEBA6)

On-chip memory (M10K block) and DSP audit for the single-SM design, at the
**post-capacity-migration defaults** (TMEM 512 rows / 64 KB, SMEM 8192 words /
32 KB, L1 256 lines / 32 KB). This is the reference for "does the design still
fit the DE-10 Nano?"

> **Caveat — read first.** Every M10K count here — and every DSP-block count
> in the [DSP budget](#dsp-budget) section below — is an **estimate from
> block-geometry rules, not a Quartus fitter report.** The two M10K lines
> carrying the most estimation risk are **GPRF (64)** and **L1 (32)**, both
> port/width-driven: if either needs true dual port (which caps at ×20, so a
> ×32 structure must width-pair) it doubles, putting
> the total at **~306 blocks (≈55%)**. That still fits, and changes no sizing
> decision. The DSP estimate carries comparable risk (§ DSP budget: it assumes
> 3 packed INT8 multipliers per variable-precision block, unverified) — **back
> all of these numbers with a real synthesis run before quoting them anywhere
> load-bearing.**

## M10K block audit

The Cyclone V SE 5CSEBA6 has **≈557 M10K blocks** (5,570 Kbit ≈ 5.5 **Mbit**,
not MByte). Current per-structure estimate:

| Structure | Geometry | Logical | M10K | Block util |
|---|---|---|---|---|
| GPRF | 32 banks × 256 words × 32b, 2R1W (2 replicas) | 32 KB | 64 | 100% |
| L1 data | **256** lines × 128 B, 1024-bit extract width | **32 KB** | 32 | **100%** |
| SMEM | 32 banks × **256** words × 32b | **32 KB** | 32 | **100%** |
| TMEM | 32 banks × **512** rows × 32b | **64 KB** | **52** (**FIT-CONFIRMED 2026-07-30**, was 64 by per-instance geometry — see the packing note under Planned physical organization) | ~98% |
| IMEM | 2048 × 32b | 8 KB | 8 | 100% |
| SFU table | 1040 × 32b, **one shared true-dual-port BRAM** for both lanes (spec §2.3.4: "one true-dual-port BRAM36... each +2 lanes adds one BRAM36 replica") | 4 KB | 6 | ~68% |
| Reconvergence stack, FIFOs, MSHRs | — | ~36 Kb | ~12 | — |
| Tensor orchestrator FIFO | 128 entries × **48 b** RTL command records — **record width pinned 2026-07-31** as `tensor_pkg::tensor_cmd_t`: op type 2 b + warp 3 b + issue-resolved TMEM row 12 b + `tmma_hi` 1 b + two SMEM byte bases 15 b each (the sim `TensorOp`'s extra fields — the raw `imm12`, pc, raw instruction, issue cycle — are trace/debug-only and RTL omits them). `tensor_fifo_depth`, 2026-07 wait_group sizing; the old 16-deep FIFO fit in registers. The command front-end (`rtl/core/tensor_cmd_fe.sv`) wraps this queue with a second, **flop-based** queue — the 8-entry in-flight queue holding taken-but-not-completed ops, an `rtl/common/fifo_reg` at 8 × 48 b ≈ 384 FF — which adds **no** M10K and no DSP; probe `rtl-tensor-cmd-fe` (P8) **FIT-CONFIRMED 2026-07-31**: M10K still 2 / 0 DSP, 293 ALM / 557 regs, slack +0.734 ns — the in-flight queue stayed in flops (memory inference would be a rule-2 violation) and the packed-struct port is Quartus-accepted | 6 Kb | **2** (48 b exceeds the M10K's widest ×40 SDP mode, so the backing store width-pairs; probe `rtl-fifo-ram` (P7) **FIT-CONFIRMED 2026-07-31**: 2 M10K / 0 DSP, slack +0.968 ns) | — |
| Tensor operand staging buffer | 2 tile-pair slots × (256 B weight tile + 256 B activation tile) = **1 KB ≈ 8 Kb of fabric REGISTERS**, plus a two-stage read-out (registered one-hot select → 40-term AND-OR mux, two ports) and a 1,024-bit-wide write path (`rtl/core/tensor_stage.sv`, spec §4.6.1). **Deliberately not block RAM — see the verdict below.** Probe `rtl-tensor-stage` (P9) **FIT-CONFIRMED 2026-07-31** (third fit, after the read-out split and a probe-harness re-pipeline): 0 M10K / 0 DSP / 4,598 ALM / 10,191 regs (~1.1 K probe scaffolding), fitter Successful, worst setup slack **+0.067 ns** — 150 MHz closed on a THIN margin; re-check at the cluster fit | 1 KB | **0** | — |
| Copy engine | 8 × 128 B line buffers (`copy_engine_max_inflight`, spec §4.6.2) + 16-entry command FIFO (~110b RTL descriptor records: two bases, stride, packed shape, warp; sim extras are trace-only) ≈ 8 Kb + 1.8 Kb | ~1.3 KB | ~2 | — |
| **Total** | | | **≈210** | |

**≈210 of ≈557 M10K blocks (≈38%).**

### Verdict — the operand staging buffer is FLOPS, not M10K or MLAB (2026-07-31, settled; do not re-litigate)

**Decision: a flop array.** ~8 Kb of fabric registers, CE-gated by the freeze
discipline and read out through muxes. Contract rule 2 is satisfied trivially:
no RAM, no ROM, no wide multiply, so no `rtl/prim/` wrapper is instantiated and
none is owed.

**Why the M10K form was rejected — geometry, not preference.** A fill read is a
whole aligned bank row: `shared_mem_banks × 32 b` = **1,024 bits landing in one
cycle** (spec §4.6.1's full-bandwidth fetch), and the fill schedule is pinned
with no drain slack, so the write cannot be spread across extra cycles. The
M10K's widest simple-dual-port port is **×40** (CV-52002 Tables 2-6/2-7, quoted
in the `prim_ram_sdp` header), so a 1,024-bit write port would need ~26 blocks
ganged **purely for width** on a structure holding 8 Kb total — and the read
side, which must serve 128-bit tile rows on two ports at once, would need its
own gang on top. That is roughly 5% of the device's M10K population spent to
store 1 KB.

**Why MLABs were rejected.** They would mean a new `rtl/prim/` wrapper — four
artifacts, documented power-up and read-during-write semantics, its own fit
assertion — for 1 KB of storage, on the tree's least-load-bearing memory.

**What the flop form costs instead.** ~8 K registers plus two SLOTS·DIM read
muxes and the 1,024-bit write fan-out. **The mux, not the storage, was the
risk** — and P9's first pass confirmed it: 0 M10K / 0 DSP / 4,211 ALM /
9,966 regs, fitter Successful, but **−0.341 ns**, with the unit's own worst
path `{a,w}_swz_q → {a,w}_rd_data_q` at **−0.267 ns** (swizzle-key XOR + 32:1
select + 128-bit mux + bypass qualification in one cycle). The pre-approved
remedy was applied **2026-07-31**: the read-out is now two cycles — a
registered one-hot SELECT stage (key forward mux → XOR un-permutation → 5:32
decode → 40-bit one-hot, plus the bypass compare) feeding a flat AND-OR MUX
stage — so the sequencer's read-index lead becomes 2 and `str_ready_next2`
replaces `str_ready_next`. **The storage medium did not change and does not
need to: the ×40 SDP port limit above is unmoved by any timing result.** Cost
of the split is +82 registers. (P9's *worst* path, −0.341 ns, was the probe
harness's own single-cycle stimulus-decode + 350-bit fold XOR, not the design;
the harness now registers its decode and pipelines the fold.)

*(SFU table sizing: TDP caps native block width at ×20 — 512×20 is the widest
true-dual-port mode; the ×32/×40 modes are SDP-only (CV-52002 Tables 2-7/2-8,
quoted in the `prim_ram_sdp` header) — so a 32-bit-wide shared table needs
width-paired blocks, 16 of each block's bits used per pair at 512 words deep
(8,192 usable bits / 16 bits) → `ceil(1040/512) = 3` pairs = **6 M10K blocks**,
~68% filled. The alternate, non-shared reading — 2 independently-ported
lanes, each its own private ×32 single-port copy at `ceil(1040/256) = 5`
blocks — would instead total **10 blocks**. Spec §2.3.4 ("one true-dual-port
BRAM36... each +2 lanes adds one BRAM36 replica") specifies the shared
reading, used above.)*

## Why the 128 → 256 word/bank doublings cost zero blocks

The M10K geometry rules that made *that* migration free (and, by the same
arithmetic, why the later **TMEM 256 → 512** does not — see below):

- One M10K holds **10,240 bits raw / 8,192 usable** bits in its native **×32**
  configuration — i.e. **256 words × 32 bits**. (Max width is ×20 in true-dual-
  port mode — 512×20; the ×32/×40 modes are SDP-only.)
- A per-bank structure occupies **at least one block per bank**, and one block
  spans **256 words** natively at ×32.
- Before the migration, SMEM and TMEM banks each held **128 words = 4,096 bits**
  — **half** the block. They already cost one M10K per bank (the one-block-per-
  bank minimum), so the second half was simply unused.
- **Doubling either to 256 words/bank fills that unused half — zero additional
  blocks.** SMEM 16 → 32 KB and TMEM 128 → 256 rows both move from 50% to 100%
  M10K utilization at the same 32 blocks apiece.
- **The L1 data array is the same story, only more so.** Its 1024-bit extract
  width forces 32 parallel blocks, each contributing 32 bits per line — so each
  128 B line consumes one word in every block. At 32 lines (4 KB) the blocks
  sat at 12% depth; growing to **256 lines (32 KB) fills all 256 words per
  block at the same 32 M10K** — the direct-mapped index widens from 5 to 8
  bits, the tag shrinks correspondingly, and no new comparators or ports are
  added. This is the whole reason the
  64×128 re-tile (which needs 24 KB SMEM and 256 TMEM rows) carries no BRAM cost
  and why the previously-planned IMEM 8 → 16 KB bump (+8 M10K) was **retired** —
  `TMEMBASE` collapsed the duplicated warp arms, so `.text` no longer overflows
  8 KB.

### Why TMEM 256 → 512 rows is *not* free (+32 M10K)

The free-doubling argument above runs out at exactly one block per bank. A
TMEM bank at 256 rows × 32b holds **8,192 bits = one M10K, 100% filled** — the
unused half is gone. Going to **512 rows × 32b = 16,384 bits** therefore needs
a **second block per bank**: TMEM **32 → 64 M10K**, the single largest line
item in the audit after GPRF, and the reason the total moved ≈190 → ≈222.
Depth-cascading two ×32 blocks per bank adds only the high address bit's
block-select mux and no extra ports, so the 1R1W obligation of spec §7.1 is
unaffected. The capacity buys per-warp accumulator **double-buffering** — two
256-row parities, so a warp's epilog can read one parity's retired rows while
the array accumulates the next SM tile into the other (spec §7.1, §9.1).

**Planned physical organization.** Those two blocks per bank are not a depth
cascade in the RTL: TMEM is built as **2 row-parity slices per bank × 32 banks
= 64 instances of `prim_ram_sdp` at 256×32**, splitting even from odd rows so
the accumulate read-modify-write (which needs 1R+1W of its own, on top of
`TMEMRD`'s read) alternates parities every drain cycle. **M10K total is
unchanged at 64** — the slices are exactly the two blocks the depth cascade
would have cost, differently addressed. A **4-way split (halves × parity) was
evaluated and rejected**: 128-row slices only half-fill an M10K, so the same
capacity would cost **128 blocks (+64)**, and the conflict-freedom it buys is
already delivered by the issue-time parity gate. Recorded as a data-driven
fallback should the gate counter ever show otherwise. The slices are
instantiated with **`OUTPUT_REG=0`** — the wrapper's internal output register
has no clock enable and would drop a datum under back-to-back reads followed
by a writeback-stall freeze — so each read path's second stage is a unit-owned
CE-gated fabric register instead: **+1,536 FF** (512-bit accumulate capture +
1,024-bit TMEMRD capture), M10K count unchanged; probe `rtl-tensor-mem` (P6)
is the fit datapoint for this form.

**FIT-CONFIRMED 2026-07-30 (P6): the unit maps to 52 M10K, not 64 — the
fitter beats the per-instance geometry by 12 blocks.** Each slice is still
its own 256×32 SDP `altsyncram` (P5's standalone 1-block figure holds), but
in context the fitter packs SAME-CONTROL instances into shared physical
blocks: within one (parity, column-half) group the 16 columns have provably
identical read/write addresses and write enables, so their 512 data bits
pack across the ×40 block boundary at `ceil(512/40) = 13` blocks per group,
4 groups = **52 blocks at ~98% fill**. DSP 0, 3,139 ALMs, 4,167 registers,
worst setup slack **+0.534 ns — 150 MHz closed**. The audit line above and
the totals use the fit number. One more mapping observation recorded in the
`prim_ram_sdp` header: the inferred mixed-port read-during-write mode came
out **"Old data"** (matching the behavioral template exactly), stronger than
the DONT_CARE default the IP parameter table describes — the wrapper's
UNDEFINED collision contract is unchanged (consumers still must not rely).

## DSP budget

The 16×16 weight-stationary systolic array is the dominant DSP consumer: 256
INT8×INT8→INT32 MACs (one per PE). A Cyclone V variable-precision DSP block
packs **~3 9×9 multipliers** in INT8 mode, so the array alone needs
`ceil(256 / 3) ≈ 86` of the 5CSEBA6's **112 DSP blocks (≈77%)** — before
adding the scalar multiply unit (`num_multiply_lanes`, default 4) and the SFU
(`num_sfu_lanes`, default 2 DSP48-equivalent lanes), which push total
utilization to **≈80%+**. That is **not** a comfortable margin: it holds only
if the array's MACs actually pack 3-per-block as assumed, and it leaves
little room for the 4 multiply lanes and SFU without spilling some INT8 MACs
into ALM-based (fabric) multipliers instead of DSP blocks. DSP is a real
constraint at single-SM scale, not free headroom — see the caveat above; this
86-of-112 figure is a geometry estimate, not a Quartus fit.

### `rtl/prim/` wrapper ledger

| Wrapper | Instances | Mapping | DSP/M10K est. | Status |
|---------|-----------|---------|---------------|--------|
| `prim_mult8_s` (signed 8×8→16, combinational) | 0 shipped (retained for `rtl/synth/probes/pe_pack/`'s packing-bisection record and its own exhaustive TB; superseded in `tensor_pe` by `prim_mult8_s_p2` 2026-07-30) | inference template, `multstyle = "dsp", keep` (the `keep` is a load-bearing fusion barrier — see below) | 1 DSP multiplier / 0 M10K per instance ⇒ 86–112 blocks for 256 (fitter packs on demand) | **FIT-CONFIRMED 2026-07-30** (historical, pre-pipeline): array fit 112/112 |
| `prim_mult8_s_p2` (signed 8×8→16, 2-stage: operand + product registers, en-gated) | 256 (one per `tensor_pe` — **shipped mainline as of 2026-07-30**) | inference template, `multstyle = "dsp"`, NO `keep` — the product register is the fusion barrier and maps into the DSP output register bank | 1 DSP multiplier / 0 M10K per instance ⇒ same 86–112 blocks for 256 (3×9×9 packing preserved with registered I/O) | **FIT-CONFIRMED 2026-07-30** via the shipped `tensor_array` fit (P4): 112/112 DSP, 0 M10K |
| `prim_ram_sdp` (simple-dual-port RAM, 1W+1R, one clock; `OUTPUT_REG` selects a 1- or 2-cycle read) | 64 shipped (the `tensor_mem` row-parity slices, at `OUTPUT_REG=0` — see the packing note under Planned physical organization), plus 1 per `rtl/common/fifo_ram` instance (also `OUTPUT_REG=0`; 128×48 at the orchestrator command-queue shape); the storage element every remaining banked structure (SMEM/GPRF/L1/IMEM) is to be built from | M10K inference template (single clocked process, registered read address, optional output register), `ramstyle = "M10K"` | 0 DSP / 1 M10K per instance (256×32 SDP, 100% fill); **2** at 128×48, where the width exceeds the ×40 SDP mode | **FIT-CONFIRMED 2026-07-30** via probe `rtl-ram-sdp` (P5): 1 M10K / 0 DSP / 17 ALM / 51 regs, worst setup slack **+3.55 ns** at OUTPUT_REG=1. The 128×48 shape is **FIT-CONFIRMED 2026-07-31** via P7 (`rtl-fifo-ram`): 2 M10K / 0 DSP / 106 ALM / 191 regs, slack **+0.968 ns** |

**Probe results (Quartus Prime Lite 24.1std, 5CSEBA6U23I7, fit reports in
`rtl/synth/probes/results/`, gitignored; numbers recorded here):**

| Probe | Result | Reading |
|-------|--------|---------|
| P1 (3 inferred mults) | **3 DSP** (no packing), slack −0.99 ns | fitter does not pack when DSPs are abundant; unregistered-DSP + fold path misses 6.67 ns even at N=3 |
| P2 (48) | **48 DSP**, slack −3.7 ns | same (probe fold tree deepens the path; timing numbers here are probe-polluted) |
| P3 (256, standalone) | **fits: 112/112 DSP** (avg 2.29/block ⇒ some blocks hold 3), slack −6.3 ns | >2-per-block packing exists under resource pressure, at 100 % DSP with zero left for multiply unit/SFU |
| P4 (`tensor_array`, the real structure, pre-`keep`-fix) | **DOES NOT FIT**: synthesis maps 256 mults → **128 blocks (2/block)**, fitter cannot place 16 of them (112 available) | in the array's operand structure the fitter achieves only 2-per-block; the 86-block geometry estimate is refuted in context |
| P5 (`synth_probe_ram_sdp`, one `prim_ram_sdp` 256×32 `OUTPUT_REG=1`) | **1 M10K / 0 DSP**, fitter Successful, slack **+3.55 ns** (17 ALM / 51 regs) | does a 256×32 simple-dual-port array actually land in **one** M10K at 100% fill (rather than a width-paired block-pair or MLABs), and does the block's own output register close 150 MHz? This is the per-instance unit the entire M10K audit above multiplies. |
| P6 (`tensor_mem`, the full TMEM unit: 64 slices + RMW datapath) | **52 M10K / 0 DSP**, fitter Successful, slack **+0.534 ns** (3,139 ALM / 4,167 regs) | the whole unit closes 150 MHz through the 16 fabric INT32 adders, and the fitter packs same-control slices across the ×40 block boundary — 52 blocks, BELOW the 64-block per-instance geometry (the mult-pack story in reverse: in-context packing beat the estimate). First `OUTPUT_REG=0` datapoint. |
| P7 (`synth_probe_fifo_ram`, one `rtl/common/fifo_ram` at the command-queue shape: DEPTH 128 × WIDTH 48) | **HARVESTED 2026-07-31: all assertions pass — 2 M10K / 0 DSP / 106 ALM / 191 regs, slack +0.968 ns, 150 MHz closed** | does a 128×48 backing store width-pair into exactly **two** M10K blocks (48 b exceeds the ×40 SDP mode, so one block cannot hold it; three blocks or an MLAB spill would refute the audit row above), and — the more interesting question — does the show-ahead control path (read-ahead issue rule, bypass/skid admission mux, occupancy counters) close 150 MHz? The storage here is trivial; the control path is the risk. |
| P9 (`synth_probe_tensor_stage`, `tensor_stage` at its default shape: SLOTS 2, DIM 16, BANKS 32, ADMIT_DEPTH 8) | **HARVESTED 2026-07-31 (third fit): ALL ASSERTIONS PASS — 0 M10K / 0 DSP / 4,598 ALM / 10,191 regs, fitter Successful, worst setup slack +0.067 ns — 150 MHz closed on a THIN margin (re-check at cluster fit).** First pass failed timing at −0.341 ns (TNS −1.307) from two distinct causes, both fixed: (1) the DUT's read-out at −0.267 ns (`{a,w}_swz_q → {a,w}_rd_data_q`, plus `fill_wr_is_a_q → a_rd_data_q` for the bypass qualification on the same path) → **read-out split into a registered one-hot SELECT stage and a flat AND-OR MUX stage**, +82 regs, read latency 1 → 2, sequencer lead 1 → 2; (2) the worst path was the **probe harness itself** (`ctrl_q[5]/data_q[*] → fold_q`: a single-cycle stimulus decode plus a ~350-bit fold XOR tree) → harness stimulus decode registered and the fold pipelined into four partials plus a combine. `expected.json` unchanged (M10K == 0, DSP == 0, fitter Successful, slack ≥ 0). | the **read-out path** is the question. 0 M10K / 0 DSP is the rule-2 assertion (anything else means the fitter inferred memory behind the design's back on a structure with no wrapper). The real risk is whether two independent 32:1 × 128 b muxes over an 8 Kb flop array — each with the §2.2 XOR row un-permutation ahead of its select and a read-during-write bypass off the 1,024-bit fill return folded in behind it — close 150 MHz, plus the ALM truth for the buffer and its 1,024-bit write fan-out. Wanted BEFORE the stream sequencer pins against this boundary: a miss costs a read-out pipeline stage the sequencer must absorb. (Register count includes the probe's own 1,024-bit stimulus shifter — ~1 K flops of scaffolding above the unit's ~8 K.) |

**Bisection (2026-07-30, `rtl/synth/probes/pe_pack/`): the 32-bit adder on
the product is what blocks 3-packing.** The pe_pack probe reproduces the
PE operand structure flat: full structure (mux-b + product→32-bit-add) →
**fails exactly like the array** (fitter places 224 cells = pure 2/block,
32 unplaceable); **mux-only → fits 112/112** (the weight-slot mux is
innocent); **add-only → fails**. Reading: the fitter fuses `mult + add`
cells toward the DSP's adder/accumulator structures, which disqualifies
them from the three-9×9 mode; pure-mult cells 3-pack fine under resource
pressure. Also established: `MAX_BALANCING_DSP_BLOCKS` is a no-op for
these cells (identical results with the cap set), and map-stage does no
packing at all — **the fitter is the packer**, and it packs just enough
to fit, not maximally (so 112-under-pressure today, denser only when
other DSP consumers exist).

**RESOLVED 2026-07-30 — the fix is a `(* keep *)` synthesis barrier on
`prim_mult8_s`'s product wire**, preventing the downstream add from fusing
into the DSP cell (verified first on the pe_pack full-structure probe:
fits 112/112 where it previously left 32 cells unplaceable). That
combinational-MAC array fit (Quartus Prime Lite 24.1std, 5CSEBA6U23I7,
fitter Successful): 112/112 DSP, 0 M10K, 7,986 ALMs, 19,848 registers,
worst setup slack **−4.98 ns** against the 6.667 ns SDC ⇒ ≈86 MHz at the
slow corner — 150 MHz was waived at that point (user decision 2026-07-30).

**The recovery recipe was then fit-proven and ADOPTED MAINLINE the same
day.** DSP input registers + DSP output register (`prim_mult8_s_p2`, both
free inside the block) + one fabric product re-register before the 32-bit
add (`tensor_pe.sv`'s `prod_r_q`) close timing at **+0.338 ns worst-corner
setup slack (all four corners met, hold included)**. The 2-stage variant
(no fabric re-register) measured −0.243 ns (≈145 MHz): the DSP→LAB product
route (~2.7 ns worst under 3-per-block sharing) plus ~1.0 ns DSP-vs-LAB
clock skew and the carry chain do not fit one cycle, and fitter effort does
not reliably recover it (−0.400 at HIGH PERFORMANCE EFFORT). Cost of the
3-stage form: +~4.1 K registers, +~1.0 K ALMs, and P=3 cycles of tile
latency (completion S+48 → S+51, entry→commit 32 → 35; cadence/throughput
unchanged — the pipeline is feed-forward, the 1-cycle psum row hop is
untouched, verified against the sim oracle TB at kLat=35). The S+48
renegotiation completed 2026-07-30 (spec §4.6.1 and the sim's
`TensorUnit::compute_completion()` pin entry→commit 35 / tile completion
S+51 via the new `tensor_mac_pipeline_depth` config knob), which unblocked
adoption; the 3-stage pipeline (`prim_mult8_s_p2` + `prod_r_q`) then landed
in the shipped `rtl/core/tensor_pe.sv`/`tensor_array.sv` the same day and
was fit-CONFIRMED directly on the shipped unit (P4, not just the
now-retired synthesis-only probe copy): **112/112 DSP, 0 M10K, 8,576 ALMs,
26,138 registers, worst setup slack +0.338 ns ⇒ 150 MHz CLOSED** at all
four corners. `tensor_array/expected.json` now asserts
`worst_setup_slack_ns >= 0`. Two standing caveats:

- The fitter packs *just enough to fit* — 112/112 today means **zero DSP
  headroom for the scalar multiply unit (~16 blocks) and SFU lanes** until
  those exist and add pressure; the 3-pack capacity (floor 86 blocks) is
  proven, so the expectation is the fitter compresses the array further
  when they land — to be re-confirmed by a combined fit at that point.
- The historical combinational-MAC numbers above (7,986 ALM / 19,848
  registers / −4.98 ns) no longer describe the shipped array; they are kept
  as the pre-pipeline baseline for comparison.

A second synthesis trap was caught and fixed by the same fit sequence:
Quartus's auto shift-register replacement converted the deeper
`pipe_delay` skew/de-skew chains into `altshift_taps`/`altsyncram` RAM
(15 M10K of inferred RAM outside `rtl/prim/` — a rule-2 violation);
`pipe_delay` now pins its delay line to fabric FFs with an
`altera_attribute` (`AUTO_SHIFT_REGISTER_RECOGNITION OFF`).

## Headroom

At ≈222 of ≈557 M10K (≈40%), roughly **three-fifths of on-chip memory is free** —
ample for a second SM's worth of GPRF/caches, a larger SFU image, or the gated
Stage-3 SMEM 32 → 64 KB (+32 M10K → ~254 blocks / ≈46%) should a later
measurement show the kernel is still memory-bound. Even the worst-case GPRF/L1
port-doubling estimate (~318 blocks / ≈57%) leaves headroom. M10K is not the
binding resource, but DSP is closer to its limit (≈80%+, see DSP budget
above) — a real synthesis run should confirm DSP fit before scaling the array
or adding a second SM. **All of this is geometry-rule arithmetic; a Quartus
fit is the authority before any of it is quoted as a hardware guarantee.**
