# sfu_unit

`rtl/core/sfu_unit.sv`, the spec §2.3 special-function unit and its local
dispatch controller (§4.5/§4.6), a §4.7 FIXED_SFU writeback client. Sim
mirror: the value model `sim/src/functional/sfu_eval.cpp` and the occupancy
model `SfuUnit` (`sim/src/timing/sfu_unit.cpp`).

## Contract

- **Dispatch face in** (REGISTERED forward: opcol's `dp_*` rank and
  `gprf_file`'s read-data registers). The unit acts iff `dp_valid_q` and
  `dp_bundle_q.unit == UNIT_SFU` (§4.5). `op[0]` is the variant (TLOOKUP or
  SFU), `op[4:1]` the function id (`dispatch_pkg`'s SFU op encoding). Both
  instructions are rs1 + immediate, so the unit has no rs2 operand port. Accept is
  unconditional and there is no backpressure: the §4.3 unit-busy countdown
  spaces SFU issues `dispatch_pkg::SFU_OCCUPANCY` apart, and an unspaced
  accept would clobber the drain exactly as the sim's `accept()` would.
- **Image load face in** (`tl_*`, REGISTERED forward from `load_bridge`, the
  §6.7 image-load window). Writes arrive only while the machine is idle. A
  load concurrent with a drain is undefined: no arbitration exists, and a
  lane table's read and write ports would collide by `prim_ram_sdp`'s rule.
  Image words below `SFU_TABLE_WORDS` write every lane's table copy (one write
  lands in all, so the copies are identical); words at or above it write the
  descriptor file whatever the configured table size (§2.3.3). A word
  presented in cycle N is decoded in N, held in the `ld_*` rank, and written
  at the edge that ends N+1; words may stream one per cycle. The `ld_*` rank
  is outside the freeze, since loads and drains never overlap.
- **Writeback face out** (`fx_*`, COMBINATIONAL forward). The unit holds two
  ranks and presents one: the skid rank `fxs_*_q` while `wb_stall_q` is high,
  the result rank `fx_*_q` otherwise, one select from flops; no take pin.
  The wide fields select per band through `dispatch_pkg::wb_skid_data` /
  `wb_skid_mask`, each band keyed by its own (identical) `wb_stall_skid_q` copy.
- **Writeback stall in** (`wb_stall_q`, REGISTERED backward from `wb_arbiter`,
  §4.7). High freezes this edge: every rank and delay line, the drain cursor,
  the table RAMs' read enable and the DSP `en`. The unit has no once-per-op
  side effects, so it needs no previous-edge-frozen dedup.
- **Panic-drain occupancy** (§4.5): `dr_act_q || |v_q || col_last_q ||
  fx_valid_q || fxs_valid_q`; no busy port. A face-cycle op is still opcol's
  `dp_valid_q`. The shadow pipe stops at S6 yet covers S7: a non-final group
  in S7 has its successor in S6, and the final one is `col_last_q`.

## Schedule

Anchors: E is the scheduler's evaluate cycle; the face (DSEL) is E+4, the
four registered issue-path edges of the §4.7 offset table.

- **DSEL (face).** The descriptor file's asynchronous read by function id,
  qualified by the variant bit, loads the `op_*` rank, which holds for the
  whole drain. Group 0's operands load `sel_q`; groups 1..GROUPS-1 load the
  `sh_q` shift rank (position k holds group k+1); the sideband loads `cap_*`.
- **Pre-select.** `sh_q` shifts toward position 0 on every unfrozen edge but
  the face's, so group g is at position 0 during face+g and loads `sel_q` at its end.
- **Lane stages.** Group g is in stage Sk during face+1+g+k:
  S0 prep, S1 funnel, S2 address add in front of the table RAM's own address
  register, S3 table read register, S4 `rd_q` and the DSP operand map,
  S5 DSP product (the wrapper's two stages), S6 POST shift and adder-operand
  select, S7 shared adder and collect.
- **Delay lines** (`pipe_delay`, enabled by `!wb_stall_q`): completing flag,
  last group's pre-select→S6; S0 sideband S0→S6; S1 sideband S1→S6; fraction S1→S4; raw S4→S7.
- **Collect.** A group lands at the end of its S7: it enters the top group
  position while the rank shifts one group down, so after GROUPS consecutive
  unfrozen landings group g is at lane-major position g. The shift enables
  `col_en_x_q` are registered from `v_q[6]`, one replica per (group, lane).
- **Present.** The last group lands at the end of face+GROUPS+7; `fx_valid_q`
  presents during face+GROUPS+8 = face+`SFU_OCCUPANCY` = E+`issue_pkg::WB_OFF_SFU`
  at the default `NUM_LANES` (no guard ties the eight stages to `SFU_PIPE_DEPTH`).

## Invariants

1. **The zero record is the decode of the all-zero word.** The descriptor
   file powers up all-zero and has no reset, and an all-zero slot must behave
   as the §2.3.3 unconfigured RAW descriptor. PRE 0 is RAW, so no class
   one-hot is lit, so every arm one-hot, SYM flag and the shift base are 0;
   fraction width 0 meets no `fw >= 16 - i`; index width 0 meets no
   `l2eff > i`; bound shift 0 meets no `bshift > i`; the stored delta planes
   are carry vectors, and a zero shift base carries into no position. The
   per-op constants `isat_hi` and `i18_thr` are derived from `op_fin_q`
   instead of stored for the same reason. Checked: `tb_sfu_unit` "a RAW
   descriptor reads the table through TABLE_BASE" (unloaded slot).
2. **The image survives `rst_n`.** Neither the table copies nor the
   descriptor file has a reset port (§6.6). Unchecked in the unit TB.
3. **A frozen edge moves nothing** but the `ld_*` rank. The table RAMs run at
   `OUTPUT_REG = 0`, whose one read register updates only on a read the gated
   `ren` accepts; at `OUTPUT_REG = 1` the output stage follows the previous
   edge's `ren` and would advance on the first frozen edge. Checked: `tb_sfu_unit`
   "the registered freeze shifts the schedule by exactly the frozen count".
4. **A TLOOKUP's derived constants are dead.** They reach the `op_*` rank
   unqualified; every consumer of a mask, bound or phase sits behind a class
   or arm flag the variant bit cleared. The shift planes are consumed
   unconditionally, but the index mask is cleared for a raw op, so the
   funnel's addend is zero, and the raw select discards the arithmetic result.
   Unchecked: the TLOOKUP case reads only never-loaded slot 0 (all zero).
5. **`cap_*` is still the completing op's at the last group's S7**
   (face+GROUPS+7): the successor's face, the only writer of `cap_*`, is no
   earlier than face+`SFU_OCCUPANCY`, so S7 reads `cap_*_q` with no delay chain.
   Checked: `tb_sfu_unit` "back-to-back ops at the minimum accept spacing".
6. **Both writeback ranks are never valid together.** At the `SFU_OCCUPANCY`
   accept spacing a second completion cannot mature while a preempted one is
   held. A property of the occupancy, not of the writeback contract (the
   select is well defined beside a stale skid), so there is no in-module
   assertion. Checked: `tb_sfu_unit` `FaceGuard`.
7. **The shift-amount select and the EXP_SPLIT clamp threshold are exact**
   (see below). No standing exhaustive check; the `tb_sfu_unit` family cases
   exercise both.
8. **Out-of-range table addresses wrap** to the low `TBL_ADDR_W` bits, with
   no range check (§2.3.3). Checked: `tb_sfu_unit` TLOOKUP case.
9. **An op with no rd or rd == x0** drains but never raises `fx_valid_q`
   (§4.7). Checked: `tb_sfu_unit` "x0 and no-rd ops drain silently".

Bit-exactness against the model holds over model-defined descriptors and the
architected input domain only.
- Degenerate descriptors the model leaves undefined (fraction width above 16,
  CLZ_NORM_EVEN with LOG2SEGS = 0) give a bounded but unspecified result:
  every derived quantity is a wrapped fixed-width value and nothing depends
  on X. A PRE code above the defined range lights no arm, so the shared adder
  reads zero, the model's default-arm answer.
- The CLZ families are specified over u32 >= 1 (§2.3.2). At rs1 == 0 this
  unit reads segment 0; the model's CLZ_NORM agrees, but its CLZ_NORM_EVEN
  forms a negative segment index. RSQRT(0) is outside the architected domain.

## Why this shape

**One funnel for every family.** Every non-raw family is one bidirectional
funnel shift of a prepared source by a net amount, giving a word W with
`W[15:0] & fmask` the fraction left-aligned to Q0.16 and `W[31:16] & kmask`
the segment index. The net amount is per-op for CLAMP
(16 + log2segs − (F_IN + AUX)), EXP_SPLIT (16 + log2segs − F_IN) and WRAP
(2 + log2segs), and per lane for the CLZ families (16 + log2segs − e, e the
leading-one index). The unit holds the right-shift amount `shb` = 32 − net,
so the funnel is `{src, 32'b0} >> amount` and the CLZ case is `shb + e`.
CLZ_NORM_EVEN normalizes against a half-width index (log2segs − 1) and ORs
the half-index one-hot into the index when e is odd; this matches the model's
two-span split bit for bit, so there is no second datapath.

**Interpolation and POST.** The DSP wrapper's sum of two products computes
`slope*f16 + (2*base + 1)*2^15`, the model's `(base << 16) + slope*f16 + 2^15`,
so the interpolant is the slice `p[33:16]`. The slice is exact because the accumulator fits 34 signed bits
for every table entry (|slope*f16| < 2^31, |(2*base + 1)*2^15| < 2^32), so
`p[36:34]` are sign copies and `acc >> 16` fits the 18-bit interpolant.
Every POST shift is the interpolant pre-scaled by 2^15 shifted right by R (e for SHR_E, e >> 1 for SHR_E_HALF, min(i, 18) + 15 for SHR_I).
Rounding uses `(v + 2^(R-1)) >> R == (v >> R) + v[R-1]`, so the round bit
rides the shared adder's carry-in. The SHR_I clamp at 18 is exact: an 18-bit
interpolant shifted right by 18 or more rounds to zero for both signs.

**Write-time descriptor decode.** The per-op constants are functions of the
descriptor word alone, so they are decoded once at the load face and the file
stores the decoded record (`sfu_desc_t`, `PD_W` bits). DSEL is then a mux and an AND, plus
the shift-amount planes (below); `isat_hi` and `i18_thr` are derived after
the op rank (invariant 1). The fraction mask, index mask and domain bound are
thermometers written as one constant compare per bit, exact over each width's
full range. The `ld_*` rank keeps the decode off the store's fan-out.

**The shift-amount select.** For the funnel amount the lane neither encodes e
nor adds it. The prefix one-hot is exactly one-hot (u == 0 folds into bit 0,
the index the model reports for it), and amount bit j is one AND-OR of that
one-hot against a registered 32-bit plane whose bit k is bit j of the amount
at leading-one position k. With delta bit k of plane j = "bit j of shb + k
differs from shb[j]" = k[j] XOR the carry out of the low j bits of shb + k,
the plane is `{32{shb[j]}} ^ (clz ? delta[j] : 0)`; a non-CLZ op's plane is
`{32{shb[j]}}`. A constant XOR of the plane is a constant XOR of the reduce,
so the fold is exact for every family, input and six-bit wrap (bits at or
above j never reach bit j's carry). Each delta bit reads at most the low five
base bits. Planes 0..3 form at DSEL; plane 0's delta is the constant k[0].
Planes 4 and 5 read four and five base bits, so the record stores their carry
vectors and DSEL XORs the constant k[j] pattern back in (0xFFFF0000 for
plane 4, 0 for plane 5). The plane also carries the shift base, which has no
other consumer. The encoded e still feeds the POST shift amount and the LOG2
exponent arm.

**The address add at S2.** The table address is `tbase + k`, and
`prim_ram_sdp` at `OUTPUT_REG = 0` registers its own read address. S1
registers the base and the addend separately and the add stands in S2 in
front of that address register, so the funnel and the carry chain do not
share a cycle. The raw path rides the base mux: a raw op's index mask is
cleared at the op rank and no raw op is CLZ_NORM_EVEN, so the addend is zero
and the base is the raw address.

**The EXP_SPLIT integer part.** The integer part is `min(u16 >> F_IN, 18)`.
When the u16 clip fires the shifted value is `2^(16 - F_IN) - 1` whatever the
operand, so the clipped answer is the per-op constant `isat_hi` (18 for
F_IN <= 11, then 15, 7, 3, 1), selected at the clamp mux; the shifter runs on
the operand's low half. `u16 >> F_IN > 18` holds exactly when
`u16 >= 19 << F_IN`, so the clamp decision is a compare of the low half
against `i18_thr`, beside the shifter. For F_IN >= 12 the threshold is 2^16,
unreachable, and the integer part cannot exceed 15.

**The POST shift amount at S1.** R's sources are S0's deepest cones and
nothing reads R before S6, so S0 registers the ingredients, S1 selects, and R
rides a delay line one stage shallower than the S0 sideband to reach S6.

**The arm select at S6.** Every symmetry fixup and every POST arm but
NORM_PACK (an OR) is an add, so S7 is one shared 32-bit adder. Every non-shift
arm's operands are functions of S6 data, so S6 selects them and the rank
carries one (a, b, carry) triple and the NORM_PACK word. S7's select is a flat
OR over arms; moving a subset of it across the register is exact for any mix.

**The skid rank.** The stall is registered, so a due result preempted by an
LDST-typed source is frozen one edge late, when `fx_*_q` may already hold its
successor. The skid copies the result rank on every unfrozen edge, so on the
frozen cycle it holds the preempted entry.
