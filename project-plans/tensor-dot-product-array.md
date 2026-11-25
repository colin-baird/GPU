# Tensor core as an array of dot-product units: experiment plan

**Status:** open, 2026-11-24. Branch `tensor-dp-array`, cut from `main` at `32909efb`.
Nothing here is adopted. `main` keeps the systolic array; the branch is dropped if the
results do not justify adoption, and merging it is the user's decision.

## 1. Question

Does the tensor core fit, route and time better on the F2 fabric as an **array of
dot-product units with broadcast operands** (the organization of NVIDIA's tensor core)
than as the shipped nearest-neighbour systolic array, at the **same throughput** and
the **same DSP count**?

The experiment runs the whole chain: spec, performance model, RTL, then a bounded fit
exploration of the single SM on the synthesis worker's `xcku5p`. There is no timing
target. The deliverable is a feasibility verdict on timing, area and routing, with the
simulated performance delta beside it.

## 2. What is held fixed

- **ISA and software contract.** `TMMA`/`TMEMLD`/`TMEMZ`/`TMEMRD`/`TWAIT` semantics, the
  16x16x16 tile, the operand alignment rule, the row swizzle, TMEM, every kernel. No
  kernel or functional-model change.
- **Throughput.** One tile every `tensor_array_dim` = 16 cycles in steady state,
  256 MAC/cycle, bubble-free back-to-back tiles.
- **DSP resources.** 256 DSP48E2 in the array, one 8x8 multiply each.
- **Everything outside the array feed.** The orchestrator FIFO, the fill engine (fill
  order, decide/act split, slot allocation, the scratchpad ownership handshake), the
  drain walk, the TMEM accumulate read-modify-write, the completion rule, the freeze.
- **The start cycle `S` and `a_start = S + 1`.** Order rules, the start gate, the
  residency lookahead and the descriptor timing all stay keyed as they are. Only the
  in-array latency `L` and the weight delivery change.

## 3. Target microarchitecture

**Array.** `DIM` = 16 dot-product units (DPUs), one per output column `j`. DPU `j` has
16 taps; tap `k` multiplies activation byte `A[i][k]` by the stationary weight
`B[k][j]`. Each cycle one activation row `i` is **broadcast**: byte `k` goes to tap `k`
of every DPU. Each DPU sums its 16 products in a pipelined adder tree, so one output
row of 16 lanes leaves per cycle. No activation hop, no partial-sum hop, no input skew
triangle, no output de-skew triangle, no tile-boundary token.

**Weights: a parallel plane, committed once per tile.** The staging buffer's weight
store for a pair slot already holds the tile as 16 logical rows of 128 bits in flops
(the swizzle is undone on the fill write). That store is presented to the array as a
2,048-bit **weight plane** per slot (REGISTERED forward, the flops themselves). The
array selects the tile's slot and captures the plane into the multipliers' weight
input registers on the **weight commit**: the same clock edge that captures the tile's
activation row 0 into the multipliers' activation input registers. The weights are
then stationary in the array for the tile's 16 rows. There is no weight stream, no
weight read-out port on the staging buffer, and no double-buffered weight slot per
multiplier.

**Why back-to-back tiles need no double buffer.** Tile `n`'s row 15 is captured one
edge before tile `n+1`'s row 0 would be, so it multiplies against tile `n`'s weights
during the cycle whose closing edge commits tile `n+1`'s. Each product's operands are
captured together, so one weight register per tap is enough at the 16-cycle cadence.

**Pipeline and latency.** Activation row `i` is presented at the array port at
`a_start + i` and its output row is on the array's output flops `L` cycles later:

```
L = tensor_array_input_stage_depth + tensor_mac_pipeline_depth + tensor_sum_pipeline_depth
  = 1 + 3 + 2 = 6                                    (was 1 + 2*16 + 3 = 36)

completion(TMMA) = S + tensor_array_dim + L + tmem_rmw_pipeline_depth = S + 25   (was S + 55)
```

- `tensor_array_input_stage_depth` (1): the activation beat, its valid, the row-0
  marker and the slot select are registered at the array's edge; the broadcast fan-out
  starts from those flops (replicated as placement needs). The weight plane takes **no**
  input stage.
- `tensor_mac_pipeline_depth` (3): the multiplier's operand, multiply and product
  registers, all three inside the DSP48E2.
- `tensor_sum_pipeline_depth` (2, new knob): the registers in a DPU's adder tree,
  counting the output-row register. Baseline: one rank after the second adder level,
  one after the fourth.

All three are parameters in RTL and `SimConfig` knobs in the simulator, so a fit round
that changes a depth is a constant change on both sides.

**Weight commit cycle.** With the defaults the plane is read during cycle
`S + 1 + tensor_array_input_stage_depth` = `S + 2`, well inside the slot's hold window
(fill decide through `S + DIM`). The invariant to keep is
`tensor_array_input_stage_depth < tensor_array_dim`.

**Freeze.** Every array register is enabled by its freeze replica, as today: one
replica per DPU, replica 0 also for the input stage. The weight registers are enabled
by commit AND not-frozen.

## 4. What changes, by layer

### 4.1 Spec (`resources/gpu_architectural_spec.md`, in place)

- §2.2 opening sentence and hardware-mapping bullets: the array is 16 dot-product
  units; the orchestrator and async model are unchanged.
- §4.6.1: array microarchitecture bullets (DPUs, broadcast, weight plane and commit, no
  double buffer and why), array feed cadence (activation stream only; the weight tile
  is committed, not streamed), the staging buffer (no weight read-out; the plane; slot
  hold unchanged), timing constants (`L`, the worked idle-array example, the
  completion formula), provenance bullets, the knob list.
- Any other section that states `S + 55`, `L = 36`, "systolic", the weight stream, or
  the double-buffered weights (§5.7 ownership windows, §7.1, §9, appendices) is
  brought into line. The 16 B/cycle weight-feed figure of §9.3 is unchanged: a
  256-byte tile every 16 cycles.

### 4.2 Performance model (`sim/`)

- `SimConfig`: add `tensor_sum_pipeline_depth` (default 2); `TensorUnit::array_latency()`
  becomes input stage + MAC pipe + sum pipe. Config parsing, validation, dump and tests
  follow.
- The model is an occupancy model, so the schedule changes only through `L`. The
  weight stream disappears from whatever describes it: comments, the boundary-trace
  derivation table in `resources/trace_and_perf_counters.md` §4, the `CONFIG` record.
- Tests and hand traces that pin `S + 55` or `L = 36` are re-derived from the spec
  (`resources/timing_reference_traces.md` is re-derived by hand, never from simulator
  output).
- `tools/check_sim_rtl_constants.py` learns the new knob and package constant.

### 4.3 RTL (`rtl/`)

| File | Change |
|---|---|
| `prim/` new multiplier wrapper | 8x8 signed, three internal stages, separate enable on the weight operand register. Four artifacts per rule 2, including a standalone Vivado assertion (1 DSP48E2, no fabric registers). |
| `core/tensor_dpu.sv` (new) | One dot-product unit: 16 wrapper multipliers and the pipelined adder tree. |
| `core/tensor_array.sv` | Rewritten: input stage, slot select and commit, 16 DPUs, output register, valid pipe. Ports: activation beat in, weight planes in, slot select in, output row out, freeze replicas. |
| `core/tensor_pe.sv` | Deleted. |
| `core/tensor_pkg.sv` | `TENSOR_SUM_PIPE`; `TENSOR_ARRAY_LAT` re-derived; `TENSOR_TMMA_LAT` follows. |
| `core/tensor_stage.sv` | Weight read-out port and its index/select/mux pipeline removed; weight planes exported. |
| `core/tensor_seq.sv` | Weight index run removed; the tile's slot select rides with the activation run. |
| `core/tensor_core_cluster.sv` | Rewired; freeze replica map per DPU. |
| `core/tensor_drain.sv`, `core/tensor_cmd_fe.sv` | Follow the package constants; audited for assumptions that `L` is large. |
| Probe tops, `.f` lists, CMake | Follow the file and port changes. |

### 4.4 Verification posture

The tensor cluster re-enters its exploration window (`rtl/CLAUDE.md` § Test-authoring
timing). Tier 1 stays a hard gate throughout.

- Kept and adapted: lint and parse gates, the array oracle testbench against
  `execute_tmma_tile`, replay and lockstep of the stage, sequencer, cluster and
  scratchpad cluster against the updated timing model, the SM/SoC/CL harness smokes
  and the end-to-end differentials (bit-exact GPT-2 over `--rtl`).
- Removed with the structure they tested: SVA properties and mutation arms that target
  the weight stream, the weight read-out or the per-PE double buffer.
- Not authored now: new directed suites, SVA or mutation arms for the DPU array. They
  are owed at adoption, and the window is logged in `UNTESTED.md` with the
  `SYNTH-PENDING` tag until the fits are harvested.
- One adversarial review of the arguments no gate covers (§6).

## 5. Fit exploration (bounded campaign)

All runs on the worker's `xcku5p-ffvb676-2-e`, constrained at 4.000 ns
(`common/clocks_shell.xdc`), read by family and failing-endpoint count, never by worst
slack alone. Whole-SM runs at `VIVADO_THREADS=1`, launched detached.

| Run | Tree | Purpose |
|---|---|---|
| `vv-sm-top-dp-base` | `main` content | Like-for-like whole-SM baseline at 4.000 ns |
| `vv-tensor-cluster-base` | `main` content + probe row | Tensor-cluster baseline (fast screen reference) |
| `vv-mult8-s-p3` | new wrapper | Wrapper assertion: 1 DSP48E2, registers inside the block |
| `vv-tensor-array-dp` | DPU array probe | Array alone: DSP count, tree cost, tap timing |
| `vv-tensor-cluster-dp0` | converted cluster | Cluster screen against the cluster baseline |
| `vv-sm-top-dp0` | converted SM | Whole-SM verdict against the SM baseline |
| up to four lever rounds | one lever each | Screened on the array or cluster probe first; the whole SM only for a lever that pays there |

**Lever menu (one per round, chosen from what round 0 shows):**

1. `tensor_sum_pipeline_depth` 2 -> 1 or 3 (registers against tree timing).
2. `tensor_mac_pipeline_depth` 3 -> 2.
3. First adder level inside the DSP48E2 (a two-multiplier sum wrapper on the
   `PCIN` cascade), removing 128 seventeen-bit fabric adders.
4. Ternary-adder tree form (16 -> 6 -> 2 -> 1).
5. Broadcast fan-out shape: replicas of the activation input stage and of the slot
   select per DPU group.

**Pre-registered expectations (hypotheses; a fit decides):**

- DSP: 256 in the array, no more than the baseline's count at the SM.
- LUTRAM: down by the 256 per-PE weight-slot primitives; SRL: the skew and de-skew
  chains gone.
- Registers: the array loses its hop, partial-sum and product re-registers (on the
  order of 10K); the cluster total falls.
- LUTs: the staging buffer loses the weight read mux, the array trades 256 twenty-bit
  adders for a narrower tree and gains a 2,048-bit slot select. Net expected down by
  2-4K in the cluster.
- Risks the fit is there to price: the broadcast fan-out (each activation bit to 16
  DSP inputs), 4,096 staging flops pulled toward the DSP columns while the fill write
  still reaches them from the scratchpad read data, and adder-tree congestion beside
  the DSP columns.

**Stop rule.** The campaign ends when the three verdicts are clear (routes or not;
LUT/FF/DSP against baseline; whether a tensor family leads the failing endpoints at
4.000 ns and by how much), or after four lever rounds on the whole SM.

## 6. Arguments that need review, not tests

1. **Commit alignment.** Row 0's activation capture and the weight capture are the
   same edge for every tile, back-to-back and after a gap, and across a freeze.
2. **Plane residency.** The selected slot's weight store is stable on the commit cycle
   for every legal schedule (fill decide/act, the slot allocator at `SLOTS` = 2, a
   `TMEMLD` between tiles).
3. **Drain alignment at small `L`.** The drain's row walk and the array's output meet
   on the same cycle at `L` = 6, and nothing in the drain, the in-flight sizing or the
   `TMEMRD` parity lookahead assumed `L` exceeds some bound.
4. **Wrapper semantics.** The behavioural multiplier (separate weight enable, three
   stages) matches what the DSP48E2 does with the registers Vivado packs.

## 7. Phases, staffing, gates

| Phase | Who | Gate |
|---|---|---|
| A. Spec text | implementer | orchestrator read-through against this plan |
| B. Performance model | implementer | simulator-side tests green; flagship A/B against `main` |
| C1. Array, DPU, wrapper, array probe (isolated worktree, parallel with A/B) | implementer | array and wrapper tests, lint |
| C2. Stage, sequencer, cluster, collateral, docs | implementer | full `check` green |
| Review | adversarial reviewer on §6; consolidation reviewer on the full diff | findings confirmed before acting |
| Commit | orchestrator | one atomic commit: spec, simulator, RTL, docs |
| D. Fits | orchestrator | §5 |
| E. Closeout | orchestrator | §8 filled in; `resources/project_status.md` only if adopted |

Between phases B and C2 the RTL-coupled tests (lockstep, replay, the constants check,
the end-to-end differentials) are red by construction, because the simulator leads the
RTL. Nothing is committed in that state.

## 8. Results

Filled in as phases complete.

### 8.1 Simulated performance (branch against `main`)

| Benchmark | `main` cycles | Branch cycles | Delta |
|---|---|---|---|

### 8.2 Fits

| Job | Tree | LUT | LUTRAM | FF | DSP | BRAM | Setup slack at 4.000 ns | Failing endpoints | Verdict |
|---|---|---|---|---|---|---|---|---|---|

### 8.3 Verdict

## 9. Out of scope, noted for later

- **Two multiplies per DSP48E2.** Broadcast gives every tap of a row the same
  activation operand, which is the precondition for packing two INT8 products into one
  27x18 multiply. That would halve the array's DSP count at this throughput. Excluded
  here by the same-DSP constraint.
- **Releasing the weight half of a pair slot at commit.** The plane is only read on
  the commit cycle, so the weight store is free 15 cycles earlier than the slot is.
  Not exploited: the slot model and its timing stay as they are.
- **An accumulate-in-DSP outer-product array.** A different organization, with a
  different operand delivery and drain; not this experiment.
