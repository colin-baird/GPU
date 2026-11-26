# Tensor core as an array of dot-product units: experiment plan

**Status:** experiment complete and adopted, 2026-11-25; verdict in §8.3, the test rebuild
that preceded the merge in §8.4. Developed on branch `tensor-dp-array`, cut from `main` at
`32909efb`, and merged to `main` on the user's decision.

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

All three are `SimConfig` knobs in the simulator. In RTL the sum depth is a package
parameter the dot-product unit builds from; the input stage and the multiplier's three
registers are fixed by the array and its DSP wrapper, and the package constants are
checked against them at elaboration. A fit round that changes the sum depth is a
constant change on both sides; one that changes the multiplier depth needs a new wrapper.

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
3. Sum inside the DSP48E2 cascade: taps chained `PCOUT` -> `PCIN` in groups of 2, 4, 8
   or 16, each tap's activation delayed by its position in the chain and its weight
   commit staggered to match, with the fabric tree summing only the chain outputs. A
   chain of 2 removes 128 seventeen-bit fabric adders; a chain of 16 removes the tree
   and adds 15 cycles of latency (a skewed broadcast). The plane is then read on
   `chain length` consecutive cycles, still inside the slot's hold window.
4. Ternary-adder tree form (16 -> 6 -> 2 -> 1).
5. Broadcast fan-out shape: replicas of the activation input stage and of the slot
   select per DPU group.
6. Slot select and weight hold inside the DSP48E2: slot 0's weight on the `A` port,
   slot 1's on the `D` port, the pre-adder's dynamic `INMODE` gating as the 2:1 select
   and `ADREG` as the committed weight register. Removes the 2,048-bit fabric slot
   select. Needs an explicitly instantiated primitive in the wrapper and is specific
   to two slots.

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

**Revised after the cluster baseline, before any converted fit (2026-11-25).**
`vv-tensor-cluster-base` shows the systolic array at 1,333 logic LUTs, 2,048 LUTRAM,
128 SRL and 3,432 registers: Vivado packs every multiply, its 20-bit add and its
partial-sum register into the DSP48E2 (262 blocks, 221 CARRY8 in the whole cluster).
The array's adders are therefore free today, and a fabric adder tree is new cost:

- Round 0 (binary fabric tree, fabric slot select) is expected roughly LUT-neutral to
  +1.5K in the cluster: about +4.3K of tree and +1-2K of slot select in the array,
  against -2,048 LUTRAM and the weight read-out leaving the staging buffer (an
  estimated 1.5-2K of its 5,371). Registers still fall, by about 2K rather than 10K.
- An area win on this fabric has to come from levers 3 and 6, which move the sum and
  the slot select back inside the DSP48E2. They go first in the lever order.
- The latency result (36 -> 6, or 36 -> about 21 with a full cascade) and the removal
  of the weight stream do not depend on any of this.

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
| E. Closeout | orchestrator | §8 filled in; `resources/project_status.md` carries the verdicts and the fit numbers on the branch |

Between phases B and C2 the RTL-coupled tests (lockstep, replay, the constants check,
the end-to-end differentials) are red by construction, because the simulator leads the
RTL. Nothing is committed in that state.

## 8. Results

Filled in as phases complete.

### 8.1 Simulated performance (branch against `main`)

`tests/run_workload_benchmarks.sh`, all 28 entries passing on both trees, `main` at
`32909efb` against the branch's performance model (array latency 6). The single-SM
entries are on the suite's default DRAMSim3 backend, with the fixed-latency delta
beside them; the 6-SM entries run on `hbm_f2` in both sweeps. 13 entries (the
normalization, softmax, embedding, epilog and residual kernels) are cycle-identical.

| Benchmark | `main` cycles | Branch cycles | Delta | Fixed-latency delta |
|---|---|---|---|---|
| `gpt2_prefill_cc` | 1,134,953 | 1,133,788 | -0.10% | -0.11% |
| `gpt2_decode_gen_cc` | 2,128,118 | 2,127,722 | -0.02% | -0.03% |
| `gpt2_decode_batch_cc` | 3,815,573 | 3,811,771 | -0.10% | -0.09% |
| `gpt2_prefill_cc_sms6` | 609,984 | 608,354 | -0.27% | same run |
| `gpt2_decode_gen_cc_sms6` | 1,634,623 | 1,632,840 | -0.11% | same run |
| `gpt2_decode_batch_cc_sms6` | 2,764,281 | 2,757,839 | -0.23% | same run |
| `gemv_cc` | 12,204 | 11,567 | -5.22% | -5.96% |
| `mlp_forward_cc` | 46,974 | 46,325 | -1.38% | -1.73% |
| `matmul_shared_cc` | 17,899 | 17,834 | -0.36% | +0.63% |
| `attention_head_cc` | 90,947 | 90,910 | -0.04% | -0.07% |
| `fused_linear_activation_cc` | 6,717 | 6,763 | +0.69% | -5.23% |
| `matmul` / `matmul_shared` (`.S`) | 55,119 | 55,027 | -0.17% | -0.17% |
| `gemv` (`.S`) | 11,954 | 12,384 | +3.60% | -4.47% |
| `fused_linear_activation` (`.S`) | 6,479 | 6,084 | -6.10% | -4.20% |

Reading: the 30-cycle latency cut is paid back once per drained run of tiles, so the
flagships move by 0.02-0.27% and only kernels a few thousand cycles long move by
percents. The three positive deltas are one-backend phase effects on short kernels
(each is negative on the other backend), not a cost of the array.

### 8.2 Fits

| Job | Tree | LUT | LUTRAM+SRL | FF | DSP | BRAM tiles | Setup slack at 4.000 ns | Failing endpoints | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| `vv-tensor-cluster-base` | `9acecf21` (systolic) | 11,974 | 2,384 | 17,613 | 262 | 33 | +0.257 | 0 | Baseline. Array 3,509 LUT / 3,432 FF; staging buffer 5,371 / 9,502; TMEM 2,500 / 3,476. Leaders: the freeze replica fan-in and the activation read-out mux |
| `vv-sm-top-dp-base` | `9acecf21` (systolic) | 86,705 | 6,244 | 80,826 | 282 | 137 | +0.148 | 0 | Whole-SM baseline: routes and closes the gate period. Tensor cluster inside it 11,490 LUT / 17,149 FF / 262 DSP (array 3,674 / 3,492; staging buffer 4,792 / 9,430; TMEM 2,613 / 3,781). Leader: the multiply unit's result select, not the tensor cluster |
| `vv-mult8-s-p3` | array worktree (uncommitted) | 1 | 0 | 0 | 1 | 0 | +3.068 | 0 | Wrapper as predicted: operand, weight, multiply and product registers all inside the DSP48E2, the separately enabled weight register included; the one LUT is the enable gate |
| `vv-tensor-array-dp` | array worktree (uncommitted), round 0 | 3,113 (array 3,019) | 5 | 6,642 (array 1,642; the rest is the probe harness) | 256 | 0 | +0.699 | 0 | Routes and closes alone. Against the systolic array (3,509 LUT incl. 2,048 LUTRAM / 3,432 FF / 262 DSP): -490 LUT, -1,790 FF, -6 DSP. Vivado folded the first adder level into the DSPs unasked (half the taps map as `C+(A''*B'')'`), so the fabric holds three tree levels (336 CARRY8) and the 2,048-bit slot select (2,052 LUT3). Leader: the single activation input bank to the DSP inputs |
| `vv-tensor-array-dp-s1` | round 0 with `TENSOR_SUM_PIPE` = 1 (latency 5) | array 3,019 | 5 | array 489 | 256 | 0 | +0.286 | 0 | Screen (array probe only, lint-clean, not simulated). The three fabric tree levels fit in one stage behind the DSP's unregistered sum: -1,152 FF and one cycle, for 0.41 ns of the standalone margin |
| `vv-tensor-array-dp-s3` | round 0 with `TENSOR_SUM_PIPE` = 3 (latency 7) | array 3,019 | 5 | array 2,251 | 256 | 0 | +0.726 | 0 | Screen. A third rank buys 0.03 ns: the tree is not the array's limiting path, the activation broadcast is |
| `vv-tensor-array-dp-r4` | round 0 with 4 activation input banks | array 3,019 | 5 | array 2,026 | 256 | 0 | +0.883 | 0 | Screen. +0.18 ns for 384 registers; the leader is still an input bank to DSP inputs, now at fan-out 4 units per bit |
| `vv-tensor-array-dp-r16` | round 0 with 16 activation input banks | array 3,019 | 5 | array 3,562 | 256 | 0 | +0.776 | 0 | Screen. Worse than 4 banks: the fan-out moves upstream, to the flop that feeds the 16 banks. Four banks is the useful setting if the broadcast binds in the whole SM |
| `vv-tensor-cluster-dp0` | converted cluster, uncommitted tree (early look) | 9,289 | 9 | 15,882 | 256 | 33 | +0.447 | 0 | Routes and closes. Against the systolic cluster: -2,685 LUT (-22%), -1,731 FF (-10%), -6 DSP, LUTRAM 2,384 -> 9, and 0.19 ns more slack. By unit: array 1,982 LUT / 1,636 FF (was 3,509 / 3,432); staging buffer 4,473 / 9,334 (was 5,371 / 9,502, and it now carries the plane's slot select); TMEM 2,318 / 3,796 (was 2,500 / 3,476: its LUTRAM delay lines became flops at the short latency); drain 151 / 189. Leader: the activation broadcast, one input-bank flop to 16 DSP inputs with no logic and 3.2 ns of route |
| `vv-sm-top-dp0` | converted whole SM, uncommitted tree (early look) | 83,948 | 3,901 | 78,741 | 276 | 137 | +0.066 | 0 | Routes and closes the gate period. Against the systolic SM: -2,757 LUT (-3.2%), -2,085 FF (-2.6%), -6 DSP, LUTRAM 6,244 -> 3,901; tensor cluster inside it 9,168 LUT / 15,083 FF / 256 DSP (was 11,490 / 17,149 / 262). Slack is 0.08 ns lower: the leader is an ALU skid capture at +0.066, and the activation broadcast into the DSP inputs is level with it at +0.068. Routing uses more wire on fewer cells: global routing utilization rises from 16.9% / 18.5% to 18.4% / 19.7% (vertical / horizontal), the placer's estimated congestion regions double in size (south long-wire region 16x16 against 8x8), and rip-up-and-reroute takes 32 iterations against 19. This run's 28 min of rip-up was host load, not the design: the identical netlist routed in 12 min as `vv-sm-top-dp` below |
| `vv-sm-top-dp` | `d5c28a6c` (converted whole SM, clean commit; in the tracked index) | 83,948 | 3,901 | 78,741 | 276 | 137 | +0.066 | 0 | Identical to the early look in every number, as a deterministic flow should be. Route time 12.0 min against the systolic baseline's 12.1 (placement 17.8 against 16.4), with the same 32 rip-up iterations: the converted SM costs the router no extra time |
| `vv-tensor-cluster-dp-r4` | converted cluster with 4 activation input banks (lever screen, uncommitted) | 9,298 | 9 | 16,266 | 256 | 33 | +0.571 | 0 | The broadcast leaves the leading paths entirely: with one bank 1,076 of the worst 5,000 endpoints were input-bank-to-DSP routes and the worst was +0.447; with four banks none is, and the 5,000th-worst endpoint is at +1.155. Cost 384 registers and 9 LUT. The cluster's leader is now a sequencer-to-TMEM synchronous-reset route that has nothing to do with the array |
| `vv-tensor-cluster-dp-s1` | converted cluster with `TENSOR_SUM_PIPE` = 1, one input bank (lever screen, uncommitted; latency 5) | 9,288 | 9 | 14,729 | 256 | 33 | +0.241 | 0 | -1,153 registers and one cycle. The one-stage tree is not what limits it: no dot-product-unit sum endpoint is among the worst 300 paths (the 300th is at +0.631); the leader is again the one-bank activation broadcast, placed 0.2 ns worse than in round 0 |
| `vv-tensor-cluster-dp-r4s1` | converted cluster with 4 input banks and `TENSOR_SUM_PIPE` = 1 (combined screen, uncommitted; latency 5) | 9,287 | 9 | 15,113 | 256 | 33 | +0.302 | 0 | Both levers together: -769 registers against round 0 and one cycle less. The headline path is a probe-harness stall replica; the first real one is a one-stage sum tree at +0.330 (27 tree endpoints in the worst 300), so with the broadcast gone the one-stage tree is the cluster's leader, about 0.24 ns behind the two-stage shape with four banks |
| `vv-sm-top-dp-r4` | converted whole SM with 4 activation input banks (lever round, uncommitted) | 83,947 | 3,901 | 79,162 | 276 | 137 | +0.065 | 0 | The tensor cluster leaves the SM's leading paths: no tensor endpoint in the worst 300 (the 300th is at +0.321), its worst is +0.379 (the staging buffer's activation read-out), and the array has 10 endpoints in the worst 5,000 against 1,003 in round 0. The SM's worst path is one register-file block-RAM input at +0.065; the next is +0.149. Route 11.5 min, 22 rip-up iterations, routing utilization 18.1% / 19.2%. Cost against round 0: +421 registers |
| `vv-sm-top-dp-r4s1` | converted whole SM with 4 input banks and `TENSOR_SUM_PIPE` = 1 (lever round, uncommitted; latency 5) | 83,947 | 3,901 | 78,242 | 276 | 137 | +0.003 | 0 | Routes and still meets the period, with nothing to spare: the one-stage sum tree is the SM's worst path (+0.003, 23 tensor endpoints under +0.2), and Vivado pulled 272 tap registers out of the DSP blocks into fabric to get there. -920 registers and one cycle against four banks alone. Not adopted: the two-stage tree keeps the tensor cluster's worst at +0.379 |
| `vv-tensor-array` | `2d7e3ebd` (array probe, four input banks; in the tracked index) | 3,113 (array 3,019) | 5 | 7,026 (array 2,026) | 256 | 0 | +0.883 | 0 | The shipped array alone. Identical to the uncommitted four-bank screen; the one-bank array at `d5c28a6c` measured 6,642 registers and +0.699 |
| `vv-tensor-cluster` | `2d7e3ebd` (cluster probe, four input banks; in the tracked index) | 9,298 | 9 | 16,266 | 256 | 33 | +0.571 | 0 | The shipped cluster. Against the systolic cluster: -2,676 LUT (-22%), -1,347 FF (-8%), -6 DSP, LUTRAM 2,384 -> 9, +0.31 ns of slack. The one-bank cluster at `d5c28a6c` measured 9,289 / 15,882 / +0.447 |
| `vv-sm-top-dp4` | `2d7e3ebd` (whole SM, four input banks; in the tracked index) | 83,947 | 3,901 | 79,162 | 276 | 137 | +0.065 | 0 | The shipped whole SM, identical to the uncommitted four-bank round. No tensor endpoint in the worst 300 (the 300th is at +0.321), the tensor cluster's worst +0.379; route 10.3 min with 22 rip-up iterations, routing utilization 18.1% / 19.2% |

**Near-critical endpoint census, whole SM** (worst path per endpoint, the 5,000 worst endpoints of each routed design):

| Fit | SM worst | Tensor cluster worst | Tensor endpoints in the worst 5,000 | of which array | Endpoints under +0.3 ns (all / tensor) |
|---|---|---|---|---|---|
| `vv-sm-top-dp-base` (systolic) | +0.148 | +0.346 (a per-PE weight-slot LUTRAM write) | 2,938 (TMEM 2,166, staging buffer 440) | 332 | 10 / 0 |
| `vv-sm-top-dp` (round 0) | +0.066 | +0.068 (activation broadcast) | 1,222 | 1,003 | 196 / 144 |
| `vv-sm-top-dp-r4` (4 input banks) | +0.065 | +0.379 (activation read-out mux) | 867 (TMEM 786) | 10 | 108 / 0 |
| `vv-sm-top-dp-r4s1` (4 banks, one-stage tree) | +0.003 | +0.003 (one-stage sum tree) | 2,103 (staging buffer 1,754) | 218 | 259 / 55 |

**Congestion and placement, both routed whole-SM checkpoints** (`report_design_analysis -congestion`,
and the placed sites of the tensor cluster's cells). Neither design has a placer or router congestion
window above level 5, the level the tool reports from. The systolic array's 262 DSPs sit in 11 DSP
columns (X7-X17) over rows 2-62 and its fabric cells span slice columns 40-107. The dot-product
array's 256 DSPs spread over 18 DSP columns (X1-X18) in the bottom 32 rows, and its fabric cells span
slice columns 15-111: one unit per column, so the activation broadcast and the weight plane both run
the width of the die. That is where the extra routed wire and the 3.2 ns broadcast routes come from.

### 8.3 Verdict

**Feasible on timing, area and routing on the single-SM xcku5p at 4.000 ns, and smaller than the
systolic core.** The shape on the branch (`2d7e3ebd`) is 16 dot-product units, four activation
input banks and a two-stage sum tree: array latency 6, TMMA completion `S + 25`.

| Whole SM at 4.000 ns | Systolic (`9acecf21`) | Dot-product units (`2d7e3ebd`) | Change |
|---|---|---|---|
| LUT | 86,705 | 83,947 | -2,758 (-3.2%) |
| Registers | 80,826 | 79,162 | -1,664 (-2.1%) |
| DSP | 282 | 276 | -6 |
| LUTRAM + SRL | 6,244 | 3,901 | -2,343 |
| Block-RAM tiles | 137 | 137 | 0 |
| Worst setup slack | +0.148 | +0.065 | set by a register-file path, not the tensor cluster |
| Tensor cluster worst slack | +0.346 | +0.379 | |
| Tensor endpoints in the worst 5,000 | 2,938 | 867 (10 of them in the array, against 332) | |
| Unrouted nets | 0 | 0 | |
| Route time, rip-up iterations | 12.1 min, 19 | 10.3 min, 22 | |
| Tensor cluster inside the SM (LUT / FF / DSP) | 11,490 / 17,149 / 262 | 9,181 / 15,468 / 256 | |

- **Timing.** With four input banks the tensor cluster is not among the SM's 300 worst paths and
  its own worst slack is slightly better than the systolic cluster's. The SM's headline slack is
  one register-file block-RAM input; the other units' leading paths move by about 0.1 ns from one
  placement to the next, so the difference from +0.148 is not a cost of the conversion. With one
  bank (round 0) the broadcast was level with the SM's worst path, so four banks is part of the
  shape, not an option.
- **Area.** The saving is the array (the per-PE weight slots and the skew and de-skew ranks go,
  and Vivado folds the first adder level into the DSP blocks) and the staging buffer's weight
  read-out. The cluster alone is 22% smaller in LUTs and 8% in registers.
- **Routing.** Routes with no congestion window at the tool's reporting level and in the same
  route time. It does use more wire on fewer cells (global routing utilization about one point
  higher), because Vivado lays the array out one unit per DSP column across the width of the die.
- **Performance model.** All 28 benchmarks pass on both trees; the GPT-2 entries are 0.02% to
  0.27% faster and `gemv_cc` 5.2% (§8.1). Throughput is unchanged by construction: one tile per
  16 cycles on the same 256 multipliers.
- **Levers.** Adopted: four activation input banks (+421 registers). Declined on measurement:
  sixteen banks (worse than four), a one-stage sum tree (the SM's worst path at +0.003), a
  three-stage tree (0.03 ns). Not run, under the stop rule, because no remaining path family
  called for them: a two-register multiplier (needs another wrapper), in-DSP cascade sums, a
  ternary tree, and the slot select inside the DSP pre-adder.

**What this does not establish.**

- **The deployed shape.** Placement of six SMs on the VU47P is an F2-build question. The array
  now spreads across the die's DSP columns where the systolic array sat in a block, which could
  matter in a two-SM-per-SLR floorplan; nothing here measures it.
- **The verification ladder.** The conversion was made in an exploration window: tier 1 is green
  and two reviews found no behavioural defect, but the array has no new directed suite, SVA or
  mutation arm, and three invariants are argued, not gated (`UNTESTED.md`, top entry). The
  rebuild is owed before this is relied on.
- **Two leads the adversarial review raised that predate the conversion and are independent of
  it**, neither confirmed: an accumulate update lost when two consecutive tiles' TMEM base rows
  differ by 13, 14 or 15 (the accumulate path has no forwarding and the spec states no
  restriction; shipped kernels use 16-aligned tiles), and the outstanding-counter decrement
  landing on different real cycles in the simulator and the RTL when a completion's cycle begins
  frozen (the cluster lockstep cannot see it by construction).

**Decision:** the user chose to rebuild the cluster's tests on the branch and then merge it
(2026-11-25). §8.4 is that rebuild; the VU47P floorplan stays unmeasured.

### 8.4 The test rebuild before the merge

Three authoring passes ran in parallel against the settled shape, each written from the spec's
cycle table and the units' port contracts, not from observed behaviour.

- **The array** (`tensor_array`, `tensor_dpu`, the multiplier wrapper): the directed suite grew
  from 8 to 14 scenarios and runs at four parameter shapes; six properties state the commit and
  slot contract on a shadow derived from the port; the array got its first mutation gate, 21
  arms across the array and the dot-product unit, all killed; the array's lockstep and replay
  now drive garbage on every weight plane on every cycle but a run's unfrozen commit.
- **The staging buffer and the sequencer** (`tensor_stage`, `tensor_seq`): a checker shadow
  that rebuilds every weight-plane row from the scratchpad return alone and pins each row's
  landing tick, its isolation, its hold through S + DIM and its freeze; a slot shadow that pins
  `a_row_slot_q` to the commit-sampled slot on every beat; directed refill, frozen-plane and
  slot-changeover scenarios at two and four slots; eleven new mutation arms, all killed; the
  staging buffer's lockstep compares the weight planes again.
- **The composition** (`tensor_core_cluster`): a directed testbench of ten scenarios, a cluster
  checker of 21 properties for the three arguments §8.3 listed as argued and not gated (the
  row-counter phase, the plane's residency at the commit, the slot's agreement across units),
  every unit's bound checker in the same build, and 10 wiring mutation arms, all killed.

**No defect was found in the conversion.** The plane's residency at the commit has five cycles
of front margin at the default geometry: delaying the plane by five cycles at the array still
passes every scenario, and six fails.

**The first of the two review leads in §8.3 is confirmed as an RTL bug.** Two abutting
same-half TMMAs whose base rows are 13, 14 or 15 apart lose the earlier tile's accumulate on
the rows they share: 3, 2 and 1 rows. At 13 the read and the write of one row land on the same
cycle, which the RAM wrapper leaves undefined on the device. Distances 12 and 16 are clean. It
is in `tensor_mem`'s read-modify-write pipe, exists on `main` before this work, and does not
depend on the array's latency. It is not fixed: the remedy (forwarding, a start interlock, or a
base-row restriction in the spec) is a design decision. The repro is kept as a hidden scenario
in the cluster testbench and the bug is recorded in `resources/project_status.md`, Standing
Caveats. The second lead (the completion decrement on a frozen cycle) was not examined.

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
