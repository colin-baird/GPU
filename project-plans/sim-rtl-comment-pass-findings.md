# Open points raised by the clean-up waves

Recorded on 2026-11-17 from the comment pass over `sim/`, `runner/`, `rtl/core/` and
`rtl/common/` (base `983dba63`). The pass changed comments only. These are the points its
implementers could not settle by editing a comment: statements they could not verify, places
where the code, the spec and the old comments disagree, and arguments that are kept but
unchecked. Each entry is one reader's observation and has not been confirmed. The work items
they point at are in `project-plans/sim-rtl-quality-backlog.md`.



## Raised by the source-level wave (2026-11-17)

Bugs and hazards, none fixed here:

- **An assertion fires once assertions are compiled in.** `sim/src/timing/load_gather_buffer.cpp` asserts that a deferred claim never lands on a busy gather buffer. The gate build defines `NDEBUG`, so it has never run. With assertions on, it aborts six of the 25 cases in `sim/tests/test_line_port_beats.cpp` (the cases at about lines 408, 449, 855, 944, 1233 and 1557 at `c2994762`). Either the model overwrites a busy row silently or those fixtures drive an illegal sequence.
- **The register-verify build does not compile.** With `GPU_SIM_REG_VERIFY=ON` (or `GPU_SIM_REG_STATS=ON`), `reg_measure::same_value` in `sim/include/gpu_sim/timing/reg.h` takes the address of a `std::vector<bool>` proxy; three translation units fail.
- **The panic sweep can replay a stale tensor push (SB-05, judged from the code).** `TensorUnit::evaluate()` stages a FIFO push on a frozen cycle and relies on the next tick's seed to discard it; the panic sweep never seeds the tensor unit. Scenario: a fault latches at issue while a tensor op sits on the operand collector's output and the writeback stall is registered for the trigger tick; the first panic tick commits the stale push, the op runs, and its completion decrements the outstanding counter a second time. The copy engine returns before staging and is not affected; the other units were not checked.
- **`TimingModel::run()` at `num_sms > 1` on a kernel with a grid barrier** has no node to release the barrier and runs to the cycle limit. No in-tree caller does this.
- **DRAMSim3 writes `libdramsim3.so` into its source directory**, so every build directory that shares the fetched source rewrites one library that all of them load.
- **`dispatch_pkg::DIV_DLC_W`** is commented as `$clog2(DIV_WC_COMPUTE + 3)` in effect, while `divide_unit` loads `DIV_WC_COMPUTE + 3`, which needs `$clog2(DIV_WC_COMPUTE + 4)`. Both give 9 at the shipped geometry.
- **`warp_scheduler` still fails lint at `NUM_WARPS=16`**: `WARP_W` comes from `issue_pkg` rather than from `NUM_WARPS` (the other half of RS-09).

Backlog items whose premise or scope was wrong:

- **RS-33 (dead outputs).** The six outputs are value-checked by the `l1_tag_array` and `l1_mshr` unit testbenches, so they are unit-contract ports. What can go is `lsu_l1`'s sink-only inputs, leaving the leaf outputs unconnected in `l1_cluster`; that needs `l1_cluster.sv` and the `lsu_l1` probe top.
- **RS-07 (verdict structs).** Yosys's SystemVerilog frontend rejects a struct-member select on an array element, and the RTL standard lists that construct as out, so the per-warp, per-entry verdict planes would each need a scalar struct temporary. The change gets larger, not smaller.
- **RS-37 (`ctl_out_t` split).** The saving needs a `soc_top` port change. The harness reads those ports by name, and spec section 6.8 and the F2 floorplan's pblock pattern both assume one control-pipe pair per SM.
- **RS-35, the `str_ready_next3` rename.** The name is in the design notes, `rtl_arch.md`, the SVA files and a probe top.
- **RS-20 in `warp_scheduler`.** `tensor_pkg` is not in the issue-side file lists, so the row width became a module parameter `TMEM_ROW_W` that must equal `tensor_pkg::TMEM_ROW_W`; a root geometry package (G-03) would remove that.
- **SS-10 and SS-11 (shared base for the fixed-latency units).** `tools/diagram_extract_ast.py` counts every `ExecutionUnit` subclass as a diagram module and cannot see base-class fields, so the signal-diagram snapshot would lose a module boundary and several edges. The extractor changes first.
- **SS-02 and SS-14.** `tools/check_sim_rtl_constants.py` binds `kIssueToWritebackOffset`, `kWritebackBitmapLen` and the scoreboard's outstanding-counter fields by name; SS-14 also has about 70 call sites in other units and tests.
- **SS-32.** The boundary-trace configuration structs have users that hold no `SimConfig` (the SM harness and a test).
- **SB-06 (fatal checker exceptions).** No existing runner exit code fits: 0 clean, 2 panic, 3 timeout, 4 load or configuration error, and the checkers are explicitly not architectural panics. A new code is a contract change.
- **RS-11.** Four of the listed guards relate names that `issue_cluster` cannot see and belong in `reconv_stack`, `sfu_unit`, `sm_top` and `multiply_unit`. Yosys also rejects `$bits(<package>::<type>)` in a `localparam`; it accepts `$bits` of a port, a member select or a typed `localparam`. No guarded relation fails today.

- **Spec section 4.6.1 against the tensor stage.** The spec says the section 2.2 row un-permutation is applied "when rows are read out of the staging buffer"; the RTL applies it on the fill write and the read side carries no key. The result is the same; the sentence does not describe the RTL as built.

Design notes: a verification pass over the 25 notes corrected 183 statements and reported false statements that the comment pass had left in source comments. A follow-up pass corrected 104 of those statements in 35 files (comments only, proven by `tools/check_comment_only.py`).

## Raised by the source-comment correction pass (2026-11-17)

Reports that turned out to describe the code, a checker or a document, not a comment. Each is one reader's finding, confirmed by a second reader only where it says so; none is fixed.

Code and checkers:

- **`l1_data_array` has an unguarded shape.** `QSEL_W` is fixed at 2 while `QUARTERS = BEATS`, so with `BANKED = 0` and more than four beats the quarter select is multi-hot and a fill overwrites slot p with beat p+4's data. Every elaboration guard accepts that shape; the shipped geometry has four beats. Either a `BEATS <= 4` guard is missing or `QSEL_W` should be `$clog2(QUARTERS)`. The header now states the requirement.
- **`sfu_unit` needs `GROUPS >= 2`** (`GRP1_OH` depends on it) and no elaboration guard checks it.
- **`lsu_mem_if` reads a RAM row that may be written the same cycle.** On the accepted last beat of a burst that leaves the write queue empty, the request registers capture the ring head while a same-cycle push may write that slot. The value is never presented, but `prim_ram_mlab`'s stated contract covers captured reads. The wrapper's contract text or the capture needs a decision. (`lsu_coalescer`'s store-word bank has the same pattern; see its section below.)
- **`cl_gpu_hbm_wrapper`: the host-writable HBM reset is one-sided.** `cfg_hbm_reset` resets the AXI-clock side of the bridge's asynchronous FIFOs while the SM-clock side stays out of reset, which `fifo_async` documents as outside its reset contract.
- **`tensor_seq_sva`: `p_done_deadline` cannot fail** (its age counter saturates at the limit it is compared against, and resets on any completion), and **`p_no_double_take` fires on two legal identical commands** issued back to back, since the command word has no unique tag.
- **`tensor_stage_sva`: `a_no_take_while_inflight_full`** checks the unit's own output, so by the file's convention it is a `p_` property.

Simulator against RTL, and the spec:

- **Write-record slot cadence.** `cache.h`'s `L1_WRITE_RECORD_SLOTS` and spec section 5.3.2 give an N+5-cycle hold; the `lsu_l1` design note derives an N+6 recurrence for the RTL. Whether the two differ at odd N (a store-secondary chain at N=5, say) needs a measurement.
- **Spec section 5.3.2 contradicts itself on `WRITE_BUFFER_FULL`:** one RTL note says it is the transport's `wr_req_stall`, the two-slot paragraph and `lsu_l1.sv` make it the L1's own record-slot occupancy.
- **The write-request stall means different things on the two sides.** The simulator's `FixedLatencyMemory::next_request_stall()` is a write-burst port hold; the RTL's `wr_req_stall` is write-queue-full. Spec section 5.6 states a one-to-one mapping.
- **Spec section 2.3.4 says the SFU descriptor file "resets to zero".** In the RTL it is a reset-less RAM that powers up zero and survives `rst_n`, as section 6.6 and the unit header say.
- **Residency planes differ around a retirement.** The scheduler clears a cycle earlier and only on unfrozen cycles; `fetch_unit` clears on the cluster's registered copy, frozen or not, and ORs launched warps in where the scheduler replaces its plane. The design note describes it; nothing tests the window.

Coverage gaps (for the verification build-out, not for now):

- `fetch_unit`'s eligibility-conservation argument has no check that exercises it: the unit testbench drives decode's faces as free pins, and the cluster testbench runs without `busy_q`.
- `tb_l1_mshr`'s randomized sweep never drives an allocate and a release of the same line on one cycle.
- `tb_lsu_addr_fifo`'s composed-pair harness never presents a successor at A+BEATS, the one case where counting entries from the first beat push matters.
- `tb_mem_port_splitter_directed`'s worst-case test is still named "forty-four beats"; it buffers 76 at the shipped geometry. The name is matched by a mutation arm in `rtl/cmake/soc_f2.cmake`, so renaming it is a three-file change.

## Raised by the third wave (2026-11-18)

Bugs and hazards, none fixed here:

- **`warp_scheduler`'s `pk_q` has no reset value inside a reset-first block**, so `rst_n` acts as its clock enable. The standard asks for such state to sit in a block tagged `// no-reset:`. slang-tidy reports it, and it is the one reason eight tops (the scheduler and everything above it) are not registered for the slang gate. `load_bridge`'s `r_id_q` has the same shape and slang-tidy does not report it.
- **Every `cl_core` harvest reported FAIL** (fixed in this wave). `rtl/synth/vivado/cl_core/expected.json` carried a round record under a top-level key that the checker read as a constraint, so the harvest failed on a key no report carries while every real gate passed. The key is gone and the record is in the README's probe row; the local result now parses as a pass. Its setup slack is negative at the F2 period and no gate asserts slack there, which is the owner's threshold decision (F-04).
- **`NUM_WARPS` is not a free parameter of `sm_top`.** Both sweep points (4 and 16) fail lint on the package-side elaboration guards, because `issue_pkg` fixes the warp count at 8. Only `TENSOR_FIFO_DEPTH=8` and `STALL_REPL=1` are registered as sweep points. A root geometry package (G-03) is what makes the other two possible.
- **The copy engine reads the memory port's staged read request before the port evaluates in the panic sweep** (`copy_engine.cpp`, `walk_rows`). The normal sweep has the opposite order. The cross-stage lint, which now checks real evaluation order, records it as its one accepted exception; the order difference between the two sweeps is SX-10.
- **ECALL does not gate the warp's next pick.** The instruction after an ECALL can be picked and dispatched while the warp is still active, up to three cycles before the retire stages it inactive. This is why an occupancy-derived drain term is not cycle-identical to the current one (SB-03).
- **`issue_pkg::TENSOR_FIFO_DEPTH` restates `tensor_pkg`'s value with no guard** (the scratchpad cap has one in `sm_top`). It matters only for a standalone issue cluster at a non-default depth. `GATHER_ENTRIES = 4` is still a repeated literal default in four files.
- **`InstructionMemory` has a mutable `data()` accessor that nothing calls.**
- **`execution_unit.h`'s `kExecUnitCount = 8`** duplicates the count now derived from the unit list in `types.h`.

Backlog items done in part, or not done because the premise was wrong:

- **RS-03.** The replica bank cannot be a struct port: the same port is instantiated at four widths (1, 17, 25 and 51 replicas). Ports stay bit vectors and each level reads the bank through a struct view declared in `dispatch_pkg`.
- **RS-19.** The round-robin pointer is a shared block. The one-hot decode is not: the nine sites have module-parameter widths, so the shared form is a small `rtl/common` module, not a package function.
- **RS-21.** `GPRF_DEPTH` and `SFU_GROUPS` are not recomputations a unit could replace: the units derive them from their own parameters and the package values agree only at the default. The first is deleted (unreferenced); the second stays (the constants check reads it).
- **RS-30.** `rd_resp_addr_q` is not dead as far as verification goes: the lockstep schema, the replay comparator, the unit and directed testbenches and the formal checker all read it.
- **RS-36.** The AXI3 buses are bundled. The AXI4 half is blocked: its ID width is a per-instance parameter (6 in the harness, 16 in the F2 build), a struct port then needs `parameter type`, and this tree's Yosys rejects that. The Avalon half saves little, since every edge of it is a flat port that a testbench or the harness drives.
- **RS-42.** The tree's convention for an open pin is an inline `PINCONNECTEMPTY` waiver, not a waiver file; the item follows the convention. Most remaining sinks are a module's own unused inputs, which need a port change in parent and child together.
- **RS-18.** Accessors cover the items the backlog listed. `lsu_dispatch`, `tensor_dispatch`, and the variant reads in the multiply, divide and SFU units still slice the op field literally.
- **RS-06.** The sink plumbing is gone; no cluster output was removed. Which of about forty open cluster outputs no testbench reads has not been audited.
- **SB-03.** Removing the operand collector's vestigial registers removes the only source of a diagram edge that `tools/diagram_extract_ast.py` requires and that `timing_discipline.md` documents in three rows; both change with it.
- **SS-43.** Two of the three decode sites get the instruction only through the fetch stage, which has to change too. Measured: the three decodes are about 2% of wall time, so the payoff is small.
- **SS-19.** There were three name tables, not four; the anchor in `stats.cpp` was a different table.
- **P-08.** See the `NUM_WARPS` point above. The backlog's claim that `TENSOR_FIFO_DEPTH=8` fails is out of date.
- **D-02.** Only the three mechanical cuts were made (about 100 KB). The benchmark paragraph held dated A/B measurements that are in no other document; it is kept verbatim in `project-plans/archived/workload-benchmark-ab-history.md`.

What the new gates report today (each is a list to work down, not a failure):

- `rtl_style_lint` (report mode): 42 findings, 20 missing `_q` suffixes and 18 reset-less blocks without the tag among them.
- `rtl_filelists`: 28 lists are not in canonical order, and three (`fetch_unit`, `instr_buffer`, `scoreboard`) list `dispatch_pkg.sv` although nothing in their closure references it (waived with that reason; dropping the entries retires the waivers).
- Test labels: 210 tests have no label because the label set has no bucket for the end-to-end diffs, the harness smokes, the workload benches and the tool self-tests. Three labels (`sim_unit`, `rtl_l2`, `rtl_l3`) need CMake 3.28 or later and are silently absent on an older one.
- slang-tidy's `OnlyAssignedOnReset` check prints a warning with no diagnostic on five units and is left out of the check set.

Left by the whole-diff review:

- **Two modulo counters.** `rr_ptr` (round-robin pointer, with a clear and a next-value output) and `wrap_counter` came from two lanes and do one job; they also differ in parameter names and in the static-assert idiom. Folding `rr_ptr` into `wrap_counter` changes the wrap expression in `warp_scheduler` and `fetch_unit`, so it needs its own equivalence proofs.

For whoever works on these tools next:

- `tools/rtl_equiv.sh` cannot compare a module whose port list changed. The method that worked: two flat-ported wrappers with the old port list and the same instance name, one around the old module and one that packs and unpacks the new ports, compared with `--gold-dir` / `--gate-dir`.
- The `soc_top` and `cl_core` proofs at two SMs do not fit in this container's memory; at `-G NUM_SMS=1` each takes about twenty minutes.
- Yosys needs a package's own enum constants package-qualified inside a package function; Verilator accepts them unqualified.
- The fit scripts' operator interface changed: one `VV_JOB` replaces the twelve per-probe job variables, and a relative `VV_XDC` is resolved against `rtl/synth/vivado/`.
- A change to a parameter default renames Verilator's specialised classes, so an already-configured build needs its `V*.dir` directories removed before it links.

## warp_scheduler

- `rtl/core/warp_scheduler.sv`: Possible real bug, not a comment problem (backlog L-01). The module's own contract says that an inhibit asserted without a same-cycle fl_flush lets the held issue face present again. soc_csr does exactly that: it holds panic_issue_inhibit through QUIESCE and PANICKED and ties fl_flush to 0. The comments now say this truthfully (the panic port group and the design note), but whether the held bundle re-dispatches during a halt has not been checked by a test.
- `rtl/core/warp_scheduler.sv`: Two geometry parameters are not derived (backlog RS-09; a source fix, so not done here). WARP_W comes from issue_pkg rather than from NUM_WARPS, and IFT_W is sized from TENSOR_FIFO_DEPTH alone. The header now lists them as parameter limits: NUM_WARPS <= 2**issue_pkg::WARP_W, and TENSOR_FIFO_DEPTH must be the largest of the four caps.
- `rtl/core/warp_scheduler.sv`: Statements kept but not proven. These came from the old comments, look consistent with the code, and no directed test or SVA checks them: the in-transit <= cap bound (invariant 6), the wsel_q / pair-form identity, why the record-B corrections need no act_w qualifier, and why the §5.7 gate covers every predecessor and is stale only in the safe direction. The design note marks each of them as unchecked.
- `rtl/core/warp_scheduler.sv`: The design note's list of 'writes that still land on a frozen cycle' is taken from the old header plus my reading of the code. It may not be exhaustive: registers rewritten every cycle with consistent values (eq_*_q, sq_q, set_prev_*, gbar_all_arrived_q) and the launch-face load are not listed.

## lsu_l1

- `rtl/core/lsu_l1.sv`: The old header said WRITE_BUFFER_FULL is the transport's combinational wr_req_stall. The code reports WRITE_BUFFER_FULL as the ledger occupancy (st_stall_q[2] = act_store_port && !wthru_free) and reads mem_wr_req_stall only in wr_accept. I removed the claim and the design note now states what the code does. If the spec's §5.3.2 RTL note says the same thing as the old header, the spec and the code disagree.
- `rtl/core/lsu_l1.sv`: Record-slot occupancy is counted two ways. The old RTL header measured 'N+5 cycles' from the rank load; cache.h's L1_WRITE_RECORD_SLOTS measures it from the grant. The gate actually counts a reservation from the cycle after its load until the accept, which is N+5 only when the load is granted at once. The note says this and keeps only the ceil((N+5)/2) rate that both sources agree on.
- `rtl/core/lsu_l1.sv`: The backlog asks for one home for the client-face protocol (lsu_coalescer.sv:378-428 vs lsu_l1.sv:85-145). This file now keeps two port-group lines citing §5.3.3, and the full producer obligations are in resources/rtl_units/lsu_l1.md. The lsu_coalescer implementer should cite §5.3.3 or that note rather than restate it.
- `rtl/core/lsu_l1.sv`: lsu_l1 has no SVA and only a smoke testbench (rtl_tb_lsu_l1), so every invariant in the design note is marked 'unchecked'. The old header's 'SVA obligation at settle' promises are gone.

## lsu_coalescer

- `rtl/core/lsu_coalescer.sv`: The store-word bank can break prim_ram_mlab's input contract that raddr must not equal waddr while wen is high (artifact 4). The old header said this rule was met structurally in 'the two windows where a read and a write coexist'. There is a third window. When a slot is admitted as the sole occupant (a cold start, or a refill after a load's final retire while the other slot is empty), senior_sel_d re-points the seat at the filling slot. On its first unload beat, with dburst_q low, sw_raddr = {slot, 0} == sw_waddr = {slot, 0} while wen is high. The value read is not consumed (no command is presented during the unload), but the contract is violated. I did not carry the old discharge claim into the note or the source; this is a source-level fix and not mine to make.
- `rtl/core/lsu_coalescer.sv`: The header and the note cite named sections in files other implementers are editing in this same pass: THE CLIENT FACE IS MEMORYLESS in lsu_l1.sv's header, and THE TAG CONVENTION in lsu_gather_file.sv. If those headings are renamed or removed, the citations go stale. The orchestrator should re-check them after all files land.
- `resources/rtl_units/lsu_coalescer.md`: Two old schedule statements were wrong, and the note states the verified version of each. First: the fallback retire's new shadow seed lands four cycles before the earliest next outcome, not two (seed at O+3, earliest outcome O+7). Second: in the entry-retire argument, the next seed-empty unload's last beat is no earlier than T+BEATS+1, not T+BEATS. Both bounds still hold, so behavior is unaffected. Invariants 4, 5, 6 and 7 in the note are marked 'unchecked' because I found no testbench case or SVA that targets them directly.

## l1_data_array

- `rtl/core/l1_data_array.sv`: Backlog cross-reference (area L3 vs the comment at old :574-580): I deleted the comment, which argued that sharing one crosspoint array between gather and store is strictly more logic. It was a rejected-alternative argument, so the comment side of the disagreement is gone. Whether area item L3 is worth doing is still open, and I did not carry the argument into the design note.
- `resources/rtl_units/l1_data_array.md`: Two design-note invariants have no direct checker and are marked unchecked (structural): the payload LUTRAM never sees raddr == waddr while wen is high, and the payload row is always written in time. The prim_ram_mlab behavioural model does not flag a collision, so no gate catches a violation of the first one.

## sfu_unit

- `rtl/core/sfu_unit.sv`: Two blocks named in backlog 5.x as having no reset branch and no no-reset tag are left as they are: the ld_addr_q/ld_data_q/ld_pd_q always_ff (base line 801) and the op_* always_ff (base line 1025). The first is preceded by a 'no-reset (address/data/record):' comment, which does not match the tool's 'no-reset:' tag form. The second has its tag above the declarations, not above the always_ff. Fixing either one means adding or moving a tool-read tag, and check_comment_only forbids that. The 'no-reset (pipe_delay):' lines are also not canonical tags. All of this needs a pass that is allowed to change tags.
- `rtl/core/sfu_unit.sv`: The old header said a load word presented in cycle N is 'visible in storage from cycle N+3'. The code writes it at the edge that ends N+1, so the asynchronous descriptor read sees it during N+2. I could not match the N+3 count to any convention, so I left it out. The new header and the note state only the verified write edge.
- `resources/rtl_units/sfu_unit.md`: The old comments said the shift-amount-select equivalence and the EXP_SPLIT clamp threshold were 'machine-checked over the whole space'. No such checker exists in the tree, so the note marks both invariants as having no standing exhaustive check; the tb_sfu_unit family cases only exercise them.

## copy_engine

- `rtl/core/copy_engine.sv`: The LOAD_REPL band copies (`fmt_load_x`) and `fr_dstw_next` / `fr_grpw_next` are net-level `(* keep, dont_touch *)`. rtl/CLAUDE.md rule 7 says Vivado keeps only the net in that case, and an equivalent combinational copy can still merge back. So it is unproven that these replicas survive on the target part. The comments now just say 'timing-driven, undoing it needs a fit'. This overlaps backlog RR-08.
- `rtl/core/copy_engine.sv`: `comp_valid_q` and `busy_q` follow the presentation, but the records reach the bank ports `smem_unit` WNET_LAT cycles later. Spec §4.6.2 says a descriptor completes when its last SMEM write commits. The old comments called this resolved because the sim fires on the same cycle and the write network neither drops nor reorders a group. The note keeps only the factual timing and does not carry that argument. Whether the spec wording should name the presentation is left to the orchestrator.
- `rtl/core/copy_mem_smem_cluster.sv`: I removed the old header paragraph calling this node 'the fit-probe unit (P31)'. Its synth probe file list is the shelved Quartus one, and I found no Vivado probe for it under rtl/synth/vivado/. If a Vivado probe is meant to exist for this node, that belongs in rtl_arch.md or the probe registry, not in source comments.

## smem

- `rtl/core/copy_mem_smem_cluster.sv`: This is not my file. Its port comment above s_beat_push_q still says 'TB-terminated: the absent shared-memory front end owns both'. smem_front exists and sm_top instantiates it as u_smem_front, so the comment is false. I deleted smem_front's own sentence that pointed at it.
- `rtl/core/tensor_smem_cluster.sv`: This is not my file. Its port comment still calls fifo_size_q 'the scheduler's occupancy gate'. In sm_top the same signal also feeds smem_front's entry gate. I reworded smem_unit's copy of the comment to say both.
- `rtl/core/smem_unit.sv`: The header still claims 'PHASES == 1 elaborates but has no build target'. This comes from the old comment ('remains elaborable ... lint-checked ad hoc'). I could not verify it without a build, and builds were not allowed.
- `rtl/core/smem_front.sv`: The old header said the entry gate 'sits inside the AGU's already-registered A1 divergence (the sim stalls AFTER the walk, this path before it)'. That is false: sim/src/timing/ldst_unit.cpp checks admission before the walk, and lsu_agen.sv's A1 note says LdStUnit holds the same way. I deleted the claim. I did not check whether the RTL and the sim are cycle-identical in the one-cycle conservative full-queue case; both read the committed size.
- `resources/rtl_units/smem_unit.md`: The note is exactly 200 lines, the budget limit. Any future addition has to replace existing text.
- `rtl/core/smem_unit.sv`: The old store-landing-shadow comment said 'a successor cannot pop before the cycle after the last landing'. My cycle count says the last record reaches the bank ports at t+n+2, the same cycle as the earliest successor pop; the successor's first bank access is t+n+3, so ordering still holds. I wrote it that way in the note (invariant 9) and pointed the source there. Please confirm the off-by-one reading.

## tensor_stage

- `resources/gpu_architectural_spec.md`: The §4.6.1 SMEM streamer paragraph (the one starting 'The §2.2 intra-tile XOR row swizzle costs the fill path nothing') says the row un-permutation is applied when rows are read OUT of the staging buffer, on the buffer read index. tensor_stage applies it on the fill WRITE (xbar_chunk and the remapped write enables), and its read side has no key. Software cannot see the difference, but the spec text does not match the RTL. The spec is not in my file set, so I did not edit it.
- `rtl/core/tensor_stage.sv`: The old 'KNOWN LIMIT AT SLOTS > 2' comment said the round-robin pointer w_alloc_q could name a busy slot while slots_in_use shows room. I think that argument is wrong. Slots are claimed in admission order and released in start order, and every stream is DIM cycles long, so the pointer names a free slot at any SLOTS whenever the count shows room. I replaced it with that statement and marked it 'Unchecked' in the design note (invariant 6). No guard or property checks it; please confirm.
- `rtl/formal/tensor_stage_sva.sv`: a_tmemld_take_owns_port, a_stall_uniform and the other a_* items sit under a 'driver contract (assumptions)' banner but are written as assert property. The old tensor_stage port comment called a_tmemld_take_owns_port an 'SVA assumption'. My comment now just names the property, without saying assume or assert.
- `rtl/core/tensor_stage.sv`: I kept the header mapping needs_smem <- compute_needs_smem_request(), but did not verify the two are equivalent. The RTL request has four clauses, and clause (a) is qualified by start_gap. The sim function's own comment describes three clauses.
- `rtl/core/tensor_stage.sv`: Three parameter limits are stated in comments but no RTL check enforces them: ADMIT_DEPTH >= FILL_READS + 2 (otherwise a fill can start later than the model's), DIM == 16 (only the sim config enforces tensor_array_dim == 16), and SLOTS >= 2. Adding guards would be a code change, so I left them as comment and note statements.

## decode

- `rtl/core/instr_buffer.sv`: Two comments say decode_unit's header states the §8 push-bit contract and its three cases (the ones beginning '(`decode_unit`'s header).' and '`decode_unit`'s header states the'). That argument now lives in resources/rtl_units/decode_unit.md, so these pointers need retargeting by whoever owns instr_buffer.sv.
- `resources/rtl_arch.md`: The instr_buffer 'Pending maintenance (the induction)' row says `decode_unit`'s header states the contract and its three cases. It should point to resources/rtl_units/decode_unit.md instead. The file is outside my list.
- `rtl/core/decode_unit.sv`: The `always_ff` that updates `dq_pb_q` has no reset branch and no `// no-reset:` tag (backlog 6.8). Adding the tag would add a tool-read comment, which the comment-only checker rejects, so I gave the reason in plain prose instead (the flop is read only when dq_valid_q && !dq_fresh_q, which always follows a held edge). The tag itself still needs adding in a source-change pass.
- `rtl/core/decode_unit.sv`: The old comment said `fd_live` is 'one combinational level off fd_valid_q'. In fetch_unit, fd_live = fd_valid_q && !doomed_rdr && !doomed_spec, and I did not check how deep the doom terms are, so I dropped the depth claim and kept only 'COMBINATIONAL doom mask'.
- `rtl/core/decode_unit.sv`: The `dq` rank split exists because of the shelved part's block-RAM clock-to-out (backlog RX-09, class X). I described it in device-neutral terms ('timing-driven; removing it changes the schedule') and did not claim it is still needed on UltraScale+. That question needs a fit.

## fetch

- `rtl/formal/fetch_unit_sva.sv`: Its header says the eligibility conservation argument 'is stated and proved in the unit's own header'; that argument now lives in resources/rtl_units/fetch_unit.md. File is outside my set, so the pointer is now stale.
- `rtl/core/fetch_unit.sv`: Backlog RX-10: fetch_unit and warp_scheduler keep two residency planes with different launch semantics (set-named vs replace-whole-plane; scheduler resets all-active). I removed the false 'collapses when the control plane lands' claim and recorded the duplication as unchecked invariant 7 and in the design note; resolving the duplication is a code decision, not mine.
- `rtl/core/instr_buffer.sv`: Port classification inconsistency in the code-adjacent banners: the old header called the push face REGISTERED forward while its port banner says COMBINATIONAL forward (off decode's rank flops); the header now says COMBINATIONAL. flush_oh is a REGISTERED one-hot but sits under the port banner '(COMBINATIONAL backward)'. I left the banner text as is beyond the per-signal comment; orchestrator may want the banner split.
- `rtl/core/instr_buffer.sv`: The pending-bit contract and pre-read are also stated in decode_unit.sv's header (other owner). My design note carries only the buffer-slot induction (hold/shift/push) and cites decode_unit for the staging; if the decode_unit owner writes a note, the two notes should cross-reference rather than duplicate.
- `rtl/core/instr_mem.sv`: The header cites spec §4.8.2 cause 0x8 (committed-path runaway fetch, registered at issue) as a spec statement; I found no RTL in rtl/core that raises cause 0x8, so the comment states the spec's rule only and does not claim the RTL implements it.

## sm_top

- `rtl/core/sm_top.sv`: The freeze-gated TMEMRD return-rank flop `tm_row` has no reset branch and no `// no-reset:` tag. Adding the tag would be a tool-read comment the checker forbids in this pass, so it needs a separate change.
- `rtl/core/sm_top.sv`: Several statements were carried into the design note from the removed comments without separate verification: `wb_arbiter` keeps the stall equation as a named node in both STALL_REPL shapes; the shim's `pipe_delay` adds the operand-collect rank to `tmrow_q` / `cps_valid_q`; `tensor_mem` presents a row two gated cycles after its grant. None looked wrong. The note's 'unchecked' markings mean I found no dedicated SVA or guard; I did not search the testbenches exhaustively.

## alu_reconv

- `rtl/core/reconv_stack.sv`: The old header contradicted itself and the code. One passage said the functional model reports a merge-then-switch as JOIN_SWITCH with join_entries_drained left at zero. functional_model.cpp actually stamps merged_entries for a switch too, and the W1 paragraph agreed with the code. I did not carry the false version into the source or the note.
- `rtl/core/alu_unit.sv`: I kept the occupancy statement (e0/e1/e2/fx/fxs valid, no busy port) as header invariant 9, but no RTL consumer reads those valids. I also dropped the old 'timing row 3' citation, because that row describes OperandCollector busy, not the ALU. Whether the RTL panic drain needs ALU occupancy at all is not settled here.
- `rtl/core/alu_unit.sv`: Backlog section 6 lists source-code items for this file (the copied selected face, the kept mux topology). They are not comment items, so I left them alone.

## mul_div_wb

- `rtl/core/wb_arbiter.sv`: tools/check_comment_only.py treats the prose phrase 'synthesis folds' as a synthesis pragma tag. The old header and the fc_* block both contained it, so a comment with that phrase has to stay on each of those two lines. Both comments are now true one-liners about the kept nodes. The same false positive caught 'synthesis probes' in opcol_wb_cluster.sv, which I reworded. The checker's pragma regex may want tightening.
- `rtl/core/divide_unit.sv`: I kept, but did not check against the arbiter's lattice, the claim that a due divide can lose its reserved slot to an LDST source or to a held fixed entry and then stays due until granted (the saturated counter tail). It is consistent with wb_arbiter invariant 2.
- `rtl/core/opcol_wb_cluster.sv`: Backlog RX-01 (retire the module or mark it test-only) is a code decision and not mine. The header now says what is true: no design module instantiates it; its testbench and the spine probes use it.

## issue

- `rtl/core/issue_pkg.sv`: WB_OFF_SHLD (14) and POP_OFF_SHLD (9) are an open owner decision. The comments now say only what the code does: the value, how each is written as a sum, and which sim member mirrors it (WarpScheduler::smem_wb_offset_ / smem_pop_offset_). I removed the old claim that 14 is the cycle smem_unit's wb_valid_q first reads high. The spec (§4.3) puts the completion at E+16 and the pop at E+11, so that claim was wrong. I did not carry it into a note.
- `rtl/core/issue_cluster.sv`: The fl_flush input is still described as the panic flush (REGISTERED forward, §4.8.1). soc_csr ties it to 0 (backlog §5 item 6), so in the composed SM the 'inhibit without a same-cycle flush re-presents the held issue' case is the only one that can happen. I described the port, not that tie-off. Whether to wire the flush or delete the chain belongs to the backlog.
- `rtl/core/dispatch_pkg.sv`: I could not check invariant 3 (TN_OP_* equal tensor_pkg::tensor_op_e) against TENSOR_OP_TMEMZ, which falls outside the lines of tensor_pkg.sv I read. TMMA=0 and TMEMLD=1 match. The old comments made the same claim, so I kept it.

## gather_mshr

- `rtl/core/l1_mshr.sv`: The old input contract said 'an allocate and a release never name the same LINE on one cycle', and spec §5.3.1's RTL note argues the same: a command to a resident line hits, so it never reaches the miss path. This conflicts with spec §5.4 ('Residency is not the hit condition': a resident line with a live chain allocates a secondary) and with `lsu_l1.sv`'s `chain_grew`, which explicitly handles a merging allocate linking onto the entry released that same cycle (`alloc_link_now && ms_alloc_tail_idx == ar_rel_idx_q`). I removed the contract from the header. I replaced it with a statement checked against the code (invariant 7: such a link leaves the new entry its chain's head from the next cycle). The spec's §5.3.1 RTL note paragraph, and its claim that suppressing the tail match is unneeded because the state is unreachable, probably need a spec owner's review. I did not carry that argument into the design note.
- `rtl/core/l1_mshr.sv`: I replaced the old header's payload read-during-write argument ('the read is always of an entry whose burst finished cycles ago'). The replacement in the note is a per-{entry, column} ordering, G >= A+2 for a fresh entry and a write no earlier than G+3+k after a reallocation, derived from this module's candidate lag and spec §5.3's release-at-grant+1 rule. The old wording looked too strong at the edge case G = A+4, and I could not verify it.
- `rtl/core/lsu_gather_file.sv`: Not verified: the header claim that gather writebacks may complete out of order across one warp's entries, and that this is safe because of the scoreboard's WAW gate. I kept it in the design note as written in the old header and did not check the scoreboard's WAW logic.

## lsu_mem_if_tag

- `resources/gpu_architectural_spec.md`: The §5.3 tag-array RTL note still says 'today's single-launch RTL meets the launch half trivially (the harness contract is one launch per power-up)' and 'a persistent multi-launch control plane must clear validity at CTRL.START'. soc_csr's RELAUNCH holds soc_rst_n, so every launch follows an SM reset. The spec is not mine to edit; l1_tag_array now states the true mechanism.
- `rtl/core/l1_tag_array.sv`: The old header claimed the §5.3.1 pin is 'the OR of a chain pin and a per-set outstanding-write count' and that a 'write-ack pin' prevents eviction of a line with a write-through in flight. Both are false: the spec and CacheTag have only the chain pin, and a write-through pins nothing. These were removed and not carried forward.
- `rtl/core/l1_tag_array.sv`: lu_rtag_q was described as feeding a '§5.3.1 pin-stall trace event'. No such event exists in the spec or the trace doc, and lsu_l1 only sinks the signal (dead output, backlog RS-33). The comment now says lsu_l1 sinks it; removing the port is source work outside this pass.
- `rtl/core/l1_tag_array.sv`: The old OUTPUT_REG rationale said 'prim_ram_sdp's read pipeline has no clock enable'. The wrapper pipelines ren so rdata_q updates only on an accepted read, though its second stage still advances on the edge after acceptance. The point was framed around 'any future §4.7 freeze', so it was dropped; only the schedule reason (verdict at N+2) remains.
- `rtl/core/lsu_mem_if.sv`: No unit testbench or SVA property reads transport_idle (only the mutant copies mention it), so invariant 10 is marked unchecked at unit level in the design note. rd_resp_addr_q is sunk by both consumers (backlog RS-30); the comments describe it only as part of the response face.
- `rtl/core/lsu_mem_if.sv`: Spec §5.6.1 and mem_bus_wrapper still use Cyclone V f2h_sdram and MPFE terminology. My comments cite the section numbers and use device-neutral wording; the spec and wrapper text are outside my file set.

## l1_rest

- `rtl/tb/l1_fill_skid/tb_l1_fill_skid.cpp`: Not my file, but its header says the skid is standalone ('no cache controller instantiates it') and that its exploration window is open. Both are stale: l1_cluster instantiates it.
- `rtl/core/l1_fill_skid.sv`: Header invariant 2 (no overflow, so full_q is never read) has no checker. Backlog RR-14 lists this unguarded push as source work; I did not do it because it is not mine.
- `rtl/core/l1_cluster.sv`: Backlog 6.8 lists mem_rd_req_*_q at the arbitration (lines 771-774 before the edit) as combinational signals with a _q suffix. That is a naming problem in the code, so I left it.

## lsu_rest

- `rtl/core/lsu_agen.sv`: The old comment on the BEATS >= 2 elaboration guard said the entry accounting holds 'with a cycle to spare' because the accept cadence is BEATS+1. That is false: the state graph reaches AGEN_IDLE on the drain cycle (A+BEATS) and accepts there, so the cadence is BEATS, which matches the sim's LdStUnit header. The predecessor's first beat push (A+2) shows in entry_free_q only from A+3, so the successor's gate sees it only when BEATS >= 3. At BEATS == 2, with exactly one slot free, a successor would be admitted one entry too many. I dropped the claim and kept the true reason for BEATS >= 2 (a one-beat walk has no AGEN_WALK cycle). The design note records the BEATS == 2 case as unchecked. Tightening the guard to BEATS >= 3 is a code change, so I left it for the owner.
- `rtl/tb/lsu_agen/tb_lsu_agen.cpp`: Not my file, reported only. The test 'back-to-back operations run at the BEATS+1-cycle cadence' pins its Model's BEATS+1 presentation spacing. Its comment says 'a unit that kept the old BEATS cadence ... fails here', which is history phrasing and reads as if the unit cannot abut at BEATS. The file's own ABUTTING tests drive the BEATS cadence.
- `rtl/core/lsu_cluster.sv`: I dropped the header's second reason for the node to exist ('the fit-probe unit for the composed LSU'). No Vivado probe for lsu_cluster exists under rtl/synth/vivado/, so the claim is either about the shelved Quartus flow or not true today.
- `rtl/core/lsu_pkg.sv`: BURSTCOUNT_W = 11 is the shelved board's bridge pin width. Removing it is code item RS-34 in project-plans/sim-rtl-quality-backlog.md, which is not mine. The comment now just calls it the §5.6.1 attach contract's fixed burstcount pin width, with no vendor document cited.

## tensor_seq_array

- `rtl/core/tensor_drain.sv`: The accumulate read lands at P + 3 + i + L. The 3 is the three fixed port registers (the §4.3 lookahead), and LEAD_D = TENSOR_ARRAY_LAT - 1 does not depend on TENSOR_RD_LEAD. It matches the array's exit cycle S + 1 + i + L only while TENSOR_RD_LEAD == 3, because P = S - (TENSOR_RD_LEAD - 1). The old header said this offset tracks TENSOR_RD_LEAD. The code does not do that, so I did not carry that claim forward. The comments now state the dependency (header invariant 7, design note invariant 9). No elaboration guard checks it.
- `rtl/core/tensor_core_cluster.sv`: Not my file. Its header comment says that when TENSOR_RD_LEAD changes, 'the drain's lead pipe grows to match'. That is false of tensor_drain's code, which is the same issue as the previous item.
- `resources/gpu_architectural_spec.md`: Not my file. §7.1 says the TMEMRD parity lookahead is '2 in the timing model, 3 in the RTL'. §4.3 and sim/include/gpu_sim/timing/warp_scheduler.h (kTmemrdExecuteLookahead = 3) say both use 3. tensor_drain's old header repeated the stale 2-ahead claim; I removed it.
- `rtl/formal/tensor_mem_sva.sv`: Not my file. tensor_mem's old header called the driver contract 'SVA ASSUMPTIONS', but the a_* properties in this file are written as `assert property`. The new header just cites 'the a_* properties' and does not say assume or assert.
- `rtl/core/tensor_array.sv`: The 4-bit stream counters still assume DIM == 16 with no guard in the RTL; only the simulator's config rejects other values. The comment now says this. This is backlog item RS-35, a code change, so not mine.

## tensor_rest

- `rtl/core/tensor_cmd_fe.sv`: The header claims an idle TMEMZ retires at accept+3, which needs the take at A+1 to equal the start S. That is consistent with resources/rtl_units/tensor_stage.md (admitted and taken on the cycle it reaches the arrival head), but I did not trace it through tensor_stage/tensor_seq code. The A+2 legality bound comes from the fifo_ram/fifo_reg show-ahead contracts, which I did verify.
- `rtl/core/tensor_core_cluster.sv`: The old drain_parity port comment said 'two cycles from now'. tensor_drain's header says three cycles ahead, and lockstep_tensor_cluster compares against current_tmemrd_port_conflict(p, 3), so the comment now says three. tensor_mem's header still calls it 'two-ahead' (probably counted relative to TMEMRD issue). That file is not mine and someone should reconcile it.
- `rtl/core/tensor_pkg.sv`: The checker reads the phrase 'synthesis probes' in a comment as a tool tag, so the UNUSEDPARAM waiver line has to keep that phrase. It does, and the statement is true.

## mem_port

- `rtl/core/mem_bus_wrapper.sv`: Spec §5.6.1 is still titled 'Cyclone V f2h_sdram (RTL contract)', and the per-beat byte-enable sourcing it carries is written against that shelved part. The header now cites §5.6.1 and has no vendor figures. The spec itself is not mine to edit, and it is unclear whether the shelved-part sourcing should remain the wrapper's normative reference.
- `resources/rtl_units/gbar_sync_node.md`: Invariants 2 (ready and inactive are disjoint) and 5 (the SM's one-cycle ready low reaches the node intact through ungated ranks) are marked unchecked. I found no unit test or SVA that covers them; the composed soc gates may exercise them indirectly, but I did not verify that.

## soc

- `rtl/core/soc_top.sv`: The claim that the per-SM copies of the inbound control pipe survive 'because synthesis keeps equivalent registers' is unverified for Vivado: the pipes carry no dont_touch attribute. I kept it, reworded, because the checker treats 'synthesis keeps' as a tool-read tag tied to that line.
- `rtl/core/soc_csr.sv`: The fl_flush rationale ('the reset sequence's soc_rst_n clears what a flush would') comes from the old comment and I could not verify it. Backlog section 6 item 6 says the SM's '|| fl_flush' reset arms are dead logic and that an inhibit without a flush re-presents the held instruction. I removed 'PROVISIONAL' and 'yet'; whether the claim holds is a design question.
- `rtl/core/soc_csr.sv`: RST_HOLD_CYCLES (a bare 8) has no comment. The backlog's coupling RST_HOLD_CYCLES >= LINK_STAGES + 2 (RS-45) is a source item, and no removed comment states it, so I added no claim.

## bridges

- `rtl/core/load_bridge.sv`: Code gap, not fixed because this pass changes comments only. In LB_W_BEATS, load_err_q <= werr_q at the burst's last word reads werr_q from before that word's word_dropped update. If the only dropped word is the burst's final word, B returns SLVERR but load_err_q never pulses, so STATUS.LOAD_ERR is missed. Header invariant 3 now states this behaviour truthfully; the code fix belongs to the source-change backlog.
- `rtl/core/hbm_port_mux.sv`: Backlog L-02: the shared-port handover is safe only if a master's registered idle, after crossing to axi_clk, falls before a command it just accepted can handshake at the port. fifo_async says its crossing latency is not a contract point, so this is an unchecked clk:axi_clk ratio assumption, now written as header invariant 3. Spec section 5.6.2 still says a master's idle 'falls in the SM domain the cycle it accepts a command'. That is wrong for both bridges: their idle is a flop that lags the counters by one cycle. The spec is outside this pass's file list.
- `rtl/core/avl_axi3_bridge.sv`: With SLICE_REMAP = 1 the bridge assumes the splitter selects the channel on avl_address[30:29] (cl_core CH_SEL_LSB = 29), and nothing guards it (backlog RS-45). The comment now says so; adding a guard is a code change.

## rtl_common

- `rtl/common/sync_2ff.sv`: dont_touch / ASYNC_REG / dont_merge sit on meta_q only; q2_q has no attribute (backlog RR-16). The old header said 'the stage registers carry' the attributes and that ASYNC_REG packs the pair into one slice. The comment now says first stage only, and the packing claim is dropped. Whether to mark q2_q is a source change, not part of this pass.
- `rtl/common/pipe_delay.sv`: The only attribute is altera_attribute, so Vivado is free to map deep instances to SRLs (RR-07). The old comment said it pins the line to fabric flops, which is false on the target. It now says what is true. Whether SRLs are intended is an owner decision.
- `rtl/common/fifo_reg.sv`: The EN_REPL replicas are nets carrying keep/dont_touch. rtl/CLAUDE.md rule 7 says a net-level attribute does not stop an equivalent copy from merging, so on Vivado the knob may have no effect. The old comment said keep 'is what makes the replication physical'. It now says the physical effect needs a fit. The 'synthesis from' / 'synthesis recognizes' wording is kept because the checker reads those phrases as tags.
- `rtl/common/fifo_mlab.sv`: cap_en_x / take_push_x carry only (* keep = 1 *), a spelling Vivado ignores. Per-band distinctness rests on the dont_touch predicate flops. Left as is because it is a source matter.
- `rtl/common/fifo_ram.sv`: The header states DEPTH >= 4, but no elaboration guard enforces it. The comment now says the limit is unguarded.
- `rtl/common/fifo_async.sv`: There is no dedicated TB or SVA. The fifo_async.md invariants cite end-to-end coverage through rtl/tb/avl_axi3_bridge only.

## sim_timing_model

- `sim/include/gpu_sim/timing/timing_model.h`: RunStatus::GbarReady is described accurately (returned only when run() drives one SM of a multi-SM run), but no in-tree caller acts on it. The backlog files this as a code removal (SS-07), which is outside this comment-only pass.
- `sim/include/gpu_sim/timing/timing_model.h`: trace_metadata_written_ is written in initialize_trace_writer() but never read (backlog SS-08). Its comment now says only what it records; removing the field is a code change outside this pass.

## sim_warp_scheduler

- `resources/gpu_architectural_spec.md`: Spec sec 4.3 (the WAIT_SMEM_DRAIN bullet) says the TMMA/TMEMLD shared-store-drain gate is RTL-only and that the timing model does not model it. But WarpScheduler::elig_rank does implement it: SchedulerIssueOutcome::SMEM_STORE_DRAIN, StallBin::SMEM_STORE_DRAIN, smem_store_drain_stall_cycles. The spec looks stale. I left it alone because the file is outside my list.
- `sim/src/timing/warp_scheduler.cpp`: The old smem_reservable comment said the pipelined SHLD fast path is boundary-exact at the minimum addr-gen issue spacing. That looks false at the default geometry: wb_offset - pop_offset = 5, so a reserved successor needs 6 cycles of issue spacing against an LDST spacing of 4. I removed the claim but did not check it against a test or the RTL.

## sim_tensor

- `sim/include/gpu_sim/timing/tensor_unit.h`: StreamBankAnalysis::interstream_violation and conflict_cycles, and the Stats counters tensor_stream_interstream_violations / tensor_stream_bank_conflict_cycles, are never set to anything but their defaults (backlog SB-04). The comments now say so, but deleting the fields and counters is a code change outside this comment-only pass.

## sim_cache

- `sim/include/gpu_sim/timing/mshr.h`: Nothing writes MSHREntry::mem_addresses, store_data or mem_size, so they are always zero. I removed the comment that said they hold trace data. Removing the fields is a code change outside this comment-only pass.
- `sim/include/gpu_sim/timing/cache.h`: Only tests read L1_REPLAY_RANK_CYCLES and L1_MSHR_RELEASE_LAG_CYCLES; no model code uses them (backlog SS-04). Each now has a one-line comment stating its meaning. The fill_installed_set_ reset in commit() (SS-06) remains, and its comment is now one line.
- `sim/src/timing/cache.cpp`: Possible code issue, not checked by any run: L1Cache::line_port_free() looks only at the beats still owed, so after a one-beat grant (line_port_beat_lanes = 32) the staged count is 0 and a second grant seems possible in the same cycle. The rewritten comment describes what the code does and does not claim one grant per cycle. Whether a second grant can actually happen needs a look at the source.

## sim_exec_units

- `sim/include/gpu_sim/timing/execution_unit.h`: The backlog says kUnitIterationLatency (all zero), kIssueToWritebackOffset, kWritebackBitmapLen and QueuedWritebackSource are dead or test-only (SS-01/02/03). Their comments now describe them truthfully, but removing or moving them is code work and was left alone.
- `sim/include/gpu_sim/timing/operand_collector.h`: busy_ and instr_ never commit true (SB-03), so busy(), resident_warp() and current_instruction() are constant in production. The class comment now says busy_ never commits true; removing them is code work.
- `sim/include/gpu_sim/timing/execution_unit.h`: The WritebackEntry::active_mask comment says it defaults to all lanes. That is true, but per SB-02 the divide, scratchpad and gather sources never set it, so the boundary record carries the default for them. That is a code fix and was not made.

## sim_smem_copy_lsu

- `sim/src/timing/ideal_ldst_path.cpp`: This is a code problem, not a comment one. IdealLdstPath has no scoreboard pointer and never publishes an entry-retire event for a store. warp_scheduler.cpp increments outstanding_lsu for every global op at issue, so with ideal_ldst_latency_cycles set, each store leaves its warp's uint8 counter one higher. Over time that can block the LSU issue gate or overflow the counter. The class comment now says plainly that a store publishes no entry-retire event. The code fix belongs to the orchestrator.

## sim_hbm

- `sim/include/gpu_sim/timing/hbm_f2.h`: The pc_traffic() accessor line is 117 characters. Its code plus the required '// timing-naming-allow:' tag already passes 100, so only moving code (which is not allowed here) or dropping the tag (planned as backlog item SS-57, the class-level exemption) can bring it under the limit.
- `sim/include/gpu_sim/timing/hbm_f2.h`: The spec text for the simulator's F2 HBM path sits physically under §5.6.1 (the Cyclone V Avalon attach), not under §5.6.2. The comments cite it as §5.6.1 with the paragraph's title. If the spec paragraph moves, these citations must follow it.
- `sim/src/timing/hbm_f2.cpp`: The timing-naming lint was not run, because the dispatch forbids ctest. All tags stay on their original lines, as check_comment_only proved, but several tag reasons were shortened to fit 100 characters.

## sim_memory_backends

- `sim/src/timing/mem_port_splitter.cpp`: MemPortSplitter::evaluate_fabric computes first_beat = last_beat_cycle + 1 - beats. The old comment claimed it 'never underflows' because channel latency exceeds the beat count, but SimConfig::validate() only requires each mem_channel_latency_cycles entry to be >= 1. The comment now states the precondition (it cannot underflow while every channel's read latency is at least line_beats). The missing validation is a source item, not a comment item.
- `sim/include/gpu_sim/timing/dramsim3_memory.h`: dramsim3_write_commit_latency_tck now only pads write_ack_queue_capacity_, because acks release when the line's last chunk is accepted. Comments that described a commit-latency countdown window were false and are corrected. Whether to keep the knob is backlog SX-04 (source work, not mine).

## sim_stats_config

- `sim/include/gpu_sim/config.h`: SimConfig::rr_launch_phase quotes the sm_top harness launch landing at (2052 + image words + 6 x launched warps + the TMEM zero sweep) cycles after reset; I could not find that formula in rtl/tb/sm_top_harness or tests/common, so it is left unverified (per-field prose, not shortened).
- `sim/include/gpu_sim/config.h`: tensor_array_dim still says '(fixed 16 in v1: square tiles only)', which matches validate()'s error string literal ('must be 16 in v1'); I left it because the string cannot change in a comment-only pass. Whether 'v1' counts as acceptable spec versioning vocabulary is the owner's call.

## sim_runner

- `runner/src/main.cpp`: The usage text (backlog 5.5) still omits --issue-boundary-trace, --memory-backend and the config keys, and hard-codes '1-8'. It is a string literal, so it was left unchanged as instructed; fixing it is a code change.

## sim_rest_b

- `sim/include/gpu_sim/timing/reg.h`: The checker counts the words 'synthesis analog' in the removed current_mut() comment as a tool-read tag (its regex matches 'synthesis <word>'). To keep that tag in place I kept a short current_mut() note before next() that contains the phrase and points to resources/timing_discipline.md § State primitives. The orchestrator may want the checker's synthesis-pragma regex tightened.
- `sim/include/gpu_sim/timing/panic_controller.h`: The func_model_ member is unused (backlog SS-08). That is a code change, which this comment-only pass does not cover, so it is left as is.
