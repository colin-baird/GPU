# RTL Tree -- File Reference

This document describes every file under [`/rtl/`](/rtl/), what it does, and where to find the
contracts it exposes. It is the peer of [`/resources/perf_sim_arch.md`](/resources/perf_sim_arch.md)
and carries the same update triggers: a file added, removed, renamed, or with meaningfully changed
responsibilities updates this document in the same changeset.

The tree's governing rules -- the two authorities (Verilator for correctness, Vivado for physical),
the primitive-wrapper discipline, the synthesizable subset, the reset/X policy, the timing
discipline, the bring-up ladder and the two validation tiers -- live in
[`/rtl/CLAUDE.md`](/rtl/CLAUDE.md). Style conventions live in
[`/resources/rtl_coding_standard.md`](/resources/rtl_coding_standard.md). Architectural truth lives
in [`/resources/gpu_architectural_spec.md`](/resources/gpu_architectural_spec.md); the resource
census for the F2 target lives in [`/rtl/synth/vivado/README.md`](/rtl/synth/vivado/README.md).

**Fit status in the per-unit entries is mostly Cyclone V data** (probe numbers `P<n>`, ALMs, M10Ks,
slack against 150 MHz), recorded when a single SM on the DE-10 Nano was the target. That target is
shelved: those figures are a frozen record, not maintained, and say nothing about the F2. A unit's
current physical status is its Vivado probe (`V<n>`) in `rtl/synth/vivado/README.md`, or the
whole-SM / `soc_top` / `cl_core` probe that contains it.

**How to read the per-unit entries.** Each names the unit's responsibility, its key contract points,
its sim mirror, and its fit status. Contract points are cited **by where they are stated** -- the
module header carries the unit's contract (its port list and its numbered invariant list) and is not
restated here. Where a unit's correctness rests on a longer argument, that argument is the unit's
design note, `resources/rtl_units/<module>.md` (the header's `Design note:` line names it; the index
is [`resources/rtl_units/README.md`](/resources/rtl_units/README.md)), cited by note and section
(Contract, Schedule, Invariants or Why this shape). The cited header text or note section is the
normative text.

---

## Tree layout

```
rtl/CLAUDE.md          Scoped contract for this tree (rtl/AGENTS.md is a symlink to it)
rtl/CMakeLists.txt     Tier-1 gate driver: finds the tools, includes rtl/cmake/, registers the
                       probe-top L0 gates and the mutant drift guards
rtl/cmake/             The .f reader, the gate-registration helpers and the per-cluster unit tables
rtl/*.f                Canonical per-top file lists (membership + compile order)
rtl/prim/              Primitive wrappers -- the ONLY place RAM/ROM/wide-multiply inference appears
rtl/common/            Generic synthesizable blocks (pure logic; storage via rtl/prim/ wrappers)
rtl/core/              SM logic -- the tensor cluster, the SMEM scratchpad, the external-memory
                       path, the L1 data cache's parts, the load/store front end, the
                       global->SMEM copy engine with its composed node, the issue->writeback
                       spine and the four execution units, the whole front end (fetch,
                       the instruction image and decode), and the multi-SM composition with
                       its §4.9.1 grid-barrier sync node and its per-SM external-memory
                       port splitter
rtl/formal/            SVA property files + their bind files (never synthesized)
rtl/tb/                Verilator testbenches and the two harness libraries (never synthesized)
rtl/harness/           Host-side driver LIBRARIES around a Verilated top -- the stand-in for the
                       absent CSR/DMA control plane, shared by testbenches and (later) a runner
                       RTL backend (never synthesized)
rtl/synth/             Vendor flow scripts, probe tops, fit assertions, harvested reports --
                       vivado/ = Vivado on the worker's xcku5p, the per-change physical gate
                       (rtl/CLAUDE.md rule 7); probes/ = the shelved Quartus (Cyclone V) flow,
                       which also holds the probe tops the Vivado probes read
rtl/cl/                AWS F2 custom-logic packages, each shaped as a stock HDK CL_DIR. The one
                       place vendor IP is instantiated -- the shell boundary, the HBM IP and the
                       AXI register slices around cl_core (rtl/CLAUDE.md rule 2 stops here)
```

`.gitkeep` files hold the empty-at-creation directories (`prim/`, `common/`, `core/`, `formal/`,
`tb/`, `synth/`). `rtl/synth/probes/results/`, `rtl/synth/vivado/results/`, the HDK flow's output
directories under `rtl/cl/*/build/` and `rtl/cl/*/verif/sim/`, and any `build/` directory are
gitignored -- harvested reports, vendor build artifacts and local CMake scratch, not tracked sources.

---

## Conventions

### The `.f` file-list convention

One `.f` file per synthesizable top, at the RTL root, named for the top. It is the **single source of
truth for that top's membership and compile order** -- packages first, then `prim/` -> `common/` ->
`core/`, paths relative to `rtl/`. Comments start with `#`; blank lines are ignored. Every consumer
reads the same list: every CMake consumer through the one reader, `rtl_read_filelist()` (the L0
gates, the unit TBs, and the `verilate()` calls under `tb/replay/`, `tb/lockstep/` and the three
`harness/*/`), the Vivado probe rows of `synth/vivado/probes.tsv` (a `.f` source entry expands to
its list), and (hand-synced) the shelved Quartus probes' `setup.tcl` source sets. The lists are
written by hand and checked by the `rtl_filelists` ctest (`tools/gen_rtl_filelists.py --check`):
each list's membership against the closure of its top's instantiations and package references,
every package before its users; `--emit TOP` prints a top's canonical list.

| File list | Top | Notes |
|-----------|-----|-------|
| `prim_mult8_s.f`, `prim_mult8_s_p3.f`, `prim_ram_sdp.f`, `prim_ram_sdp_be.f`, `prim_ram_mlab.f` | the five wrappers | standalone -- each is a single file with no package |
| `pipe_delay.f`, `ctrl_pipe.f`, `fifo_reg.f`, `fifo_ram.f`, `fifo_mlab.f`, `butterfly_net.f`, `prio_lowest_oh.f`, `rr_ptr.f`, `skid_reg.f`, `wrap_counter.f` | the ten common blocks | `fifo_ram.f` pulls in `prim_ram_sdp` and `fifo_mlab.f` pulls in `prim_ram_mlab`; the others are single files, package-free |
| `tensor_array.f`, `tensor_mem.f`, `tensor_cmd_fe.f`, `tensor_stage.f`, `tensor_seq.f`, `tensor_drain.f` | the six tensor units | each is its own transitive set; `tensor_array.f` carries `prim_mult8_s_p3`, `common/pipe_delay` and `tensor_dpu` |
| `tensor_dpu.f` | `tensor_dpu` | `tensor_pkg`, `prim_mult8_s_p3`, then the unit -- the array's dot-product unit linted on its own |
| `tensor_core_cluster.f` | `tensor_core_cluster` | the union of the six, deduped, in dependency order |
| `smem_bank_array.f`, `smem_route_detect.f`, `smem_serial_drain.f` | the three SMEM leaf units | `smem_bank_array.f` pulls in `prim_ram_sdp`; all three carry `smem_pkg` and **not** `tensor_pkg` (the package layer is a forest -- see `core/smem_pkg.sv`) |
| `smem_unit.f` | `smem_unit` | the union of the three leaves plus `prim_ram_mlab`, `common/fifo_mlab` (the decoupling FIFO and its ring) and `common/butterfly_net` |
| `tensor_smem_cluster.f` | `tensor_smem_cluster` | the union of `tensor_core_cluster.f` and `smem_unit.f`, deduped; the only list carrying **both** packages, which is legal because a top is a module (see `core/tensor_smem_cluster.sv`'s geometry guard) |
| `l1_bank_array.f` | `l1_bank_array` | `prim_ram_sdp_be` then the bank array -- the L1's storage, no package |
| `l1_data_array.f` | `l1_data_array` | `prim_ram_sdp_be`, `l1_bank_array`, `prim_ram_mlab` (the operand record's payload rows), then the unit; package-free -- the geometry travels as module parameters |
| `l1_mshr.f` | `l1_mshr` | `lsu_pkg`, then `prim_ram_mlab` (the two metadata banks), then the unit -- the id space and the line geometry come from the package the transport also reads |
| `l1_fill_skid.f` | `l1_fill_skid` | `lsu_pkg`, then `prim_ram_sdp` and `common/fifo_ram` (the beat queue's storage), then the unit |
| `l1_pin_file.f` | `l1_pin_file` | the unit alone -- it is set-indexed, takes no address and reads nothing from `lsu_pkg` |
| `mem_bus_wrapper.f` | `mem_bus_wrapper` | `lsu_pkg` first, then `common/fifo_reg` (the pending-read-id queue), then the wrapper |
| `lsu_mem_if.f` | `lsu_mem_if` | `lsu_pkg`, `prim_ram_mlab` (the WRITE_Q payload ring), `common/fifo_reg` (four queue instances, the write queue's reduced to its control half), then the transport |
| `lsu_mem_cluster.f` | `lsu_mem_cluster` | the union of `lsu_mem_if.f` and `mem_bus_wrapper.f`, deduped, in dependency order |
| `lsu_l1.f` | `lsu_l1` | `lsu_pkg` then the unit -- the controller instantiates NOTHING, so its list is the shortest of any `rtl/core/` top |
| `l1_cluster.f` | `l1_cluster` | the union of `lsu_l1.f`, the four L1 leaf lists, `l1_fill_skid.f` and `lsu_mem_cluster.f`, deduped, in dependency order -- the whole cache |
| `lsu_agen.f` | `lsu_agen` | `lsu_pkg` then the unit -- the AGU instantiates nothing |
| `lsu_addr_fifo.f` | `lsu_addr_fifo` | `lsu_pkg`, then `prim_ram_sdp` and `common/fifo_ram` (the beat queue's storage) and `common/fifo_reg` (the meta sideband), then the unit |
| `lsu_coalescer.f` | `lsu_coalescer` | `lsu_pkg`, `prim_ram_mlab` (the store-word bank behind the payload beat bus), `common/prio_lowest_oh` (six instances: the shared unload seed arm, two seed arms per slot, and the free-entry choice), then the unit -- every other state element is fabric |
| `lsu_gather_file.f` | `lsu_gather_file` | `lsu_pkg`, then `prim_ram_sdp_be` (the values RAM) and `common/prio_lowest_oh` (ten instances: a band chain per band per leg, plus a band-occupancy chain per leg), then the unit |
| `lsu_cluster.f` | `lsu_cluster` | the union of `l1_cluster.f`, `lsu_agen.f`, `lsu_addr_fifo.f`, `lsu_coalescer.f` and `lsu_gather_file.f`, deduped, in dependency order -- the whole load/store unit |
| `copy_engine.f` | `copy_engine` | `lsu_pkg` **and** `smem_pkg` (the transport's id space and the scratchpad's write record meet in this one module -- legal because a top is a module, the same argument `tensor_smem_cluster.f` makes), then `prim_ram_sdp` (the per-lane line-buffer array) and `common/fifo_ram` (the command queue), then the unit |
| `copy_mem_smem_cluster.f` | `copy_mem_smem_cluster` | the union of `copy_engine.f`, `lsu_cluster.f` and `smem_unit.f`, deduped; carries **both** packages, on the same argument `copy_engine.f` and `tensor_smem_cluster.f` make |
| `lsu_dispatch.f` | `lsu_dispatch` | `dispatch_pkg` + the unit — pure logic, no prim, no common |
| `smem_front.f` / `tensor_dispatch.f` / `copy_dispatch.f` | the three sideband-consuming shims | package(s) first, then `common/pipe_delay.sv`, then the unit (`smem_front.f` carries `lsu_pkg` + `smem_pkg`; `tensor_dispatch.f` carries `dispatch_pkg` + `tensor_pkg`) |
| `gprf_file.f` / `opcol.f` / `wb_arbiter.f` | the spine leaves | `dispatch_pkg` first in each; `gprf_file.f` adds `prim_ram_sdp` (the 64 bank replicas); the other two are package + unit only (pure logic) |
| `opcol_wb_cluster.f` | `opcol_wb_cluster` | the union of the three spine leaves' lists, deduped, plus the node |
| `alu_unit.f` | `alu_unit` | `dispatch_pkg` + the unit — pure logic, no prim, no common (the round-1 `prio_lowest_oh` JALR select was deleted for the masked-OR base at round 2) |
| `prim_mult33_s_p3.f` | `prim_mult33_s_p3` | the wrapper alone |
| `prim_mult18x2_s_p2.f` | `prim_mult18x2_s_p2` | the wrapper alone |
| `multiply_unit.f` | `multiply_unit` | `dispatch_pkg`, then `prim_mult33_s_p3` (the four lane multipliers), then the unit |
| `divide_unit.f` | `divide_unit` | `dispatch_pkg`, then the unit (the single-completion-slot design instantiates no storage wrapper) |
| `sfu_unit.f` | `sfu_unit` | `dispatch_pkg`, then `prim_ram_sdp` (the per-lane segment-table copies) and `prim_mult18x2_s_p2` (the per-lane interpolators), then `common/pipe_delay` (the sideband/group-tag delay lines), then the unit |
| `reconv_stack.f` | `reconv_stack` | `dispatch_pkg`, then `prim_ram_mlab` (the eight per-warp parked-group stacks — the unit's whole storage, 56 MLABs / 0 M10K / 0 DSP), then `prio_lowest_oh` (the redirect-channel grant's lowest-wanting-walk pick), then the unit. No `issue_pkg`: the arm face arrives as loose signals, so nothing here reads the issue entry type |
| `scoreboard.f` | `scoreboard` | `dispatch_pkg` then `issue_pkg` (the two issue-side packages, kept parse-checked together as the pair the scheduler will consume), then the unit -- pure logic, no prim, no common |
| `warp_scheduler.f` | `warp_scheduler` | `dispatch_pkg` then `issue_pkg`, then `common/prio_lowest_oh` (the round-robin scan's first-eligible encode -- the reuse rule, not a private prefix-zero network) and `common/rr_ptr` (the scan's pointer), then the unit. No prim: the whole stage is flops, so 0 M10K / 0 MLAB / 0 DSP by construction |
| `issue_cluster.f` | `issue_cluster` | the union of the seven members' lists (`warp_scheduler.f`, `scoreboard.f`, `opcol.f`, `gprf_file.f`, `wb_arbiter.f`, `alu_unit.f`, `divide_unit.f`), deduped, plus the node. Carries both issue-side packages; the only prim is `gprf_file`'s `prim_ram_sdp` (the cluster's whole storage, 64 M10K), the commons the scheduler's `prio_lowest_oh` and `rr_ptr` and the `pipe_delay` on the TMEM row sideband |
| `decode_unit.f` / `instr_buffer.f` | the two decode-half leaves | `dispatch_pkg` then `issue_pkg` then the unit, in each, with `rv_pkg` (the opcodes and immediates) after `issue_pkg` in `decode_unit.f` -- pure logic, no prim, no common. `decode_unit` reads `dispatch_pkg` for the §4.5 unit ids and `op` codes it emits and `issue_pkg` for the entry type it assembles; `instr_buffer` reads nothing but `issue_pkg`'s entry width (the entry is opaque to it) and carries `dispatch_pkg` ahead of it only because the two issue-side packages are kept parse-checked together as the pair every issue-side consumer sees -- the `scoreboard.f` precedent |
| `decode_cluster.f` | `decode_cluster` | the union of the two leaves' lists, deduped, plus the node |
| `instr_mem.f` | `instr_mem` | `prim_ram_sdp` then the unit. No package member -- the module speaks only in words and widths. The one prim is the image itself: at the §4.1 default 8192 × 32, **32 M10K / 0 MLAB / 0 DSP — a geometry estimate, unconfirmed by fit** (the width-slicing rule P46 established at 2048 × 32, where the fitter took the block's deep-narrow ×5 mode for ⌈32/5⌉ = 7 rather than the 8 a depth cascade predicted; at 8,192 deep the mode is 8K × 1, so ⌈32/1⌉ = 32) |
| `fetch_unit.f` | `fetch_unit` | `dispatch_pkg` then `issue_pkg` (for `NUM_WARPS` / `WARP_W`, carried as the pair every issue-side consumer sees), `rv_pkg` (the opcodes and B/J immediates), `common/rr_ptr` (the scan's pointer), then the unit. The round-robin scan is a registered pointer-priority plane whose "somebody ahead of me is eligible" partials are committed too, so the pick is ONE lookup off flops -- there is no lowest-set-bit encode to share and no `prio_lowest_oh` instance anywhere in the front end. No prim either: the next-fetch address file (`nxt_q`) is 8 × 32 flops with four write arms, not a memory, so the unit alone is 0 M10K / 0 MLAB / 0 DSP |
| `frontend_cluster.f` | `frontend_cluster` | the union of `fetch_unit.f`, `instr_mem.f` and `decode_cluster.f`, deduped, plus the node. It carries `rv_pkg`, one prim (`prim_ram_sdp`, the image) and one common (`rr_ptr`, the fetch scan's pointer); nothing in the front end instantiates `prio_lowest_oh`. At the default image the whole cluster is **7 M10K / 0 MLAB / 0 DSP, FIT-CONFIRMED (P46, closed at round 6)**, every block of it the image |
| `sm_outer_cluster.f` | `sm_outer_cluster` | the union of `frontend_cluster.f`, `issue_cluster.f`, `reconv_stack.f`, `multiply_unit.f` and `sfu_unit.f`, deduped, plus the node. Carries both issue-side packages, four prims (`prim_ram_sdp` for the GPRF replicas / the image / the SFU table, `prim_ram_mlab` for the eight stacks, `prim_mult33_s_p3` and `prim_mult18x2_s_p2` for the two DSP paths) and three commons (`prio_lowest_oh`, `rr_ptr`, `pipe_delay`), plus `rv_pkg` |
| `sm_top.f` | `sm_top` | the union of `sm_outer_cluster.f`, the four shim lists, `copy_mem_smem_cluster.f` and `tensor_core_cluster.f`, deduped, in dependency order -- **the whole synthesizable single-SM tree**: six packages (every one but `bus_pkg`), six prim wrappers (every single-clock one but `prim_mult8_s`, superseded by its `_p2` form), seven commons (`prio_lowest_oh`, `pipe_delay`, `butterfly_net`, `fifo_mlab`, `fifo_reg`, `fifo_ram`, `rr_ptr`), then 53 `rtl/core/` modules. **72 files** |
| `gbar_sync_node.f` | `gbar_sync_node` | the unit alone -- no package, no prim, no common. 0 M10K / 0 MLAB / 0 DSP by construction |
| `mem_port_splitter.f` | `mem_port_splitter` | `lsu_pkg` first (the read-id ceiling, the line geometry and the Avalon widths the seam is stated in), then the `rtl/common/` blocks it instantiates -- `fifo_reg` for the ticket queue (12 x 2 b), `fifo_ram`, with its `prim_ram_sdp` storage, for the per-channel beat queues (48 entries at the default, past `fifo_mlab`'s 32-row ceiling), and `wrap_counter` for the upstream write-beat and read-presentation beat counters -- then the unit |
| `mem_port_link.f` | `mem_port_link` | `lsu_pkg` first (the Avalon widths the seam is stated in), then `prim_ram_mlab` and `fifo_mlab` (the far end's 16-deep command FIFO) and `skid_reg` (the far end's presentation stage), then the far half `core/mem_port_link_far.sv` and the unit `core/mem_port_link.sv` |
| `soc_top.f` | `soc_top` | `sm_top.f` verbatim plus `common/ctrl_pipe.sv`, `common/skid_reg.sv`, `common/wrap_counter.sv`, `core/mem_port_splitter.sv`, `core/mem_port_link_far.sv`, `core/mem_port_link.sv`, `core/gbar_sync_node.sv` and `core/soc_top.sv` -- the multi-SM machine (spec §6.8), its §4.9.1 grid-barrier join, the per-SM port splitter, the pipelined memory link in front of it and the per-SM control-plane pipe pair. The seam units add only their own files: `sm_top.f` already carries `lsu_pkg`, every FIFO member, `prim_ram_sdp` and `prim_ram_mlab` |
| `prim_ram_sdp_dc.f` | `prim_ram_sdp_dc` | the dual-clock wrapper alone |
| `sync_2ff.f` | `sync_2ff` | the synchronizer alone -- no package, no prim |
| `fifo_async.f` | `fifo_async` | `prim_ram_sdp_dc` (the storage) then `sync_2ff` (the two pointer crossings) then the FIFO |
| `avl_axi3_bridge.f` | `avl_axi3_bridge` | `lsu_pkg` first (the Avalon widths and the read-id ceiling the seam is stated in) and `bus_pkg` (the AXI3 bundles), then `fifo_async.f`'s three members (the five crossings) and `common/wrap_counter` (the write-beat counter and the outstanding-write ring's two pointers), then the unit |
| `soc_csr.f` | `soc_csr` | `dispatch_pkg` + `issue_pkg` (the pl face's widths, NUM_FIXED, the warp geometry), `common/prio_lowest_oh` (the first-fault pick), then the unit |
| `load_bridge.f` | `load_bridge` | `dispatch_pkg` (the SFU load-face widths) then the unit |
| `load_router.f` | `load_router` | the unit alone (pure steering, no members) |
| `host_data_bridge.f` | `host_data_bridge` | `bus_pkg` (the AXI3 bundles the shared port carries) then `fifo_async.f`'s three members (the four crossings), then the unit |
| `hbm_port_mux.f` | `hbm_port_mux` | `bus_pkg` (the AXI3 bundles) + `common/sync_2ff` (the two crossed idle levels), then the unit |
| `cl_core.f` | `cl_core` | `soc_top.f` verbatim plus `bus_pkg`, the four F2 memory-path members, `soc_csr`, the three window/mux blocks beside `load_bridge`, and the top — the whole CL minus the vendor shell |
| `synth_probe_*.f` (41) | the probe tops | the design's list verbatim plus the probe top appended (`synth_probe_tensor_array.f` is `tensor_array.f` plus the Vivado probe top). `synth_probe_gprf_opcol.f` is the one that merges two designs' lists by WIRING (the P24-style pair: `opcol` drives `gprf_file`'s read ports inside the probe top); `synth_probe_l1_mshr.f` merges two lists that share no wire (`l1_mshr` and `l1_pin_file` -- see its probe row); `synth_probe_mul_dsp_pressure.f` likewise merges `tensor_array.f` and `multiply_unit.f` with no wire between the two DUTs (the packing-pressure pair), and `synth_probe_dsp_pressure3.f` merges THREE -- `tensor_array.f` + `multiply_unit.f` + `sfu_unit.f`, deduping the shared `core/dispatch_pkg.sv` and `common/pipe_delay.sv` -- again with no wire between the DUTs |

### CMake integration

Root `CMakeLists.txt` adds `rtl/` directly, and adds `rtl/tb/replay/` then `rtl/tb/lockstep/` **after
every `tests/` subdirectory** -- the replay capture fixtures name workload bench targets as their
test commands, and the lockstep half links the replay half's support library.

`rtl/CMakeLists.txt` is the driver: it finds Verilator, yosys and slang-tidy, includes the helpers, includes
the five unit tables, and registers the probe tops' L0 gates and the nine mutation-gated units'
drift guards itself, labeling the shelved Quartus probe tops' L0 tests `shelved` and the drift
guards `rtl_mut`. The root `CMakeLists.txt` labels the `tb/replay/` tests `rtl_l2` and the
`tb/lockstep/` tests `rtl_l3` (CMake 3.28 and later), and registers the source-tree checks
`rtl_filelists` (`tools/gen_rtl_filelists.py --check`) and `rtl_style_lint`
(`tools/lint_rtl_style.py`, report mode) under the `lint` label. Every path argument to a helper is
relative to `rtl/`.

| File | Purpose |
|------|---------|
| `cmake/RtlFilelist.cmake` | **`rtl_read_filelist(out flist)`**, the one `.f` reader: the list's entries as absolute paths, in order, a relative list and every entry resolved against `rtl/`. Including it sets `RTL_ROOT`. Forced `ENCODING UTF-8`: without it `file(STRINGS)` splits lines at non-ASCII bytes and turns comment tails into phantom filenames. Included by `RtlGates.cmake`, `tb/replay/`, `tb/lockstep/` and the three `harness/*/CMakeLists.txt` |
| `cmake/RtlGates.cmake` | The registration helpers. **`rtl_label(label test...)`** appends a ctest label; the helpers below label their tests `rtl_l0` (L0), `rtl_l1` (TBs) or `rtl_mut` (mutation arms and baselines). **`add_rtl_unit(NAME n TOP t FLIST f [VFLAGS ...])`** registers the L0 gates for one top: `rtl_lint_<n>` (`verilator --lint-only -Wall`), `rtl_yosys_smoke_<n>` (`yosys read_verilog -sv`, the empirical multi-frontend subset check) and `rtl_slang_<n>` (slang-tidy under the check set the file writes to `build/rtl/slang-tidy.cfg`, failing on any warning; not for the tops in `RTL_SLANG_SKIP`, which reach `warp_scheduler`'s reset-less `pk_q`); the parse smoke and slang are parameter-blind, so a `VFLAGS` variant carries the lint only. **`rtl_units(name...)`** is that call for each top named for its list; **`rtl_unit_variant(name top -G...)`** is the lint of a top under parameter overrides, where one shape alone does not cover its elaboration paths. **`rtl_tb_executable`** builds a Catch2 TB executable (`SIM` links `gpu_sim_lib`); **`rtl_tb_model`** adds one Verilated model to it (from a list or literal sources, plus bound SVA and extra files); **`add_rtl_tb(name ...)`** composes the two into a unit TB registered once per X mode, or once under `ONE_BUILD`, with `VARIANTS` compiling several parameterizations into one binary. **`add_rtl_mutation_gate(unit SUITE s ARMS ...)`** registers a unit's mutation arms and baseline |
| `cmake/prim_common.cmake` | Unit table: the `rtl/prim/` wrappers and the `rtl/common/` blocks -- L0, variants, TBs |
| `cmake/tensor_smem.cmake` | Unit table: the tensor core and the shared-memory scratchpad, with the mutation gates of the array (over two copies, with the dot-product unit's drift guard), the four orchestrator units and the cluster node |
| `cmake/memory.cmake` | Unit table: the bus wrapper and transport, the L1, the LSU front end and the copy engine, with the `mem_bus_wrapper` and `lsu_mem_if` mutation gates and the `lsu_mem_cluster` composition copy's drift guard |
| `cmake/sm_core.cmake` | Unit table: the front end, issue, the issue-to-writeback spine and execution units, divergence, the dispatch shims, and the compositions up to `sm_top`, with the two `sm_top` lint variants (`sm_top_tensor_fifo_depth8`, `sm_top_stall_repl1`) |
| `cmake/soc_f2.cmake` | Unit table: the multi-SM SoC and the F2 memory path and control plane, up to `cl_core`, with the `mem_port_splitter` mutation gate |

L1 testbenches are built with Verilator's `verilate()`, through the helpers above. Three patterns recur:

- **Multi-model builds.** One TB executable carries several parameterizations as separate Verilated
  models (distinct `PREFIX`), because parameters are a build-time property. The TB learns which model
  it is running from the prefix. The cheaper sibling idiom, where the suite is one source that reads
  its parameter as a constant, is **one executable per parameterization**: a Verilator `-G<PARAM>=<n>`
  override paired with a matching `-D<PARAM>=<n>` compile define, which is how `tb/fetch_unit_l1/`
  covers the three §4.2 buffer depths.
- **The X-discipline double-build** (contract rule 5). Every unit TB and every lockstep TB is built
  twice, with `--x-assign 0 --x-initial 0` and with `--x-assign unique --x-initial unique`, and
  registered as two CTests (`..._x0` / `..._xunique`). Any behavioral difference between the two is a
  bug. `prim_ram_sdp` and `prim_ram_sdp_be` each cross this with an `OUTPUT_REG` sweep -- four
  builds apiece.
- **Mutation expect-fail gates.** Each of `tensor_array`, `tensor_cmd_fe`, `tensor_stage`,
  `tensor_seq`, `tensor_drain`, `tensor_core_cluster`, `mem_bus_wrapper`, `lsu_mem_if` and
  `mem_port_splitter` ships a deliberately broken copy under `tb/<unit>/mutants/`, selected by a compile-time `-DMUT_<NAME>` define and
  registered by `add_rtl_mutation_gate()`. Each mutation is one CTest running **the same** scenario
  suite and requiring the named scenario to FAIL, through `tb/common/expect_tb_failure.sh` (which
  demands both a nonzero exit AND a Catch2 assertion report -- a crash or an empty test filter is not
  a caught mutation). A **mutant baseline** CTest builds the same copy with no define and must PASS,
  so a mutation arm's failure cannot be copy drift. No SVA is bound into mutant builds: a bound
  property aborting first would not answer whether the scenario catches the defect.
- **Mutant drift guards.** Every arm above rests on the copy being the unit outside its `MUT_`
  points, and the baseline only checks that where the scenarios happen to look.
  `rtl_mutant_drift_<unit>` checks it mechanically: `tb/mutant_drift_guard.py` collapses each
  mutation construct to its `else` arm, rewrites the module name, and diffs the result against
  `core/<unit>.sv` **as code**: comments and blank lines are dropped and whitespace inside a line
  collapsed (`tools/comment_strip.py`), so a comment edit on either side never trips it, and the
  prologues are excluded (the unit's design header and the copy's mutation catalogue). A change that
  edits a unit's code without regenerating its copy goes red here instead of leaving arms that
  still fail, for the wrong reason. Mutant builds carry `-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM` on the
  command line rather than lint pragmas in the copy: a deleted clause leaves its readers unread, and
  a pragma is a comment, which the guard does not compare.

### CTest name conventions

| Pattern | Rung (label) | What it is |
|---------|------|-----------|
| `rtl_lint_<top>` / `rtl_yosys_smoke_<top>` / `rtl_slang_<top>` | L0 (`rtl_l0`) | Verilator lint, yosys parse smoke, slang-tidy |
| `rtl_tb_<unit>_x{0,unique}` | L1 (`rtl_l1`) | directed TB + bound SVA |
| `rtl_tb_<unit>_<variant>_x{0,unique}` | L1 | the same, once per parameterization when a suite sweeps one (`rtl_tb_fetch_unit_l1_d{2,3,4}_x{0,unique}` -- the §4.2 buffer depth) |
| `rtl_tb_<unit>_mutate_<mut>` / `rtl_tb_<unit>_mutant_baseline` | L1 (`rtl_mut`) | mutation gate + its baseline |
| `rtl_mutant_drift_<unit>` | L1 (`rtl_mut`) | the mutant copy is still the unit outside its `MUT_` points |
| `rtl_replay_selftest` | L2 (`rtl_l2`) | harness self-check (schema, swizzle, time base) |
| `rtl_replay_capture_<workload>` | L2 | fixture: runs a bench with boundary capture on |
| `rtl_replay_<unit>_<workload>[_mutate_<mut>]` | L2 | workload trace replay + its mutation gates |
| `rtl_lockstep_<unit>_x{0,unique}` | L3 (`rtl_l3`) | random lockstep cosim |
| `rtl_lockstep_<unit>_mutate_<mut>` | L3 | comparator self-check |

`rtl_filelists` and `rtl_style_lint` (label `lint`) check the source tree, not a rung. The shelved
Quartus probe tops' L0 tests also carry `shelved`. L4 (fit/STA) is **not** a CTest -- see `rtl/synth/`.

---

## `rtl/prim/` -- primitive wrappers

Contract rule 2: no inferred or instantiated RAM, ROM, or multiplier of width >= 8x8 anywhere outside
this directory. Every wrapper ships four artifacts in one changeset -- (1) a behavioral model,
(2) a Quartus mapping, (3) a standalone fit assertion, (4) documented semantics sourced from Intel's
handbooks. In four of the five wrappers the inference template **is** the behavioral model, so
artifacts 1 and 2 cannot diverge. `prim_ram_sdp_be` is the exception -- P16 refuted inference for
byte enables, so its mapping is an explicit `altsyncram` and its two artifacts are separate texts,
checkable against each other only by the fit. Adding, resizing, or re-mapping a wrapper updates
`fpga_resource_budget.md` in the same changeset.

**Artifact 2 has a Xilinx form beside the Quartus one (rule 7).** Every steering attribute is a pair on one declaration: `ram_style = "block"` beside `ramstyle = "M10K"`, `ram_style = "distributed"` beside `ramstyle = "MLAB, no_rw_check"`, `use_dsp = "yes"` beside `multstyle = "dsp"`. Each tool ignores the other's attribute, so the Quartus mapping is unchanged by construction and the Vivado flow (`rtl/synth/vivado/`) maps the same text to RAMB18/RAMB36, LUTRAM and DSP48E2 by intent. `prim_ram_sdp_be` is again the exception: Vivado defines neither selector macro, so it synthesizes the BEHAVIORAL branch, and that branch's shape had to become Xilinx's byte-write idiom -- a flat `WIDTH`-bit row written through a byte part-select, carrying the `ram_style` attribute. The packed byte-lane row Quartus refuted at P16 (split four ways) is refuted by Vivado for a different reason: it is not recognized as a RAM at all and lands in flops, the attribute ignored under a warning. Nothing in this Xilinx column converts to a Cyclone V number; its numbers live in `rtl/synth/vivado/README.md`.

**Two storage technologies, chosen by width-per-row and by whether the read may cost a cycle.**
`prim_ram_sdp` / `prim_ram_sdp_be` are M10K blocks: the block prices a word by its WIDTH (widest
simple-dual-port mode x40), so a 1,300-bit record costs `ceil(1300/40)` = 33 blocks whatever the
depth, and a 4-deep file of such records burns 33 blocks to hold 1.3% of them. `prim_ram_mlab` is
LUTRAM: 32x20 bits per MLAB, so the same file costs `ceil(1300/20)` = 65 MLABs -- LABs out of the
fabric pool rather than blocks -- and its read is ASYNCHRONOUS, which is what lets a
flops-to-LUTRAM conversion be schedule-free. Wide-and-shallow with a read that must land this cycle
goes to the MLAB wrapper; everything else goes to the M10K wrappers.

### `prim/prim_ram_sdp.sv`

Simple-dual-port RAM (1W + 1R, one clock), `WIDTH` x `DEPTH` with an `OUTPUT_REG` knob. The tree's
only storage element: TMEM row-parity slices and `fifo_ram`'s backing store are built from it, and
SMEM banks / GPRF / L1 / IMEM will be.

- **Artifact 4** is the file's longest section, quoting CV-52002 and UG-01068 by table number.
  Load-bearing clauses: **read-during-write at the same address across ports is UNDEFINED** (the
  model returns old data as a legal choice, never a promise); **power-up state is all zeros**
  (contents and outputs), supplied by an `initial` block -- permitted only here, and the reason the
  two X modes agree; **the `OUTPUT_REG` read-latency table** (0 -> 1 cycle, 1 -> 2 cycles), where
  `rdata_q` moves on nothing but an accepted read and otherwise holds indefinitely; and the port-width
  asymmetry (256x32 is legal in SDP mode and impossible in true-dual-port), which is why structures
  needing >1R+1W at width must be banked.
- **Freeze discipline.** The internal read pipeline has no clock enable, so consumers that must
  freeze instantiate at `OUTPUT_REG=0` -- where the only read state updates solely on `ren`-high
  cycles -- and supply the second read stage themselves. Both `fifo_ram` and `tensor_mem` do this and
  say so (`resources/rtl_units/fifo_ram.md`, Why this shape; `tensor_mem`'s comment on its
  `acc_rdata_q` capture).
- **Fit:** P5 (`rtl-ram-sdp`) HARVESTED 2026-07-30 -- 1 M10K / 0 DSP, setup slack +3.55 ns at 256x32
  `OUTPUT_REG=1`. P6 additionally observed the fitter packing same-control instances across the x40
  width boundary in context (52 blocks for 64 instances) and reporting inferred RDW mode as
  "Old data" -- neither weakens the UNDEFINED contract at the wrapper boundary. A second P5
  configuration (`rtl-ram-sdp-smem`, `expected_smem.json`) pins the scratchpad's own bank shape,
  512x32 at `OUTPUT_REG=0` -- depth-cascaded into 2 M10K, since one block's widest x32 SDP mode tops
  out at depth 256 -- and is `SYNTH-PENDING`.

### `prim/prim_ram_sdp_be.sv`

The byte-enable sibling of `prim_ram_sdp`: same read port, same power-up and read-latency contract,
one extra write-side input `wben` masking the write to a subset of the word's 8-bit lanes. It exists
because the L1 data array composes a lane scatter IN THE ARRAY rather than in fabric -- the
alternative is a read-modify-write turnaround plus a byte-wise priority merge network, measured at
~6.1 K LE for one direction of the 128-byte line port (P15). The L1 data array (256 lines x
128 B, 1024-bit extract width) instantiates 32 of these as parallel x32b blocks. It is **not** a
superset to standardize on: the byte-enable feature carries device constraints the plain wrapper does
not, so a consumer that never masks instantiates `prim_ram_sdp`.

- **Artifact 4** documents only the delta; everything `prim_ram_sdp` states about port limits,
  mixed-port RDW, power-up and the `OUTPUT_REG` table carries over verbatim. Load-bearing clauses:
  **granularity is pinned to 8 data bits** (UG-01068 3.9 -- legal byte sizes 5/8/9/10, with 5 and 10
  MLAB-only; the width must be a multiple of the byte size, checked at elaboration by the
  missing-module static-assert idiom); **`wben` is active high, LSB = low byte lane, masked lanes
  retain their previous value** (CV-52002 "Byte Enable in Embedded Memory Blocks"); **`wen` gates the
  whole write and `wen && wben == 0` is a defined no-op**; and **same-address RDW stays UNDEFINED,
  masked lanes included** -- the byte-enable-specific masked-lane read modes
  (`NEW_DATA_WITH_NBE_READ` / `NEW_DATA_NO_NBE_READ`) are *same-port* options and a simple dual-port
  RAM only supports mixed-port RDW (UG-01068 Table 12 footnotes (8)/(12)/(14)). Two ambiguities are
  documented rather than resolved: whether byte size 10 is legal on an M10K (UG-01068 contradicts
  itself; sidestepped by pinning 8, and by the fact that x40/x20 are not multiples of 8 so the
  parity-carrying wide modes are unreachable through this wrapper), and whether byte enables are
  available with the output register bypassed (no source says either way).
- **Artifact 2 is an EXPLICIT `altsyncram`, and inference is refuted.** The wrapper originally used
  Intel's byte-enabled inference template so one text served as both model and mapping. P16 measured
  that route at **4 M10K instead of 1**: Quartus Prime Lite 24.1std split the per-lane write loop
  into four independent 256x8 `DUAL_PORT` altsyncrams (Info 276029 per lane) rather than one 256x32
  with `byteena_a` -- 128 blocks at the L1 array's 32 instances. Artifact 2 is now an explicit
  `altsyncram` instantiation (`DUAL_PORT`, `byte_size` 8, `width_byteena_a` = WIDTH/8,
  `ram_block_type` "M10K", `read_during_write_mode_mixed_ports` "DONT_CARE",
  `power_up_uninitialized` "FALSE", no init file; `address_reg_b` "CLOCK0" with `outdata_reg_b`
  "CLOCK0"/"UNREGISTERED" selected by `OUTPUT_REG`, `rden_b` carrying `ren`), and the behavioral
  model is a separate text beside it.
- **The two texts are selected by one `ifdef`**, resolved to `PRIM_RAM_SDP_BE_QUARTUS` from either
  Quartus's own `ALTERA_RESERVED_QIS` or the project-set `PRIM_RAM_SDP_BE_ALTSYNCRAM`
  (`VERILOG_MACRO` in the probe's `setup.tcl`), `undef`'d at end of file. Verilator and yosys define
  neither and take the model, so no gate invocation changes. **This is the tree's only wrapper whose
  artifacts 1 and 2 are different texts**, which raises rule 2's semantics-mismatch stakes: no
  per-commit gate can see the Quartus branch. The header therefore states each contract point once
  next to the parameter that encodes it -- read latency (`address_reg_b`/`outdata_reg_b`), the
  `ren`-low hold (`rden_b`, sourced from the ALTSYNCRAM guide's Read Enable section: the output
  "retains the previous values that are held during the most recent active read enable"), byte
  masking (`byteena_a`/`byte_size`), power-up zeros (no `init_file` +
  `power_up_uninitialized("FALSE")`), and the undefined same-address RDW (`DONT_CARE`) -- and the
  directed TB pins the model against exactly those clauses. Only the fit can check the other half.
  A third ambiguity is logged with the other two: no consulted revision tabulates read-enable
  support for the M10K specifically (the ALTSYNCRAM guide predates it and names M9K/M144K), so the
  hold clause is read across from the M9K row and corroborated by the P5/P6 fits.
- **Fit:** P16 (`rtl-ram-be`) pins the same 256x32 `OUTPUT_REG=1` shape as P5, so the two results
  **subtract**. **Round 1 (inference) harvested 2026-08-05 and FAILED: 4 M10K / 0 DSP / 18 ALM /
  +2.799 ns** -- the finding that motivated the explicit remap above. **Round 2 (explicit mapping, plus the
  `rdcontrol_reg_b` "CLOCK0" flow-fix) harvested 2026-08-05: ALL ASSERTIONS PASS -- 1 M10K /
  0 DSP / 17 ALM / 52 regs, slack +3.589 ns**, byte-for-byte the P5 footprint, so the feature is
  free and the selector macro provably reached the wrapper. `OUTPUT_REG=0` is lint- and TB-clean
  but has no fit datapoint (see AMBIGUITY 2 above).

### `prim/prim_ram_mlab.sv`

Simple-dual-port **LUTRAM** (1 synchronous write port + 1 **asynchronous** read port, one clock, no
read enable), `WIDTH` x `DEPTH`, mapped to Cyclone V MLABs. It exists for the shape the M10K wrappers
price badly -- a handful of very wide rows -- and it is the tree's named ALM-recovery lever: the SM's
largest recoverable line items were wide-shallow flop files behind wide read muxes, and this wrapper
is what they convert into. Consumers: `l1_mshr`'s metadata plane (two replicated
control banks plus four payload columns), `lsu_coalescer`'s store-word bank behind the payload beat
bus, `lsu_mem_if`'s WRITE_Q payload ring, `l1_data_array`'s operand-record payload rows (4 x 256,
written a row per cycle by the payload burst and read at the select stage's phase index), and --
through `common/fifo_mlab` rather than directly -- `smem_unit`'s SIMT decoupling FIFO ring
(2,089 x 4 -- 103 MLABs as fit, the 64 never-read sub-word address bits trimmed to a
2,025-bit ring).

- **The asynchronous read is the whole reason it is a separate wrapper**, not a `prim_ram_sdp`
  parameterization. `rdata` is a continuous function of `raddr` and the array contents -- a
  COMBINATIONAL output, which `timing_discipline.md` forbids for an ordinary stage boundary and which
  is exactly what this primitive sells. It is not a pipeline stage and adds no cycle: in the
  consumer's cycle it is a combinational element in series with whatever drives `raddr` (a registered
  index) and whatever consumes `rdata` (a flop, or a shallow cone into one). The consumer classifies
  the LOOKUP; the boundary it publishes is still its own register. That is the same shape as reading
  a flop array through a mux, which is what the wrapper replaces, and it is why both conversions were
  schedule-free. **The port carries no `_q` suffix**, deliberately, so the asynchrony is visible at
  every instantiation (`rtl_coding_standard.md` § Cross-module interfaces).
- **Artifact 4** is sourced from CV-52002 (the Cyclone V handbook's embedded-memory and LAB chapters)
  and UG-01068, quoted by table number. Load-bearing clauses: **geometry** -- an MLAB is 32x20 SDP
  bits and an MLAB *is a LAB spent as memory*, so the cost rule is `ceil(WIDTH/20) x ceil(DEPTH/32)`
  MLABs = ten ALMs each and **zero M10K**, with only `DEPTH <= 32` fit-confirmed; **mode** -- simple
  dual port only, no true dual port on this block, so a second reader is a second BANK (cheap here in
  a way it never is on an M10K, because the cost is linear in LABs); **no read enable exists** on an
  MLAB, so `rdata` has no hold behavior to specify; **same-address read-during-write is UNDEFINED**;
  and **power-up = contents zero, read through to `rdata`** (the MLAB's unregistered-output row reads
  memory contents rather than clearing, so the zero comes from the array, which the tool fills).
  Two ambiguities are documented rather than resolved: which edge the MLAB writes on internally (the
  two sources disagree; the conservative reading states the same-address prohibition over the WHOLE
  write cycle rather than the instant of the edge), and whether the zero power-up of an *unregistered*
  output is a device guarantee or a tool default (which is why the contract carries a consumer
  obligation on top of the modelled value).
- **The RDW clause is an INPUT contract, the `prim_ram_sdp_be` idiom, and it is stricter than the
  M10K wrappers' version.** A consumer MUST NOT present `raddr == waddr` in a cycle where `wen` is
  high; `rdata` is undefined for that whole cycle and the model's old-data answer is an incidental
  consequence of the nonblocking write, not a promise (deliberately untested). The hazard the handbook
  names for the MLAB is METASTABILITY, not staleness -- a combinational read of a cell in transition
  -- which is why no "just avoid the edge" allowance is offered. **The obligation is discharged
  STRUCTURALLY by both consumers, and only reads that are CAPTURED must be collision-free:** an MSHR
  allocate targets a FREE entry while every captured read targets a LIVE one (free and live are
  disjoint by the valid vector); the write ring writes at the tail and reads at the head, and
  `tail == head` only at size 0 (empty -- nothing captures the read) or size WR_DEPTH (full -- the
  push is refused, so there is no write). A consumer that cannot make an argument of that kind wants
  `prim_ram_sdp`.
- **`no_rw_check` is a contract clause, not a hint.** The declaration carries
  `(* ramstyle = "MLAB, no_rw_check" *)`. `MLAB` is what forbids the fitter from spending one M10K
  instead of 65 LABs, or from leaving a 4-deep array in flops; `no_rw_check` is required for
  correctness of the mapping, because an unregistered-output MLAB physically cannot produce the model's
  old-data value, so a fitter asked to honor the HDL literally must add fabric bypass logic or refuse
  the MLAB outright.
- **Fit: P28 (`rtl-ram-mlab`) HARVESTED 2026-08-09 -- ALL ASSERTIONS PASS at one 640x4 instance:
  32 MLABs (`ceil(640/20)`, exact, no padding and no width repacking), 0 M10K, 0 DSP, 320 ALMs used
  for memory over 32 memory LABs (the ten-ALMs-per-MLAB geometry rule, fit-confirmed as an equality),
  setup slack +0.451 ns** on the path the wrapper exists to sell -- registered index, asynchronous
  lookup, shallow combinational consumer, flop. The template maps **1:1**, so the P16 fragmentation
  class did not recur here and artifacts 1 and 2 remain one text. Three details the fit confirmed that
  no local gate can reach: the map stage inferred an `altdpram` with `RAM_BLOCK_TYPE` = LUTRAM and
  `OUTDATA_REG` = UNREGISTERED (the inference route arrives at the same megafunction the pre-declared
  `altdpram` fallback would have instantiated by hand); the RAM summary's read-during-write columns are
  EMPTY for the instance, which is the physical form of the undefined-collision contract; and the
  power-up `initial` was emitted as an attached `.mif`, so the zero contents are explicitly loaded
  rather than left to the default fill. A round-1 fit at the same geometry also measured 32 MLABs but
  absorbed the probe's read register into the block (`OUTDATA_REG` = OUTCLOCK) -- a free optimization
  for a consumer that registers the read, and a reminder that a consumer's own flop may migrate into
  the array; the shipped assertion is the unregistered-output one.
- **New `parse_fit.py` keys.** MLABs have no fit-*summary* line at all (`Total RAM Blocks` counts M10K
  only), so this wrapper is why `harvest.sh` passes `--fit-rpt` and why `mlab` / `alm_memory` /
  `mlab_bits` exist as assertable keys. P28 and both consumer probes gate on `mlab` as an equality.

### `prim/prim_ram_sdp_dc.sv`

**Dual-clock simple-dual-port RAM wrapper** — one synchronous write port on `wr_clk`, one
synchronous read port on `rd_clk` (registered read address, 1-cycle read latency in the read
domain), mapped to distributed LUTRAM under Vivado (`ram_style = "distributed"`) and MLAB under
Quartus (`ramstyle = "MLAB, no_rw_check"`). It exists because the F2 memory path (spec §5.6.2)
crosses clock domains through `common/fifo_async`, whose storage must be written in one domain and
read in the other — a shape neither single-clock wrapper can express. Artifact 4's load-bearing
clause is stated as an INPUT legality rather than an output mode: a read of an entry is DEFINED
only when the covering write's visibility crossed into the read domain through an external
synchronization mechanism (the Gray-pointer FIFO discipline); an unsynchronized read returns an
UNDEFINED value, which is why `no_rw_check` is a contract clause exactly as in `prim_ram_mlab`.
Power-up all-zeros via the wrapper `initial` (rule 5), which is what makes both X modes agree.

- **Fit home is the Vivado xcku5p flow** (rule 7's second toolchain): no consumer enters the
  single-SM Cyclone V build, so the A6 M10K/DSP ledger is untouched by construction and artifact
  3 is a Vivado probe (SYNTH-PENDING — `UNTESTED.md`), not a Quartus one.
- Behavioral reference (the `rtl/prim/` L2/L3 exception): its own artifact-4 semantics, exercised
  through `fifo_async`'s consumers at genuinely asynchronous clock ratios (`tb/avl_axi3_bridge/`).

### `prim/prim_mult8_s.sv`

Signed 8x8 -> 16 combinational multiplier, `multstyle = "dsp"`. Its consumers are the shelved
Cyclone V packing probes (`mult_pack`, `pe_pack`), which register the product or its accumulate in
the cycle the operands arrive.
`(* keep *)` on the product wire is a **fusion barrier** -- a downstream add fusing into the DSP cell
disqualifies it from Cyclone V three-9x9 packing and caps at 2-per-block (256 MACs -> 128 blocks,
unplaceable on a 112-block device). Fit: P1/P2/P3 (`mult_pack`) pin the packing ratio at N=3/48/256;
the `pe_pack` bisection identified the fusion as the blocking element and verified the barrier at
112/112.

### `prim/prim_mult8_s_p3.sv`

Signed 8x8 -> 16, three register stages -- operand registers `a_q`/`b_q`, the multiply register
`m_q`, the product register `p_q` -- with a second enable `b_en` on the `b` operand register alone:
`a` is captured on every `en` edge, `b` only on an `en && b_en` edge. The tensor array's tap
multiplier: `a` is the broadcast activation, `b` the stationary weight, and `b_en` the tile's weight
commit. Semantics, counting `en`-high cycles: `p(t) = a(t-3) * w(t-3)`, `w(t) = b(t)` on a `b_en`
cycle and `w(t-1)` otherwise; exact, no reset, power-up X in the model. Xilinx mapping: `use_dsp`
on the multiply register steers each instance into one DSP48E2 with all three register ranks inside
the block and none in fabric. Which of the block's A/B, M and P registers carry the ranks is the
tool's choice and differs by context: the standalone probe uses A/B, M and P (`AREG`/`BREG` = 1);
inside the dot-product unit the composed array uses two A/B ranks (`AREG`/`BREG` = 2) plus one of M
or P, half the instances with the first adder level folded into the block -- cycle-equivalent. The
b-side capture register stays on its own clock enable `en && b_en` (one fabric AND gate per
instance) and the rest on `en`: the block's A1/A2/B1/B2/M/P registers each have their own enable
(UG579 Table 3-4). It carries the Xilinx attribute only (no Quartus
`multstyle`; rule 2 does not require the shelved mapping on a new wrapper). Fit: probe V14
(`rtl/synth/vivado/mult8_s_p3/`, `dsp == 1`), harvested: 1 DSP48E2, no fabric register.

### `prim/prim_mult33_s_p3.sv`

Signed 33x33 -> 66, three-stage pipelined (operand registers + partial-product registers + the
fabric combined-product register) — the scalar multiply unit's lane multiplier. One 33-bit
signed multiply covers all four RV32M products: the parent sign- or zero-extends each 32-bit
operand into bit 32 per the op variant and slices the high or low product word, so no unsigned
multiplier variant exists. `en` gates all three stages together (the parent's global freeze).
The measured Cyclone V decomposition (P36) is `mult_ll` + one sum-of-two `add_lh_hl` block +
`mult_hh` — 3 variable-precision blocks per instance — with the fitter retiming the middle
register into the DSP pipeline banks as PARTIAL registers; the third stage exists because the
2-register form measured red at 150 MHz with the 3-block partial combine left in the consumer's
cycle. Semantics:
`p(t) = a(t-3) * b(t-3)` over `en`-high cycles; no reset, power-up X in the model (real DSP
banks power up to 0, strictly safer). Fit: P36 (`multiply_unit`, in context at 4 instances) and
P37 (`mul_dsp_pressure`, the device-level packing check beside the tensor array).

### `prim/prim_mult18x2_s_p2.sv`

Signed sum-of-two-products, `p = a0*b0 + a1*b1` over 18-bit signed operands into a 37-bit signed
result, two-stage pipelined (operand registers + product-sum register) — the SFU's per-lane
interpolation multiply (§2.3.3 / §4.6), where a segment entry contributes `slope * fraction` plus a
base term with the rounding constant folded into the second product. Both banks are intended to map
into the DSP block's own input and output register banks, and the *sum* is intended to be the
block's internal adder: the wrapper's premise is **one variable-precision DSP block per instance**,
so an N-lane SFU costs N blocks (lanes cannot share — the sum-of-two occupies the block's adder).
**Two stages, not the 33x33's three, deliberately**: `prim_mult33_s_p3` carries a third, fabric stage
because a 33x33 decomposes across three blocks and leaves a partial combine outside the DSP, and a
native single-block sum has no fabric combine to give a cycle to. `en` gates both stages together
(the parent's global freeze). Semantics: `p(t) = a0(t-2)*b0(t-2) + a1(t-2)*b1(t-2)` over `en`-high
cycles, exact two's-complement arithmetic with no saturation (each product exact in 36 bits, their
sum in 37); no reset, power-up X in the model (real DSP banks power up to 0, strictly safer).
Fit: P41 (`mult18x2`, the standalone wrapper assertion) — **HARVESTED 2026-08-15, ALL GATES PASS
round 1: `dsp == 1` exact (single-block sum-of-two confirmed), 0 M10K / 0 MLAB, +3.384 ns at
150 MHz, 54 ALM / 199 regs ≈ pure harness — both register banks absorbed into the block.** The
pre-named remedy for a decomposed sum or a retimed output register (a third, fabric register bank,
a +1-latency wrapper change) was not needed.

---

## `rtl/common/` -- generic building blocks

Pure logic; any storage inside comes from an `rtl/prim/` wrapper. Use-or-add is mandatory
(`rtl_coding_standard.md`'s reuse rule).

### `common/pipe_delay.sv`

Enable-gated delay line: `q` reproduces `d` after `DEPTH` accepted cycles. `DEPTH == 0` is legal and
purely combinational. No reset -- contents are datapath, consumed only under a parent's
reset-qualified valid pipeline. The delay line is pinned to fabric FFs with
`AUTO_SHIFT_REGISTER_RECOGNITION OFF`: without it Quartus's auto shift-register replacement converts
deeper instances into `altshift_taps`/`altsyncram` RAM -- inferred RAM outside `rtl/prim/`, a rule-2
violation the `tensor_array` fit measured as 15 M10K. Used for the array's row-index pipe and for
`tensor_mem`'s RMW metadata taps.

### `common/butterfly_net.sv`

A `STAGES`-stage 2:1 routing network over `2**STAGES` positions, parameterized on payload `WIDTH`,
`MERGE`, `VALID_BIT`, `INPUT_REG` and `PIPE_MASK`. Project-agnostic -- it speaks in positions and
controls only.
Stage *k* touches position bit *k* alone under a 2-bit `{mode, value}` control: XOR (a permutation,
`out[p] = in[p ^ (v<<k)]`), or force -- which at `MERGE = 0` duplicates the forced half onto both,
and at `MERGE = 1` collapses the pair onto the receiving half, taking the HI source when its
`VALID_BIT` is set and the LO source otherwise.

- **`INPUT_REG` and `PIPE_MASK` cut the stage chain.** `PIPE_MASK` bit *k* set places a register row
  AFTER stage *k*; `INPUT_REG` places one BEFORE stage 0 -- the same construct at the position whose
  downstream segment is the whole chain, for the common case where the mux ranks a caller feeds the
  network from are the loaded segment. Together they split the chain into segments that each apply
  their own stages combinationally and hand off through flops. **Latency = `INPUT_REG +
  $countones(PIPE_MASK)` cycles**; the default (`INPUT_REG = 0`, `PIPE_MASK = 0`) is the pure
  combinational network and the only build in which `clk` has no reader (it carries an
  `UNUSEDSIGNAL` waiver naming that). Every row registers the full payload TOGETHER WITH the
  per-stage controls the remaining stages have not consumed yet -- at the input rank that is ALL of
  them -- so **a control change travels with its payload**: back-to-back vectors under different
  controls each emerge routed by their own, which is what lets a client keep presenting on its own
  service cycle. Rows change nothing about stage order, merge steering or therefore the winner rule
  below: those are properties of the chain, not of where it is cut. The rows carry no reset (the
  tree's no-reset payload-register idiom: a routed payload is qualified by its own valid bit under
  `MERGE = 1`, by the consumer's enables otherwise). `smem_unit` runs its write instance at
  `INPUT_REG = 1` + `PIPE_MASK = 4'b0100` (latency 2) and its read instance at `INPUT_REG = 0` +
  `PIPE_MASK = 4'b0010` (latency 1), over its `NET_STAGES` = 4-stage / 16-position scratchpad
  instances.
- **Stage order is low bit first, high bit last, and it is load-bearing.** Merge stages prefer their
  HI source, so the LAST stage applied is the most significant discriminator: a chain of forced
  stages therefore delivers the **highest-indexed valid source**, which is spec §5.7's
  duplicate-store winner. A hi-first pick under a high-bit-first order would select a different
  position -- the two conventions are one decision, and the module header says so.
- Deciding whether a mapping lies in the realizable family is the CALLER's job (`smem_route_detect`
  does it for the scratchpad); this module only routes.
- An elaboration guard rejects `VALID_BIT >= WIDTH` (the missing-module static-assert idiom).
- **Fit:** no standalone probe -- P14 pins both scratchpad instances transitively (32 b read
  duplicating, 42 b write merging).

### `common/prio_lowest_oh.sv`

The lowest set bit of a `WIDTH`-bit vector, as a one-hot: `out_oh[i] = in_vec[i] && (in_vec[i-1:0]
== 0)`. Pure combinational, no clock, no state, no project vocabulary. **Zero in yields zero out**,
and that is contract rather than accident -- every caller pairs the encode with its own "is there
anything at all" reduction instead of reading a defaulted index out of the module. An elaboration
guard rejects `WIDTH < 1` (the missing-module static-assert idiom).

- **It is the tree's prefix-zero network, extracted.** The idiom was textually copied nine times
  across `lsu_coalescer` (the shared unload seed arm plus two seed arms per slot) and
  `lsu_gather_file` (a band chain per band per leg, plus the band-occupancy chain per leg) before
  this module existed, with a tenth copy in the coalescer's free-entry choice -- a
  `rtl_coding_standard.md` reuse-rule violation. The extraction is source text only: the module body
  is the copied text verbatim, so the flattened netlist is unchanged (verified by a flattened
  yosys `stat` diff over the gather file: identical cell counts by type).
- **Instances are deliberately NOT shared.** Callers hold several instances over different masks in
  the same cycle where one behind a select would do, because a select rank in front of a prefix-zero
  network puts its own delay -- and whatever deep control term steers it -- in series ahead of the
  whole network, which P25 measured at 8 levels / 6.957 ns and refuted. The same select taken AFTER
  the encodes lands on a flop's D input. Folding N instances back into one behind a mux undoes a
  fit-confirmed remedy, and the header's invariant list states the rule.
- **Width is a timing decision.** The gather pick bands 32 rows into four groups of eight precisely
  because a 32-wide encode measured too deep (P27: 9 levels / 7.267 ns), so widening an instance is
  never a convenience.
- **L0/L1:** lint at `WIDTH` 32 / 8 / 4 / 2 / 1 (each a distinct elaboration; 1 generates the
  `g_first` arm alone) plus the yosys parse smoke, and `tb/prio_lowest_oh/` -- exhaustive over
  `WIDTH` 8, every single-bit and adjacent-pair vector plus a randomized sweep at 32, both X modes,
  against `v & -v` as the reference.
- **Fit:** no standalone probe -- P25, P26 and P27 pin every instance transitively, and the
  extraction is netlist-neutral by construction.

### `common/rr_ptr.sv`

A round-robin pointer over `N` slots, `N <= 2**W` and not necessarily a power of two
(elaboration-guarded): `ptr_adv = (ptr_q + 1) mod N` COMBINATIONAL, `ptr_q` REGISTERED; reset and
`clr` load 0, and `clr` beats `adv`. The contract is the module header. Consumers: `warp_scheduler`
(`u_rr`, the §4.3 issue scan's pointer, which commits `rr_mask_q` from `ptr_adv`) and `fetch_unit`
(`u_rr`, the §4.2 fetch scan's pointer `rr_q`). No sim counterpart; 0 RAM / 0 DSP. L0 at N 8 and
N 5 (`rtl_lint_rr_ptr`, `rtl_lint_rr_ptr_five`, `rtl_yosys_smoke_rr_ptr`, `rtl_slang_rr_ptr`);
L1 = `tb/rr_ptr/` against a modulo counter at N 8 and N 5, both X modes. No standalone probe.

### `common/fifo_reg.sv`, `common/fifo_ram.sv` and `common/fifo_mlab.sv`

Three synchronous FIFOs with a **show-ahead (first-word-fall-through) REGISTERED head**. They publish
the **identical port list and semantics** and share the `WIDTH` / `DEPTH` parameters, so a queue is
re-pointed between them by changing the module name alone; any change to the contract must land in
all three files. `fifo_reg` and `fifo_mlab` each accept ONE further parameter, `EN_REPL`, a physical tuning
knob with no behavioral effect at any legal value (below — fifo_reg bands its entry-enable
cone, fifo_mlab its head-capture cone); `fifo_ram` has no counterpart, and a queue that
overrides the knob drops the override when it re-points there. Pick `fifo_reg` when
`DEPTH x WIDTH` fits comfortably in flops, `fifo_mlab` for a WIDE-SHALLOW record at a power-of-two
`DEPTH` of at most 32 (its one added constraint — the ring pointers wrap by truncation and only one
MLAB row bank is fit-confirmed; a queue that outgrows 32 rows re-points to `fifo_ram`), `fifo_ram`
when the queue warrants a block RAM.

The shared contract is stated in each header's port list and invariant list, and in the Contract
sections of `resources/rtl_units/fifo_ram.md` and `resources/rtl_units/fifo_mlab.md`. Its clauses: the head is a flop output with no combinational path from
`push`/`push_data`; push-to-head visibility on an empty FIFO is 1 cycle; pop-to-next-head at
occupancy >= 2 is 1 cycle; same-cycle push and pop work at every legal occupancy; and `push` while
`full_q` / `pop` while `!head_valid_q` are **undefined behavior, deliberately unguarded** -- there is
no silent-drop or silent-duplicate logic, and the producer must make both structurally impossible.
`pushes_q` is a free-running WRAPPING push count; a producer computing in-flight from it uses modular
arithmetic (exact, because the difference is bounded by `DEPTH`). Every register is enabled by
`tick_en = !stall`, so a frozen cycle is a complete no-op.

| | `fifo_reg` | `fifo_ram` | `fifo_mlab` |
|---|---|---|---|
| Storage | register file, compacted at the head by a shift | head + skid + RAM read bus, bulk in one `prim_ram_sdp` | head register + pointer ring, bulk in one `prim_ram_mlab` (every entry in the ring, the head's slot mirrored into the head register) |
| Structural invariant | array always compacted at the head end | `ram_cnt_q > 0 => skid_valid_q \|\| bus_valid_q` -- **the RAM is never entry #2**, which is what makes the 1-cycle pop-to-next-head promise hold (the header's invariant list; `resources/rtl_units/fifo_ram.md`, Invariants) | `(wr_ptr_q - rd_ptr_q) mod DEPTH == size_q mod DEPTH` (the ring census); the ASYNCHRONOUS read is what makes pop-to-next-head 1 cycle with no skid at all -- the ring is read at `rd_nxt_q` (the slot behind the head, a register: `rd_ptr_q + 1`) on every cycle, and the head register LOADS from it on a pop at occupancy >= 2 (the PROMOTE), from `push_data` when the push becomes the head (the BYPASS), and HOLDS otherwise; the pop reaches only the capture enable, never the LUTRAM address or the data select |
| Constraints | -- | `DEPTH >= 4`; backing RAM rounded to `2**$clog2(DEPTH)` rows | `DEPTH` a power of two in 2..32 (pointer truncation wrap; one MLAB row bank) |
| Wrapper use | none | `prim_ram_sdp` at `OUTPUT_REG=0` -- see `resources/rtl_units/fifo_ram.md`, Why this shape, and its `rd_issue` rule that guarantees a bus datum is captured no later than the cycle a new read is accepted | `prim_ram_mlab` -- the asynchronous-read LUTRAM, `ceil(WIDTH/20)` MLABs at any legal depth |
| Fit | no standalone probe; P8 confirms the in-flight instance stayed in flops | P7 (`rtl-fifo-ram`) HARVESTED 2026-07-31 -- 2 M10K / 0 DSP, 106 ALM / 191 regs, +0.968 ns | no standalone probe; the retired wide divide's P38 harvests are its fit datapoints -- the 1,064 x 32 ring mapped at exactly 54 MLABs in all seven rounds. The tree's live instance is `smem_unit`'s SIMT decoupling FIFO (2,089 x 4), whose 105-MLAB ring P14b asserts as an equality |

Same-address read-during-write never occurs in `fifo_ram`: a read is issued only when the RAM is
non-empty and the invariant bounds `ram_cnt_q` at `DEPTH-1`, so the pointers cannot coincide.
`fifo_mlab` discharges `prim_ram_mlab`'s same-address obligation structurally instead: the read is
captured only on a PROMOTE (a pop at occupancy >= 2), when the slot behind the head holds a live
entry and the write lands behind the live span, so the two pointers cannot coincide; the one
occupancy at which they do coincide under a push (occupancy 1, the read address being the slot the
push fills) is a cycle the head either takes `push_data` (with a pop: the BYPASS arm) or holds
(without one), and the ring read is presented-but-unused (the allowance the wrapper's artifact 4
grants).

**`fifo_reg`'s `EN_REPL`: the entry-enable fan-out knob (physical only, `1 <= EN_REPL <= WIDTH`,
elaboration-guarded).** The pop decision and the insertion one-hot steer EVERY entry flop --
`ins_oh[i]` selects `push_data` against the shift source at all `WIDTH` bits of slot *i*, and
`pop_fire` enables the shift on every non-tail slot -- so at a wide `WIDTH` that is one net into
thousands of loads, which shows up in STA as a routing tail with almost no logic depth in it (the
shape a replicated driver fixes and a pipeline cut cannot). `EN_REPL` splits the entry array into
that many equal-as-possible BANDS of bits, band *b* owning
`[b*WIDTH/EN_REPL, (b+1)*WIDTH/EN_REPL)`, and gives each band its own copy of the whole enable cone
(`push_fire_x`, `pop_fire_x`, the insertion index, `ins_oh_x`) derived from the identical inputs and
held apart by a **`(* keep = 1 *)`** attribute -- the net-level counterpart of the
`DONT_MERGE_REGISTER` attribute `tensor_stage`'s `fill_wr_key_x_q` replicas use, and what stops
synthesis from common-subexpressioning the copies back into one net. Every band is bit-for-bit the
same logic on the same cycle, so `EN_REPL` is invisible to the contract, to `fifo_reg_sva`, and to
every TB. **Default 1 is the single net the module has always had**: band 0's copies are also what
the occupancy counters read. `fifo_mlab` carries the same knob over its own head-capture nets
(the capture enable and the push-versus-ring arm select, banded and `keep`-held identically), and the tree's only
instance that overrides either is `smem_unit`'s SIMT decoupling FIFO on the `fifo_mlab` side
(`FIFO_EN_REPL` = 8, a timing-driven choice); every other instance of either
module elaborates at the default and is untouched.

---

### `common/sync_2ff.sv`

The tree's clock-domain-crossing synchronizer: two destination-domain register stages carrying the
CDC-preservation attributes of both tools (`dont_touch` + `ASYNC_REG` for Vivado, `dont_merge` for
Quartus — rule 7's spelling table). The whole contract is an input legality: a multi-bit `d` is
legal ONLY Gray-coded (at most one bit changes per observable transition) or quasi-static (changed
only while the consumer provably is not looking). Reset clears both stages, which is why the
producers the tree crosses (Gray pointers, a sticky error level) also reset/idle at zero.
Consumers: `common/fifo_async` (two pointer crossings per instance) and `core/avl_axi3_bridge`
(the sticky-error level). No sim counterpart; the reference is the stated contract.

### `common/fifo_async.sv`

**The dual-clock (asynchronous) FIFO** — Gray-coded binary/Gray pointer pairs crossed through
`sync_2ff`, storage in one `prim_ram_sdp_dc`, and a show-ahead REGISTERED head on the read side
(the fifo_ram output-path discipline reduced to bus → head, no bypass: every entry makes the RAM
round trip, ~5 rd_clk cycles push-to-head when empty — two synchronizer edges, the registered
non-empty term, the RAM read, the head capture — 1-cycle pop-to-next-head and one entry per
rd_clk cycle sustained). The crossed write pointer feeds exactly one read-domain flop, the
registered non-empty term `nonempty_q`, computed against the read pointer's NEXT-state Gray so a
read issued in the same cycle is already subtracted; the WIDTH-bit RAM read enable, the pointer
advance and the valid bits hang off that flop, never off the synchronizer-plus-compare cone (the
450 MHz domain's budget is ~2.2 ns, and a wide clock-enable fan-out driven combinationally from
the synchronizer is what fails it). The term is never optimistic — it asserts only when the
pointer held now was strictly behind the crossed image one edge earlier, and that image only
advances — so its one edge of staleness, like the synchronizer's two, can only make the FIFO look
emptier than it is. Deliberately NOT port-compatible with the single-clock FIFO family: the
clock pair and the missing `size_q`/`stall` make a silent re-point impossible, which is correct —
substituting a single-clock FIFO at a domain boundary is a design error, not a parameterization.
Push-while-full and pop-while-empty are ILLEGAL and unguarded (the fifo_reg posture); `full_q` is
computed against the two-edge-stale crossed read pointer, so it asserts conservatively but never
misses. DEPTH is a power of two >= 4 (elaboration-guarded — the Gray full/empty comparisons
address the top two pointer bits). Both resets must overlap at bring-up; a one-sided reset
misaligns the pointer pair undetectably (the composition's §6.6 contract covers it). First
customers: the five crossings inside `core/avl_axi3_bridge`. No sim counterpart; contract-vs-TB
per the common-module rule.

## `rtl/core/` -- SM logic

Three groups so far -- the **tensor cluster** (seven modules plus a package), the **SMEM scratchpad**
(four modules plus a package, spec §5.7), and the **external-memory path** (`lsu_mem_if` and
`mem_bus_wrapper` plus `lsu_pkg`, spec §5.6/§5.6.1) -- plus the two composition tops
`tensor_smem_cluster`, which joins the first two at the §5.7 read port, and `lsu_mem_cluster`, which
joins the transport to its bus wrapper; and the **L1 data cache** (`l1_bank_array` +
`l1_data_array` for the array and its lane<->line port, `l1_tag_array` for residency, `l1_mshr` for
the miss file and its chains, `l1_fill_skid` for the fill beats in flight, `l1_pin_file` for the
per-set chain pins, `lsu_l1` for the controller that paces all of them, and `l1_cluster` for the
composition -- spec §5.3/§5.3.1/§5.3.2/§5.3.3/§5.3.4). The five leaves were built ahead of their
controller for pricing and none of them instantiates another; every edge between them is
`lsu_l1`'s, and `l1_cluster` is where those edges are wired and where the whole cache is one DUT.
The fifth group is the **load/store front end** (`lsu_agen` for §5.1's adder bank, `lsu_addr_fifo`
for the beat-shaped decoupling FIFO, `lsu_coalescer` for §5.2's leader-elected grouping and
`lsu_gather_file` for §5.2.1's per-warp assembly buffers), with `lsu_cluster` joining all four to
`l1_cluster` as the whole global-memory datapath in one node -- the first DUT at which end-to-end
data correctness is checkable. The newest group is the **front end** (`decode_unit` for §4.2's
decode map split across its rank, pending slot and backpressure bit, `instr_buffer` for the per-warp
buffers that produce the two-deep head face and hold the §8 pre-read rank, `decode_cluster` for
their composition; `instr_mem` for §4.1's preloaded image and its load-time write port, `fetch_unit`
for §4.2's next-fetch address file, round-robin scan, static predictor and redirect apply, and
`frontend_cluster` joining all three under one registered transient boundary -- the node that turns
a preloaded image and a launch pulse into the head face `issue_cluster` consumes, with nothing
upstream of it).

The tensor composition is: `tensor_cmd_fe` queues and retires commands ->
`tensor_stage` admits them, fills operand slots from SMEM, serves the activation read-out and
presents each slot's weight tile as a plane -> `tensor_seq` decides start cycles and drives the
activation beat run with its slot -> `tensor_array` commits the plane and computes ->
`tensor_drain` addresses the writes and serializes completions -> `tensor_mem` stores.
`tensor_core_cluster` wires all six (plus the `DIM` `tensor_dpu` instances inside the array) and is the
SM-facing node.
The scratchpad composition is `smem_bank_array` (storage), `smem_route_detect` (the fixed-mapping
routability verdict) and `smem_serial_drain` (one word-serial step) under `smem_unit`, which owns the
decoupling FIFO, the two `common/butterfly_net` routing networks, the service state, the grants and
the writeback.

Every module here fully qualifies package references in its port list and aliases them via
`localparam` in the body: **no import statement in any form survives the yosys default frontend**
(`rtl_coding_standard.md` § Imports). All seven tensor modules CE-gate every register on
`tick_en = !stall`, the REGISTERED backward global writeback-stall freeze (spec §4.7) -- the
arbiter's registered stall, high on the frozen cycle itself. Three of them take that freeze as a
REPLICA VECTOR rather than as a wire -- `tensor_array` one bit per dot-product unit, `tensor_stage` one per
tile store plus one for its control state, `tensor_mem` one per register half -- and
`tensor_core_cluster` carries the concatenation of all of them. Every bit holds the same level on
every cycle, so the split is physical only: it keeps each driver's clock-enable fan-out inside the
size class the fabric routes from a single flop. The
scratchpad modules take no `stall` at all -- the two leaves hold no state, and `smem_unit` is
structurally exempt from the freeze (spec §4.7 / §5.7) -- so freeze safety there is a producer-side
obligation stated in their headers.

### `core/tensor_pkg.sv`

Constants package. Geometry (`TENSOR_ARRAY_DIM` 16, `TENSOR_ACT_W` 8, `TENSOR_ACC_W` 32, row/out-row
bit widths), TMEM geometry (`TMEM_ROWS` 512, `TMEM_COLS` 32, `TMEM_ROW_W` 12, `TMEM_RMW_PIPE` 3),
schedule constants, the orchestrator command record, and the SMEM/warp constants. Names mirror the
sim where a counterpart exists (`TMEM_COLS` == the sim's `TMEM_BANKS`).

Three distinctions the package's comments pin and every consumer relies on:

- **In-array partial sums are narrower than TMEM accumulators.**
  `TENSOR_ARRAY_PSUM_W = 2*TENSOR_ACT_W + $clog2(TENSOR_ARRAY_DIM)` = **20** (and
  `TENSOR_ARRAY_OUT_ROW_BITS` = 320) is the width of every output lane, because the array
  emits the raw tile and every lane is a dot product of at most `DIM` signed INT8 products
  (`|sum| <= DIM * 16384 = 2^18`, reached by an all-(-128)x(-128) column; signed 19 misses it by one
  count). `TENSOR_ACC_W` stays 32 -- TMEM's INT32 contract -- and the array's exit sign-extends.
- **Physical row parities vs. software accumulator parities.** The two `TMEM_ROWS/2` slices
  `tensor_mem` builds are the *physical* parities (even/odd rows, row bit 0). Spec §9.1's
  "accumulator parities" are contiguous row *ranges* a kernel double-buffers; one of those spans both
  physical parities uniformly.
- **`effective_row` is issue-time-resolved.** `tensor_cmd_t.effective_row` is
  `(tmem_base[warp] + imm12) & 0xFFF` (spec §2.2), never the raw literal -- resolving at drain time
  would mis-bind a since-rebased `TMEMBASE` against queued ops. It is therefore 12 bits exactly; the
  drain's row *sweep* is a different, 13-bit quantity and belongs to the consumer.

Schedule constants, derived rather than transcribed: `TENSOR_MAC_PIPE` 3 (the tap multiplier's
three registers), `TENSOR_ARRAY_IN_STAGE` 1, `TENSOR_SUM_PIPE` 2 (a dot-product unit's adder-tree
ranks, output register included), `TENSOR_ARRAY_LAT = ARRAY_IN_STAGE + MAC_PIPE + SUM_PIPE` (6),
`TENSOR_TMMA_LAT = DIM + ARRAY_LAT + RMW_PIPE` (25), `TENSOR_MOVE_LAT` 1, `TENSOR_RD_LEAD` **3**
(`tensor_stage`'s read-out depth: INDEX CAPTURE -> SELECT -> MUX). `SMEM_BANKS` (16, spec §5.7's
`shared_mem_banks`) sizes `TENSOR_TMEMLD_BURST = TMEM_FULL_ROW_BITS / (SMEM_BANKS * 32)` -- the
number of aligned bank-row reads a TMEMLD burst takes to move one whole TMEM row, 2 at the default
geometry -- mirroring the sim's `tmemld_burst_cycles()`; the tensor units that carry no `BANKS`
parameter of their own read this package copy. `tensor_cmd_t` is the 48-bit orchestrator record
(`op`, `warp`, `effective_row`, `tmma_hi`, `a_base`, `b_base`), mapped field-for-field onto the sim's
`TensorOp` with the trace/debug-only fields omitted. A file-wide `UNUSEDPARAM` waiver covers the fact
that each top lints against a different subset of the constants.

### `core/tensor_dpu.sv`

One dot-product unit, one per output column `j`: `DIM` `prim_mult8_s_p3` taps and a pipelined
balanced adder tree. Tap `k` multiplies activation byte `k` of the broadcast row by its stationary
weight `B[k][j]`; the weight register captures byte `k` of the unit's weight column on a `w_commit`
edge, and every register (the multipliers' included) is enabled by the unit's freeze replica
`tick_en`. Level `l` of the tree holds `DIM >> l` sums of `2*ACT_W + l` bits (17/18/19/20) -- each
exactly the bound of a sum of `2^l` INT8 products, so nothing overflows and nothing is carried wider
than it must be. Plain fabric adders (rule 2 covers multiplies and RAM only).

`tensor_pkg::TENSOR_SUM_PIPE` (1..4) sets the tree's register ranks, the output register `sum_q`
included. Placement rule: a rank closes level `l` when `floor(l*N/4) > floor((l-1)*N/4)`, so
N = 1 registers level 4 only, 2 registers levels 2 and 4 (the default), 3 registers 2, 3 and 4, and 4
registers every level; an elaboration guard refuses any other N and any `DIM` but 16. The unit has
no reset: the tree ranks and `sum_q` are `no-reset` datapath qualified by `tensor_array`'s valid
pipeline. No sim counterpart; covered through the array's testbench and by six arms of the array's
mutation gate (`tb/tensor_array/mutants/tensor_dpu_mut.sv`).

### `core/tensor_array.sv`

The tensor core's datapath (spec §2.2 / §4.6.1): an input stage, `DIM` per-unit slot selects, `DIM`
`tensor_dpu` instances whose output registers ARE the output row, and a reset-qualified valid
pipeline that is **the** qualifier for every `no-reset` datapath register in the unit and in its
children. Parameters: `SLOTS` (the staging pair slots, default `TENSOR_STAGE_PAIR_SLOTS` = 2, at
least 2) and `A_IN_REPL` (activation input-stage banks, default 4, dividing `DIM`).

- **Ports.** `a_row_valid_q` / `a_row_data_q` / `a_row_slot_q` (REGISTERED forward): runs of exactly
  `DIM` consecutive beats, rows of A in order, byte `k` of beat `i` = `A[i][k]`, runs abutting but
  never overlapping, the slot constant across a run. `w_plane_q` (REGISTERED forward, flat,
  `SLOTS * 2048` bits): plane `s` at `[s*2048 +: 2048]`, weight row `k` at `[k*128 +: 128]` within it,
  byte `j` of row `k` = `B[k][j]`; the selected slot's plane is read on the run's weight-commit cycle
  only and may hold anything on every other cycle. `out_row_*` (REGISTERED forward): row `i` of the
  **raw** product `C = A·B` (no accumulation; TMEM does the `+=`), lane `j` at
  `[PSUM_W*j +: PSUM_W]`, `TENSOR_ARRAY_LAT` cycles after row `i`'s beat is presented. `stall`
  (REGISTERED backward, `DIM` replicas).
- **Pipeline** (cycle 0 = the beat on the port): edge 1 the input stage -- the activation bank(s)
  `a_in_q`, the per-unit replicas of the weight commit `commit_q` (= the beat is valid and the
  port-side beat counter is 0, i.e. row 0) and of the slot `slot_q`, and valid bit 0; cycle 1 the
  slot select muxes `plane[slot_q]` into each tap's weight input; edge 2 the taps' operand registers
  (activation always, weight on `commit_q`); edge 3 the multiply register; edge 4 the product
  register; edge 5 the tree rank after level 2; edge 6 the tree's level-4 register, which is
  `out_row_data_q`. `LAT = IN_STAGE + MAC_PIPE + SUM_PIPE = 1 + 3 + 2 = 6`; a TMMA started at S
  (activation row `i` at `S + 1 + i`) has its last row on the output flops at **S+22** and its TMEM
  completion at **S+25**. The row index and last flag ride a `pipe_delay` of depth `LAT` off the
  port-side counter.
- **The weight commit (the central invariant).** `commit_q` drives every tap's `b_en`, so the weight
  registers capture `plane[slot]` on the same edge the activation registers capture row 0 -- for a
  run that abuts the previous one, one after a gap, and across a freeze (the commit flops, the input
  stage and the taps all hold together). Back-to-back tiles need no double buffer: tile `n`'s last row
  is captured with tile `n`'s weights one edge before tile `n+1`'s commit replaces them, and each
  product's operands travel together from there.
- **Replicas.** Each unit has its own registered `{commit, slot}` replica, `(* dont_touch = "yes" *)`
  on the register (rule 7), because the commit and slot fan out to 2,048 mux bits and 256 enables;
  the activation input stage is replicated `A_IN_REPL` times under the same attribute (default 4, one
  bank per four units, so no bank flop drives more than four DSP columns). The slot select is combinational fabric in front of the multipliers' `b`.
- **Freeze.** `stall` arrives as `DIM` identical replicas, **one per dot-product unit**: bit `j`
  gates unit `j` (its taps and tree), bit 0 additionally gates the input stage, the commit/slot
  replicas, the beat counter, the valid pipeline and the row-index pipe. `out_row_valid_q` is HELD
  high across a stall, which is why an unfrozen consumer would accumulate the same row twice --
  `tensor_mem`'s header states the matching expectation.
- **20-bit lanes, INT32 exit.** Every lane is bounded by `DIM * 16384 = 2^18`, so the tree's last
  level and `out_row_data_q` are `TENSOR_ARRAY_PSUM_W` = 20 bits per lane (320 bits). The widening to
  the spec's INT32 is a lossless per-lane sign-extension wired in `tensor_core_cluster`.
- Sim mirror: `execute_tmma_tile()` for values, `TensorUnit::array_latency()` for the latency.
- **Fit:** probe V15 (`rtl/synth/vivado/tensor_array/`, `synth_probe_tensor_array`), harvested at
  4.000 ns (`rtl/synth/vivado/README.md`); the multiplier wrapper alone is V14.

### `core/tensor_mem.sv`

The SM-global Tensor Memory (spec §7.1): 32 columns of INT32 accumulators over `TMEM_ROWS` rows, the
accumulate read-modify-write datapath behind the array, the overwrite port for `TMEMLD`/`TMEMZ`, the
`TMEMRD` read port, and the §6.6 zero sweep.

- **Row-parity banking** (header section of that name). `TMMA` is `+=`, so each output row costs
  1R + 1W -- the entire port budget of an SDP block, leaving `TMEMRD` portless. Each column is two
  `TMEM_ROWS/2` x 32 `prim_ram_sdp` slices selected by row bit 0. A drain walks consecutive rows, so
  the accumulate read strictly alternates slices, and the **odd** RMW depth puts the RMW's own read
  and write on opposite slices every cycle: the accumulate path never contends with itself.
- **`TMEMRD` loses the arbitration** (`rd_stall`) -- a fixed-cadence array has no backpressure path.
  In an integrated machine that never fires, because the §4.3 parity issue gate holds a colliding
  `TMEMRD` out of issue two cycles earlier. **That gate's lookahead is published by the orchestrator,
  not by this unit**, which sees rows only as they arrive; the arbiter here is defense-in-depth, and
  "gate-obeying `TMEMRD` traffic never sees `rd_stall`" is a standing cluster-level invariant.
- **Ports** and **Driver contract** (two header sections). `stall` arrives as **two**
  identical replicas splitting the unit's registers into halves of roughly equal mass, so neither
  driver carries the whole unit's clock-enable load: replica 0 gates the accumulate RMW pipeline
  (`tick_en_acc`), replica 1 the overwrite port, the zero sweep and the `TMEMRD` return path
  (`tick_en_mov`); no register reads both. Acceptance predicates are `acc_valid_q && !stall[0]`,
  `ovw_valid_q && !stall[1]` and `rd_valid_q && !rd_stall && !stall[1]` -- `rd_stall` reports the
  port conflict alone and never folds the freeze into it; completion pulses fire the cycle the write is
  **presented**, including for a row-clamped op -- the write is dropped, the op still completes; the
  driver contract's four clauses (no overwrite overlapping an in-flight RMW, no traffic during the
  sweep, no `TMEMRD` of a row with a write in flight, a stalled request held stable) are checked as
  **SVA assumptions**, never as logic.
- **`OUTPUT_REG = 0`** on all 64 slices, for the freeze reason the comment on the `acc_rdata_q`
  capture states: architecturally nothing
  moves (the unit's own capture flop IS §4.6.1's "RAM q registered" stage), physically one register
  moves from the M10K output bank into fabric.
- Sim mirror: `FunctionalTensorMemory` for architectural state and clamp rules;
  `TensorUnit::tmma_completion_offset()` for the S+25 write presentation.
- **Fit:** P6 (`rtl-tensor-mem`) HARVESTED 2026-07-30 -- **52** M10K / 0 DSP, +0.534 ns. 52 rather
  than 64 because the fitter packs same-control slices across the x40 block boundary; the assertion
  is re-pinned to that fit truth and the mechanism is recorded in the budget ledger.

### `core/tensor_cmd_fe.sv`

The orchestrator's command front-end: the arrival-ordered command queue every TMEM-writing op enters,
the in-order handoff to the stream sequencer, and the completion serializer that drives the backward
per-warp outstanding-tensor decrement (spec §8). Holds no datapath.

- **Two cursors, two heads** (the header's two-queue table). A command is ACCEPTED, then TAKEN by the
  sequencer, then COMPLETES, and the take and completion cursors are far apart. A show-ahead FIFO
  presents one entry, so the unit holds two queues: `u_cmd_q` (a `fifo_ram`, `DEPTH` = 128) whose head
  is the oldest not-yet-taken op, and `u_inflight` (a `fifo_reg`, `INFLIGHT_DEPTH`) whose head is the
  oldest not-yet-completed op -- the only op that can complete.
- **The `wait_group` contract** (the header's invariant list). Per-warp in-order completion is
  load-bearing for correctness: `TWAIT imm = N` infers "everything but my newest N ops has landed",
  and a completion shortcut would break `wait_group` kernels with **no functional-simulator symptom**
  (the functional model applies every TMEM effect at issue). The property is structural -- two strict
  FIFOs, one take path, one completion path, no tag by which a consumer could name a different entry.
- **Interface legality**: `disp_valid_q` while `full_q`, `seq_take` while `!seq_valid_q` or while
  `inflight_full_q`, and `head_done_q` while `!head_valid_q` are all illegal and unguarded. There is
  no dispatch backpressure output because the §4.3 occupancy gate makes overflow structurally
  impossible upstream.
- **Completion timing** (the header's port list): `head_done_q` is asserted during the
  completion cycle C, and `comp_valid` is COMBINATIONAL off it -- the sim's `next_release_` backward
  wire shape, a transient out of registered state rather than a flop of its own.
- Sim mirror: `TensorUnit::accept()` / `commit()` / `current_fifo_size()` / `current_fifo_pushes()`.
- **Fit:** P8 (`rtl-tensor-cmd-fe`) HARVESTED 2026-07-31 -- 2 M10K / 0 DSP, 293 ALM / 557 regs,
  +0.734 ns. Also the tree's first synthesizable packed struct on a module port
  (`tensor_pkg::tensor_cmd_t`), accepted by the Quartus frontend, with the in-flight `fifo_reg`
  confirmed in flops.

### `core/tensor_stage.sv`

The operand staging buffer and SMEM streamer (spec §4.6.1, §5.7): the tile-pair slots, the fill
scheduler and its address generator, the SMEM read-port ownership request, the `TMEMLD` burst bypass,
the start gate, the array-facing activation read-out and the weight planes. The largest unit in the
tree.

- **Storage is a flop array, not block RAM** -- rule 2 is satisfied trivially. The geometry decides
  it: a fill read is a whole aligned bank row -- 16 banks x 32 b = 512 bits -- landing in one cycle
  (spec §4.6.1's full-bandwidth fetch), and the fill schedule is pinned with no drain slack, so an
  M10K's widest simple-dual-port x40 port would need ~13 blocks ganged purely for width on a structure
  holding 8 Kb total, with the read side needing a second such gang to serve 128-bit tile rows; MLABs
  would mean a new wrapper with four artifacts for 1 KB. The verdict and the rejected alternatives are
  recorded in `fpga_resource_budget.md`.
- **Fixed-length fill, pinned read order** (the header's invariant list; `resources/rtl_units/tensor_stage.md`, Invariants). The §4.6.1 C1 operand
  alignment rule makes a 256 B tile always exactly `FETCH_PER_TILE = 4` aligned bank-row reads, so a
  fill is always `FILL_READS = 8` reads, one per cycle, in the order *phase B ascending, then phase A
  ascending*. There is **no residency compare and no shortened fill**: a `TMMA` whose `a_base`
  repeats the previous one's refetches it, because skipping would cache tile content behind an
  address match nothing invalidates.
- **The TMEMLD burst is `BURST_BEATS` reads plus an assembly register** (`resources/rtl_units/tensor_stage.md`,
  Schedule). One TMEM row is
  `BURST_BEATS = TMEM_FULL_ROW_BITS / (BANKS*32)` aligned bank-row reads -- 2 at the default 16-bank
  geometry -- presented on consecutive cycles from the take (`S`), addresses `a_base`, then
  `a_base + ROW_BYTES`. Every beat but the last (`HOLD_BEATS = BURST_BEATS - 1` = 1 beat) lands in the
  512-bit assembly register `burst_hold_q`; the LAST beat is not captured here, because the cluster's
  overwrite mux fronts the register and takes that beat live off the return bus. `burst_data_valid_q`
  marks `S+BURST_BEATS`, the move's CHAIN POINT, where the whole row exists -- the held beats plus the
  live one -- and `tensor_drain` drives `tensor_mem`'s overwrite port the cycle after. `HOLD_BEATS == 0`
  (a geometry whose burst is a single read) degenerates the register to one unused bank row, because a
  zero-width port is not expressible.
- **The fill DECISION is pipelined: decide at k, act at k+1** (`resources/rtl_units/tensor_stage.md`,
  Why this shape). The admission cone -- arrival head, previous fill, slot
  availability, TMEMLD block, grant, slot choice -- resolves at k and is captured into
  `fill_go_q` plus the fill descriptor; the first scratchpad read, its address, and the read-out
  select decode all happen at k+1 off registers alone. The split is a timing requirement, not a
  model refinement: the decision cone plus the sequencer's candidate mux into the SELECT flops was the
  dominant violating family of the cluster fit. Admission timing is unchanged (the engine accepts the
  next decision on the cycle the running fill presents its LAST read, and back-to-back fills keep
  their one-cycle read spacing); every fill read, `slot_ready_q`, `str_ready_next3` and any
  residency-bound tile start move by exactly one cycle. That is a **cycle-level divergence from the
  timing model** carried by the divergence register, not by the spec.
- **The §2.2 crossbar key is replicated per output chunk.** One copy of `fill_wr_key_q` per crossbar
  chunk mux, held apart by a Quartus `DONT_MERGE_REGISTER` attribute, for the fanout isolation for the
  cluster fit's second violating family (a 3-bit register selecting four 4:1 x 128-bit muxes --
  `CH_PER_FILL` = 4 copies, each an `SUB_W` = 2-bit-keyed select over its group's 4 tile rows). Same
  value everywhere; only the loading is split. The write enables read the same copies for the GROUP
  REMAP slice (the key bits above the within-row XOR, `GRP_W` = 1 bit at this geometry). There is no
  read-side copy: the key has no consumer on the read path at all.
- **The freeze arrives as a replica vector, split per TILE STORE.** The staging buffer is the densest
  clock-enable load in the SM -- `SLOTS` slots x 2 tiles x `DIM` rows of tile data, thousands of CE
  pins on one wire -- so `stall` is `TS_STALL_REPL` = `2*SLOTS + 1` bits wide, partitioned along
  the buffer's own datapath split: `[0 +: SLOTS]` the weight stores (replica *s* gating slot *s*'s `DIM` rows),
  `[SLOTS +: SLOTS]` the activation stores by the same rule, and `[2*SLOTS]` everything else -- the
  fill engine and its descriptor, the admit queue, the slot ledger, the burst and its assembly
  register, the ownership grant, the read-out ranks and every outgoing pulse. The partition is
  exactly the generate loop the buffer already has, so no register reads two replicas, and every bit
  carries the same level on every cycle. The width is pinned by an elaboration guard rather than left
  a knob; the parameter exists only so the composition can name the same width on its own side.
- **The weight tiles have no read-out.** `w_plane_q` is every slot's weight store, the flops
  themselves with no logic, in logical row order (plane s at `[s*DIM*128 +: DIM*128]`); the array
  selects the tile's slot and reads the plane on its weight-commit cycle alone,
  `S + 1 + TENSOR_ARRAY_IN_STAGE`, inside the slot's hold window.
- **The activation read-out is three-stage and its index port registers on arrival.** `INDEX CAPTURE` (the
  port's own enable/slot/row flops) then `SELECT` (one-hot decode, nothing else) then `MUX` (one-hot
  AND-OR over the buffer alone), so data is on the port `TENSOR_RD_LEAD` = 3 cycles after the index, and the
  sequencer leads by that. `resources/rtl_units/tensor_stage.md`, Why this shape: the capture stage exists so the cross-module leg out of `tensor_seq` terminates in a
  flop instead of driving the select decode -- every violating family of the cluster fit ended in
  this stage's select flops. The **MUX cycle is pinned to the array beat, not to the index**, so the
  extra depth costs the sequencer one more cycle of lead and moves nothing the array or `tensor_mem`
  sees.
- **The lookahead bottoms out at the fill's first read.** `str_ready_next3` asserts from fill read
  index `FILL_READS - TENSOR_RD_LEAD`, **clamped at 0** -- index -1 would name the DECIDE cycle, and
  asserting there would put the admission cone back inside the sequencer's start decision. At the
  shipped geometry `FILL_READS = 8 > TENSOR_RD_LEAD = 3`, so the clamp is inactive and no start pays
  a cycle for it; it is the guard for a geometry with a shorter fill.
- **There is NO read-during-write bypass**, and an elaboration-time guard enforces that (`resources/rtl_units/tensor_stage.md`,
  Invariants, plus the `read-out window guard` block). A MUX cycle is pinned to the array beat, so the deeper read-out
  moves only the index, and the fill walk holds its position relative to the beats that read it.
  Every first-MUX cycle lands on or after the row's flop-array cycle, the A-low beat **exactly** on
  it, so the window arithmetic is re-derived from the elaborated parameters (`GRD_*` localparams:
  activation group 0, since a group's margin grows by `CH_PER_FILL - 1` per group; the whole weight
  plane against its commit cycle; and the commit against the slot's release at `S + DIM`) and a
  negative margin fails elaboration. The binding margin is the fill's LENGTH, not the read-out depth: the A-low beat's
  margin reduces to `FETCH_PER_TILE - 2`.
  The static assert is an **instance of a deliberately undeclared module** whose name is the
  diagnostic -- chosen empirically, like the rest of the subset: an elaboration `$error` is a hard
  syntax error in Quartus even when the guard holds, and every silent-arithmetic trick (negative
  width, zero replication, divide by zero) is accepted by at least one frontend. Legal in all three
  when the branch is untaken; fatal in both authorities when taken (Verilator `MODMISSING`, Quartus
  error 12006). The yosys smoke is a `read_verilog` parse and does not resolve instances, so it is
  inert here.
- **The §2.2 un-permutation happens on the fill WRITE, not the read** (`resources/rtl_units/tensor_stage.md`,
  Why this shape). The enabling fact is that
  `chunk(r) = (r & 8) | ((r & 7) ^ T)` preserves bit 3, so one physical bank row carries exactly one
  aligned group of logical rows permuted among themselves -- a key-controlled crossbar strictly within
  the landing row, no cross-row movement. `isa.h`'s `tensor_tile_row_addr()` is the single authority
  for the permutation. It lives on the write side because read-side normalization would force a
  same-cycle path out of `tensor_cmd_fe`'s head flops into the select flops -- the path the cluster fit
  failed on.
- **Slots** (the comment on `w_alloc_q`). Pair slots are counted the spec's way, on a single
  round-robin pointer: every fill writes both stores of its slot, so one `str_slot` addresses both.
- **The admit view** (`resources/rtl_units/tensor_stage.md`, Contract; the sizing argument under Invariants) states taken-when per op class (a TMMA on the
  cycle its fill is DECIDED, one before that fill's first read; a TMEMLD as soon as it is startable,
  after which it blocks every fill until its burst cycle passes; a TMEMZ as soon as it is startable,
  blocking nothing), plus the admit
  queue's **head bypass** so admit and start can land on the same cycle, and the `ADMIT_DEPTH` /
  `INFLIGHT_DEPTH` sizing argument (`ADMIT_DEPTH >= FILL_READS + 2` = 10 is the floor at the narrowed
  8-read fill; the shipped default is 12).
- **SMEM side**: `timing_discipline.md` row 21(a) verbatim -- a REGISTERED grant plus one
  COMBINATIONAL backward `smem_acquire` wire. The `TMEMLD` request term is qualified by
  `!start_gap`; see `resources/rtl_units/tensor_stage.md`, Invariants. The counterpart today is
  a testbench memory model, not a `SharedMemoryUnit` -- the full §5.7 contract belongs to the future
  SMEM cluster.
- Sim mirror: `TensorUnit`'s staging functions, field for field --
  `compute_stage_fill_startable`, `compute_stage_fetch_cycles`, `compute_tile_fetches`,
  `fill_read_at`, `compute_stage_slots_in_use`, `compute_needs_smem_request`,
  `FillEntry::ready_cycle` -- exact in structure, the fill's decide/act split adopted into the sim
  (D4; see the decide/act bullet). The directed TBs, the SVA fill shadow and the L2 replays pin the
  shared split timing -- retargeted in the tensor realignment pass, the whole `^rtl_` sweep green.
- **Fit:** P9 (`rtl-tensor-stage`) HARVESTED 2026-07-31 on the third fit, **at the predecessor
  32-bank / `FILL_READS = 4` geometry** -- 0 M10K / 0 DSP, 4,598 ALM / 10,191 regs, **+0.067 ns --
  thin**, flagged for re-check under cluster placement. Fit 1 (-0.341 ns) exposed the single-cycle
  read mux, fixed by the SELECT/MUX split; fit 2 (-0.121 ns) was the probe harness itself, fixed by
  registering the stimulus decode and pipelining the fold. **RE-HARVESTED 2026-08-02 at the narrowed
  16-bank geometry** (512-b fill port, 8-read fills, the 2-beat TMEMLD burst plus assembly register,
  `ADMIT_DEPTH` 12): **all assertions pass -- 0 M10K / 0 DSP, 5,848 ALM / 10,378 regs, +0.339 ns**;
  the halved fill fan-out relaxed the prior thin margin, and the ALM growth is the `ADMIT_DEPTH` 12
  queue, the burst assembly register and the group-remap muxes. The decide/act split and the
  crossbar-key replication are aimed at the CLUSTER fit (P10), whose timing is deferred to
  integration-phase fit-effort work. Both fits measure a shape that read weights out one row per
  cycle; the unit serves them as the parallel `w_plane_q` planes, a shape measured inside the
  `tensor_cluster` Vivado probe (V13, harvested).

### `core/tensor_seq.sv`

The stream sequencer. It owns two things: **when** each queued op starts, and the activation beat run
that feeds the array once one has. No storage -- one beat counter, two order countdowns, a descriptor
register, a take pipe and the run's slot delay line.

- **The schedule** (`resources/rtl_units/tensor_seq.md`, Schedule). S is the later of the **pipeline-order** bound (a
  pure function of the previous started op: `prev_S + DIM` for TMMA-after-TMMA, `prev_C` for anything
  involving a move) and the **start gate** (both operands resident; moves are unbound by it). Both are
  known ahead, which is what lets the sequencer lead them by the read-out depth. The same section also
  derives **why a move between two TMMAs costs a bubble**, and pins its length: the two arms chain on
  different references (the fill's cadence vs. the move's completion), so the gap grows one-for-one
  with each term it chains on -- `BURST + 1 + LEAD_IDX + TENSOR_RD_LEAD + TENSOR_TMMA_LAT - DIM` =
  `2 + 1 + 5 + 3 + 25 - 16` = **20 cycles** at the default 16-bank geometry (2-beat burst, `LEAD_IDX`
  = `FILL_READS - TENSOR_RD_LEAD` = 5), pinned by the interleave scenario in `tb/tensor_seq/` and
  cross-checked against the timing model's own 20.
- **Commit lead follows physical binding** (`resources/rtl_units/tensor_seq.md`, Schedule). How far before S an op
  commits is decided by *what it physically binds on its take cycle*, not by its class: a TMMA binds
  the staging read port (activation beat 0 is on the array at `S + 1`) and commits at
  `S - TENSOR_RD_LEAD` (= S-3); a TMEMZ binds **nothing** and takes the
  same lead clamped by head visibility (the *residual lead* `r`); a TMEMLD binds the scratchpad read
  port on its take cycle and therefore cannot lead at all -- it commits AT `S`, and its chain point (the
  cycle its whole burst exists) is `S + BURST` (`TENSOR_TMEMLD_BURST`, 2 bank-row reads at the default
  16-bank geometry), `BURST - TENSOR_MOVE_LAT` cycles past a TMEMZ's `S + TENSOR_MOVE_LAT`.
- **The start-cursor gap** (the body section of that name; `resources/rtl_units/tensor_seq.md`, Why this shape). Because the admitted head advances at a
  TMEMZ's commit, `tensor_stage`'s "next op" view can name the op behind it while the schedule has
  started nothing -- while the timing model keys the same decision on its *start* cursor. `start_gap`
  closes exactly that window; it is HIGH on `[take, S]` and LOW from `S+1`, and **the upper end is
  inclusive** because the model's cursor is a committed count. A TMEMLD is deliberately excluded --
  suppressing its request on its own start cycle would release port ownership on the burst cycle.
- **The beat run, and the index/data table** (`resources/rtl_units/tensor_seq.md`, Schedule) gives the index-cycle /
  beat-cycle table for the activation port and shows consecutive runs abut with no overlap and no
  gap. The beat column is pinned to `S`; only the index column moves with `TENSOR_RD_LEAD`. The
  index leg is counter-direct by design: the sequencer-to-`tensor_stage` edge is the one
  cross-module combinational path in the cluster and is kept to a counter and a register, landing in
  the port's INDEX CAPTURE flops rather than in its select decode.
- **`a_row_slot_q`** (REGISTERED forward, to the array) is the run's slot register delayed
  `TENSOR_RD_LEAD` cycles through a `pipe_delay` on the freeze enable, so each beat carries the
  slot of the index that fetched it; the array selects that slot's weight plane at its commit.
- **The descriptor handoff** (`resources/rtl_units/tensor_seq.md`, Schedule) publishes one REGISTERED descriptor per
  started op, at most one per cycle, during cycle P = commit + 1 -- so a TMMA's P is `S - 2`, tracking
  the read-out depth -- carrying class / warp / row / half
  and nothing numeric -- every timing quantity the drain side needs is a fixed offset from P and a
  package constant, so the arithmetic is not duplicated. `desc_done_q` is a **separate wire**, not a
  flag on the descriptor pulse, for the reason the note gives under Invariants (tying them together
  would allow two descriptors in one cycle).
- Sim mirror: `compute_pipeline_earliest()`, `compute_completion()`, and the schedule-commit block.
- **Fit:** no standalone probe **by design** -- the unit instantiates no storage and its only physical
  question is the cross-module index leg, which a lone fit cannot measure. Folded into P10, whose
  2026-08-02 re-fit at the narrowed geometry passed resources exactly, with timing deferred to
  integration-phase fit-effort work by user decision.

### `core/tensor_drain.sv`

The drain tracker: everything downstream of a start -- the TMEM accumulate walk a TMMA's output rows
land on, the overwrite write a move makes, the serialized completion event, and the three-cycles-ahead
drain-read parity status the §4.3 issue gate reads. Operand data never passes through it; it supplies
addressing and valids.

- **The drain schedule** (`resources/rtl_units/tensor_drain.md`, Schedule) is a table hanging off the descriptor cycle P
  and package constants: a TMMA's row `i` accumulate read at `P + 3 + i + L` (the array's own exit
  cycle, which is also `tensor_mem`'s c0), its write at read + R, its completion on the last write.
  The TMMA offset is the `LEAD_D = L - 1` lead-pipe depth plus the three port registers, and
  neither tracks `TENSOR_RD_LEAD` while P does, so the accumulate read lands on the array's exit
  cycle only at `TENSOR_RD_LEAD` = 3 (the header's invariant list). The move rows key on
  `desc_done_q`, which rides `C` directly, and do not move at all.
- **The row sweep is 13 bits** (the header's invariant list). §2.2's wrap-once-then-clamp rule means
  `effective_row + i` is not re-wrapped, so the walk reaches 4110; a 12-bit counter would alias
  4096..4110 onto **live** rows 0..14. The 12-bit port drive folds an out-of-range sweep onto a
  `ROW_OOB` row that §7.1's clamp already covers, keeping all out-of-range handling in one place. A
  fully clamped tile still completes on schedule -- completion is a **cycle**, never a count of writes.
- **The §4.3 parity status** (`resources/rtl_units/tensor_drain.md`, Why this shape) is not a predictor: it is the same walk run
  three cycles early, with the port drive taken off it through three registers, so the value is honest
  from a run's FIRST beat rather than extrapolated off a running index. It is **clamp-blind**,
  mirroring the sim's `accumulate_read_parity()`, which is conservative in the only direction that
  matters. **THREE is the consumer's number, not this unit's**: §4.3 defines the published lookahead as
  the distance from the cycle the gate is evaluated to the cycle the admitted `TMEMRD` presents its row
  query, and `warp_scheduler` evaluates it LIVE in its SELECT rank, three registered edges ahead of the
  ALU face cycle that carries `tm_req`. The timing model's single issue stage reads two ahead of its own
  execute; both machines refuse the same `TMEMRD`s. Because the blocked parity alternates every drain
  cycle, a lookahead off by one **inverts** the verdict rather than degrading it — which is exactly what
  the two-ahead publication did before this unit was re-timed, and what `s10_tensor_warps8` now guards.
  The re-timing traded depth between the two chains — `pre_start` (and with it `q_pop`) one cycle
  earlier, a third register in the port chain — so no observable moved: the same rows drain on the same
  cycles, the TMEM port grant pattern is unchanged, and only the lookahead of the published status
  differs. It is a registered MECHANISM divergence from the sim, not a schedule one.
- **A deliberate, flagged +1 divergence for moves** (`resources/rtl_units/tensor_drain.md`,
  Why this shape). A `TMEMLD`'s / `TMEMZ`'s
  TMEM write is presented at S+2 and completes there, where the spec's `start + 1` puts both at S+1.
  It is a property of the boundary, not of the design: a TMEMLD's burst data does not exist until
  S+1, and a TMEMZ at residual lead `r = 0` first reaches the drain side one cycle after it would have
  had to drive. The rule is made **uniform** for both classes and every lead, which is what keeps it
  safe -- write presentations stay as separated as the sequencer made them, and the machine's cycle
  count is unchanged because the next op chains on the sequencer's start schedule (the chain point,
  `S + 1`, distinct from the completion event at `S + 2` — the spec §4.6.1 states both). The timing
  model carries the same two quantities (`kMoveChainOffset` / `kMoveCompletionOffset`), so this is
  aligned behavior, not a divergence; the unit mutation gates cover both constants.
- **One queue, one cursor** (the header's invariant list; `resources/rtl_units/tensor_drain.md`, Invariants): a single in-order descriptor FIFO, no tags
  and no second read port, with the `r = 0` move bypassed straight off the descriptor because it
  completes before a registered head could present it.
- Sim mirror: `compute_tmem_write()`, `accumulate_read_parity()`,
  `current_tmemrd_port_conflict(p, 2)`, `commit()`'s completion pop.
- **Fit:** no probe of its own -- flops and muxes only; covered by P10 (re-fit 2026-08-02:
  resources exact, timing deferred to integration-phase fit-effort work).

### `core/tensor_core_cluster.sv`

The tensor cluster hierarchy node -- a **real design module, not a testbench top**. It wires the four
orchestrator sub-units to the array and TMEM and exposes exactly `TensorUnit`'s boundary set:
dispatch in, FIFO occupancy out (§4.3 gate), SMEM port + ownership (§5.7 / row 21(a)), completion out
(row 22), drain-parity status, the `TMEMRD` port, the §6.6 zero-sweep hook, and `stall` in --
REGISTERED backward, the arbiter's registered stall, asserted = "this cycle is frozen", CE-gating
every register in all six sub-units through `tick_en`. It arrives as `TC_STALL_REPL` identical
replicas, an elaboration guard pinning that width to `DIM + 5 + TS_STALL_REPL` = **26** at the
shipped geometry rather than leaving it a knob: this cluster holds the largest concentration of
frozen registers in the SM, and one driver per consumer is what keeps each replica's clock-enable
fan-out inside the size class the fabric routes from a single flop. The map is `[DIM-1:0]`
`tensor_array` (one per dot-product unit -- the array alone is larger than the rest of the cluster, so it
splits at the granularity the array's own generate loop already has), `DIM+0` `tensor_cmd_fe`, `DIM+1 ..` a
contiguous `TS_STALL_REPL`-wide slice for `tensor_stage` (which splits its own share further, one per
tile store -- its `§4.7 freeze replica map` block holds that inner map), then one each for `tensor_seq` and
`tensor_drain` and two for `tensor_mem`'s accumulate and move/read halves. Because the replicas are
equal by construction the split is physical only: no contract in this node depends on the count.

- **The wiring table** (`resources/rtl_units/tensor_core_cluster.md`, Contract) lists every internal edge with its direction
  (R = registered forward, C = combinational backward, C-fwd = the one deliberate combinational
  forward exception); each edge's contract is the one its two sub-units state at their own ports. The node adds **no logic** to
  any of them except one mux.
- **Array -> TMEM alignment** (`resources/rtl_units/tensor_core_cluster.md`,
  Schedule). The payload comes from
  `tensor_array` and the addressing from `tensor_drain`; the two producers never exchange a signal, so
  the note argues the identity from their schedules -- exact, for every row, with no adapter
  register. It holds at the shipped `TENSOR_RD_LEAD` = 3: `tensor_drain`'s lead pipe and port chain
  do not track the read-out depth (its header's invariant list), and the drain's elaboration guard
  requires `TENSOR_ARRAY_LAT > TENSOR_RD_LEAD`. The array's own `out_row_idx_q` / `out_row_last_q` are therefore redundant here and left
  unconnected.
- **Stage -> array weight commit.** `tensor_stage`'s `w_plane_q` (the weight stores' flops) goes
  straight to the array, which reads slot `a_row_slot_q`'s plane on `S + 1 +
  TENSOR_ARRAY_IN_STAGE`; the stage's slot hold and its read-out window guard keep the plane equal
  to the tile on that cycle. The 320-bit array row is sign-extended lane by lane to the 512-bit INT32 half-row on
  this edge -- pure wiring off the array's output flops, the only place the two widths meet.
- **`start_gap` is the one cross-unit wire that exists only because these two units are composed** --
  each is self-consistent alone. See `resources/rtl_units/tensor_core_cluster.md`, Why this shape. Its TMEMZ take-cycle term reads `tensor_stage`'s `str_queued` (the admit
  queue's head-valid flop -- `str_valid` without its same-cycle head-bypass) rather than
  `str_valid`: a bypass-presented TMEMZ take goes unreported, and needs no report, because on that
  cycle the op at the stage's arrival head is the bypassed TMEMZ itself and the TMEMLD request clause
  the gap qualifies is already false. What the choice buys is that the SMEM request condition, and
  therefore the scratchpad's combinational acquire wire, is a function of committed state rather
  than of the stage's live admit cone (`resources/rtl_units/tensor_seq.md`, Why this shape, the per-class derivation).
- **The overwrite-data mux is the node's only logic**: `tensor_drain` supplies a payload *selector*
  because the two sources sit on opposite sides of it -- an all-zero row for TMEMZ, the streamer's
  burst return for TMEMLD, composed into the full 1,024-bit TMEM row from `tensor_stage`'s held
  earlier beats (`burst_hold_q`) below the beat live on `smem_rd_data_q` this cycle, on the burst's
  last cycle `S+BURST` (`burst_data_valid_q`, 2 beats at the default 16-bank geometry). The
  cycle-by-cycle alignment argument is `resources/rtl_units/tensor_core_cluster.md`, Schedule and Invariants.
- **`INFLIGHT_DEPTH` is pinned here, not in `tensor_cmd_fe`.** The bound is
  `ADMIT_DEPTH + floor(TENSOR_TMMA_LAT / DIM) + 1` = 14 at the defaults (`ADMIT_DEPTH` 12, the
  started-but-not-completed population 2); the parameter is set to bound + 4 = 18, because
  `inflight_full_q` is an admit gate and a depth that merely *bound* the population would silently
  delay fills the timing model runs early.
- Sim mirror: the whole of `TensorUnit` plus `FunctionalTensorMemory`.
- **Ladder:** L0 (`rtl_lint_`, `rtl_yosys_smoke_`, `rtl_slang_tensor_core_cluster`); L1
  (`tb/tensor_core_cluster/`, both X modes, with every tensor unit's bound checker and
  `formal/tensor_core_cluster_sva.sv` in the build, and a 10-arm mutation gate over the node's
  wiring); L2 (`tb/replay/replay_tensor_cluster.cpp` over the three captures); L3
  (`tb/lockstep/lockstep_tensor_cluster.cpp` against the sim's `TensorUnit`).
- **Fit:** P10 (`rtl-tensor-cluster`) -- **RE-FIT 2026-08-02 at the narrowed geometry** (the
  narrowed streamer, the 2-beat TMEMLD overwrite composition, `ADMIT_DEPTH` 12 / `INFLIGHT_DEPTH`
  20): **resources exact, 15,052 ALM (−545); the 133 MHz gate FAILS on placement/fan-out families --
  timing DEFERRED to integration-phase fit-effort work by user decision** (logic paths judged
  reasonable). Round record: `rtl/synth/probes/README.md`.

### `core/tensor_dispatch.sv`

The **TENSOR dispatch shim** (spec §2.2/§4.4/§4.5/§4.6.1): the adapter between the broadcast
dispatch face and `tensor_core_cluster`'s `disp_valid_q`/`disp_cmd_q` input, which speaks
`tensor_pkg::tensor_cmd_t` rather than a dispatch bundle. ALU/MULTIPLY/DIVIDE/SFU carry this
translation inside their own dispatch controllers; the orchestrator takes a pre-assembled command,
so the assembly is a named node. **Adds no cycle** — the command is a combinational assembly and
the command queue's own push register is the capture. Self-selects on `unit == UNIT_TENSOR`, whose
routing set is the three TMEM writers (TMMA.LO/HI, TMEMLD, TMEMZ); TMEMRD is not here (§4.5 routes
it to the ALU, which reaches TMEM through its own `tm_req` side file). Sim mirror:
`TensorUnit::accept` (`sim/src/timing/tensor_unit.cpp`). No storage: 0 M10K / 0 MLAB / 0 DSP.

| Contract point | Value |
|---|---|
| Dispatch face in | `dp_valid_q`/`dp_bundle_q`/`dp_op_a_q`/`dp_op_b_q`, REGISTERED forward — `opcol`'s sideband rank plus `gprf_file`'s two read-data registers |
| Row sideband in | `tmrow_q`, REGISTERED forward and **UNDELAYED** — `warp_scheduler` exports it beside the ISSUE face, one rank ahead of the dispatch face. **This shim owns the operand-collect delay** that the scheduler's port comment defers to the composition: one `pipe_delay #(DEPTH 1)` enabled on `!wb_stall_q`. Depth 1 is structural — `tmrow_q` and `is_bundle_q` are registered on the same edge, and `opcol` is a single flop rank between issue and dispatch |
| Orchestrator face out | `disp_valid_q`/`disp_cmd_q`, REGISTERED forward; `disp_valid_q` while the command queue is full is ILLEGAL (§4.3's occupancy gate makes it impossible) |
| `op` decode | op[1:0] = the op form, `tensor_op_e` **by value** (so the command takes it as a slice); op[2] = `tmma_hi` |
| Operand map | Lane 0 only (§2.2/§2.7 warp-uniformity), truncated to `SMEM_ADDR_W` = 15. `a_base` = rs1's word for TMMA and TMEMLD; `b_base` = rs2's word for TMMA only — §4.4's decode-side field mux has already put TMMA's rd-field register in rs2, so no third GPRF port is implied. The unused base is **zeroed**, matching the functional model (`tensor_b_base` stays 0 for TMEMLD/TMEMZ), which keeps the face bit-identical for a later L2/L3 at this boundary |
| Stall dedup | `wb_stall_q`, REGISTERED backward. The take is `dp_valid_q && sel && !wb_stall_q`, firing on the LAST cycle of a held presentation — the derivation is indifferent to the stall being registered, since the face's producer (`opcol`) and this consumer key on the same net. That is the cycle the sim's `commit()` gate lets the accept land, and the cycle `alu_unit`/`multiply_unit`'s capture ranks fire. No `was_frozen_q` pin: that form selects the FIRST cycle and exists for side effects re-evaluated out of a frozen INTERNAL rank, which this shim has none of |

### `core/smem_pkg.sv`

Constants package for the shared-memory scratchpad (spec §5.7). Geometry (`SIZE_WORDS` 8192,
`ADDR_W` 15, `BANKS` 16, `BANK_DEPTH` 512 = two depth-cascaded M10K, `BANK_ROW_W` 9, `BANK_SEL_W` 4,
`BANK_ROW_BITS` 512, `WORD_IDX_W` 30, `OOB_BYTES` 32768), the SIMT-path widths (`LANES` 32,
`LANE_W`/`WARP_W`/`DEST_W`, `FIFO_DEPTH` 4 = `shared_mem_fifo_depth`), `smem_fifo_entry_t` --
one complete warp instruction for the decoupling FIFO (`warp`, `dest`, `is_load`, `active_mask`, and
all `LANES` lane addresses and store words), mapped field-for-field onto the sim's `AddrGenFIFOEntry`
plus its `TraceEvent` -- and the fixed-mapping routing types.

- **`PHASES` and lane phases.** The datapath is `BANKS`-wide, not `LANES`-wide: word index -> bank is
  `word & (BANKS-1)`, and consecutive words fall in consecutive banks, so a warp access is served in
  `PHASES = LANES / BANKS` = 2 service cycles, cycle *p* carrying lanes `[p*BANKS, (p+1)*BANKS)`, LOW
  PHASE FIRST -- an architectural commitment (the duplicate-store winner rule extends past one phase's
  width because the higher phase lands last). `PHASE_W` is only the width of a phase INDEX; the
  datapath itself carries phases one-hot, so nothing is forced to encode one.
- **The routing record, in two forms one cycle apart.** `smem_route_partial_t`
  (`ROUTE_PARTIAL_W` = 84 b) is the detector's raw answer, and it carries the FOLDS rather than the
  verdict they imply: the per-bit disagreement masks `t_dis` / `bank_dis` (`NET_STAGES` =
  `BANK_SEL_W` = 4 b each), the per-phase RAW row folds `hi_dis` (`PHASES * WORD_HI_W` = 2 x 26 b,
  phase *p* at `[p*WORD_HI_W +: WORD_HI_W]`; bit *k* set iff bit *k* of the word above the bank field
  disagrees over that phase's active lanes), the 4-bit control `value` -- SHARED
  across the access's phases, because spec §5.7 fixes the lane->bank mapping family once for the whole
  access -- and the PER-PHASE `shared_row` / `shared_oob` a row-uniform access reads (`shared_row`
  holds `PHASES` rows, phase *p* at `[p*BANK_ROW_W +: BANK_ROW_W]`), because row uniformity is only
  required WITHIN a phase: the read side drives one shared row per service cycle and may drive a
  different one on the next. There is no `mode` field, because `mode == t_dis` by construction (XOR is
  preferred wherever both control families work). `smem_route_ctrl_t` (`ROUTE_CTRL_W` = 29 b) is the
  queued form, one cycle later: the combined `fast` bit with the access's direction already applied,
  plus the controls. The combine is `routable = ((t_dis & bank_dis) == 0)`,
  `row_unif = (hi_dis == 0)`, `fast_load = routable && row_unif`,
  `fast_store = (t_dis == 0) || (routable && row_unif)` -- a few gate levels, deliberately on the
  consumer's side of a register rank so the 32-lane reductions own the push period alone. **The row
  fold travels raw** rather than pre-collapsed to a flag per phase: the split is taken at the natural
  joint, with the 32-lane two-sided reduction per high-word bit on the detector's side of the rank
  and the `WORD_HI_W`-input OR that collapses a phase's vector on the consumer's, at a cost of
  `PHASES * WORD_HI_W` record flops instead of `PHASES`.
  **Neither record widens the FIFO record**: a queue slot is a bare `FIFO_ENTRY_W` = 2,089 b entry and
  the controls travel beside the queue in `smem_unit`'s verdict sidecar, so there is no `FIFO_REC_W`.
  The EXTERNAL push port is an `smem_fifo_entry_t` either way -- the verdict is computed inside the
  scratchpad, at the queue's input.
- **The write network's record**, `{valid, row[8:0], data[31:0]}` = `WREC_W` 42 b with
  `WREC_VALID_BIT` on top (`butterfly_net`'s merge key). Carrying the row alongside the data is what
  lets a fast store span several bank rows: each bank takes its write-port row from the record
  delivered to it.

- **The package layer is a forest, not a graph.** `SIZE_WORDS`/`ADDR_W`/`BANKS` also exist in
  `tensor_pkg` (the frozen streamer port list speaks in them) and are **restated** here rather than
  referenced, because the yosys default frontend rejects a qualified `other_pkg::NAME` **inside a
  package body** while accepting the identical reference inside a module. Both copies are the spec
  §5.7 defaults; the merge point is the future tree-wide root package that also absorbs `MAX_WARPS`,
  and the composition top that instantiates tensor and scratchpad units together is where a
  mechanical equality check belongs. Same empirical-subset rule as the import ban
  (`rtl_coding_standard.md` § Packages).
- **Lane addresses are carried full width** (32 b) rather than pre-decoded to a bank row: both
  routing decisions are defined on the full word index, so an out-of-range lane still contributes its
  word to the routability verdict and to the distinct-word count. Range handling and low-bit masking
  are use-time rules (spec §5.7's clamp-tolerant no-fault path), not representation.
- A file-wide `UNUSEDPARAM` waiver covers the fact that each top lints against a different subset of
  the constants (`tensor_pkg` carries the same waiver).

### `core/smem_bank_array.sv`

The scratchpad's storage (spec §5.7): 16 independent `prim_ram_sdp` banks, 512 x 32 b each, at
`OUTPUT_REG = 0`. **Pure structure** -- no logic, no state, no reset port -- so contract rule 2's
storage sits in one auditable spot. Address-agnostic by design: it takes row indices and per-bank
enables, never a byte address, because the word/bank decode and the range check belong to the
requester. Ports are flat vectors (bank *b* owns `[b*W +: W]`), the subset forbidding unpacked ports.

- **The read side takes ONE shared row, the write side a row per bank.** The asymmetry is the
  datapath's: every reader presents one row (the streamer reads a whole bank row, a fast SIMT load is
  row-uniform WITHIN THE LANE PHASE it is serving by its own fast-path condition -- a later phase
  simply presents a different row -- and a slow load enables the single elected bank), while a fast
  SIMT store spans rows and each bank takes its row from the record the write network delivered.
- **Depth cascading.** A bank is `BANK_DEPTH` x `WORD_W` = 512 x 32 b, and the M10K's widest
  simple-dual-port mode at depth 512 is x20 (below a 32-bit word), so Quartus builds each bank from
  TWO blocks with the row's high bit selecting between them -- one mux level on `rd_data_q`'s cone and
  nothing else; the hold semantics below are the wrapper's, unchanged.

- **Read contract / hold semantics** (the header's invariant list): a read accepted at an edge
  presents its word one cycle later; a cycle with `rd_en` low updates nothing, so `rd_data_q` holds
  indefinitely. That hold **is** the freeze mechanism -- the module has no `stall` port, and gating
  `rd_en`/`wr_en` on the tick enable is the producer's obligation.
- **Read-during-write is UNDEFINED**, inherited verbatim from the wrapper's documented semantics.
  Nothing is owed: spec §5.7 grants no ordering guarantee between a store and a concurrent read.
- **`OUTPUT_REG` must stay 0** for two independent reasons the header states: the frozen, fit-confirmed
  tensor streamer edge is a 1-cycle read with no slack for a second stage, and `prim_ram_sdp`'s
  internal read pipeline has no clock enable, so at `OUTPUT_REG = 1` a consumer living in logical time
  under a freeze would lose a datum (`tensor_mem`'s slices are at 0 for the same reason).
- Sim mirror: none at unit granularity -- its reference is the wrapper's documented semantics
  (power-up zeros, 1-cycle read, hold-on-`ren`-low), the `rtl/prim/` exception to the L2/L3 rungs.
- **Fit:** no standalone probe -- P14 (`rtl-smem-n16{a,b}`) pins it transitively, and its
  `m10k == 32` equality is exactly this module's claim: 16 banks x 2 depth-cascaded blocks at 100%
  fill, no width-pairing and no same-control packing across banks (the same total block count the
  predecessor 32-bank/1-block-each geometry pinned, now reached by depth rather than by bank count).
  **Harvested 2026-08-02 (P14 round 1, held through the round-4 close): `m10k == 32` exact.**

### `core/smem_route_detect.sv`

The fixed-mapping routability detector (spec §5.7), purely combinational: given a warp access's
active mask and its 32 lane word indices, it folds the evidence that decides whether the lane->bank
mapping is realizable by the butterfly networks in ONE bank cycle PER LANE PHASE, and emits the
controls that realize it (`smem_route_partial_t`). It is instantiated at the decoupling FIFO's INPUT,
so its cone is a push-to-flop path and never sits in the bank-access path; it is a separate module so
it can migrate to the real AGU stage when one exists.

- **It emits the FOLDS, not the verdict.** Everything here costs a reduction over 32 lanes, and the
  whole cone gets one period; the final combine is a handful of AND/OR terms. Splitting them at a
  register rank leaves the push cycle carrying only the reductions -- terminating in flops the fitter
  can place against them -- and hands the cheap part to `smem_unit`'s sidecar ARM cycle (the combine
  equations are stated once under `smem_pkg` above). EVERY disagreement mask travels raw, the
  per-phase row folds `hi_dis` included: what costs a period is the 32-lane two-sided reduction per
  bit, not the OR that collapses a phase's `WORD_HI_W` bits into a uniformity flag or the AND/NOR
  over the two 4-bit shared-control masks, and neither is worth a rank of its own.

- **The family, per bit.** Writing `t(l) = bank(l) ^ l` for the XOR control a lane would need, bit
  *k* is realizable iff, over the ACTIVE lanes, every `t(l)` agrees on bit *k* (an XOR stage carries
  them all) or every `bank(l)` does (a force stage). Routable = no bit disagrees on BOTH. Each
  disagreement is a two-sided OR over the lane column -- two 32-input reductions per bit, no pairwise
  compare anywhere. **XOR is preferred where both families work** (`mode[k]` is set only where `t`
  disagrees), which is what makes a bijective mapping route with no force stages. These folds run over
  every active lane, not per phase: the controls are shared across the access's phases (one detector
  verdict per access, applied on every service cycle), so a bit disagreeing across a phase boundary is
  just as unrealizable as one disagreeing inside a phase.
- **The two directions are not symmetric.** A LOAD also needs one shared bank row PER PHASE: the read
  side drives a single row address broadcast to all banks on each service cycle, so every active lane
  of a phase must lie in the same bank row, compared over the FULL 26 bits above the bank field (the
  out-of-scratchpad bits included, so an access straddling the scratchpad's end is not mistaken for
  row-uniform) -- and a phase's row may differ freely from its neighbour's, because the next cycle
  drives the next phase's. A STORE is fast iff the mapping is all-XOR bijective WITHIN a phase (rows
  free, carried per lane by the write network) OR the load condition (routable and per-phase
  row-uniform, so colliding lanes share the one row and the merge picks the winner). Both arms are
  degree 1 per phase by construction; a force-bit mapping with per-lane rows takes the word-serial
  path whether or not its degree is 1 -- the narrowing that keeps a collision-group row compare out of
  this cone.
- **The control values are AND-ORs, not muxes.** Where a fast verdict holds the active lanes agree on
  whichever field the control comes from, so "the agreed value" is "1 iff some active lane has the
  bit set" -- one reduction per bit, no leader selection. Where the verdict does not hold the values
  are don't-care, which is what makes that legal. `shared_row` and `shared_oob` follow the same rule
  against each PHASE's own row-uniformity fold, over that phase's active lanes alone; an empty phase
  (no active lane in it) is vacuously uniform, matching the sim's per-phase fold, and the consumer
  still spends that phase's service cycle on it.
- Sim mirror: `smem_fixed_mapping_fast_path()` (`sim/src/timing/shared_memory_unit.cpp`) -- the
  single source of truth for the verdict the combine produces, which must agree bit for bit because
  the sim charges the occupancy the RTL then takes.
- **Fit:** no standalone probe -- P14 pins it transitively. The detector cone is the named timing
  suspect there: it was P13's round-4/5 residual at the predecessor 32-bank geometry, and P14 round 1
  came back with it as the dominant failing family (1,660 pairs, worst −1.416 ns, ~7.4 ns asked of the
  push cycle). The fold/verdict split is the round-2 response (slack −1.416 → −0.721 ns, the family
  gone from the violators); round 3 cleared the write-path family and left the per-phase row fold
  into `det_part_q` as the worst remaining cone at −0.749 ns, which the round-4 **row-fold split**
  above answers by moving the `WORD_HI_W` OR-reduction across the rank. P14 round 4 is the re-probe.

### `core/smem_serial_drain.sv`

One election of the word-serial drain (spec §5.7) as **two combinational halves**, with every
register -- including the one BETWEEN the halves -- owned by the consumer:

| Half | Reads | Produces |
|---|---|---|
| **GATHER** (E1) | `residual`, `lane_word`, `lane_oob` | `leader_word` (30 b), `leader_oob` |
| **SERVE** (E2) | `residual`, `lane_word`, `lw_word` (the consumer's REGISTERED `leader_word`) | `serve` |

The consumer registers `residual <= residual & ~serve` on the serve half's edge, so an access drains
in exactly its distinct-word count of ELECTIONS -- two cycles each.

- **The two halves may not share a clock period, and that is the whole reason for the split.** The
  gather half is a priority select over 32 lanes plus a 30-bit AND-OR gather; the serve half is 32
  30-bit equality compares feeding the residual update, which closes its own loop. Chained they are
  ~11 ns at the 150 MHz target (the P13b round-3 fit's worst family, `residual_q`/`pend_word_q` ->
  `residual_q` at ~10.7 ns, measured against the predecessor 32-bank geometry; the cell's own logic --
  a fold over 32 lanes and a 30-bit word -- is unaffected by the bank narrowing). `smem_unit`'s
  `lw_word_q` / `lw_oob_q`, qualified by `lw_valid_q`, are the flops in between; wiring `leader_word`
  straight into `lw_word` rebuilds the cone the split exists to break, so **the boundary is a
  contract, not an option**.
- **The election is over WORDS, not banks.** The leader is the lowest-indexed residual lane (a
  priority encode over the mask alone); its 30-bit word is selected by AND-ORing the word columns
  against the leader one-hot (30 one-bit reductions, never a 30-bit 32:1 mux); `serve` is every
  residual lane carrying that word -- the broadcast merge, free on a load because the read network
  runs in duplicate mode.
- **No separate routing outputs.** A word index's low bits ARE its bank and its row, so the consumer
  slices the REGISTERED `lw_word_q` (bank `[3:0]`, row `[12:4]`) rather than the cell producing them
  twice.
- **The duplicate-word store winner is NOT elected here.** Folding a highest-index encode on top of
  the serve half's cone does not make the period, so the consumer elects it a rank later off the
  REGISTERED serve mask (`smem_unit`'s delivery rank 2). This cell's job ends at naming the step.
- **There is deliberately no per-bank parallel service.** One distinct word per election is what
  makes the slow path the fast datapath run serially: one shared read row, one bank enabled, one
  write record routed. Serving several banks at once would need per-bank rows and per-bank selects
  back -- the structure this datapath exists without.
- **Out-of-range lanes participate** unchecked, which is what keeps the election count bit-exact
  against the sim; suppressing the access is the consumer's job, done from `leader_oob`. Inactive
  lanes are excluded by never entering `residual`.
- Sim mirror: `smem_distinct_word_count()` (`sim/src/timing/shared_memory_unit.cpp`) -- the single
  source of truth for the count; one election (both halves) is one iteration of its lowest-holder
  rule.
- **Fit:** no standalone probe -- P14 pins it transitively. The loop that must close is
  `residual_q -> lw_word_q` (gather) and `lw_word_q -> serve -> residual_q` (serve), each in its own
  cycle.

### `core/smem_unit.sv`

The SM-facing scratchpad (spec §5.7). It owns the storage (one `smem_bank_array`), the SIMT
decoupling FIFO (one `rtl/common/fifo_mlab` at 4 x 2,089 b, `EN_REPL` = 4 -- a 103-MLAB ring plus a
flopped head), the routability detector at that queue's
input with its verdict sidecar, the two `common/butterfly_net` instances that route one queued
access to the banks, the word-serial drain that serializes an access the networks cannot route in
one cycle, the two
port-grant pop gates, and the loser-holds writeback buffer. Four edges: the SIMT push, the writeback,
the tensor streamer's read port (the exact flip of `tensor_stage`'s frozen scratchpad group), and the
copy engine's write port.

- **The only unit in the tree with no `stall` port.** Spec §5.7's exemption from the global
  writeback-stall freeze (§4.7; `timing_discipline.md` rows 16 and 20) is structural here: the
  service path, the FIFO pops and the x0-drop accounting advance every cycle, freeze safety is a
  producer-side obligation on all three input edges, and the internal `fifo_mlab` is tied
  `stall = 0`. `resources/rtl_units/smem_unit.md`, Why this shape, names the hazard the exemption prevents -- a stall gate over the unit's own
  state while the FIFO commit stays ungated silently loses an entry -- so the exemption is not
  "fixed" by a later reader.
- **LANE PHASES: the datapath is BANKS wide, not LANES wide** (spec §5.7). At the 16-bank geometry a
  warp access is served in `PHASES = LANES / BANKS` = 2 consecutive service cycles, cycle *p* carrying
  lanes `[p*BANKS, (p+1)*BANKS)` at network position `l & (BANKS-1)`, LOW PHASE FIRST.
  `pop_phase_q` -- a one-hot shift register launched by the pop -- is the whole sequencer: bit *p* is
  high exactly *p*+1 cycles after a pop, and every phase-dependent select (the fast read row/enable,
  the write record's per-bank data/row/valid) is an AND-OR against it, so nothing on a bank port or a
  network input reads anything but flops. **Ordering across phases is a commitment, not an
  implementation convenience**: two lanes in different phases storing to the same word must land in
  phase order (the later phase's write overwrites), because the functional model applies a warp's
  stores in ascending lane order and a repipelining that reordered or overlapped phase landings would
  silently change the architectural result of a cross-phase duplicate store. Only `PHASES == 2` (and
  the degenerate `PHASES == 1`, where every phase term folds away) are validated shapes; the sequencer
  is written generally over `PHASES` so the degenerate build stays elaborable as a cross-check.
- **FOUR service counts: fast/slow and load/store are both schedule forks.**

  | | store | load |
  |---|---|---|
  | fast | `n = PHASES` | `n = PHASES + 1` |
  | slow | `n = 2W + 2` | `n = 2W + 3` |

  `fast` is the queued verdict's direction-selected bit and `W` the distinct-word count the drain
  realizes. The load column is one cycle longer than its store counterpart in BOTH rows because the
  read network carries a pipeline cut the write network does not pay (below); the slow row is `2W`
  rather than `W` because an election takes two cycles. At the default geometry `PHASES` is 2, so the
  four counts are 2, 3, `2W+2` and `2W+3`. The two paths still share the residual mask: a fast access
  retires one phase's slice of it per service cycle, a slow one retires the elected word's lanes at
  each serve half.
- **An election takes TWO cycles, then TWO registered delivery ranks before anything touches a
  bank.** `smem_serial_drain`'s gather and serve halves cannot share a period, so **E1** gathers the
  leader word into `lw_word_q` / `lw_oob_q` (valid flag `lw_valid_q`) and **E2** serves against that
  registered word, updates the residual and loads rank 1. E1 for the next word runs the cycle AFTER
  E2 because it reads the updated residual, so elections cost exactly two cycles each and do not
  overlap. Rank 1 (`dlv_*_q`) holds the election's result -- served lanes, elected bank (index and
  one-hot decode, both sliced/decoded from `lw_word_q`), row, range verdict, and `dlv_rem_q`, the
  residual the step leaves behind. Rank 2 (`dlv2_*_q`) holds the folds that read rank 1: the
  duplicate-word store WINNER over the served mask -- as `dlv2_wxor_q = winner ^ bank`, the winner's
  NETWORK-POSITION one-hot `dlv2_win_pos_oh_q` and its LANE-PHASE one-hot `dlv2_win_ph_oh_q` -- and
  the last-step verdict `dlv_rem_q == 0`, plus a pass-through of the rest. **Rank 2 IS the
  bank-access cycle**, so the bank cone is registers → write network → banks, the fast store's shape,
  and rank-2 cycles fall two apart, one per election. The fast path never runs an election and feeds
  the capture stage directly from its single service cycle.
- **The two issue bits are POP-REGISTERED, so no bank port or network input reads the residual
  fold.** `pend_fast_load_q` / `pend_fast_store_q` are the head verdict's direction-selected fast bit
  ANDed with the direction, latched at the pop; `just_popped_q` is a 1-bit "this is the cycle after
  a pop" qualifier. A fast load's `bank_rd_en` is then
  `{BANKS{pend_fast_load_q && fast_any_issue && !fast_rd_oob}}` and a fast store's per-lane record
  valid is `pend_fast_store_q && fast_any_issue && residual_q[l] && !lane_oob[l]` -- flops plus the
  lane's own bits, where `fast_any_issue` is `pop_phase_q != 0`. `|residual_q` survives only as the
  ELECTION sequencer.
- **The winner is a log-depth tree over ALL 32 LANES, not one phase's 16, and the shape is
  load-bearing.** A slow election is phase-agnostic -- the lanes serving one elected word may
  straddle the phase boundary -- so the winner's index is a full `LANE_W`-wide LANE index, not the
  narrower `BANK_SEL_W`-wide bank index a single-phase design would need; narrowing it would fold
  lanes 16..31 onto 0..15 and elect the wrong lane's data. A linear 32-iteration sweep over the served
  mask does not make the period; the shipped fold is `LANE_W` = 5 levels of `{any, index}` pairs each
  preferring its HIGH child, evaluated off rank 1's registered serve mask a full cycle clear of the
  election that produced it. The winner's one-hot lane is then split into its NETWORK POSITION (lane
  modulo `BANKS`) and its LANE PHASE (lane divided by `BANKS`) -- both exact because the winner is
  one-hot -- which is what lets a slow store's single presenting cycle route the winner's record into
  whichever phase's bank columns it actually lives in.
- **The schedule** (`resources/rtl_units/smem_unit.md`, Schedule), for a pop at `t`: the service window `t+1 ..
  t+n` (fast: one bank access per PHASE, at `t+1 .. t+PHASES`; slow election *k*: E1 `t+2k-1`, E2
  `t+2k`, rank 1 `t+2k+1`, rank 2 = bank access `t+2k+2`, the last at `t+2W+2`), capture one cycle
  behind each bank access, a load's routed words one cycle behind THAT, `busy_q` high across `t+1 ..
  t+n+1` (= `shared_mem_bram_latency_cycles + n`), and `wb_valid_q` first readable at `t+n+2` -- the
  cycle the sim's `current_has_result()` first reads true, derived in the note from the sim's `Reg`
  semantics rather than restated. The **1-cycle BRAM latency is structural**: the capture stage *is*
  that cycle, so a different latency needs another stage, not a parameter.
- **BOTH networks are PIPELINED.** The write instance runs at `butterfly_net`'s `INPUT_REG = 1` plus
  `PIPE_MASK = 4'b0100` -- an input rank ahead of stage 0 and one cut after stage 2 of the network's
  `NET_STAGES` = 4, so three segments (the record build: the phase mux plus the engine's 2:1 select |
  stages 0-2 | stage 3 and the fan-out route across the 16 bank columns) and a latency of 2. The
  record build owns a segment because it reads `pend_word_q` / `pend_st_q`, whose 32-lane fan-in and
  placement spread the mux ranks inherit; the three stages behind the input rank are local column
  hops by comparison. The read instance runs at `INPUT_REG = 0` + `PIPE_MASK = 4'b0010`, one cut
  after stage 1, latency 1: the routed hops from the 16 bank columns into the result slots does not
  make the period either, but its input segment starts at the bank output registers with no logic in
  it, so there is nothing for an input rank to shorten -- the write side's mirror image. The controls
  travel with their payload, so a client keeps presenting on its own service cycle and each captured
  step is routed by the bank IT elected.
  - Both latencies are DERIVED (`WNET_LAT` = `WNET_INPUT_REG + f_mask_ones(WNET_PIPE_MASK)`, and the
    read side likewise), and guarded: elaboration static-asserts `RNET_LAT == 1` (the `cap2_*_q`
    alignment rank is one rank) and `WNET_LAT == 2` (the engine client's stated landing contract and
    the store-landing shadow's width). Where the rows SIT is a timing choice; how many there are is a
    schedule commitment.
  - *Write side, unchanged schedule*: a store's records LAND on the bank ports two cycles after the
    service cycle that presented them, after the occupancy has ended. Successor ordering survives by
    construction (a successor cannot pop before `t+n+2` and its own first bank access is later
    still); the quiescence contract does not, and carries a shadow (below).
  - *Read side, +1 on every load*: the cut does NOT move the capture stage that structurally IS the
    BRAM-latency cycle. It adds an ALIGNMENT RANK behind it -- `cap2_valid_q` / `cap2_last_q` /
    `cap2_serve_q`, the same bookkeeping one cycle on, where the routed words actually arrive and
    `res_data_q` is written. `cap_bank_q` has no counterpart there: it steered the route at the
    network's INPUT and travels through the cut with its payload. That one rank is the whole of the
    load-vs-store occupancy fork, and it is the `+1` the timing model's fast-load (`PHASES + 1`)
    and slow-load (`2W + 3`) service counts carry (§5.7).
- **`store_path_quiescent_q` carries `wr_pipe_q`**, a `WNET_LAT`-deep (2) shift register set on every
  cycle SIMT store records are presented to the write network. Quiescence is a claim about the BANK
  PORTS and the occupancy stops short of them, so the predicate is `no queued entry && no draining
  store && wr_pipe_q == 0`. `busy_q` is deliberately NOT extended to cover the flight time;
  `eng_wr_port_busy_q` is likewise unchanged, the engine self-serializing by grant.
- **The verdict waits in a SIDECAR, never in the bank-access path and never in the queue record.**
  `smem_route_detect` sits on the push side; `smem_unit` registers its folds at the push edge, then on
  the ARM cycle combines the verdict, applies the entry's direction to it and writes the resulting
  `smem_route_ctrl_t` into a 4-slot bank (`sc_ctrl_q`). **The endpoint is the point**: the detector's
  32-lane disagreement folds get one period, and they now land on `det_part_q` -- `ROUTE_PARTIAL_W`
  = 84 flops plus the armed entry's `is_load` bit, placeable directly against the reductions that
  drive them -- instead of on a field of the 4 x 2,089 b queue array, whose slots are spread across
  the unit and sit behind the queue's shift muxes. The controls are then constants for the access's
  whole occupancy.
  - *The verdict combine is on the ARM cycle, and it is nearly free.* `arm_routable`,
    `arm_row_uniform`, `arm_fast_load`, `arm_fast_store` read `det_part_q` alone; the arm cycle
    carries them plus the direction select and the slot's decoded write enable. `arm_row_uniform` is
    the `PHASES x WORD_HI_W` OR-reduction of the RAW row folds -- the round-4 split, which moved that
    reduction off the detector's side of the rank at a cost of +50 record flops (34 b -> 84 b). The
    split is the P14 round-2 response to the round-1 dominant failing family (the fold cone
    terminating in the sidecar slots' `fast` bits, ~7.4 ns on the push cycle), extended in round 4 to
    the row fold that was the round-3 residual (−0.749 ns), and it spends slack the admission
    distance already contained -- **the schedule does not move**: admission stays push + 2.
  - *The entry's direction rides the det rank* (`det_is_load_q`) rather than being re-read from the
    queue: `fifo_reg` exposes its head alone and the slot being armed is not in general the head.
  - *Back-to-back pushes cannot cross.* The det rank is written on `fifo_push` and read only on the
    arm cycle, and `sc_arm_q` is `fifo_push` delayed one cycle, so the read is always exactly one
    cycle behind the write that fed it. A push at *t*+1 commits its own folds at the *t*+1 edge --
    after the *t* push's combine has been sampled into its slot -- and is combined at *t*+2 under an
    `sc_arm_slot_q` loaded with its own write pointer. One entry per arm cycle, one arm cycle per
    push.
  - *The sidecar is one FLAT PACKED VECTOR, not an unpacked array indexed by a variable, and that
    shape is load-bearing.* An unpacked array written at a variable index is exactly the
    memory-inference pattern, and Quartus takes it: at the predecessor 32-bank geometry's round 5 fit
    an unpacked `sc_ctrl_q[4]` array of 29 b routing controls was inferred into a block RAM, failing
    the `m10k == 32` assertion and defeating the sidecar's whole placement purpose -- the detector
    cone terminated at RAM data-in registers instead of placeable flops. Written as a packed vector
    with one decoded write enable per slot and an explicit read mux (slot 0 the default arm, every
    other slot one equality against the read pointer), the same 116 bits of storage stays in fabric
    flops.
  - *Mirror pointers, not a shift.* `sc_wr_ptr_q` advances on every push and `sc_rd_ptr_q` on every
    pop; `head_ctrl` is `sc_ctrl_q[sc_rd_ptr_q]`. The invariant is `fifo_mlab`'s: the queue is
    strictly in-order and a pop never moves its write side, so the *k*-th push and the *k*-th pop
    name the same slot on both sides and the mirrors cannot drift (`fifo_pushes_q`'s low bits are
    `sc_wr_ptr_q`, available as a cross-check). An elaboration guard holds `FIFO_DEPTH` to a power
    of two, which is what makes a free-running counter a mirror.
  - *The ready gate costs the schedule's one push-relative cycle.* `sc_ready_q[s]` is set by the arm
    cycle's slot write itself (same edge, same enable) and cleared by the pop that consumes the slot,
    and `fifo_pop` gains `&& sc_ready_q[sc_rd_ptr_q]`. So **a head is poppable at push + 2, never at
    push + 1** -- unchanged by the detector split, which reuses that cycle rather than adding one; the
    FIFO-admission `+1`, which the timing model charges the same way (an entry pushed at `p` is
    poppable at `p + 2`). Everything downstream of the pop is unchanged. Quiescence needs no sidecar
    term: `fifo_mlab` registers head validity at the push edge, one cycle ahead of the ready bit, so
    a staged entry is already covered by the conservative queue term.
- **`res_data_q`'s enables read only registers.** The 1,024-register result bank (32 lanes x 32 b,
  unaffected by the bank narrowing) is cleared on `just_popped_q` rather than on `fifo_pop`, keeping
  the pop cone's fan-in (grant gate, sidecar ready bit, busy predicate) off 1,024 register enables.
  Landing the clear a cycle late is safe at both ends: the earliest capture write is `t+3` (a fast
  load's `cap2` rank), and the previous access's result left through `wb_data_q` at its take,
  strictly before the pop that follows it.
- **The queue's storage is a LUTRAM ring, and its head-capture cone is REPLICATED eight ways**
  (`FIFO_EN_REPL` = 8, passed to `fifo_mlab`'s `EN_REPL`). The four entries live in one
  `prim_ram_mlab` of 103 memory LABs (⌈2089/20⌉ = 105 by geometry; synthesis trims the 64 never-read
  sub-word address bits to a 2,025-bit ring -- fit-confirmed 2026-08-27) at `FIFO_DEPTH` = 4 of each
  block's 32 rows, and only the head stands in flops. The ring is read at the slot behind the head
  (a register, `rd_nxt_q`) every cycle; the head loads from it on a pop at occupancy >= 2, from
  `push_data` when the push becomes the head, and holds otherwise, so the pop reaches only the
  head's enable. Same problem class as the clause above, inside the FIFO rather than around it: the
  head register is `FIFO_ENTRY_W` = 2,089 b and two nets steer every bit of it -- the capture enable
  and the push-versus-ring arm select -- the routing-tail shape P14 round 3 reported at
  −0.59..−0.51 ns with essentially no logic depth in it. Eight bands cut both to ~261 bits of load
  each, every band's cone off three registered occupancy predicates of its own (`eq0/eq1/ge2_x_q`,
  held apart by `dont_merge` + `dont_touch`); `EN_REPL` is a parameter, so a re-probe can move it.
  The replication is functionally invisible (`fifo_mlab` § `EN_REPL`), so `tb_smem_unit` and the
  FIFO's own TB/SVA collateral are unchanged by it.
- **The read side is one shared row plus enables.** A fast load reads THE PENDING PHASE's verdict row
  on every bank and un-permutes through the read network with the access's own controls (which
  deliver `bank(l)`'s word to lane *l*), so consecutive phases may name different rows; a slow load
  enables delivery rank 2's registered elected bank alone and runs the network in **duplicate** mode
  from the capture stage's `cap_bank_q` (one further behind, matching the read data), broadcasting
  that bank's word to all 32 lanes -- the free merge that retires every same-word lane at once,
  whichever phase it sits in. An out-of-range word enables nothing and the lane's slot is forced to
  zero; each access clears all 32 slots (on `just_popped_q`, above), so an inactive lane reads zero,
  which is what the functional model puts in `trace.results`.
- **The write side is one record per NETWORK POSITION**, built from whichever phase's lanes are
  presenting: `{valid, row, data}`, with `valid` clearing an inactive, unserved or out-of-range lane --
  that clearing IS the store drop, and no separate suppression exists. A fast store uses the access's
  own controls, so rows differ per lane and each bank takes its record's row; a slow store runs
  all-XOR in delivery rank 2 with the registered `value = winner ^ elected bank`, the `s = l ^ b`
  routing that lands the winning lane's record on the elected bank (exact at position width because
  `((w & (BANKS-1)) ^ bank) == ((w ^ bank) & (BANKS-1))`). On the slow path **only the WINNER's
  record is presented valid** (`dlv2_win_pos_oh_q`, gated to the winner's own phase by
  `dlv2_win_ph_oh_q`'s phase mux ahead of the network's first cut): all-XOR is a permutation, so every
  served lane would otherwise reach some bank with a live record. Presenting the winner alone makes
  the delivered valid bit the whole per-bank write enable for every client and every path -- which
  keeps a bank-column-spanning narrowing term off the bank write-enable path, and is what lets the
  network be pipelined at all (such a term would have to be delayed to match the pipe).
- **The duplicate-word `SHST` winner WITHIN one phase is the network's.** Every lane merged onto a
  bank in the same phase shares the elected word, so they all address one location and only their
  data differs: the functional model applies a warp's stores in ASCENDING lane order, so the last
  write standing is the highest-indexed merged lane's. `butterfly_net`'s merge stages pick their HI
  source and run low position bit first, which delivers exactly that lane -- no separate election, no
  32:1 data mux. See that module's invariant list. A CROSS-phase duplicate is outside the network
  entirely -- the two lanes are presented on different cycles and both write, so the winner is the
  phase order's (see LANE PHASES above).
- **Two networks, one direction each**, rather than one shared bidirectional network: the payloads
  differ in width (32 b vs 42 b) and in merge semantics (the write side collapses duplicates and
  picks a winner, the read side duplicates one word onto many lanes). Only one is live for a SIMT
  access -- `pend_is_load_q` is fixed for its whole occupancy. Four elaboration-time guards (the
  missing-module static-assert idiom, as in `tensor_smem_cluster`) hold the shape's assumptions now
  that `LANES != BANKS`: `LANES` must be a multiple of `BANKS` (the phase partition), `BANKS` a power
  of two (the network width), the read network exactly one pipeline cut (the alignment-rank
  bookkeeping is written for one), and `FIFO_DEPTH` a power of two (the sidecar mirror pointers).
- **`ENG_WRITE_CLIENT` (default 1) selects the copy engine's write path.** At 1 the engine is a
  CLIENT of the write network: it presents per-source-slot records and its own controls, which enter
  through a 2:1 input mux, and every bank write in the unit is then a delivered record -- one
  delivery structure for fast, slow and engine writes alike. At 0 it drives the bank write ports
  directly through the existing 2:1 port mux and the network stays SIMT-only. BOTH port groups are
  declared whatever the parameter says; the unused one carries an `UNUSEDSIGNAL` waiver naming the
  parameter. Exclusivity with a draining `SHST` is the grant protocol's either way -- an input
  contract, not an arbiter.
- **Ownership is held by the requesters, not here.** The unit exposes the two committed port-busy
  predicates (`strm_port_busy_q` = an in-flight load *including a drained result still held for the
  arbiter*; `eng_wr_port_busy_q` = a store mid-service) and consumes each requester's committed grant
  ORed with its COMBINATIONAL acquire wire, which is what closes the one-cycle acquisition race. Both
  bank port muxes are 2:1 selects on the external enable -- their two sources are exclusive **by
  protocol**, an SVA obligation rather than priority logic.
- **The engine's write enable is not re-gated on `eng_owned_q`.** The engine writes only under its
  committed grant (spec §5.7) and its edge arrives already gated; re-gating would add a term to the
  write-enable path without changing any legal behavior, so the requirement is an input contract, not
  logic.
- **`completions_q`** is the §4.3 SHLD reserved-writeback gate's other input: a free-running WRAPPING
  count of COMPLETED SIMT shared-memory operations, one per op, incremented on exactly the two
  conditions that free `busy_q` -- `drain_done && !wb_expected` (a finished SHST, or an x0-destined
  SHLD's drop) and `wb_valid_q && wb_take` (a consumed load writeback). Those are the same three
  events, at the same points, that the sim's `SharedMemoryUnit::completions_total_` counts, so
  `(issued_total - completions_q)` is the shared path's in-flight population on both sides; the RTL
  consumer subtracts modularly. The arms are mutually exclusive (a take is strictly later than its own
  access's drain, and one access occupies the unit), so the counter never owes two in a cycle. Width
  is one bit above the FIFO's occupancy width. No RTL consumer yet.
- **`store_path_quiescent_q`** is the §5.7 BARRIER-release visibility obligation the sim cannot model
  (its functional model applies stores at issue). Deliberately conservative -- any queued entry counts
  as not-quiescent, because the in-order FIFO can hide stores behind a blocked load head -- and it
  spans the write network's flight time through `wr_pipe_q`. The AND into the barrier release belongs
  to the future scheduler.
- Sim mirror: `SharedMemoryUnit` (`sim/.../timing/shared_memory_unit.{h,cpp}`) plus the cross-stage
  `shared_mem_fifo_` it pops -- `timing_discipline.md` rows 20, 21(a) and 25.
- **Ladder: L0 + SMOKE ONLY.** The datapath is a prototype pending its fit result, so `tb/smem_unit/`
  carries one vector per path -- a fast row load, a fast bijective two-row store, a force-bit
  multi-row slow store, a slow broadcast load, an x0 drop, a routed engine client write, and a
  cross-phase duplicate store (the higher lane phase's write overwrites, the LANE PHASES ordering
  commitment above) -- the schedule, and the FIFO-admission distance (a directed check that the pop
  fires at push + 2 and not at push + 1, plus back-to-back pushes of opposite verdicts each popping
  with their own sidecar slot's controls); the adversarial rungs -- SVA, mutation gates, lockstep,
  SIMT-face replay -- are rebuilt against the fit-confirmed shape. Logged in `UNTESTED.md`.
- **Fit:** P11 (`synth_probe_smem` -- `rtl-smem`) **FAILED** on the single-cycle-scatter predecessor
  datapath: the full-width form measured 42,701 / 41,910 ALM (102%) and the relation-matrix redesign
  placed at 27.1 K ALM (65%) but was UNROUTABLE. The storage was free in both (32 M10K, 0 DSP, rule 2
  held). Its successor -- the 32-bank fixed-mapping datapath this section described before the
  narrowing -- ran P13a (`ENG_WRITE_CLIENT = 0`) / P13b (`= 1`) through five rounds: every round from
  round 2 on placed and routed cleanly and `m10k == 32` held, but round 5 (the campaign endpoint, run
  2026-08-02) landed 33 M10K -- the unpacked verdict sidecar inferred into block RAM, the finding
  behind the flat-packed-vector sidecar shape now shipped (above) -- at 11,888 ALM / 17,755 regs / 0
  DSP / **−1.114 ns**. **P13 is RETIRED**: the geometry it measured is superseded by the 16-bank
  phased scratchpad this module now implements. **P14a / P14b** (`rtl-smem-n16{a,b}`, one run per
  `ENG_WRITE_CLIENT` value, the same GO/NO-GO structure) ran four harvested rounds on 2026-08-02 and
  **GATE CLOSED at a user-set −1.2 ns slack floor under the 150 MHz overconstraint** (~127 MHz
  achieved; round 4: **8,936 ALM (−24.8% vs the 32-bank endpoint) / 16,037 regs / 32 M10K exact /
  0 DSP, slack −1.137** -- every targeted logic cone cleared, the residual in the fitter's
  placement-noise band; 150 MHz closure re-opens at full-SM integration per the two-tier policy).
  The decoupling FIFO's move onto the LUTRAM ring was re-fit 2026-08-27 (job `rtl-smem-n16b-area1`,
  `--parallel=1`, same-tree baseline 8,847 ALM / −1.933): **7,481 ALM / 10,042 regs / 32 M10K / 103 MLAB
  / 0 DSP, slack −1.315** -- the entity 3,580 → 2,076 inside the pre-registered bracket, the baseline's
  `entry_q` family gone, the floor still missed on the untouched E1 gather (`lw_word_q`); adopted on the
  area census, the floor call the user's (`smem/expected.json`, `UNTESTED.md`). See
  `fpga_resource_budget.md` for the resource ledger, `rtl/synth/probes/README.md` for the
  round-by-round record, and `project_status.md` § RTL Bring-Up for the P13 campaign's closing
  verdict.

### `core/smem_front.sv`

The **shared-memory front end** (spec §2.4/§5.1/§5.7): the adapter between `lsu_cluster`'s SHARED
push face (`lsu_agen`'s second push face — a beat/meta record pair) and `smem_unit`'s SIMT queue
push face (one whole `smem_pkg::smem_fifo_entry_t`). The two record shapes differ, so §2.4's
routing of SHLD/SHST off the shared AGU into the scratchpad's own queue needs a node, not a wire.
Sim mirror: `LdStUnit`'s shared-path push (`sim/src/timing/ldst_unit.cpp`'s `target_is_shared`
selection into `TimingModel`'s `shared_mem_fifo_`), whose boundary is **entry-granular** — one whole
`AddrGenFIFOEntry` on one cycle, with no beat structure at all. No storage wrapper: 0 M10K / 0 MLAB
/ 0 DSP; its state is the `BEATS-1`-deep beat shift chain and two gate bits.

**Why the meta cycle is the push cycle, and why that costs nothing.** `lsu_agen` presents the META
record on the SAME CYCLE as the entry's FINAL beat push, precisely so a visible meta implies its
beats are already queued (spec §5.1's RTL note). On that cycle every beat is therefore either
already captured here or standing live on `s_beat_data_q`, so the whole entry is available
combinationally and pushing it then reproduces the sim's observable cycle exactly.

| Contract point | Value |
|---|---|
| AGU push face in | `s_beat_push_q`/`s_beat_data_q`/`s_meta_push_q`/`s_meta_data_q`, REGISTERED forward, GUARANTEED-ACCEPT — `lsu_cluster`'s `s_*` group pin for pin |
| Beat accumulation | A chain of `BEATS-1` `pipe_delay #(DEPTH 1)` stages (the `rtl/common/` reuse rule) clocked by `s_beat_push_q`, so intervening GLOBAL-path beats on the AGU's other face never disturb it. Tap `i` is the record pushed `i+1` pushes ago; lane group `b` reads tap `BEATS-2-b`, and group `BEATS-1` reads the LIVE face |
| Meta unpack | `{warp, lsu_pkg::agen_meta_t}`, the `lsu_agen` record: mask [31:0], signed [32], size [34:33], is_store [35], dest [40:36], warp [43:41]. **`is_load` is the INVERSE of the meta's `is_store`**; size and signedness are DROPPED — §2.4's scratchpad pair is word-only and the entry type has no field for them |
| Queue push face out | `fifo_push` = `s_meta_push_q`, plus `fifo_entry` packed in `smem_fifo_entry_t`'s declaration order. Pushing while the queue is full is ILLEGAL — the entry gate below plus §4.3's issue-side occupancy gate are what make it impossible |
| Entry gate out | `s_entry_free_q`, REGISTERED occupancy, read ONCE per operation before a walk starts. It is **not** `!fifo_full_q`: `lsu_addr_fifo`'s rule applies — an entry must be counted from its FIRST BEAT PUSH, because the AGU accepts its next operation on the same cycle its previous meta lands while `smem_unit`'s occupancy only grows at the meta. Effective occupancy = `fifo_size_q` + this cycle's meta push + the entry in assembly, registered from that next-cycle value. A concurrent POP is not visible, so the gate is CONSERVATIVE by at most one cycle in the full corner (the AGU parks in WAIT and re-reads) — it can defer a walk, never lose one, and sits inside `lsu_agen`'s already-registered A1 divergence |
| Freeze | **None.** No `wb_stall_q` pin and no dedup obligation: the input is `lsu_cluster`'s push face, which `lsu_dispatch` has already deduplicated against §4.7's freeze; `lsu_cluster` has no freeze port and `smem_unit` is structurally stall-exempt (§4.7's exemption bullet) |

### `core/tensor_smem_cluster.sv`

The tensor cluster wired to the real scratchpad: one `tensor_core_cluster`, one `smem_unit`, the six
scratchpad-side streamer signals closed between them, and every other edge of both units re-exported
unchanged and unrenamed. **The node contains no logic at all** -- not a mux, not a register -- only
the elaboration-time geometry guard, which produces no hardware. It is the first integration DUT in
the tree's cluster ladder.

- **What the composition pins** (the header's closed-edge table): spec §5.7 / `timing_discipline.md`
  row 21(a). `smem_rd_en`/`smem_rd_addr` ->
  `strm_rd_en`/`strm_rd_addr`, `strm_rd_data_q` -> `smem_rd_data_q`, `smem_owned_q` ->
  `strm_owned_q`, `strm_port_busy_q` -> `smem_port_busy_q`, `smem_acquire` -> `strm_acquire`.
  Because the requester holds the grant and the scratchpad holds only the busy predicate, the pairing
  is complete: what was an SVA assumption on each side is now a wire. The header also argues that **no
  combinational loop crosses the pair** -- both backward signals are zero-logic functions of
  `smem_unit`'s committed registers.
- **`smem_req` has no consumer** and is re-exported as a cluster output. §5.7's protocol is
  grant-and-busy, so the scratchpad never sees the request level; it is carried out because it is the
  observable the grant-window properties are written on.
- **The elaboration-time geometry guard.** `SIZE_WORDS`/`ADDR_W`/`BANKS` are restated in both
  `tensor_pkg` and `smem_pkg` (the package layer is a forest -- see `core/smem_pkg.sv`), and this is
  the first module that legally sees both, so it is where the promised equality is checked
  mechanically. Same **deliberately-undeclared-module** idiom as `tensor_stage`'s read-out window
  guard, for the same empirical reasons: the guard name is the tool diagnostic
  (`tensor_smem_cluster_scratchpad_geometry_differs_between_packages`), Verilator `MODMISSING` /
  Quartus 12006. Inert under the yosys parse smoke, which does not resolve instances.
- **Freeze asymmetry.** `stall` -- REGISTERED backward, the arbiter's registered stall, high on the
  frozen cycle itself, a `TC_STALL_REPL`-wide replica vector this node re-declares (with its
  elaboration guard) and passes through to `tensor_core_cluster` untouched -- reaches only the tensor
  half; `smem_unit` is structurally exempt
  (spec §4.7) and the node does not synthesize a freeze for it. Safety on the streamer edge is the
  producer's obligation and is already met -- `tensor_stage` gates `smem_rd_en`/`smem_acquire` on
  `!stall`, and `smem_bank_array` holds its registered read data with the enable low.
- **TB-driven edges** (the header's port groups): the SIMT push, the writeback take,
  the engine write, plus the two scheduler-facing observables `completions_q` and
  `store_path_quiescent_q`. `smem_unit`'s input contracts carry up unguarded;
  the streamer's two clauses of that list are *discharged* here rather than assumed.
- **The engine edge is the write-network CLIENT shape** (`eng_cl_en` / `eng_cl_rec` /
  `eng_cl_mode` / `eng_cl_value`): the node instantiates `smem_unit` with `ENG_WRITE_CLIENT = 1` and
  re-exports that group, tying the dedicated group off. `eng_owned_q` / `eng_acquire` /
  `eng_wr_port_busy_q` are unchanged.
- Sim mirror: `TensorUnit` + `FunctionalTensorMemory` + `SharedMemoryUnit` and the cross-stage
  `shared_mem_fifo_`.
- **Ladder:** L0 (`rtl_lint_tensor_smem_cluster`, `rtl_yosys_smoke_tensor_smem_cluster`), L1
  (`tb/tensor_smem_cluster/`, both X modes) and L2 (`tb/replay/replay_tensor_smem_cluster.cpp` over
  all three captures, with both mutation gates) are green. **No L3 for the composition** -- the two
  halves each have their own lockstep against the sim object that mirrors them, and a composed
  lockstep would need a fixture wiring `TensorUnit` to `SharedMemoryUnit` on the sim side.
- **Fit:** P12 (`synth_probe_tensor_smem_cluster` -- `rtl-tensor-smem-cluster`) -- **HARVESTED
  2026-08-02 at the 16-bank geometry: composition resources PASS after one re-pin -- 85 M10K / 112
  DSP exact** (the 128×48 command queue packs into one block in composition, a packing finding with
  ports unchanged; the equality re-pinned 86 → 85), **23,226 ALM (762 less than the two halves
  standalone) / 51,556 regs, fitter Successful; timing informational per the P10 integration
  deferral.** It is the first fit in which the §5.7 streamer edge is a real cross-module route
  rather than a top-level pin on both halves.

### `core/l1_bank_array.sv`

The L1 data cache's storage (spec §5.3): `LINE_WORDS` byte-enabled simple-dual-port banks,
`LINES` x `WORD_W` each -- 32 banks x 256 rows x 32 b at the default geometry, 32 KB -- one
`prim_ram_sdp_be` wrapper per **line word**. Pure structure: no logic, no state of its own, no
reset, so contract rule 2's storage sits in one auditable spot. The peer of `smem_bank_array` for
the cache, and written to the same conventions (flat vector ports, address-agnostic, `rd_en` /
`wr_en` as COMBINATIONAL forward address-port wires, `rd_line_q` REGISTERED forward).

- **The slicing is by WORD, not by line.** A 128-byte line occupies row `r` of EVERY bank, so one
  row index names a whole line, a read presents all 1,024 bits in one cycle, and a write can touch
  any subset of the line's bytes through the per-bank `wben` inputs. That is what makes the
  store-side compose land IN the array instead of through a fabric read-modify-write merge. §5.2
  leaves a byte named by two or more active lanes of one store UNDEFINED unless every colliding
  lane writes the same value, so the compose above resolves no lane ordering -- it is a flat
  per-byte AND-OR, and this array simply stores its products under their enables.
- **`OUTPUT_REG` is pinned to 1**, a **two-cycle read**, and the parent's beat schedule is built
  around it: the array read is issued on the grant cycle, the select stage takes the next, and the
  fabric's first beat is the one after -- exactly when the output register presents the line. The
  block's own register is therefore free in schedule terms, and it is what keeps the gather cone
  launching from inside the M10K rather than paying a flow-through read's Tco plus the adverse
  block->fabric clock skew, which is what P18 round 1 measured as the unit's worst path family.
  Both settings are fit-confirmed at this geometry -- P16 round 2 at `OUTPUT_REG = 1`, P18 round 1
  at `OUTPUT_REG = 0` (the round that resolved the wrapper's AMBIGUITY 2) -- so the choice is a
  schedule and timing decision that costs no blocks either way.
- **SAME-ROW read-during-write is UNDEFINED**, inherited verbatim from the wrapper (`DONT_CARE`);
  different rows are unconditionally defined, the two ports being independent. The parent makes the
  undefined case *unreachable* -- see `l1_data_array`'s port serialization below.
- **Power-up** contents and `rd_line_q` are all-zero (wrapper artifact 4), which is why the module
  has no `rst_n` and why its two Verilator X modes agree. Line *validity* is a tag-array property,
  never a data-array one.

### `core/l1_data_array.sv`

The L1 data cache's array and its shared, beat-serialized lane<->line port (spec §5.2.1 *Write
port*, §5.3 *Read hit* / *Write hit*, §5.3.1 *Port model*, §5.2's per-byte store rule).
Instantiated by `l1_cluster` and paced by `lsu_l1`; instantiates `l1_bank_array` and nothing else.
Arbitration lives above it -- here there is one command port, one operation in flight, and a
combinational `cmd_stall` that says whether the next one can start.

One resource carries the storage AND every crossing between a warp's 32 lanes and a 128-byte line,
as three operations on one command port:

| Op | What it does |
|---|---|
| `GATHER` | reads the resident line at grant, extracts each active lane's sized, sign/zero-extended word over the beat run (hit extraction, secondary-load drain) |
| `SCATTER` | merges each beat's lanes into one {word data, byte enable} pair per bank and writes them straight into the array -- no read-modify-write, no line register. Under the command-port flag `cmd_compose_only_q` the merge still runs but the **array write is suppressed**: that is §5.3's write-around store miss, whose line is not resident |
| `FILL` | installs a fetched line a QUARTER AT A TIME from `l1_fill_skid`'s head -- one array write per beat, in the same `G+3 .. G+N+2` window a scatter writes, under that beat's quarter-line byte enables -- and **extracts nothing**. Its presence pattern is the IDENTITY regardless of the command's mask, so an install is always exactly `BEATS` beats and `BEATS` skid pops. The lanes waiting on the line are served afterwards by an ordinary `GATHER` of the installed row (§5.3.1's drain replay), which is why a fill is "a store whose data comes from memory" |

| Contract point | Value |
|---|---|
| Walk / occupancy | the §5.3 **banked phased walk** (`BANKED = 1`, the default and the architecture). The line is four 32-byte QUARTERS, a beat reaches ONE of them, and the warp's lanes are partitioned into `BEATS` fixed PHASES of `BEAT_LANES`. The walk visits phases in ASCENDING order and, within a phase, serves one beat per quarter that phase's ACTIVE lanes touch in ASCENDING quarter order; an empty or single-quarter phase still costs exactly one beat (no early exit). Occupancy is `N = SUM_p max(1, quarters phase p touches)`, **`N in [4, 16]`** with the floor at 4 -- a one-lane drain costs the floor, 16 is the dense quarter-straddling worst case. The ORDER IS NORMATIVE, not an implementation choice: it fixes which beat's product a §5.2-undefined byte ends up holding, on the array and on the external face alike. Occupancy matches the timing model beat for beat -- `l1_fixed_phase_beat_count` (`sim/src/timing/coalescing_unit.cpp`) computes the same `N` from the same lane mask and the same `off[6:5]` quarter bits |
| Beat -> lane map | a beat serves exactly (its phase's lanes) AND (active) AND (in the quarter it serves) -- the **serve mask**. Phase `p` is the hardwired lane slice `p*BEAT_LANES .. +BEAT_LANES-1` and is never repacked with another phase's, which is what keeps the port a fixed 8-lane select against one quarter rather than a warp-wide crossbar |
| `BANKED = 0` | the unconditional whole-line port: the presence matrix folds to the IDENTITY for every operation, so `N == BEATS` unconditionally and both datapath cones widen back to the whole line. This is the sim's `l1_banked_line_port = false` regression anchor and the A/B baseline the banked charge is measured against; it is also the only legal setting at any geometry but the quarter shape (`BEATS == 4`, `BEAT_LANES == 8`, `LINE_WORDS == 32`), which an elaboration guard enforces. The **sequencer is single-source** across both settings -- only the gather's line source and the merge's line placement are generate-split |
| Walk state | the presence matrix, formed combinationally from the PRESENTED command (mask-qualified, so an inactive lane's don't-care offset can neither cost a beat nor propagate X) and registered at the grant edge, OUTSIDE the `cmd_stall` cone; `pres_q[BEATS]` holds it, `rem_q[QUARTERS]` the live phase's unserved quarters (row 0 bypasses straight into `rem_q` at grant), and `sel_ph_oh_q[BEATS]` the PHASE one-hot, which owns the select mux's `BEATS`:1 steer. Per beat, all from registered bits: `sel_q_oh = rem_q & (~rem_q + 1)` (lowest remaining quarter, `'0` on an empty phase), `sel_qsel` its encode with a defined `2'd0` default (the X policy, since an empty beat drives the gather's quarter select anyway), `rem_next = rem_q & ~sel_q_oh`, `phase_done = (rem_next == '0)`, `sel_last = sel_ph_oh_q[BEATS-1] && phase_done`. `pres_q` / `rem_q` are no-reset, qualified by `sel_valid_q`; the three phase one-hots are reset flops |
| Beat pipeline | **four stages**, writing `G` for the grant cycle: ARRAY READ (issued at `G`, standing on `rd_line_q` at `G+2` -- the bank's internal read register plus the block's output register), SELECT (`G+1 .. G+N`, a `BEATS`:1 mux over the operand record landing in the narrow beat-group rank; a phase spanning `k` quarters holds the mux on its own group for `k` consecutive cycles, and what changes beat to beat is the served quarter and the serve mask -- `BEAT_LANES` two-bit equalities against the already-muxed phase slice), FABRIC-A (`G+2 .. G+N+1`, the PER-LANE work of both directions -- one shared 4:1 QUARTER SELECT of the held line, the shared 3-to-8 word-within-quarter decode, the one-hot AND-OR extraction over that 256-bit slice, and the store side's byte placement and byte-enable generation; **nothing here touches the array**), FABRIC-B (`G+3 .. G+N+2`, the PER-LINE work of both directions -- the per-lane byte rotate and size/sign extend off the mid-rank into the wb beat rank, and the 32-byte 8-way per-byte AND-OR merge off the compose rank, replicated across the line and enabled into the served quarter, into the banks' write port). SELECT runs one beat AHEAD of FABRIC-A, and the array's two read stages are what pay for beat 0's select -- the line is not available until `G+2` in any case, so **every** beat comes through the mux and there is no beat-0 special case. The fabric is cut ONCE PER DIRECTION, each time where that direction's width collapses: the gather cut after the AND-OR (a lane is one word plus two byte-select bits, not a quarter's worth of candidate words -- the **mid-rank**), the store cut after the per-lane decode products (a lane is its own word one-hot, placed word and byte enables, before the merge fans eight lanes across the quarter -- the **compose rank**). Both cuts land on the same stage, so FABRIC-B is not a gather-only stage |
| Grant | `cmd_stall` (COMBINATIONAL backward) is low when idle **or** from the retiring operation's LAST SELECT CYCLE, which is its **penultimate** FABRIC-A beat (`G+N`) -- the select stage, not the fabric, is what paces the port. Back-to-back operations therefore sustain one per the retiring operation's OWN `N` cycles with no bubble, the successor's array read overlapping the retiring operation's last two FABRIC-A beats. `cmd_stall` is `(sel_valid_q && !sel_last) || cmd_port_conflict`, with `sel_last` = "last phase AND no quarter remaining". FABRIC-B holds no resource the grant rule arbitrates, so adding it moved the port's LATENCY and not its cadence. One exception: the write turnaround below |
| Result | TWO faces. The CONTROL face: `out_valid_q` pulses `N + 3` cycles after the grant cycle, **uniformly for all three operations** -- a writer's completion pulse rides the same schedule even though its last array write landed one cycle earlier, at `G+N+2` -- carrying `out_op_q` / `out_mask_q` / `out_tag_q` (the operation's full lane mask and tag off the mid-rank's metadata). The DATA face: a GATHER's extraction leaves as the **wb beat rank** (`wbb_*_q`, ~286 b: valid, 256 b of the beat's eight shaped lanes, the 8-b serve mask, the phase one-hot, `last`, and the 16-b tag on EVERY beat), one record per beat at `G+4 .. G+N+3` -- the tap-rank idiom on the gather side. `wbb_valid_q` is **gather-qualified at the source** (registered from `md_valid_q && GATHER`), so scatter and fill beats publish nothing; an empty beat publishes with a clear serve mask. The LAST beat presents on the same cycle as `out_valid_q`, so a consumer writing per beat lands its final write on the same edge the old monolithic write landed -- the reshape is latency-neutral by construction, and the four composed pins (21/28/56/28) hold verbatim |
| Compose tap | `tap_valid_q` / `tap_data_q` (`LINE_BITS`) / `tap_be_q` (`LINE_BYTES`) / `tap_last_q`, REGISTERED forward: one beat per SCATTER beat at `G+4 .. G+N+3`, carrying exactly what the bank write port takes. It fires for BOTH scatter variants -- a store hit taps and writes the array, a write-around miss taps only -- so it is the §5.3.2 write-through record's source and a store costs ONE port grant, not two. The beats of one operation are contiguous and the last lands on the same cycle as `out_valid_q` (an overlapping successor's first tap is `G+N+4`), so the consumer needs no per-beat tag. `tap_last_q` is the run's end marker -- registered off the walk's own last-beat rider (`cp_store_q && md_last_q`), so it is **coincident with** the final `tap_valid_q` pulse and clear on every other cycle, non-final tap beats included. It is what lets ONE consumer serve every `N in [4, 16]` with no schedule of its own. The tap's SHAPE stays line-wide although the merge is a quarter wide: the data outside the served quarter is a replicated copy and is meaningless, the enables outside it are always clear, and an EMPTY phase's beat still taps with every enable clear. Narrowing the port to {quarter, quarter select} is a deferred follow-on |
| Fill beat in | `fill_beat_data_q` (`BEAT_LANES * WORD_W` = one quarter line), REGISTERED forward from `l1_fill_skid`'s show-ahead head, with `fill_beat_taken` (COMBINATIONAL backward) as its per-beat pop -- asserted on exactly the `BEATS` compose cycles the install writes, always four, because a fill's presence is the identity regardless of `cmd_mask_q` (a mask-derived pattern would be empty and break the skid's pop contract). The beat is replicated across the line and the byte enables of the quarter that beat owns select which copy lands, so the skid's registers reach the write port's DATA through **wires alone** and the only per-beat decode a fill pays for is `fill_be`, a `QUARTER_BYTES`-wide enable steered by the SERVED-QUARTER one-hot `md_q_oh_q` -- which under identity presence is phase `p` serving quarter `p`. There is no beat-select mux on the fill's data. What the two writers DO share is the port itself: `wr_data` is a **LINE-WIDE 2:1** between the replicated fill beat and the replicated store merge, `wr_be` the same 2:1 between `fill_be` and `st_be`, both selected by `cp_fill_q`. That mux is charged to the write port rather than to either writer; collapsing it (a second array write port for fills, or fill data routed through the merge's OR) is a named out-of-scope datapath change. Input contract: a FILL is presented only when the skid head is the line's FIRST beat and the whole line is staged (§5.3.4's receipt), so the run cannot underrun and nothing re-checks the head's id |
| Early-regrant staging | each stage reads only the rank IMMEDIATELY behind it, because the overlapping grant reloads the operand record AND the walk state one cycle before the retiring operation's final FABRIC-A beat, and the beat-group rank one cycle before its final FABRIC-B beat. So: the operation controls, the write ROW and the result metadata copy from the record into the beat-group rank on every select cycle, alongside the walk's per-beat products (`bg_qsel_q` the served quarter, `bg_srv_q` the serve mask -- which REPLACES the raw active bits, nothing downstream wanting "active but not served" -- and `bg_last_q` the run's last-beat marker, which the fixed walk could derive from the phase one-hot and this one cannot); and everything FABRIC-B reads travels one stage further -- the extracted words, byte selects, shaping controls, phase one-hot, serve mask, last-beat marker **and the result metadata** into the mid-rank, and the per-lane compose products, SERVED bits, the write row **and the served-quarter one-hot** into the compose rank -- since at `G+N+2` the beat-group rank already carries the successor's beat 0, so publishing `out_mask_q`/`out_tag_q`/`out_op_q` from it would publish the successor's metadata and driving `wr_row` from `bg_row_q` would land the retiring store's last beat in the successor's row. A FILL's payload stages nowhere at all -- it is read off the skid head in the cycle it is written and popped the same cycle. The array's read output needs nothing -- the successor's read lands at `G+N+2`, the first cycle the retiring operation no longer needs it |
| Collision rule (store) | per **BYTE**, §5.2 leaves the value **UNDEFINED** when two or more active lanes of one store name that byte -- unless every colliding lane writes the same value, in which case that value is stored. There is no winner to elect, so the merge is a flat AND-OR (each byte of the served quarter = OR of the placed bytes of the lanes that hit it) and the carve-out holds structurally, an OR of equal values being that value. The ENABLE side was always order-free and is unchanged: a byte is enabled if ANY hitting lane named it, so a colliding byte IS written and only its value is undefined. **Across beats** nothing merges either: beats run in ascending PHASE order and, within a phase, ascending QUARTER order (§5.3's normative walk), each its own array write, so a later beat's enable overwrites an earlier one's in the M10K -- equal-value colliders land their value whichever beat wrote last, differing-value colliders leave an undefined byte for which the overwrite is one legal outcome. Two beats can collide only ACROSS phases: within one phase each byte belongs to exactly one quarter and that quarter is served exactly once. Lanes naming **different** bytes are not a collision and all land exactly, which is why resolution is per byte and not per word. The functional model's ascending-lane order is one legal outcome, not the contract |

- **Port serialization: how the two array ports share a cycle.** `prim_ram_sdp_be`'s mixed-port RDW
  is `DONT_CARE` only for the SAME row; different rows are unconditionally defined, and this unit
  spends that fact rather than forbidding the coincidence. The array is read only on a grant cycle
  (`rd_en = grant && reads`) and written only on a WRITER's COMPOSE-stage cycles (`G+3 ..
  G+N+2`, one write per beat, one cycle behind the FABRIC-A beat of the same beat number) --
  **both writers share that one window**, a SCATTER writing its merge products and a FILL writing
  the skid's head beat, which is why the port carries at most one write per cycle by construction
  (the compose stage holds one operation's beat) and why a fill needs no schedule term of its own.
  A writer therefore has writes OUTSTANDING from its grant through its final compose beat, occupying
  THREE stages on the way there (select, FABRIC-A, compose), and over that window `cmd_stall`
  refuses -- beyond the ordinary busy condition -- any **GATHER whose `cmd_row_q` equals that
  writer's row**, each stage compared against the row IT holds. The window is the same for both
  scatter variants: a compose-only scatter writes nothing and could be waived, but the grant rule is
  deliberately a function of the operation and the rows alone, so the port's cadence never depends on
  a tag verdict. Two
  guarantees follow: whenever both ports are enabled in one cycle the rows differ, so no read is
  ever undefined; and a same-row reader is held until the whole in-flight writer has been accepted,
  which is §5.4's write-before-read order -- and, for a fill, is exactly what makes the §5.3.1 drain
  replay safe, since the primary's GATHER *is* a same-row reader behind the fill that installed the
  line. The cost is **three cycles, on a writer -> same-row-reader handoff only** (the window expires
  at writer-`G+N+3`, exactly the cycle the writer publishes its completion pulse); a
  different-row reader and a following writer of either kind keep the full cadence, so store->fill
  and fill->store handoffs are bubble-free like store->store. The alternative shape -- strict
  `rd_en`/`wr_en` exclusion, no comparator -- charges the same three cycles to EVERY reader behind a
  writer, so the row comparison buys the smaller divergence at the price of three `ROW_W` equalities
  in the `cmd_stall` cone. **Every term is stage-occupancy held, so the window SELF-EXTENDS over a
  walk of any length** -- nothing here counts beats, which is why the phased walk needed no change
  to the turnaround rule. The select-stage term stays gated at `BEATS == 1`, which is exactly "a walk
  can be one beat long"; under `BANKED = 1` the floor is four, so it is dead at the shipped shape as
  before.
- **What is one copy and what is per-direction**, the design's central question because P11 priced
  an arbitrary 32-lane x 32-word crossbar at ~11 K ALUT *per direction*. Single-copy: the **array
  itself** (extraction source and compose target are the same physical storage -- composing IN the
  array is what removes the line-wide assembly register and its one-mux-level feedback loop
  entirely), the **wb beat rank** (written by a GATHER alone; ~286 b of the beat's own products
  where the 1,024-flop result rank it replaced accumulated the whole warp -- assembly now happens
  in the gather file's RAM under per-beat byte enables, so the array holds one beat, not one
  line), the
  **operand record** (whose payload is per-lane store words and nothing else -- a
  SCATTER's field, since a fill's data comes off the skid and a gather's off the array -- and which
  is the ONE part of the record the grant does not latch whole: it fills a 256-bit ROW PER CYCLE from
  `cmd_payload_beat_q` under an internal burst counter started at the grant, row `p` taken from the
  pin during `G+p`, which the fixed walk cannot read before `G+1+p`. The payload rows live in a
  4 x 256 `prim_ram_mlab` -- 13 MLABs, written by the burst and read asynchronously at the select
  stage's phase index, the select mux's payload leg BECOMING the read address -- while the offsets
  and mask stay in flops, offsets arriving grant-parallel where the MLAB's one write port wants
  row-serial. The walk itself discharges the wrapper's whole-cycle same-address RDW prohibition:
  the captured read index trails every presented write index by construction, and at the regrant
  overlap the retiring operation reads the last row while the successor writes row 0), the
  **sequencer** (presence matrix, walk state and their per-beat isolate/encode), the
  **select stage and its beat-group rank** (which also carries the operation controls, the write row,
  the result metadata and the walk's per-beat products -- the early-regrant staging above), the
  **FABRIC-A/FABRIC-B cut itself**
  (one pipeline stage, one valid and one travelling phase one-hot serving both directions; its two
  data halves are per-direction and charged below), the **served quarter** (decoded once and consumed
  by both directions -- the gather's 4:1 line select in FABRIC-A and the store's byte-enable
  placement in FABRIC-B, which is exactly the steering a FILL beat already needed), and the
  **word decode**
  (8 one-hot 3-to-8 decoders over the word WITHIN the served quarter, decoded ONCE and consumed
  twice -- combinationally by the extraction in FABRIC-A, and as a REGISTERED copy in the compose
  rank, which is why the store cut registers an 8-bit one-hot per lane instead of re-decoding offset
  bits into FABRIC-B). Per-direction, each
  split across the two fabric stages: the **gather cone**
  (one shared 4:1 `QUARTER_BITS` select of `rd_line_q` -- its ONE source, extraction being a
  GATHER's business alone -- then 8 x 8-way one-hot AND-OR in FABRIC-A, terminating in the
  **mid-rank** (`BEAT_LANES` extracted words and byte-select pairs, the shaping controls, the phase
  one-hot, the serve mask, the last-beat marker and valid, and the result metadata), then byte
  rotate + sign/zero extend in FABRIC-B) and the
  **store compose** (byte placement + enable generation in FABRIC-A, terminating in the **compose
  rank** -- per-lane word one-hot, placed word, byte enables and SERVED bit, plus the write row, the
  served-quarter one-hot and a store-beat valid -- then the 32 byte-wide 8-way **AND-OR merges** in
  FABRIC-B, replicated across the line under `md_q_oh_q`'s enable placement, terminating in
  the banks' write port AND in the **tap rank**, the store side's registered export of the same
  products). That is the SAME structure the gather cone uses -- one AND term per (lane, byte)
  hit into one OR tree -- because §5.2 gives the merge no ordering to resolve (the Collision rule
  row above). A priority select would additionally gate every lane's term with the negated hits of
  all higher lanes; the P18 refit measured the two forms AREA-EQUIVALENT (the fracturable ALM
  packs the gating into inputs the select already needs -- the harvest block below records the
  refutation), so the flat form is kept for the shorter cone (+0.508 on the floor) and the
  order-free contract, not for area. Under the banked walk the merge is a QUARTER wide and reaches
  the line by replicate-and-enable -- the fill's shape, and the reason the two writers share one 2:1
  rather than two datapaths -- so the P18-era "keeps its full width" reading no longer holds: what
  compose-in-array removed was the feedback arm (a byte no lane names is a cleared enable, not a
  re-circulated register byte) and the line register behind it; what the banked walk removes is
  three quarters of the merge's width.
- **Sub-word handling lives here**, not in a lane-side load/store unit: §5.2.1 puts the per-lane byte
  offset on the line request, and beat serialization makes the rotate/extend population `BEAT_LANES`
  rather than `LANES` -- 8 copies instead of 32. Access **size and signedness are operation-uniform**
  and so are single ports. Per-lane offsets are 7 bits (byte within the line); every access lies
  inside one line by §5.1, so no cross-line path exists.
- **`butterfly_net` is not reusable here.** It routes `2**STAGES` positions under GLOBAL per-stage
  controls, so its family is XOR permutations and broadcast/merge collapses over a square position
  set; this unit needs per-lane arbitrary selects over a rectangular 8 x 8 mapping.
- **TWO schedule terms the timing model charges identically** (`L1_ARRAY_RESULT_TRAIL_CYCLES`,
  `L1_ROW_TURNAROUND_TRAIL_CYCLES` in `cache.h`): (1) **latency +3** -- the result lands
  `N + 3` cycles after the grant, uniformly for all
  three operations. One cycle is the select stage (routing a full line, 32 lane words and 32 byte
  offsets into a 32:1 select fabric in the producer's own cycle would put the producer's address
  path and this fabric in one period), one is the banks' output register, which keeps the gather
  cone launching from inside the M10K, and one is the FABRIC-A/FABRIC-B cut, which halves both
  per-direction cones.
  (2) **the write turnaround** -- three cycles on a writer -> same-row-reader handoff (store or
  fill; the fill-behind-store arm no longer exists, both writers sharing one write window), the price
  of a single-ported array rather than a fabric register. **The WALK is the same charge on both
  machines** -- `N` is computed from the same lane mask and quarter bits -- so throughput is one
  operation per its own `N` cycles, and a different-row reader behind a writer pays nothing.
- **§5.3.2's write-through payload is settled, and it is the compose tap.** The record the write
  buffer holds is the masked store record the tap publishes beat by beat, so there is no second port
  grant and no read-back of the line the store just composed -- the store costs the sim's one grant.
  What remains the controller's is the accumulation of the tap beats into the record and the
  single-enqueue-port arbitration among {store hit, store write-around, store-secondary drain}. The
  run's extent is not the controller's: `tap_last_q` marks the final beat in band, so the record
  closes on a marker rather than on a beat count restated across the boundary.
- Sim mirror: the `line_port_beat_lanes` datapath in `L1Cache` (`sim/src/timing/cache.cpp` --
  `line_port_free()`, `grant_client_act()`, `grant_fill_install()`, `drain_chain_head()`,
  `apply_line_port_results()`, `advance_line_port()`) with its beat charge from `l1_fixed_phase_beat_count`
  (`sim/src/timing/coalescing_unit.cpp`), plus the data array the data-free timing model does not
  carry at all. The
  sim is the cycle authority for occupancy and grant priority; this unit owns the routing and the
  storage the sim does not model (the sim carries lane masks only -- byte offsets are, per §5.2, an
  RTL detail). §5.3.1's FILL > secondary drain > HIT arbitration is the **controller's**, not this
  unit's: here there is one command port and one operation in flight.
- **Ladder: L0 + SMOKE.** L0 (`rtl_lint_l1_bank_array`, `rtl_lint_l1_data_array`,
  `rtl_lint_l1_data_array_one_beat`, `rtl_lint_l1_data_array_unbanked`, their yosys parse smokes,
  and the same pair on the probe top)
  plus the mechanical smoke gate `rtl/CLAUDE.md` § Test-authoring timing requires per new module:
  `tb/l1_data_array/` (both X modes). The unit's **exploration window, REOPENED by the banked
  reshape, has had its FIT half discharged** -- P18 harvested 2026-08-09 and the ALM verdict
  accepted by the user (Fit block below) and the sim realignment done (the model charges the array's
  schedule) -- but it stays OPEN for the remaining condition, the
  full ladder rebuild (directed walk suite, SVA, mutation gates, L3 lockstep),
  with an `UNTESTED.md` entry open for as long as the window is. Two lint variants cover the elaboration paths the default
  does not: `_one_beat` the degenerate `BEAT_LANES = LANES` shape (single-entry phase one-hot,
  zero-width replications in the one-hot constants; it cannot satisfy the quarter guard, so it
  carries `BANKED = 0` by construction), and `_unbanked` the unconditional whole-line port at the
  DEFAULT geometry -- the identity presence matrix and the two widened datapath cones, which is the
  A/B anchor and the cheap revert path if the fit refuses the narrowing.
- **Fit:** P18 (`synth_probe_l1_data_array` -- `rtl-l1-data-array`).
  `l1_data_array/expected.json` asserts `m10k == 32`, `dsp == 0`, fitter Successful; ALM, registers
  and slack are harvest **measurements**, and slack is the resumed campaign's open question. **Round
  1 harvested 2026-08-05:** all assertions pass -- 32 M10K / 0 DSP / 8,638 ALM / 4,196 regs, slack
  −5.764 ns, the worst family being the gather read cone launching from the banks' flow-through read
  path (~9.4--9.7 ns data delay plus ~2.5 ns adverse block->fabric skew). **Round 2 shipped
  2026-08-05, re-probe `SYNTH-PENDING`:** banks to `OUTPUT_REG = 1` with the beat schedule shifted a
  cycle (result at `BEATS + 2`, regrant at the penultimate fabric beat so throughput is unchanged),
  which takes the flow-through Tco and its skew off the path at the source and costs ≈ +1,090 fabric
  registers of beat-pipeline staging. **Round 3 shipped 2026-08-05, re-probe `SYNTH-PENDING`:**
  P15's rotate/extend rank, taken at last -- the fabric splits into FABRIC-A (word routing, both
  directions) and FABRIC-B (byte shaping) across a 330-flop mid-rank, at a further +1 cycle of
  latency and no change to the regrant point, the cadence, the array-read lifetimes or the store
  turnaround. **Round 3 harvested 2026-08-05:** all assertions pass -- 32 M10K / 0 DSP / 8,707 ALM /
  5,647 regs, slack −2.540 ns; the gather cone is CLEARED (no extraction-path family in the
  violators) and the worst family is the store compose, the last full-width single-stage fabric.
  **Round 4 harvested 2026-08-05 (8,890 ALM / 6,438 regs, slack -1.314 ns, the compose family
  cleared):** the COMPOSE RANK -- the store cone gets the analogous cut, its per-lane decode
  products (word one-hot, placed word, byte enables, active bit) registering at the FABRIC-A edge
  alongside the mid-rank, and the per-byte priority merge plus the array write running one stage
  later, inside the existing FABRIC-B cycle. 561 flops, no new stage, and no change to latency,
  cadence or the regrant point; the cost is the ORDERING WINDOW -- a scatter's writes move to
  `G+3 .. G+BEATS+2`, so the same-row-reader / fill turnaround grows 2 -> 3 cycles and `cmd_stall`
  gains a third `ROW_W` equality (elaboration-gated back to two at `BEATS >= 2` by round 5, where
  the select-stage term is subsumed on every grantable cycle). **Round 5 harvested 2026-08-05
  (8,910 ALM / 6,414 regs, slack -1.711 ns): the closure evidence** -- a strictly smaller design
  swung 0.4 ns the wrong way with the violators rotated across unrelated shallow families, the
  placement-noise-band signature. **GATE CLOSED at a user-set slack floor of -2.0**
  (`expected.json` asserts it); final 150 MHz closure re-opens at full-SM integration.
  **Narrowing refit harvested 2026-08-08** (compose tap + beat-sourced install + `LINE_READ`
  deleted): 32 M10K / 0 DSP / 9,108 ALM / 6,411 regs at the probe, `l1_data_array` ENTITY 8,546 ALM
  / 11,040 comb ALUT / 5,080 regs, slack -1.712 -- inside the band at its worst edge.
  **Store-collision round shipped 2026-08-09, harvest pending:** the per-byte merge rewritten
  priority -> flat AND-OR (the Collision rule row above), a purely combinational swap inside
  FABRIC-B with no rank and no schedule term moved. Pre-registered: the entity falls to
  ~5,600-6,000 ALM, registers UNCHANGED as a negative control, 32 M10K / 0 DSP unchanged, and the
  compose family -- the band's historical worst -- should SHORTEN, since an AND-OR is strictly
  shallower than the chain it replaces. The ALUT model behind that bracket (~-3,700 comb ALUT) and
  the yosys directional (-1,978) disagree by roughly 2x, so the landing point also settles which
  predicted better; a NEW worst family is a finding to name, not noise.
  **Store-collision round harvested 2026-08-09 -- all assertions pass (32 M10K / 0 DSP, fitter
  Successful, slack -1.204 against the -2.0 floor), but the ALM claim is REFUTED with the opposite
  sign:** probe 9,608 ALM / 6,473 regs; ENTITY **9,064.5 ALM / 12,569 comb ALUT / 5,142 regs**
  against 8,545.5 / 11,040 / 5,080 -- the AND-OR costs **+519 ALM and +1,529 ALUT**, ~14% MORE than
  the priority chain. The rise is at SYNTHESIS, not placement -- the map report's entity row
  already reads 12,569 comb ALUT before the fitter runs -- so it is technology mapping and a re-fit
  will not wash it out. The mechanism below is a reading of the numbers rather than something the
  reports decompose, but it is the transferable lesson: both predictors counted GATES, and
  a Cyclone V ALM is a fragmentable 6-input LUT. A last-wins priority chain is a cascade of 8-bit
  2:1 muxes and one 6-LUT absorbs TWO mux stages (4 data + 2 selects), so the negated-higher-lane
  term is free -- it rides a LUT input the select already needed -- whereas the AND-OR makes each
  output bit a 16-variable function (8 hits x 8 data bits) that folds less tightly and needs an OR
  tree above it. **On a 6-LUT fabric a wide priority mux chain packs at least as well as the flat
  AND-OR of the same width; a wide select network cannot be priced by gate count.** The +62
  registers are NOT a schedule change: the fit report attributes them to routability register
  duplication (`cp_*_q~DUPLICATE`, `bg_off_q[*]~DUPLICATE`), and no source flop moved. TIMING went
  the other way as pre-registered: **-1.712 -> -1.204 (+0.508), better than the whole band**, with
  the compose family shortened out of the lead -- the -40C path report now runs the GATHER cone
  first (-0.873 `bg_off_q[*] -> md_word_q[*]`) and the compose family second (-0.822,
  `cp_*_q ->` the banks' write ports), so the new leader is a previously named, untouched family.
  **At composition the same round measures the entity FLAT, not smaller:** 9,329.5 ALM / 13,002
  comb ALUT inside `l1_cluster` (P23, against 9,360 before) and 9,067.1 / 13,002 inside
  `lsu_cluster` (P27). Both composed probes pass every hard gate and both MISS the inherited ALM
  bracket -- P23 14,532 (-182 vs 14,714, predicted ~11-12 K), P27 17,254 (+233 vs 17,021, predicted
  ~13-14 K). Net across all three nodes: **a timing win (P18 +0.508, P23 +0.392, P27 -0.131 in
  noise) and an area loss to area-neutral**; the ~2,700-3,000 ALM recovery the change was
  undertaken for does not exist anywhere, and the architectural simplification stands on its own.
  **BANKED QUARTER-WALK ROUND HARVESTED 2026-08-09 -- ALL HARD GATES PASS AND THE ALM VERDICT IS
  THE LARGEST RECOVERY THIS TREE HAS MEASURED; the user ACCEPTED it, so the reshape stands as the
  architecture.** P18: 32 M10K / 0 MLAB / 0 DSP / 262,144 block bits exact, probe 3,689 ALM /
  4,630 comb ALUT / 5,106 regs, **ENTITY 3,273.7 ALM / 4,372 comb ALUT / 3,783 regs against
  9,064.5 / 12,569 / 5,142 -- -5,791 ALM (-64%), ALUT -65%**; slack **-0.01** against the -2.0
  floor (was -1.204), i.e. ~2 ns of cushion, with the former lead family `bg_off_q -> md_word_q`
  gone and **no violating paths at all** in the -40C report -- none of the three pre-registered
  watch items (`rd_src` fan-out, the grant-edge presence load, the extra level in `sel_last`)
  appeared. Registers fell -1,359 at the entity against a pre-registered -155; the ~-1,204 excess
  is STRUCTURAL narrowing the pre-registration did not enumerate -- the TAP rank narrowing to
  quarter width (1,024 registered data bits + 128 enables -> 256 + 32, replicated to the line-wide
  port by wires) plus the compose rank's placed-data and byte-enable columns narrowing 4x -- and
  NOT inference, the memory rows being exact. It carries into composition at close to full size:
  P23 14,532 -> **10,146** (-30%) / 11,079 regs / informational -0.021, its one violating family
  the walk's own rider `bg_qsel_q[1] -> md_word_q[28]` at -0.013 and no `lsu_l1`-originated family;
  P27 17,254 -> **12,499** (-28%, the whole LSU from ~41% to ~30% of the device) / 17,378 regs /
  informational -0.303, the 97/100 data-array launch profile GONE and the new lead the untouched
  front-end cone `lsu_coalescer|cmd_line_addr_q[18]~DUPLICATE -> lsu_l1|pin_clr_valid_q` at -0.271.
  **The two rounds together are the transferable rule:** flattening a wide lane<->line select
  network bought nothing (+519 ALM) and narrowing one bought -5,791, so a select network's WIDTH is
  what costs on this fabric and only a fit prices it in either direction.

### `core/l1_tag_array.sv`

The L1 data cache's tag store and its lookup pipeline (spec §5.3 *Tag array -- registered,
fill-priority arbitration*, plus the tag install of §5.3.1's two fill paths). **Standalone** -- no
cache controller exists in RTL yet; this is the residency oracle the future cache instantiates
beside `l1_data_array`, built now so a fit can price it. Instantiates one `prim_ram_sdp` and
nothing else. It answers exactly one question -- "is the line this command addresses resident?" --
and owns exactly one piece of state, the tag/valid entry per set. The address split, the MSHRs and
their chains, the pins, the write buffer and the line data all live above or beside it.

- **Geometry.** Parameterized `ADDR_W` / `LINES` / `LINE_BYTES`, with the tag width DERIVED
  (`ADDR_W - $clog2(LINES) - $clog2(LINE_BYTES)`) so the two L1 units cannot drift apart silently.
  At the shipped shape (32-bit addresses, 256 sets, 128-byte lines) that is 7 offset bits, 8 set
  bits and a **17-bit tag**. Three elaboration guards (power-of-two lines and line bytes, at least
  one tag bit) in the house static-assert idiom. The controller does the split; this unit takes a
  set index and a tag already separated, exactly as `l1_data_array` takes a row index.
- **The cycle contract**, pinned in the header and by the TB: a lookup presented on cycle N issues
  its tag read AND samples its valid bit at the edge ending N (both therefore see the tag state at
  the START of N -- the spec's own words); the compare runs during N+1; the registered verdict
  (`lu_valid_q`, `lu_hit_q`, `lu_line_valid_q`, `lu_rtag_q`) is published for one cycle at N+2. One
  lookup may be presented EVERY cycle -- the two stages are a pipeline, not an occupancy -- so
  verdicts emerge one per cycle in presentation order. There is no reordering and no variable
  latency, which is why the unit carries no opaque request tag: per-command metadata rides the
  controller's own pipeline. **The architectural cycle of a lookup is N**; N+1/N+2 are where the
  answer is computed and published, and §5.3 carries an RTL note recording that mapping.
- **The fill always wins, and the RDW corner is unreachable.** `cmd_stall = ins_valid_q &&
  (cmd_set_q == ins_set_q)` -- one `SET_W` equality, and that is the whole rule. An install is a
  SINGLE-EDGE write, so a read edge and a write edge coincide on exactly one cycle (the one where
  both commands are presented); a lookup past that edge holds its tag in the RAM's read register,
  which only an accepted read updates. **The compare stage therefore needs no term of its own** --
  the difference from `l1_data_array`'s three-stage `cmd_port_conflict`, where a SCATTER has array
  writes outstanding across three stages. The physical (DONT_CARE mixed-port RDW) and architectural
  (a lookup deciding against pre-fill state for a set the fill has claimed) halves of the rule are
  the SAME event, which is why one wire serves both.
- **The refusal is the unit's ONE backward wire, and it has to be.** §5.3 charges the racing
  command "one cycle later", and the timing model charges the same (`fill_conflict_retry_cycles`
  counts one cycle per refusal and the coalescer re-stages within the tick). A REGISTERED retry
  output would be read at N+1 and re-presented at N+2 -- two cycles, a divergence from both the
  spec sentence and the sim -- so the refusal is COMBINATIONAL BACKWARD, computed from two
  registered inputs and consumed the same cycle by the controller's command-hold. It is not
  qualified by `cmd_valid_q`, so it can be interrogated for a hypothetical command (the TB's
  `stall_for`). The unit has no occupancy, no capacity and no structural busy: a lookup is accepted
  on every cycle `cmd_stall` is low, an install on every cycle, unconditionally.
- **The write-first bypass is available and deliberately NOT taken.** The install's set and tag
  stand on registered inputs at cycle N, so a same-set lookup's post-fill verdict is one mux with
  no RAM read and no retry. §5.3 forbids it in as many words, and the retry is load-bearing
  upstream: §5.3.1's registered MSHR file is safe only because no command reaches
  `find_chain_tail` in a cycle a primary for its set is freed -- exactly the cycle this wire
  refuses.
- **The valid bits are a fabric register vector, not part of the RAM word** -- one
  `logic [LINES-1:0] valid_q`, cleared by reset in a single cycle. Block RAM has no reset (its
  all-zero state is a POWER-UP property, `prim_ram_sdp` artifact 4), so a valid bit inside the RAM
  word would make "invalidate every line" a `LINES`-cycle sweep contending for the write port
  against fills. The price is `LINES` flops and one `LINES`:1 single-bit read mux. Reading that mux
  at cycle N rather than in the compare cycle is the cheaper and shallower of TWO CORRECT choices
  (1 flop vs `SET_W`, and the mux alone in the presentation cycle rather than in parallel with the
  RAM-Tco-plus-equality cone) -- the two readings differ only by installs committed at edge N, and
  those are exactly what `cmd_stall` refuses, so the choice's safety is not independent of the
  refusal. The install side is atomic by construction: the RAM write and the valid-bit set commit
  at the same edge.
- **What the vector does NOT carry:** the sim `CacheTag`'s `pinned` bit. §5.3.1's pin is the chain
  pin, owned by `l1_pin_file` under the controller and not read
  by a lookup; what a pin decision needs from the tags is `lu_line_valid_q` / `lu_hit_q`, with
  `lu_rtag_q` reconstructing the resident line address for the pin-stall trace event.
- **Invalidation outside reset: the epoch boundary, and nothing else.** There is still no cache
  invalidate INSTRUCTION -- §5.3's RTL note is explicit that L1 validity is cleared by MECHANISMS,
  never by an ISA operation -- and there are exactly two: kernel launch (§6.8) and `GBARRIER`
  release (§4.9.1). Reset covers the launch half under the one-launch-per-power-up harness
  contract; the release half is the `flash_inv` input, a REGISTERED forward one-cycle pulse from
  `sm_top`'s `gbar_release` pin that clears the whole vector at that cycle's edge. It outranks a
  same-cycle install by construction -- §4.9.1's release condition requires the SM to be drained, so
  no fill can be in flight -- and the tag RAM is untouched, a tag under a clear valid bit being
  unreadable. One input, one clear, no port and no sweep: precisely the property this structure was
  chosen for. Threaded `sm_top` -> `copy_mem_smem_cluster` -> `lsu_cluster` -> `l1_cluster` ->
  here as a pure wire at every level.
- **`OUTPUT_REG` is 0** (one-cycle read), the opposite of `l1_bank_array`'s pinned 1, for three
  independent reasons: the read's consumer is a 17-bit equality plus one AND (two logic levels, so
  a second read stage buys margin it does not need and charges every L1 access a cycle it does);
  `prim_ram_sdp`'s read pipeline has no clock enable, so at `OUTPUT_REG = 1` a datum can be pushed
  through by a cycle that accepted nothing (the `tensor_mem` / `smem_bank_array` freeze argument);
  and the configuration is fit-confirmed (P6's 64 instances, P14's 16).
- **An install may target an already-valid set** -- the ordinary conflict-miss replacement. Nothing
  is written back (write-through), and nothing above this unit needs to prevent it: a write in
  flight pins no line, because §5.4's same-address ordering closes at the external port rather than
  by residency (§5.3.2's read-ordering screen, §5.6.1's same-port rule).
- **The two-cycle verdict is the timing model's schedule too:** `L1Cache` presents the lookup at
  `C` and reads its verdict at `C+2` (`L1_ACT_LATENCY_CYCLES` counts the disposition register
  behind it), so the two cycles are part of the shared load-hit latency (`C+N+7`, the controller's
  schedule term S-A), not a difference between the machines.
- **Status / ladder:** L0 green (`rtl_lint_l1_tag_array`, `rtl_yosys_smoke_l1_tag_array`); L1
  SMOKE only -- `tb/l1_tag_array/`, both `--x-assign` modes -- under the open settle-first window;
  L2/L3 pending a cache controller and a boundary capture at this edge; **L4 SYNTH-PENDING (P19)**.

### `core/l1_mshr.sv`

The L1 data cache's miss-status holding registers (spec §5.3.1, plus §5.3.4's id space):
the `NUM_MSHRS`-entry file, the same-line merge and its dependent chains, the per-id fill receipt,
and the external-memory read-request slot. **Standalone** -- no cache controller exists
in RTL yet. It answers two questions ("which MSHR does this miss join or take?" and "which chain
entry is drainable next?") and owns one piece of state, the entry. **There is no data plane here at
all** -- a fetched line never enters this unit; the beats in flight live in `l1_fill_skid`.

- **The entry, and what the metadata columns are.** §5.3.1's `valid` / `cache_line_addr` /
  `is_store` / `next_in_chain` / `is_secondary` are ARCHITECTURE the unit interprets; everything else
  in the entry -- lane mask, per-lane byte offsets, size/signedness, per-lane store words, the
  destination tag -- is REQUEST PAYLOAD it only has to return unchanged (the `l1_data_array`
  `cmd_tag_q` idiom, at width). It is stored as COLUMNS, because its two halves move on different
  schedules. The **control column** (`META_CTL_W`, default **275**) is `l1_data_array`'s command
  record minus the two fields this unit already owns (the operation, implied by `is_store`; the row,
  derived from the line address) and minus the store words: size 2 + signed 1 + mask 32 + offsets
  32x7 + tag 16; it is written whole at the allocate and read whole by both read ports. The
  **payload columns** (`PAY_COLS` x `PAY_BEAT_W`, default 4 x 256) are the per-lane store words, one
  eight-lane beat group each, written one column per cycle on their own narrow face over the four
  cycles after a STORE secondary's allocate and read one column per cycle by that entry's drain. A
  load allocation writes them not at all. The field LAYOUT inside the control column is the
  controller's and is deliberately not restated.
- **The metadata plane is `prim_ram_mlab` COLUMNS; everything else stays in flops.** The metadata is
  97% of the file's bits and the only part the unit never DECODES, so it is the one part that can
  leave the fabric. It was `NUM_MSHRS x 1,299` registers behind two wide one-hot AND-OR read muxes --
  the worst shape fabric has and the worst shape an M10K has (33 blocks to hold four records). The
  CONTROL column is REPLICATED into two banks because an MLAB is simple-dual-port only and it has two
  independent readers that must both be served every cycle (the entry-read port and the
  always-published drain candidate); replication is LUTRAM's standard answer and is cheap here
  because the cost is linear in LABs. Both control banks take the SAME allocate write, so their
  contents are identical at every instant and neither is authoritative. The PAYLOAD columns are NOT
  replicated -- their one reader is the drain replay, because the entry-read port serves the fill FSM
  and the PRIMARY drain replay and a chain primary is always a LOAD (§5.3), so what that port returns
  is replayed as a GATHER with no payload to consume. **No schedule moves**: each control bank's
  `rdata` stands exactly where the combinational mux stood, the flop that publishes the record is the
  same flop with the same enable on the same cycle, and the lookup is a combinational element INSIDE
  one cycle rather than a boundary. The payload columns' read goes one step further and leaves the
  unit UNREGISTERED on `pay_rd_data` -- the class `prim_ram_mlab` exists to sell, captured in the
  array's operand-record row the same cycle. **The payload read face is the unit's only
  not-registered-forward boundary, and it is unregistered on BOTH sides**: `pay_rd_data` out, and
  `pay_rd_idx` / `pay_rd_beat` in, which the controller drives as a COMBINATIONAL SELECT OF FLOPS
  rather than as flop outputs (hence no `_q` on any of the three). The window over which the address
  is meaningful is the replay, not the cycle. The valid/chain/candidate/receipt/line-address state
  stays in flops, where the scan logic needs it in parallel.
- **The payload read address is the DRAIN's, not the candidate's, and it binds only inside a replay
  window.** `pay_rd_idx` is presented by the controller from the index its array command rank
  captured at the drain's load, held for the `PAY_COLS` cycles grant .. grant+`PAY_COLS`-1 that the
  replay consumes. The always-published candidate names the LOWEST-INDEX chain head, which can move
  to another chain the moment some other entry is released, so a payload streamed off it would mix
  two entries' store words; reading at the index the drain OWNS makes the stream's stability a
  property of the rank rather than of the pick. OUTSIDE a window the input contract says nothing:
  the address parks on whatever index the last window left, and `pay_rd_data` is uncaptured and
  undefined -- exactly the presented-but-unused read `prim_ram_mlab`'s artifact-4 obligation excuses
  (it "binds only reads whose value is CAPTURED"), so a parked address colliding with a column write
  is not a violation.
- **The wrapper's same-address input contract is discharged structurally, per column kind.**
  CONTROL: the only write is an allocate, which targets the free slot `~valid_q` picked; every read
  whose value is CAPTURED targets a VALID row (the entry-read register loads only under
  `erd_req_valid_q`, the candidate register only under `drain_hit`, whose index comes from `sec_head`
  = `valid_q` ANDed with the head test). Free and live are disjoint, so a captured read is never a
  collision. On a cycle a bank's result is NOT captured its address is a don't-care and may name the
  row being written -- `rdata` is undefined for that cycle and nothing consumes it, which is the same
  allowance the write ring takes for an empty-queue head read. PAYLOAD: here the write DOES target a
  live row (the store secondary that just allocated), so disjointness does not carry and the argument
  is a SCHEDULE one -- a column write happens only in the `PAY_COLS` cycles after an allocate, and
  the entry cannot be drained inside that window because a freshly chained secondary is not a chain
  head until its predecessor is released, the candidate that would offer it lags the file by a cycle,
  and the controller's rank costs another. Power-up needs no allowance either: the control banks
  capture only at indices whose valid bit is set, and an entry's valid bit and its control column are
  written on the same edge.
- **The cycle contract**, pinned in the header and by the TB. Everything a cycle presents resolves
  against the file state at the START of that cycle and commits at its end. An allocate presented at
  N publishes `alloc_done_q` / `alloc_idx_q` / `alloc_secondary_q` at N+1, and for a PRIMARY the
  external read request stands on `rd_req_*_q` at N+1 -- **the same cycle the sim's registered
  request slot delivers it**, so the miss->fetch path carries no divergence. A release presented at
  N frees the entry from N+1, and EVERY entry -- primary and secondary alike -- is released at ITS
  OWN DRAIN, because a primary's metadata is what its drain replays with; the controller presents
  that release one cycle after EVERY drain's GRANT, load and store alike, where the lane<->line port
  latches the operand record and therefore the last cycle the entry's CONTROL column is read. A
  store secondary's payload columns are still streaming out of the plane through grant+3, which
  outlives the release, but they are column-banked per entry and the two walks are offset: the
  replay reads column t-grant at cycle t, an allocate at cycle A writes column t-A-1, so a
  same-{entry, column} coincidence needs A = grant-1 -- an allocate into an entry still valid at its
  own drain's grant. An entry
  read presented at N publishes the record (control column only) at N+1. A payload column write
  presented at N lands in the LAST-ALLOCATED entry's column `pay_wr_beat_q` at the end of N; a
  payload read address presented at N is answered combinationally during N. The LAST fill beat of a matching
  in-range id, presented at N, sets that entry's receipt (`fill_ready_q[id]`) from N+1, and it stands
  until the entry is released.
- **Three combinational interrogation outputs, in the same idiom**: `alloc_full` (§5.3.1's
  `MSHR_FULL`), `alloc_merge` (the same-line scan's result for the address on
  `alloc_line_addr_q`) and `alloc_tail_idx` (WHICH entry that allocate would link onto --
  meaningless while `alloc_merge` is low). Neither is qualified by `alloc_valid_q`, so the controller can interrogate
  both for a hypothetical miss the same cycle it would present one -- the `l1_tag_array` `cmd_stall`
  argument verbatim (a registered refusal costs the retry a second cycle the timing model does not
  charge). `alloc_merge` is what forks a store miss between chaining and writing around (§5.3): the
  decision must be made before anything commits, because a store that allocated a primary would
  issue an external read no undo can recall, and the alternative -- a second copy of the in-flight
  line addresses in the controller -- is the one thing this file exists to be the single home of.
  `alloc_tail_idx` publishes the tail the same scan already found, which turns the controller's
  pin-clear question ("did the chain I am about to close just grow?") from a line-address compare
  into an index equality: P22 round 2 measured the line-compare form as the controller's worst path
  family, with every violated path terminating in it.
  Because the free-slot pick reads committed state, a file freeing its last-but-one entry at N still
  reports full at N: §5.3.1's extra `MSHR_FULL` cycle, pinned by a directed case.
- **Merging and the chain.** `alloc_line_addr_q` is compared against every valid entry in parallel
  (§5.3.1's linear scan as combinational width) -- physically as TWO comparator banks, one per
  coalescer slot line (`alloc_line_addr_lo_q` / `alloc_line_addr_hi_q`, the same line unmuxed), with
  the coalescer's seat (`alloc_line_sel_q`) selecting the verdict, so the seat's 2:1 stands behind
  the bank instead of ahead of it; every registered use of the line reads `alloc_line_addr_q`. A match makes the entry a secondary linked onto the
  chain TAIL (the matching entry with no successor) and issues no fetch; no match makes it a primary
  that starts a chain and issues one. `next_in_chain` is stored as {successor valid, successor
  one-hot} rather than the spec table's binary index plus sentinel -- the same
  `log2(num_mshrs)+1` bits at NUM_MSHRS = 4, and what makes both chain scans pure bitwise.
- **The chain head is DERIVED, not stored** -- a secondary heads its chain when no valid entry points
  at it, which is the sim's own scan in `drain_chain_head` as NUM_MSHRS x NUM_MSHRS bits of
  AND-OR. With the primary released at ITS drain completion rather than at its install, the first
  secondary becomes a candidate one drain later than it did before, which is exactly the
  install -> primary-drain -> secondary-drains order the controller wants, obtained for free. A stored head pointer would be state the sim does not have and could disagree with. The
  unit publishes ONE candidate (the lowest-index head) where the sim screens candidates against the
  tag array and moves on; `resources/rtl_units/l1_mshr.md`, Invariants, carries the argument for why
  that screen can never fail for a chain head, so the two are equivalent.
- **The `find_chain_tail` invariant is honored BY CONTRACT** (§5.3.1: "no command reaches
  `find_chain_tail` in a cycle a primary for its set is freed"), and ONE argument now discharges it
  for every entry: every release is a drain completion, and a drain only runs on a RESIDENT line
  (its own install put it there, the chain pin holds it there), whose commands hit and never reach
  the miss path. The install cycle itself is covered independently by `l1_tag_array`'s `cmd_stall`
  refusal. Together: an allocate and a release never name the same line. The cheap belt-and-braces
  (suppressing the tail match on an entry being released this cycle) is deliberately NOT taken -- it
  would make an unreachable state reachable with different behavior (a redundant primary fetch of a
  line already installing) and diverge from the timing model in a corner no gate watches.
- **The fill receipt is a bit, not a buffer.** `lsu_mem_if`'s beat presentations go to
  `l1_fill_skid`; what lands here is `fill_ready_q[e]`, set by the beat whose index is
  `LINE_BEATS-1` -- the cycle the whole line is staged and therefore the cycle the entry becomes
  installable. Ids outside [0, NUM_MSHRS) belong to the copy engine and pass by untouched; the check
  is a zero-compare on the id bits above the index, which is why NUM_MSHRS is guarded to a power of
  two. `LINE_BEATS` is a parameter of the unit for the same reason `MEM_ID_W` is -- the transport's
  shape reaches this file only through the receipt.
- **The read-request slot lives here**, not in the controller: the request's id IS the index this
  unit just picked, so routing the index out and the request back would add a cycle to the miss->fetch
  path for nothing. The sim makes the same call (`process_load`'s miss arm calls
  `mem_if_.set_next_read_request` directly). No backward wire -- the transport's read path never
  stalls, which is what lets the sim discard the acceptance result too.
- **Why the pin is NOT here:** §5.3.1's chain pin is per-SET state over 256 sets, an MSHR is
  per-LINE state over 4 entries, and the SIM puts them in different places for the same reason (the
  pin is a `CacheTag` bit, not a member of `MSHRFile`).
  It lives in `l1_pin_file`; the split also separates two rule-2 risk classes for the fit probe --
  a 4-deep file of very wide records is an MLAB/M10K PACKING risk (now a deliberate MLAB mapping,
  gated as `mlab == 130`), a 256-entry set-indexed vector is the P13 INFERENCE class, and one
  assertion over both could not say which fired.
- **Two schedule terms the timing model charges identically** (`cache.h`'s fill and drain
  constants): the ENTRY READ costs a cycle (combinational forward data out of a module is forbidden,
  and putting the 4:1 mux in the controller would only move it; the model's fill FSM has the line
  address at `B+1` for the same reason); and the DRAIN CANDIDATE is published one cycle behind the
  file, so a secondary that becomes head at N is offered at N+1 (the model's candidate promotion).
  The candidate carries the whole record precisely so a chain still drains at one entry per cycle
  once offered -- a read round trip per entry would have halved that.
- **The primary's release is at its drain, not its install,** on both machines: an entry is
  released one cycle after its drain's grant (`L1_MSHR_RELEASE_LAG_CYCLES`), so MSHR occupancy --
  and the `MSHR_FULL` window with it -- spans the install-to-drain distance.
- **Fit (P20, composed with `l1_pin_file`).** The MLAB round HARVESTED 2026-08-09 -- **all
  assertions pass: mlab == 130 exact (two banks of `ceil(1299/20)` = 65), 1,300 ALMs used for memory,
  0 M10K, 0 DSP, 2,538 ALM / 1,838 registers total, setup slack +0.461 ns.** Against round 3's
  flop-plane baseline (5,421 ALM / 9,807 regs / +0.18 ns) that is **-2,883 ALM (-53%) and -7,969
  registers**, and the timing margin IMPROVED. By entity, `l1_mshr` itself is 1,441.5 ALM -- of which
  1,300 is the two banks' memory -- leaving **141.5 ALM of fabric logic and 250 registers for the
  whole unit**; `l1_pin_file` is unchanged at 311.2 ALM / 264 regs. **The registers fell further than
  the 5,196 the metadata plane holds, and the reason is the P28 round-1 phenomenon happening for
  real: the fit's RAM summary reports `Port B Output Registers: yes` on BOTH banks**, i.e. the fitter
  absorbed each consumer's ~1,299-bit capture rank INTO the MLAB's own output register bank
  (5,196 + 2,657 = 7,853 of the 7,969). That is a free optimization and NOT a schedule change -- the
  register is still one register clocked at the same edge under the same enable, just inside the
  array -- but it means the shipped instances run with a REGISTERED output, so artifact 4's power-up
  clause flips from "read memory contents" to "cleared"; both readers discharge the power-up
  obligation structurally either way, and the registered form is the safer of the two. The new
  critical family is the predicted one in its absorbed form -- `is_secondary_q[3]` (the chain-head
  scan) into the drain bank's `dataout_reg[*]` -- so the drain-candidate leg is the unit's period, at
  +0.461.
- **Status / ladder:** L0 green (`rtl_lint_l1_mshr`, `rtl_lint_l1_mshr_eight`,
  `rtl_yosys_smoke_l1_mshr`); L1 SMOKE only -- `tb/l1_mshr/`, both `--x-assign` modes -- under the
  open settle-first window; L2/L3 pending a cache controller and a boundary capture at this edge;
  **L4 harvested (P20 above), and re-harvested at every storage change.**

### `core/l1_fill_skid.sv`

The L1 data cache's **fill staging skid** (spec §5.3.1 *Load miss fill path*, §5.3.4): the in-order
beat queue between the transport's fill-beat presentation and the data array's install port. It is
the only place a fetched line rests between the Avalon pins and the banks, and it holds that line as
BEATS in block RAM, never as a line-wide register. **Standalone** -- the controller that pops it
does not exist yet. Instantiates `common/fifo_ram` (and through it `prim/prim_ram_sdp`) and nothing
else.

| Contract point | Value |
|---|---|
| Record | `{MSHR index, beat index, beat data}` = `IDX_W + BEAT_W + AVL_DATA_W` = **260 b** at the shipped shape. The id shrinks to an MSHR index because the range screen is here |
| Depth | `NUM_MSHRS * LINE_BEATS` = **16 beats = 4 lines**, the STRUCTURAL CEILING: only `NUM_MSHRS` L1 read ids exist (§5.3.4), each read returns `LINE_BEATS` beats, and an entry cannot be reallocated until its release, which is its DRAIN completion -- strictly after the install that popped its beats. `full_q` is therefore unreachable and unread, in the `fifo_ram` legality tradition |
| Storage | `fifo_ram` at `WIDTH 260, DEPTH 16`, i.e. one `prim_ram_sdp` -- the only legal home for the storage (contract rule 2). In flops the same queue would be 4,160 bits, handing back exactly what deleting the per-MSHR line registers won |
| In | `fill_beat_*_q` (REGISTERED forward from `lsu_mem_if`, guaranteed-accept -- `readdatavalid` cannot be back-pressured). Beats whose id is outside `[0, NUM_MSHRS)` are the copy engine's and pass by untouched |
| Out | `head_valid_q` / `head_idx_q` / `head_beat_q` / `head_data_q` (REGISTERED forward, show-ahead), with `head_pop` COMBINATIONAL backward. A pop at T presents the next entry at T+1 at occupancy >= 2 (`fifo_ram`'s promise), which is what lets the array pop one beat per cycle across an install's whole write run |

- **In-order, with head-of-line blocking accepted.** The array installs from the head, so a fill
  whose target set is pinned (§5.3.3's deferral) parks at the head while later fills queue behind
  it. Deadlock-free: the pin that defers the head clears when its chain has drained, and neither
  that chain's drains nor its primary's install needs anything from the beats stuck behind the head
  -- they need the array's command port and the tag array, neither of which the parked fill holds.
  It delays installs; it cannot wedge them. The timing model holds its `pending_fill_` the same
  way: a second response is not taken until the current install completes.
- **Why the beats park here and not in the MSHR file.** The alternative is `NUM_MSHRS` whole-line
  fabric registers (4,096 flops) which additionally force the line to exist at full width -- the
  exact shape the quarter-line datapath exists not to build.
- **NO SIM COUNTERPART** -- the timing model is data-free and its fill delivery is one event, so
  this unit's L2/L3 reference is its own documented contract, in the `rtl/common/` posture rather
  than the timing-model-stage one.
- **Status / ladder:** L0 green (`rtl_lint_l1_fill_skid`, `rtl_lint_l1_fill_skid_eight`,
  `rtl_yosys_smoke_l1_fill_skid`); L1 SMOKE only -- `tb/l1_fill_skid/`, both `--x-assign` modes --
  under the open settle-first window, so the depth ceiling and the no-loss / no-duplication /
  in-order properties are SVA obligations the ladder rebuild still owes; L2/L3 wait on the composed
  `l1_cluster` harness. **L4: P21 HARVESTED 2026-08-08, all assertions pass on the first fit -- 7
  M10K / 0 DSP / 385 ALM / 802 regs, +1.546 ns.** It has its own probe rather than joining the
  composed `l1_mshr` / `l1_pin_file` probe, whose headline assertion is `m10k == 0`.

### `core/l1_pin_file.sv`

The L1 data cache's per-set PIN ledger (spec §5.3.1 *Line pinning*): one chain-pin bit per set and
two query ports. **Standalone.** It answers one question -- "is this set un-evictable right now?" --
and knows nothing about MSHRs, chains, tags, lines or the transport's queues. Sim mirror:
`CacheTag::pinned` and `L1Cache::is_pinned()`.

- **One pin reason, and a write-through pins nothing.** §5.3.1's chain pin is set by EVERY primary
  fill install and cleared when the primary and its whole chain have drained (the primary is the
  first member of its own chain); its lifetime is the chain's, and its purpose is to keep the line
  the drains read from resident. Because the install and the primary's own drain are separate port
  operations and the fetched line exists nowhere else, the pin is **load-bearing for data
  correctness**, not only for ordering -- nothing else stops a second staged fill for the same set
  from evicting an installed line before anything has read it. Under write-around the written line is usually not resident at all, and §5.4's
  store→load ordering is provided at the external port instead (the §5.3.2 read-ordering screen plus
  the f2h_sdram same-address rule), so this unit has **no write side**: no outstanding-write
  accounting, no cap, no completion channel, and one pin bit per query port with no reason to
  attribute.
- **The storage is fabric, not a RAM**, for three independent reasons any one of which is
  sufficient: the ledger clears in ONE cycle and block RAM has no reset (the `l1_tag_array`
  valid-vector argument); one cycle can carry a set for one set AND a clear for another, two
  independent single-bit writes a single-port block cannot serve; and two query ports read it every
  cycle beside those writes.
- **Two query ports, publishing at N+2.** TWO because the MISS path (§5.3.1's `LINE_PINNED`) and the
  FILL-DEFER path (§5.3.3) consult the ledger for different sets on the same cycle, and sharing one
  port would make the fill path wait on the command path in exactly the family of cycles the
  deadlock argument is about. AT N+2 because that is when `l1_tag_array` publishes its verdict and
  the stall decision is a conjunction of the two ("valid AND different tag AND pinned" needs all
  three terms on one cycle); both units resolve against the state at the START of N, so aligning the
  delivery costs nothing and saves the controller a rank.
- **Set wins over clear.** The same-set collision is unreachable (a set holding a draining chain is
  pinned, so a fill that would install a different tag into it is deferred), and losing a pin is the
  unsafe direction -- a spurious pin costs only a stall.
- **The ports are SET-INDEXED**, not address-indexed: the split of a line address into a set index
  is the controller's, exactly as it is for `l1_tag_array`'s lookup and install ports. The unit
  never sees an address.
- **Status / ladder:** L0 green (`rtl_lint_l1_pin_file`, `rtl_lint_l1_pin_file_small`,
  `rtl_yosys_smoke_l1_pin_file`); L1 SMOKE only -- `tb/l1_pin_file/`, both `--x-assign` modes --
  under the open settle-first window; L2/L3 pending a cache controller; **L4 SYNTH-PENDING
  (composed with `l1_mshr`)**.

### `core/lsu_pkg.sv`

Global-memory-path constants (spec §5.3 / §5.3.4 / §5.6 / §5.6.1): the fixed 128-byte line
geometry, the external-memory transport's read-id space (`NUM_MSHRS` 4 + `COPY_MAX_INFLIGHT` 16 =
`MAX_READ_IDS` 20, mirroring the sim's `num_mshrs` / `copy_engine_max_inflight` by name, with the id
field `MEM_ID_W` DERIVED as `$clog2(MAX_READ_IDS)` = 5 so no budget can outgrow it -- the sim restates
the shipped width as `SimConfig::kMemReadIdBits` and its `validate()` refuses a budget past it), the two
restated write-path depth (`WRITE_Q_DEPTH` 4 = the sim's `write_buffer_depth`, the depth of the
§5.3.2 write buffer in masked store records, with a comment naming the spec paragraph that is
the shared source of truth), and the
f2h_sdram Avalon attach shape (`AVL_DATA_W` 256, `LINE_BEATS` 4, the port's fixed 11-bit
`burstcount`). The peer of `tensor_pkg` / `smem_pkg` for the LSU cluster; package-forest rules
apply as everywhere (no package-to-package references).

- **Status / ladder:** constants only; L0 transitively through every `.f` that carries it.

### `core/mem_bus_wrapper.sv`

The SM-side ↔ Avalon-MM external-memory protocol wrapper -- spec §5.6's `mem_bus_wrapper`,
implementing the §5.6.1 f2h_sdram contract: one serialized request engine (a 3-state FSM) that
plays a write as one 4-beat 256-bit **masked** burst -- each beat driving its own 32-bit
`byteenable` straight off the producer's beat register -- and issues a read as one burst-read
command, plus a `fifo_reg`-backed pending-read-id queue (depth `MAX_READ_IDS`; returns are in order
per §5.6.1, so a returning beat is attributed by beat-counting against the queue head, no tag
matching). **Writes are posted: there is no write response and the wrapper synthesizes none.** The
wrapper does NOT capture the write payload -- the transport holds its queue head and presents one
beat -- and it does NOT assemble a read line: each accepted `readdatavalid` beat is presented on its
own as `{resp_beat_valid_q, resp_id_q, resp_beat_idx_q, resp_data_q}`, four per line in ascending
index order, so **no line exists at full width in either direction here**. Avalon command
outputs are pure functions of FSM state that advances only on `!avl_waitrequest`, satisfying the
hold-while-stalled rule structurally. Two backward edges to the producer: `req_stall`
(asserted = blocking; the spec table's `mem_req_ready` complement) and `wr_beat_taken` (asserted =
the presented write beat was accepted this cycle). The response channel is REGISTERED forward with
a guaranteed-accept contract (no backward wire -- the port returns at most one beat per cycle and at
most `LINE_BEATS` per outstanding read, so a consumer sized to the id ceiling times the beat count
always has room).

- **The masked-burst port contract is spec §5.6.1's sourced, documented-semantics RTL note, which the
  header cites** (the `rtl/prim/` artifact-4 posture applied to an attach): per-beat byte enables are legal in an
  Avalon burst and may change between words; an all-zero-`byteenable` beat is a valid transaction;
  the f2h_sdram port takes a 32-bit `byteenable` per 256-bit word with no pattern restriction and
  charges nothing for it without controller ECC (DM-pin masking, no read-modify-write); and
  same-address ordering is enforced WITHIN a port, which is why **all L1 external traffic stays on
  this one port**. The one residual ambiguity -- the Avalon specification's general recommendation
  of contiguous power-of-two enable patterns, against the MPFE's own acceptance of arbitrary AXI
  `wstrb` -- is stated in that note rather than resolved, with a board-level litmus at integration
  and a wrapper-local fallback (per-touched-run bursts).

- **NO SIM COUNTERPART** -- the C++ backends chunk lines internally (spec §5.6), so this unit's
  L2/L3 reference is the documented §5.6.1 contract, exercised by the TB's Avalon slave model:
  the same posture as an `rtl/prim/` wrapper's artifact-4 semantics. Sim-vs-RTL lockstep begins
  one module inland, at `lsu_mem_if`, whose surface mirrors the sim's `ExternalMemoryInterface`.
- **Status / ladder:** L0; **L1 complete** -- the smoke TB plus the directed suite, its bound SVA
  (`formal/mem_bus_wrapper_sva.sv`) and 7 mutation arms, all in both X modes (settle authoring pass,
  2026-08-05); exercised at composed scope by the `lsu_mem_cluster` L2 replay and L3 lockstep. Its
  L4 item is the **composed** probe P17 (`synth_probe_mem_cluster` -- P17 HARVESTED 2026-08-05: ALL PASS -- 0 M10K / 0 DSP / 4,634 ALM / 12,170 regs, +0.567 ns (150 MHz closed standalone)), not
  a standalone one: alone this is a 3-state FSM plus a 12x4 FIFO.

### `core/lsu_mem_if.sv`

The SM-side external-memory transport -- spec §5.6's `lsu_mem_if`. Its client face is the **RTL form
of the C++ `ExternalMemoryInterface` surface, edge for edge**, which is the point: this is the
boundary at which L3 lockstep against `FixedLatencyMemory` is meaningful. Registered read-request
slot with **no backward wire** (read acceptance is unconditional, legal by construction from the
§5.3.4 id-uniqueness ceiling); registered write-request slot with combinational-backward
`wr_req_stall` (the write queue's `full_q` = the sim's `next_request_stall()`); the combinational
`rd_slot_staged` peek (`next_read_request_staged()`, designed in for the copy engine and currently
unexercised); a show-ahead read-response **metadata** queue with a client pop; and
read-strictly-over-write arbitration -- qualified by the read-ordering screen -- onto the single
serialized request channel to `mem_bus_wrapper`. There is no write-completion channel: Avalon posts
writes (§5.6.1) and the cache keeps no per-write accounting.

- **The metadata / data split** is the unit's load-bearing structural decision and is stated in full
  in `resources/rtl_units/lsu_mem_if.md`, Why this shape: metadata `{id, line_addr}` is queued (one entry per
  COMPLETED read, pushed by its last beat) and popped at leisure, while the data is forwarded as
  `fill_beat_*_q` -- one `AVL_DATA_W` BEAT per presentation, id- and index-tagged, `LINE_BEATS` per
  read in ascending order -- for clients to capture into the per-id storage they already own. It is
  what lets the transport match the sim's data-free `RegFifo<MemoryResponse>` contract without 12 KB
  of duplicated line payload, or even one line's worth. The two halves meet on the read's LAST beat:
  that beat pushes the metadata and is the §5.3.4 receipt.
- **The write queue IS the §5.3.2 write buffer**, holding masked store records shaped as
  `LINE_BEATS x {256 b data, 32 b enables}` = `WR_REC_W` 1,152 b, plus a line address, and
  `wr_req_stall` IS `WRITE_BUFFER_FULL`. **The RECORDS live in a `prim_ram_mlab` RING; the queue's
  CONTROL does not move.** A 4-deep file of ~1,150-bit records is the worst shape fabric has and the
  worst shape an M10K has (`ceil(1152/40)` = 29 blocks for four records), and the natural MLAB shape
  at `ceil(1152/20)` = 58 LUTRAM blocks. So the payload is written at a tail pointer on the push and
  read ASYNCHRONOUSLY at a head pointer, while the OCCUPANCY stays exactly where it was -- in the
  same `fifo_reg` instance reduced to its control half (`WIDTH 1`): `wr_req_stall` is still that
  instance's `full_q`, `wr_q_size_q` its `size_q`, `head_valid_q` still says a record is available,
  and the two pointers move on the same push and pop events the counter does, so there is ONE
  occupancy and one source of truth. The ring replaces a head-COMPACTING shift of
  `WR_DEPTH x WR_REC_W` flops with two pointer counters -- entries no longer move, the pointers
  travel instead -- so the wide entry-enable fan-out the `EN_REPL` knob exists to relieve is gone
  from this queue entirely (the knob still applies to the read-side queues, which flop their
  payloads). The swap is schedule-free because the asynchronous head read stands where the shift's
  head tap stood, in front of the same registered beat presenter. The wrapper's same-address input
  contract is discharged by the pointers: `tail - head == size` modulo `WR_DEPTH` every cycle, so
  `tail == head` only at size 0 (empty -- `wr_q_head_valid_q` is low, `take_wr` is false, nothing
  captures the read) or size `WR_DEPTH` (full -- `wr_req_stall` refuses the push, so there is no
  write). `WR_DEPTH` is guarded to a power of two at elaboration, which is what makes the modular
  argument exact.
  The **line addresses are a field of the same queue, kept separately**: head-compacted in FLOPS
  under the SAME push, pop and insertion index and taking their occupancy from that queue's
  `size_q`, because the screen must compare EVERY entry at once and no single-read-port structure
  can serve that. The array is narrow (`WR_DEPTH x LADR_W`), so compaction costs nothing there, and
  keeping it compacted rather than ring-indexed beside the payload leaves the screen's comparand,
  its thermometer and the head address `req_addr_q` takes bit-for-bit what they were.
  The COMPOSE/staging slot where the array's taps merge byte-enable-qualified stays in flops too --
  it is the merge surface, not queue storage.
- **The read-ordering screen** (§5.3.2, §5.4) lives here because this is where the write buffer and
  both read requesters meet: a read head whose line address matches any buffered write does not win
  the arbitration that cycle and the queued write goes instead. The comparison covers the
  **registered write slot** as well as the queue entries, since the enqueue and the entry's
  appearance in the buffer are one event architecturally. It cannot wedge (a screened read yields to
  a write, the queue drains FIFO, the read follows) and it does not weaken the read path's
  unconditional acceptance -- it delays SUBMISSION, never acceptance.
- **The screen's verdict is REGISTERED** -- `{screen_valid_q, screen_match_q}`, the flopped
  ANY-MATCH OR of the five line-address equalities and the comparator bank's only consumer. This is
  the timing cut that ends the bank's cone one rank before the take terms, so the beat presenter's
  load enable, the command register's select and both queues' enables sit behind flops. Registering
  the OR rather than per-entry bits is what makes it head-compaction-immune (the verdict is a
  property of the live SET, which the queue's shift permutes but does not change). `screen_valid_q`
  clears on every read-queue pop and sets one cycle after a head is present, so a verdict is never
  read against a head other than its own -- at the cost of **one warm-up cycle per read head**
  (+1 on every read submission; the timing model registers its screen verdict the same way, on the
  cache side of the boundary -- §5.6.1). **A warming-up read is not overtaken:** a write goes only when
  there is no read head at all or the head carries a valid MATCH verdict, so strict reads-first
  survives at the price of one idle port cycle. The note's freeze argument (Invariants) is why a late verdict
  is only ever conservative -- the set of buffered writes aliasing a queued L1 read is frozen at the
  read's transport entry and only shrinks (older stores are already visible; younger same-line
  stores chain as store secondaries behind the live MSHR instead of entering WRITE_Q) -- and why
  copy-engine reads are carved out of it (no MSHR, no freeze; §5.4 records the non-guarantee).
- **The write burst is head-held and beat-sourced.** The head record stays in the queue while its
  burst plays and the transport presents one beat, advancing on `wr_beat_taken`; the queue pops when
  the LAST beat is LOADED into the presenter, one beat early, which is what lets the next record be
  taken on the cycle that beat is accepted so back-to-back bursts keep the port's
  `LINE_BEATS + 1`-cycle cadence. The one-beat-early pop cannot open an ordering hole: the command
  register is not free until the last beat is ACCEPTED, so a read taken on that cycle reaches the
  wrapper the cycle after, strictly behind the write's final beat.
- **One in-order pairing queue** exists because the wrapper's read-completion channel is
  address-free (Avalon read returns carry no address, deliberately -- the wrapper is the protocol
  layer): the issued-read-address queue, paired head to head against the §5.6.1 in-order return
  property that the wrapper's own pending-id queue already rests on.
- **Queue sizing arguments** are enumerated in `resources/rtl_units/lsu_mem_if.md`, Invariants; the read-side
  depths are the exact §5.3.4 ceiling and the write queue is `lsu_pkg::WRITE_Q_DEPTH` (the restated
  `write_buffer_depth`).
- **The read-over-write ordering-safety argument** (`resources/rtl_units/lsu_mem_if.md`, Invariants) is why the
  reordering cannot break §5.4: a read that DOES overtake queued writes is, by the screen, a read of
  a different line, and cross-line order is not promised.
- **`transport_idle` is the §5.6.1 condition's TRANSPORT half** -- the half `lsu_l1`'s `st_idle_q`
  reports it cannot see. COMBINATIONAL (no `_q`, the `lsu_cluster` `st_idle` classification and its
  reasons: every term is a flop output, so registering it would publish a cycle late and put a
  consumer that ANDs it with `st_idle` on two time bases). Seven terms, one per structure that can
  hold a transaction: neither presenting client valid (`rd_req_valid_q`, `wr_req_valid_q` -- a
  request at the face lands in a queue only next edge, so without them the reduction reads idle on
  the cycle before the work arrives), the read request queue, the issued-read pairing queue, the
  read-response metadata queue, the write buffer's `wr_q_size_q`, and `req_valid_q`. Two terms are
  deliberately absent because another covers them exactly: `fill_beat_valid_q` (the pairing queue
  holds a line through its last beat, and the metadata queue is non-empty from the same edge the
  last beat presents) and the beat presenter's `wbeat_q` (a live burst holds `req_valid_q`, which is
  what covers the final beat after the head record pops at the PENULTIMATE one). **It cannot see
  past the port:** Avalon posts writes and the design synthesizes no write response, so the last
  observable event in a write's life is the wrapper accepting its final beat -- the signal means
  "every write handed to the port, no read outstanding", never "the bytes are in the array". It is
  wires from here to `sm_top` (`lsu_mem_cluster` / `l1_cluster` `mem_transport_idle` ->
  `lsu_cluster` / `copy_mem_smem_cluster` `st_mem_transport_idle` -> `sm_top`/`soc_top`
  `mem_transport_idle`), and is never folded into `st_idle` at any level: the cache and transport
  halves stay separately reportable and a consumer that wants the whole condition ANDs them.
- **Sim mirror:** `ExternalMemoryInterface` / `FixedLatencyMemory`
  (`sim/include/gpu_sim/timing/memory_interface.h`), accessor by accessor -- the mapping table is in
  the header. **One registered interpretation:** `rd_slot_staged` is post-flop here where the sim's
  peek is pre-flop, so a second client's yield decision is combinational one cycle earlier, in the
  cluster that muxes the two clients onto the slot wires (the comment on the `rd_slot_staged` port;
  `resources/rtl_units/lsu_mem_if.md`, Contract).
- **Status / ladder:** L0; **L1 complete** -- the composed smoke TB plus the directed suite, its
  bound SVA (`formal/lsu_mem_if_sva.sv`) and 7 mutation arms, all in both X modes (settle authoring
  pass, 2026-08-05); **L2** (`tb/replay/replay_lsu_mem_if.cpp`, from the MEMORY capture stream, with
  a third `write-swap` ordering arm on the workload fixture) and **L3**
  (`tb/lockstep/lockstep_lsu_mem_if.cpp`, against the sim's `FixedLatencyMemory` object, with
  `dut-input-drop` / `ref-value` comparator self-checks -- the freeze-keyed arms do not apply to a
  boundary with no stall pin), both at composed `lsu_mem_cluster` scope. L4 is P17 -- harvested
  2026-08-05 on the pre-narrowing shape (ALL PASS -- 0 M10K / 0 DSP / 4,634 ALM / 12,170 regs,
  +0.567 ns) and again 2026-08-08 on the narrowed transport with the registered screen verdict
  (3,716 ALM / 8,502 regs, +0.711 ns). **The MLAB round HARVESTED 2026-08-09 -- all assertions pass:
  mlab == 58 exact (`ceil(1152/20)`, 4,608 implementation bits = 4 x 1,152 with no padding),
  580 ALMs used for memory, 0 M10K, 0 DSP, 2,363 ALM / 3,899 registers, setup slack +0.532 ns.**
  Against the flop-queue baseline that is **-1,353 ALM (-36%) and -4,603 registers** (the predicted
  net was -4,604: 4,608 payload flops out, two 2-bit pointers in). By entity, `lsu_mem_if` is
  1,714.6 ALM / 1,986 regs, of which `prim_ram_mlab:u_wq_rec` is 580.5 ALM / 58 MLABs / 2 flops; the
  `fifo_reg:u_wr_q` control half is down to **3.5 ALM / 5 registers**. The RAM summary confirms the
  1:1 mapping again at a second width -- Type MLAB, Simple Dual Port, 58 blocks, 0 M10K, RDW mode
  columns empty, a `.mif` attached -- and here the read stayed **unregistered** (`Port B Output
  Registers: no`), the opposite of what the fitter chose for the MSHR banks, because this consumer's
  capture flop sits behind a beat slice rather than directly on the read. Slack dipped 0.711 ->
  0.532; the predicted LUTRAM cone did NOT lead. The worst family is the wrapper FSM's beat-advance
  enable (`state_q.MBW_WRITE` -> `wbeat_q[0]~0`, fan-out 288, into `req_wdata_q[*].ena`) -- two
  logic levels, 66% interconnect -- i.e. the presenter's control cone, not its data source.
  **The L1 and L3 collateral carries the registered screen verdict's read-submission timing** (the
  +1 warm-up the timing model now also charges, §5.6.1) — the whole `lsu_mem_if` suite is green;
  L0, the L2 replays and the mutation arms were never affected.
- **Three registered sim-vs-RTL divergences,** all rooted in `FixedLatencyMemory` modelling a
  latency and no port, all measured with numbers by both harnesses and all ACCEPTED FLATLY (verdict
  register: the fixed backend is a latency calibration stand-in; the residual is decomposed and
  pinned at the composed pins; `lockstep_lsu_mem_if.cpp`'s header states the arithmetic):
  **D1** the write ack is `external_memory_latency_cycles - 7` cycles EARLY here, because §5.6.1
  synthesizes it at final-beat acceptance while the sim gives a write the full latency;
  **D2** write throughput is one burst per `LINE_BEATS + 1` cycles with a real `wr_req_stall`,
  against the sim's unbounded one per cycle and a stall wire that is never driven;
  **D3** read return bandwidth is one line per `LINE_BEATS` cycles against the sim's one per cycle.
  Reads are otherwise EXACT up to the screen's warm-up cycle below.
- **The screen's warm-up is a shared charge, placed differently:** the registered verdict costs
  one warm-up cycle per read head on both machines (§5.6.1), the RTL's inside the transport and the
  timing model's inside `L1Cache` ahead of its request slot; the composed structural read depth is
  **9** cycles (client stage -> metadata head), and a bus model at delay `(L + 1) - 9` puts the two
  metadata heads on the same cycle. Sustained cadence is unaffected -- the read command period at
  the Avalon face stays 2 cycles and the return period stays `LINE_BEATS`.

### `core/lsu_mem_cluster.sv`

The composition of `lsu_mem_if` and `mem_bus_wrapper`: the whole path from the L1 / copy-engine
client face to the f2h_sdram port. **Wires only, no logic** -- like the tensor composition nodes, it
exists because the two halves are only checkable together (the transport's client face means nothing
without a real bus; the wrapper's SM face means nothing without a real client) and because it, not
either half, is the fit-probe unit.

- **Status / ladder:** L0, and the DUT of everything the path has: the `tb/lsu_mem_if/` smoke TB and
  directed L1 suite (with both bound SVA checkers and the transport's mutation arms, whose mutant
  DUT is a copy of THIS node -- `tb/lsu_mem_if/mutants/lsu_mem_cluster_mut.sv`), the L2 replay, the
  L3 lockstep, and the P17 probe (P17 HARVESTED 2026-08-05: ALL PASS -- 0 M10K / 0 DSP / 4,634 ALM / 12,170 regs, +0.567 ns (150 MHz closed standalone)).

### `core/lsu_l1.sv`

The L1 data cache **CONTROLLER** (spec §5.2.1, §5.3, §5.3.1--§5.3.4, §5.6.1): the unit that turns the
six §5.3 flows into cycles. It owns **no storage and no datapath width** -- it instantiates nothing at
all -- and every array, file, ledger and queue in the L1 is a sibling it paces. Sim mirror: `L1Cache`
(`sim/src/timing/cache.cpp`), whose `process_load` / `process_store` / `grant_fill_install` /
`drain_chain_head` resolve inside one tick against `tags_.current()`, where each of those
reads is a pipelined sub-unit here.

| Contract point | Value |
|---|---|
| Client command in | REGISTERED forward, ONE registered slot (§5.3.3): `{is_store, line addr, size, signed, lane mask, 32 byte offsets, tag}`, plus `cmd_wbeat_q` -- the store payload's EIGHT-LANE BEAT BUS, an asynchronous LUTRAM read of the producer's registered {slot, beat} address. The controller keeps **no copy** -- it reads the producer's slot at the cycles it needs it (the tag lookup at C, `alloc_meta_q` at the allocate cycle, the array's operand record at the grant), which is what makes §5.3.3's "memoryless command consumer" literal |
| Payload beat bus | `cmd_wbeat_q` in, `cmd_dtake` out (COMBINATIONAL backward, one pulse per store attempt that consumes its payload: `grant_hit && SCATTER`, or `ms_alloc_valid && store` for a chained miss). Beat 0 stands with the presented command; after a `dtake` at cycle D the producer stands beat `p` during `D+p`. A bounced attempt takes no `dtake`, so beat 0 is still standing for the re-presentation. THE PAYLOAD NEVER ENTERS THE RANK |
| Client backward | `cmd_stall` (COMBINATIONAL) = `busy_q \|\| tg_cmd_stall`. Held for the whole attempt, so the slot is stable for the reads above |
| Client outcome out | REGISTERED forward `cmd_done_q` / `cmd_retry_q` / `cmd_reason_q`. A retry has exactly TWO causes, both needing a fresh tag verdict: `LINE_PINNED`, and a stale verdict (a fill installed into the command's set mid-attempt). `PORT_BUSY` / `MSHR_FULL` / `WRITE_BUFFER_FULL` wait in place instead |
| Writeback | `gb_valid_q` = the array's `out_valid_q` qualified by `out_op_q == GATHER`; the data, mask and tag go from the array to the gather buffers WITHOUT entering this unit |
| Lookup pipeline | C present (tag + pin MISS query, both off the client slot) -> C+2 verdict (the LINE_PINNED conjunction meets: valid AND different tag AND pinned; the store fork and the chain answer are registered here too) -> C+3.. act -> C+4.. the array command rank's presentation. ONE command in flight. (C, not N: N is reserved for §5.3's phased beat count throughout this unit) |
| **Disposition (§5.4)** | **Residency is not the hit condition.** An access is served in place only if the tag HITS **and** the MSHR's same-line scan (`ms_alloc_merge`) is empty; a resident access whose line still has an un-drained chain allocates a SECONDARY and drains at its turn, on the same machinery a miss-derived secondary uses. The tag answers HIT from the install onward while the chain keeps draining, so the tag alone would let a younger same-line access pass an older secondary — the reordering §5.4 *Guaranteed* forbids. Two consequences at the allocate: it is HELD for the one cycle a chain-closing pin clear is presented (a release is visible to the scan for one cycle after the clear is committed, so a merge there would orphan itself behind a dropping pin), and it BOUNCES if the live scan shows the chain gone under a latched chaining disposition (which would otherwise allocate a store PRIMARY, the one entry §5.3.1 forbids). Both read flops or the same comparator bank the chain-growth verdict already reads live; neither reaches the rank's load cone. Chain length is bounded by NUM_MSHRS, and the (n+1)-th same-line access waits on `MSHR_FULL` |
| **Array command rank** | The one registered rank between every requester and `l1_data_array`'s command port: op, compose-only, size, signed, mask, row, 32 offsets and tag, plus the presentation valid and the drain bookkeeping the grant needs — **318 flops**, the record's PAYLOAD HALF having moved onto the beat pin below. **Loaded** on the arbitration's decision, **held** while the array refuses, **freed** by the grant; reloadable on any cycle it is empty or is being granted, so the port's cadence is unchanged. It exists because without it the client slot, the MSHR's same-line comparator bank, this controller's steering and the array's grant rule stack into one period — P23 round 1 measured that path at 8 levels / 10.8 ns |
| Array payload pin | `ar_payload_beat_q`, 256 b, NOT a rank field: a 2:1 between `cmd_wbeat_q` (client scatter) and the MSHR's payload column read (store-secondary drain), with beat `p` standing during grant+`p` off a burst counter registered on the array grant. The SOURCE and the drained entry's INDEX are captured AT the grant and read live only on the grant cycle itself — the rank is reloadable on that cycle, so from grant+1 `ar_src_q`/`ar_rel_idx_q` describe the successor and a live read would switch the stream mid-payload. The counter needs no arbitration: the array's earliest regrant is grant+N with N >= BEATS, so a walk always retires before the next grant restarts it |
| MSHR payload write | `ms_pay_wr_valid_q` / `_beat_q` / `_data_q` (REGISTERED forward): a chained store secondary's four beats captured off `cmd_wbeat_q` and presented one column per cycle over the four cycles after the allocate. No index on the face — the file addresses them with its own last-allocate index, and the client cadence (allocates no closer than five cycles) keeps a burst inside one allocate's window |
| Fill FSM | `F_IDLE` (skid head is a line's first beat -> one entry read) -> `F_DESC` (capture the line's set and tag, 26 flops) -> `F_PIN` (the §5.3.3 defer query every cycle; a pinned set PARKS the fill at the skid head) -> grant -> `F_INSTALL` (re-read the entry every cycle so `erd_meta_q` is live for the replay) -> completion (tag install + the primary's GATHER replay) -> `F_PDRAIN` only if that grant was refused |
| Port arbitration | FILL > PDRAIN > SDRAIN > HIT, one priority select per cycle at the **rank's load point**, on flop-only terms (the store fork rides `act_merge_q`, not the MSHR's live comparators). Never preempts and never re-decides: an operation in the rank is committed, so a fill that becomes ready behind a waiting hit follows it onto the network. At most one operation is pending between the decision and the port, so the §5.3.1 priority still names which operation the network serves next |
| Write-through record | `mem_wr_req_data_q` / `_be_q` ARE the accumulator: the array's compose tap is merged in place across a scatter's tap run under the taps' own byte enables -- a later beat's byte REPLACES an earlier one's, matching the bank write port. The reason is **AGREEMENT, not a value rule** (§5.3.2): two beats of one store may name the same byte, and while §5.2 leaves that byte's VALUE undefined it does not license L1 and external memory holding DIFFERENT bytes there; the record and the line the same pass installed are two views of one store, so the record replays what the port actually did. A bitwise OR across beats would fabricate a byte the port never wrote and split the two views apart. The per-byte AND-OR WITHIN a beat is the merge itself and arrives already resolved in the tap's products. **The run is delimited by the ARRAY, not counted here:** `tap_run_q` is a single first-beat-detect flop (set by a run's first tap, cleared by its `tap_last` -- the RUN and not the grant arms it, because with two records in flight a successor's grant lands inside its predecessor's tap window) selecting the first beat's clear-what-it-does-not-name init, and the target slot goes valid on `ar_tap_valid_q && ar_tap_last_q`. The controller holds **no** beat arithmetic for the tap run, so the accumulate is correct for every walk length the port can run. `WRITE_BUFFER_FULL` is the transport's `wr_req_stall` read the cycle it would be staged. **TWO RECORD SLOTS, the transport's write slot being the head and `sh_*_q` the shadow.** A run whose face is clear accumulates straight into the head and is staged at G+N+4; a run whose face is still occupied takes the shadow and is handed over **wholesale** the first cycle the head drains -- a LOAD ENABLE on the head's flops, never a multiplexer, so nothing combinational reaches the transport's pins. The hand-off is in order, so records reach the port in scatter-grant order and §5.4's same-line ordering is untouched. Only ONE accumulation is ever live (grants are >= N apart, taps end at G+N+3), so the merge state stays single. Admission is the **record ledger** `wrec_v_q` / `wrec_line_q`, a two-deep in-order queue of reserved-but-not-accepted records' LINE ADDRESSES, popped at the transport's accept; a scatter is not requested while two reservations stand, and the occupancy is flops, so the rank's load cone never reaches the transport. **The reservation is taken at the SCATTER's rank load but the ledger entry arrives one edge later**, from `ar_line_q` rather than from the `ld_line` arbitration mux the load itself takes -- composed (P27) that mux's output reached the ledger through the data array's combinational `cmd_stall` and the load decision, a 6-level / 9.201 ns leg, and the re-source makes the ledger's write flop-to-flop. `wrec_pend_q` is the reservation for that one cycle and BOTH readers scan it, so nothing observes the gap: the admission gate counts it as occupancy, and §5.4's read hold compares it against `ar_line_q`, which holds the reserving command's line for exactly that cycle (a successor's rank load lands only on the edge that ends it). The pending bit cannot back up -- every cycle it is set, that cycle's edge pushes it. Two slots sustain one record per ceil((N+5)/2) cycles -- under the client face's own rate at every N, which is what takes the write path out of the store's period |
| **§5.4 read hold** | The ledger's line addresses close the read-ordering screen's cache-side blind spot. §5.3.2's screen lives in the transport and sees a record only from the cycle the head slot publishes it, so a record still being composed from the tap, parked in the shadow slot, or merely reserved by a scatter in the rank is invisible to it — and a same-line miss allocating there would issue its external read past a write it must follow. The ALLOCATE (where the read is issued) therefore waits while a ledger entry the screen cannot yet see names the command's line: entry 1 always, entry 0 only while the head slot is not valid, because records reach the transport in order so entry 0 IS the head slot's record whenever the head slot is valid. The hold releases exactly as the screen takes over, and cannot wedge — records drain to the transport with no dependence on the client face. It holds the miss COMMAND where §5.3.2 holds a queued READ: inside the cache the read has no existence apart from its allocate |
| MSHR release | Presented one cycle after EVERY drain's GRANT, not its completion, load and store alike -- the array latched the operand record at the grant, so the metadata is already consumed. A STORE secondary's drain is still reading its payload columns out of the MSHR through grant+3, which outlives the release, but that read cannot collide with a reallocation's write: the payload plane is column-banked per entry and the two walks are offset, the replay reading column t-grant at cycle t while an allocate at cycle A writes column t-A-1, so a same-{entry, column} coincidence would need A = grant-1 -- an allocate into an entry still valid at its own drain's grant, which the file never offers. Everything the release needs (index, last-member bit, line address) was captured into the command rank at its load. The candidate is blocked for three cycles after the rank takes it (rank holds it / release presented / candidate rank still pre-release), or the registered command would let the same entry drain twice. The chain pin rides the same release, because it protects the line's residency for the drain's ARRAY access, which the grant already committed. Its clear is suppressed by a chain-growth verdict that is an INDEX EQUALITY -- `l1_mshr`'s `alloc_tail_idx` (which entry a merging allocate would link onto) against the entry the rank is about to release, `$clog2(NUM_MSHRS)` bits off two registers. Three terms cover three cycle groups (this cycle, and the two the last-member bit was blind to), so the clear is qualified on the grant cycle itself as well as across the rank's wait |
| Status out | `st_idle_q` (§5.6.1's kernel-completion condition, CACHE SIDE only -- see the flag below), `mem_transport_idle` (COMBINATIONAL, `lsu_mem_if`'s `transport_idle` by wires: the same condition's TRANSPORT half, carried BESIDE `st_idle_q` and never folded into it) and `st_stall_q[3:0]` (PORT_BUSY / MSHR_FULL / WRITE_BUFFER_FULL / fill-conflict, for the §5.3 counters) |

- **Every presented value is a REGISTERED value.** Each sub-unit input is one of this module's flops,
  a sibling's `*_q` output, or a pure slice of the client slot (the producer's flop output); the only
  combinational logic between a flop and a sub-unit pin is valid qualification and priority
  selection. That is what keeps the module clear of the loop the siblings' port comments warn about --
  nothing presented is ever a function of a backward wire the same sub-unit drives that cycle. **The
  array command port gets more than that: a rank of its own** (above), so nothing combinational from
  the client slot, the MSHR's interrogation outputs or the fill FSM reaches an array pin. The array's
  `cmd_stall` lands on the rank's LOAD ENABLE and on nothing else.
- **The same-row fill interlock.** A command may not enter the rank while an install into its row is
  pending, because the array's turnaround rule releases a same-row reader the cycle AFTER the
  writer's final compose write -- which for an install, whose run is a fixed four beats, is exactly
  its completion cycle -- so without the interlock a HIT could be granted the moment the eviction
  lands and extract the wrong line. The attempt waits, and the same install's tag write then bounces it
  through `TAG_STALE` one cycle later; the two terms are contiguous, so no cycle of the install's
  window is uncovered.
- **The pin's set and clear can never collide**, discharging `l1_pin_file`'s same-set input contract
  structurally: a set is registered off a FILL grant and a clear off a DRAIN grant, and both are
  grants of the array's single command port.
- **THE SIX TIMELINES.** Three symbols: **C** = the client slot's presentation cycle, **B** = the
  cycle a fetched line's LAST beat is accepted on the bus, and **N** = that operation's §5.3 phased
  beat count at the lane↔line port (`N in [4, 16]`, floor 4). N is a property of the operation's own
  lanes, so a constant carrying an N is **exact whenever each of the operation's phases stays inside
  one quarter** -- the unit-stride and sparse cases, and every case any measured workload produces --
  and grows beat for beat with the quarter spread otherwise. The **fill/install constants are always
  exact**: a fill's presence is the identity, so its run is a fixed four beats. Stated once here and
  once in `resources/rtl_units/lsu_l1.md`, Schedule; every downstream consumer keys off these numbers.

  | Flow | Schedule |
  |---|---|
  | Load hit | lookup C, verdict C+2, rank load C+3, array grant C+4, **writeback presented C+N+7** (C+11 at the floor). "Hit" is the DIRECT disposition -- resident AND no live chain; a resident access over a live chain runs the secondary row below |
  | Load miss (primary) | accepted C+3 (allocate), read request C+4; install rank-loaded B+4 and **granted B+5**, array writes B+8..B+11, **install completes B+12** (tag installs here -- all exact), primary GATHER rank-loaded B+12 and **granted B+13**, **lanes written B+N+16** (B+20 at the floor) |
  | Load secondary | accepted C+3; granted its PREDECESSOR's N cycles after that predecessor's grant (B+17 behind a primary granted at B+13 whose walk was the floor), **lanes written grant+N+3**. Identical whether the lookup missed or found the line resident with the chain still draining |
  | Store hit | rank load C+3, grant C+4, array updated by C+N+6, taps C+8..C+N+7, **record staged C+N+8** (C+10 / C+8..C+11 / C+12 at the floor) -- or C+N+9 when the run took the SHADOW slot, which is reachable only while an older record still holds the transport face |
  | Written-around store miss | identical, array write suppressed -- the tap is the store's whole effect |
  | Store secondary | accepted C+3 (miss-chained or resident-chained alike); drained as a SCATTER its predecessor's N cycles after that predecessor's grant (5 rather than 4 at the beat floor, the record path's own rate), array updated grant+N+2, record staged grant+N+4 (grant+N+5 via the shadow), entry released grant+1 |

  Sustained rates: one client command per **6** cycles when it consumes the port at the beat floor
  (per 5 when it only allocates), one **store at that same 6** -- the two record slots sustain one
  record per ceil((N+5)/2) cycles, under the face's rate at every N, so the write path no longer sets
  the store's period -- one chain member per **its own N** (a STORE chain per 5 at the floor).
- **The controller's registered schedule terms, ALL ADOPTED INTO THE TIMING MODEL** (each was decided
  here and registered, none absorbed silently; the list stands as the authoritative statement of the
  RTL's schedule and as the ladder rebuild's timing-claims input, and every "against the model's X"
  below names the shape the model used to have): load-hit latency
  C -> C+N+7 against the model's C+N (2 verdict + 1 disposition + 1 command rank + the array's own 3
  -- the DIVERGENCE IS THE SEVEN, the walk itself being the model's own charge);
  client acceptance one per 6 cycles for a port-consuming command at the floor (the port's own
  ceiling is N, and the attempt retires at the array grant because a bounce is still possible after
  the rank's load);
  store cadence **the client face's own** (the second record slot removed the write path from the
  store's period, so the store carries no divergence beyond the client cadence above; the model used
  to price a store at N+6 and its variant arm at N+1, and the one cycle that stood against that arm
  was the face's outcome-at-grant, not the record path); the fill schedule above; chain drain one member per
  its own N (**unchanged by the rank** -- it adds latency per drain, not period, because the
  candidate's 3-cycle promotion and the port's N-cycle regrant still gate the successor and the
  rank's load overlaps both -- except a STORE chain at the beat floor, which the record path paces at
  5 rather than 4);
  **every install pins**, where the model used to pin only a chained fill and now pins unconditionally
  with the same chain-growth suppression;
  **resident secondaries** -- a resident same-line access over a live chain is priced here at its
  chain turn and costs an MSHR entry, where the model used to serve it as a hit off residency alone;
  the model now takes the same spec-literal chaining fork (§5.4), with the RTL's two allocate-side
  guard cycles modeled as a live-tail re-read and a one-cycle refusal -- registered MECHANISM
  divergences, schedules aligned;
  **the §5.4 read hold** -- a same-line miss's allocate is deferred while a write-through record for
  that line is still inside the cache, invisible to §5.3.2's screen. The model's original register
  here ("its screen and its record sit on the same side of the boundary, so it needs no hold") was
  REFUTED: the model's screen scans the write buffer, not the compose pipeline, and only the old
  store cadence was ordering the pair. It now carries `record_blinds_read`, the exact analogue,
  holding the allocate and counting `record_read_hold_cycles`.
- **FLAGGED, not decided here:** launch-boundary invalidation stays reset-only (the spec defines no
  invalidate operation). `st_idle_q` still carries only the cache half of §5.6.1's condition, but
  the transport half is no longer missing: `lsu_mem_if` exports `transport_idle`, which travels
  beside this pin all the way to `sm_top` rather than being folded into it.
- **Status / ladder:** L0 green (`rtl_lint_lsu_l1`, `rtl_lint_lsu_l1_eight`,
  `rtl_lint_lsu_l1_wide_beat`, `rtl_yosys_smoke_lsu_l1`); smoke TB landed (`tb/lsu_l1/`, 16 cases /
  1,090 assertions, both X modes -- the standalone stub suite); the settle-first window stays OPEN
  for the directed/SVA/mutation/L2/L3 rungs. **L4 CLOSED: P22 round 3, 0 M10K / 0 DSP / +0.161 ns --
  150 MHz standalone** (round history in the probes README).

### `core/l1_cluster.sv`

The whole L1 data cache as one hierarchy node: `lsu_l1` + `l1_tag_array` + `l1_pin_file` + `l1_mshr` +
`l1_data_array` (+ `l1_bank_array`) + `l1_fill_skid` + `lsu_mem_cluster`. **Wires plus the §5.3.4
two-client arbitration and nothing else** -- the `lsu_mem_cluster` / `tensor_core_cluster` posture.
Four faces cross the boundary: the coalescer face (§5.3.3), the COPY-CLIENT face (§5.3.4), the
Avalon-MM face (§5.6.1, `lsu_mem_cluster`'s verbatim) and the status face.

- **The copy-client face is the node's only logic**, and the transport stays internal ("the L1 owns
  the port"). Four groups: the REGISTERED request (`copy_rd_req_valid_q` / `_addr_q` / `_id_q`, the
  client's FULL transport id), muxed onto the transport's read slot under STRICT CACHE PRIORITY; the
  YIELD wire `copy_rd_slot_staged` (COMBINATIONAL backward); the response-metadata head
  (`copy_resp_*_q`) with its pop ORed into the cache's; and the fill-beat channel exported
  unmodified (already id-screened at every consumer). **Why the losing mux arm is unreachable, which
  is load-bearing:** the read slot has no backward wire, so a dropped request would be LOST and its
  line buffer would wait forever. What rules that out is
  `copy_rd_slot_staged = ms_alloc_valid && !ms_alloc_merge` -- *exactly* the term `l1_mshr` flops
  into `rd_req_valid_q`, i.e. the cache's STAGING decision -- so a client that stages only on cycles
  it reads low presents only on cycles the cache does not. That is the same information the sim's
  pre-flop `next_read_request_staged()` peek carries, which is what `lsu_mem_if`'s `rd_slot_staged` port comment
  asks the muxing cluster to produce; `mem_rd_slot_staged` (post-flop, either client) survives beside it
  as an observability pin. **That expression is a RE-DERIVATION and is pinned, not trusted**:
  `l1_mshr` computes the same term privately from its own `alloc_valid_q` / `tail_hit`, nothing holds
  the two equal, so the cache's own un-muxed claim is exported beside it as `cache_rd_req_valid_q`
  and the equality `cache_rd_req_valid_q == $past(copy_rd_slot_staged)` runs on every cycle of every
  composed scenario. The two response pops are DISJOINT BY ID RANGE, which is what lets them be ORed
  with no arbiter. `copy_resp_addr_q` has **no consumer** -- the client routes by id alone --
  and is carried for the settle-time replay and SVA collateral at this face; `copy_mem_smem_cluster`
  leaves the pin open.

- **Three edges bypass the controller deliberately**, each a datapath it has no business widening:
  the fill BEATS (skid head data straight into the array's install port, the array's
  `fill_beat_taken` straight back as `head_pop` -- the controller sees only the head's index and beat
  number); the EXTRACTED BEATS (the array's `wbb_*_q` wb beat rank straight to the gather-buffer
  data face, with `out_mask_q` / `out_tag_q` alongside on the control face; the controller
  publishes only the qualified control valid `gb_valid_q`); and the EXTERNAL READ REQUEST (`l1_mshr` drives the transport's read slot
  directly, because the id IS the index the file just picked -- the one edge on which RTL and the
  timing model agree exactly; the copy client's request joins it at the slot mux above, not inside
  the controller).
- **Three elaboration guards pin the geometry** where four parameterizations meet:
  `BEAT_LANES * WORD_W == AVL_DATA_W` (a lane↔line beat and a transport beat are the same bytes),
  `LANES / BEAT_LANES == LINE_BEATS` (an install run pops exactly one line), and
  `NUM_MSHRS <= MAX_READ_IDS`. The first two pin `BEAT_LANES` to 8 at the shipped word size, so the
  node's free knobs are `LINES`, `NUM_MSHRS` and the tag widths.
- **`BANKED` (default 1) is named through to `l1_data_array` and nothing else.** The node holds no
  guard of its own for it -- the array owns the quarter-shape legality check -- and no other leaf
  depends on it, because the controller reads the walk's length off the array's own end markers
  (`tap_last_q`, `out_valid_q`) rather than counting beats. Setting it to 0 at this node is therefore
  the whole revert path to the unconditional whole-line port.
- **Status / ladder:** L0 green (`rtl_lint_l1_cluster`, `rtl_lint_l1_cluster_eight`,
  `rtl_lint_l1_cluster_512`, `rtl_yosys_smoke_l1_cluster`); smoke TB landed (`tb/l1_cluster/`, 11
  cases / 1,209 assertions, both X modes -- the flat-memory end-to-end suite that caught the two
  composed-only corruption bugs, both fixed in the array-command-rank round); settle-first window
  OPEN for the remaining rungs. **L4: resources CLOSED (40 M10K exact / 0 DSP, all four rounds, plus
  `mlab == 188` exact from the 2026-08-09 MLAB round -- 130 MSHR + 58 write ring, with the M10K count
  unmoved because MLABs are LABs spent as memory); timing INFORMATIONAL by user decision 2026-08-08**
  (the composed-cluster posture -- see the probe row). The MLAB round measured **14,714 ALM /
  12,139 regs (-4,389 / -12,567 vs round 3) at -1.973 informational slack (+1.015 better)**, with the
  violator family still `l1_data_array`'s own gather AND-OR (`bg_off_q` -> `md_word_q`) and no cone
  from either conversion.

### `core/lsu_agen.sv`

**Load/store ADDRESS GENERATION** (spec §5.1): the bank of 32-bit adders that turns one warp's
operand vectors into the per-lane effective addresses the coalescer groups by line, walked
`BEAT_LANES` lanes at a time and pushed straight into `lsu_addr_fifo`. **Standalone** -- it
instantiates nothing. Sim mirror: `LdStUnit`'s address-generation phase
(`sim/src/timing/ldst_unit.cpp`), whose `cycles_remaining_` countdown of `ceil(LANES / units)`
cycles is here made structural -- the count IS the beat walk, and the entry reaches the FIFO a beat
at a time instead of whole.

| Contract point | Value |
|---|---|
| Operand face in | `op_*_q`, REGISTERED forward from dispatch / operand collect -- **PROVISIONAL**: that boundary does not exist in RTL, so the group is the sim's `accept(DispatchInput)` shape as wires and is revisited at operand-collect bring-up. `op_valid_q` is a ONE-CYCLE presentation made on any cycle the state graph is IDLE -- which includes the previous operation's drain cycle, so a presentation may legally land while `busy_q` is still high. Every field is held stable through that operation's **LAST SELECT** cycle and no longer; nothing is read off the pins on the drain cycle, because the successor accepted there already owns them |
| Occupancy out | `busy_q`, REGISTERED status -- **not** a stall wire: the producer spaces presentations off the scheduler's `unit_busy_[LDST]` countdown rather than presenting and being refused. It spans **BEATS = 4** cycles of the operation's **BEATS + 1 = 5** cycle occupancy at the shipped shape and covers the deferred wait and the walk indistinguishably |
| Push faces out | `g_*` (global) and `s_*` (shared, §2.4's SHLD/SHST routing), REGISTERED forward and **GUARANTEED-ACCEPT**. The record wires are SHARED between the two faces -- one set of data flops driving both ports, `op_is_shared_q` selecting which face's VALIDS fire -- because a single walk is in flight at a time, so the fork costs a mux on a valid rather than a second 512-bit register. The `s_` face is TB-terminated until the SMEM cluster takes it at integration |
| Entry gate in | `g_entry_free_q` / `s_entry_free_q`, REGISTERED occupancy from each FIFO, read ONCE **before the walk starts**. An operation presented while the target FIFO is full is HELD rather than started, which is what makes the push face guaranteed-accept: the alternative -- starting and stalling mid-beat -- would turn the push into a ready/stall boundary, put the operand-hold contract on a variable window and hand the FIFO a partial entry to account for |
| Meta record | `{warp, dest, is_store, size, signed, active mask}` = **44 b** at the defaults, presented on the SAME CYCLE as the FINAL beat's push. The layout below the warp tag is `lsu_pkg::agen_meta_t` (41 b), which `lsu_addr_fifo` and `smem_front` unpack; the warp tag above it is a unit parameter |

- **The two-stage walk, and what the rank costs.** A walk generates `BEATS` beats through two ranks:
  SELECT registers beat k's `BEAT_LANES`-wide slice of each operand vector (`sel_base_q` /
  `sel_data_q`, **2 x 256 b**, not 2 x 1,024), and ADD meets the registered pair with the adder bank
  one cycle later. The rank exists because a 4:1 select over two 1,024-bit vectors in series with
  32-bit carry chains and a 512-bit record load measured 6.22 ns against a 6.667 ns period (P24
  round 1). The select runs one beat AHEAD of the add, so THROUGHPUT is unchanged at one beat per
  cycle; what it costs is one cycle of OCCUPANCY (the last select is followed by a drain cycle in
  which the add rank finishes alone). Beat k selects on cycle A+k and pushes on A+2+k.
- **The drain cycle is SHARED, and everything the add rank needs is staged onto the select edge.**
  The state graph is back in `AGEN_IDLE` for the drain, so a waiting successor is ACCEPTED on it:
  the back-to-back accept cadence is **BEATS**, successive walks overlap by a cycle, and every
  `op_*` pin names the SUCCESSOR while this operation's final beat and meta record are still being
  formed. The wide vectors are safe (a beat's slice is registered at its own select), but every
  op-scoped SCALAR the add rank reads has to be staged the same way -- the immediate (`sel_imm_q`),
  the face (`sel_shared_q`) and the meta record, which is captured on the operation's own
  `sel_last`. Read straight off the pins on the drain cycle they name the successor, which tags a
  completing entry with the next operation's warp and makes §5.2's entry-retire pulse decrement a
  warp that never issued it. `tb/lsu_agen/`'s abutting cases drive exactly this spacing; `Model`'s
  looser BEATS+1 spacing cannot distinguish the two.
- **The unit owns no copy of anything wide.** The 1,024-bit operand vectors stay upstream and are
  read a slice at a time under the producer's hold contract; the result goes straight out onto the
  push face. The whole warp's 32 addresses never exist at once anywhere in this unit.
- **Why the meta record is LAST.** A visible meta head IMPLIES its entry's `BEATS` beat records are
  already queued ahead of any later entry's, which is what lets the coalescer pop `BEATS` beats
  unconditionally with no per-beat valid check. Put the meta first and the implication runs
  backwards. See `core/lsu_addr_fifo.sv`, where the invariant is load-bearing.
- **Two schedule points the timing model shares** (`A1` / `A2`; the header's schedule and invariant
  list): an operation presented while the target FIFO has no free entry is held BEFORE the walk starts (`A1`) (`LdStUnit` arms
  its walk only once its admission gate passes; neither machine loses the operation); and
  occupancy is **BEATS + 1, not BEATS** (`A2`) -- the select->add rank's drain cycle
  (`LSU_AGEN_DRAIN_CYCLES`), which is latency rather than throughput and is what bought the
  150 MHz closure the one-rank form did not reach.
  The accept CADENCE stays at BEATS, since successive walks share that drain cycle.
- **Status / ladder:** L0 (`rtl_lint_lsu_agen`, `rtl_lint_lsu_agen_wide_beat`,
  `rtl_yosys_smoke_lsu_agen`); L1 **SMOKE only** -- `tb/lsu_agen/`, both `--x-assign` modes -- under
  the open settle-first window, so directed L1 scenarios, SVA and mutation arms are owed at settle;
  L2 additionally needs a boundary capture at the dispatch face, which does not exist.
  **L4: P24 round 2 HARVESTED 2026-08-09, all assertions pass -- 13 M10K / 0 DSP / 1,710 ALM /
  3,130 regs, +1.144 ns, 150 MHz CLOSED.** The blocks are `lsu_addr_fifo`'s (the pair is fit
  together -- see the probe row); this unit instantiates no storage, and `DSP == 0` is an assertion
  rather than a formality, the eight 32-bit adds having to stay carry chains on a device whose 112
  blocks are entirely the tensor array's.

### `core/lsu_addr_fifo.sv`

The load/store **DECOUPLING FIFO** (spec §5.1), beat-shaped: the queue that lets address generation
fill an entry and move on while the cache side consumes entries asynchronously. `ENTRIES` = §5.1's
architectural 4, each entry one warp's 32 addresses, 32 store words and one meta record.
Instantiates `common/fifo_ram` (and through it `prim/prim_ram_sdp`) for the beats and
`common/fifo_reg` for the meta sideband, and nothing else. Sim mirror: the timing model's
`RegFifo<AddrGenFIFOEntry>` between `LdStUnit` and `CoalescingUnit` -- same depth, deliberately not
the same shape.

| Contract point | Value |
|---|---|
| Beat store | `fifo_ram` at `ENTRIES*BEATS = 16` rows x `2*BEAT_LANES*WORD_W = 512` b -- one BEAT RECORD per producer cycle, so the write port is exactly the width of `lsu_agen`'s adder bank with no serializer between them. The sim's flat entry (32 addresses + 32 store words = 2,048 b x 4 = ~8.2 K flops) is what this shape refuses to spend against the tree's binding constraint, the ALM ledger |
| Meta sideband | `fifo_reg` at `ENTRIES` x **44 b** -- narrow enough to be worth flopping, and the only field group the consumer needs before the beats |
| In | `beat_*_q` / `meta_*_q`, REGISTERED forward from `lsu_agen`'s `g_` (or `s_`) push face taken verbatim, GUARANTEED-ACCEPT -- no backward wire |
| Out | `mh_*_q` (meta head) / `bh_*_q` (beat head), REGISTERED forward, show-ahead (both queues' contract), with `bh_pop` / `mh_pop` COMBINATIONAL backward, each ILLEGAL while its own head is invalid |
| Occupancy out | `entry_free_q` -- the count against the depth, REGISTERED from the NEXT-cycle value so it is exact on the cycle the producer's entry gate reads it -- `entry_count_q`, the §5.1 occupancy the §4.3 warp-scheduler issue gate reads, and `meta_pushes_q`, the meta queue's committed push total (ONE PER ENTRY = one per accepted SIMT op, the grain the sim's `LdStUnit::current_fifo_total_pushes()` counts in) that the same gate subtracts its issued total against. `meta_pushes_q` WRAPS, so that subtraction is modular; its width is one bit above the occupancy's. Both are exported with no RTL consumer yet |
| Occupancy GRAIN NOTE | `entry_count_q` and `meta_pushes_q` count at DIFFERENT events -- the count opens an entry at its FIRST beat push, the push total counts it one walk later at its META push. A §4.3 gate forming `(issued - meta_pushes_q) + entry_count_q` therefore counts a MID-WALK entry twice: an over-count of at most one entry (the producer is serial), never an under-count, so the gate stays safe against overflowing the queue while being one entry more conservative than the sim's during a walk. Making the pair exact would take a second counter incremented on `entry_start` |

- **The load-bearing invariant: a meta head implies its beats.** `lsu_agen` pushes an entry's meta
  record on the same cycle as that entry's FINAL beat, and both queues have the same one-cycle
  show-ahead push latency, so the cycle a meta record becomes the meta head is a cycle on which ALL
  `BEATS` of its entry are resident ahead of any later entry's. The consumer may therefore pop
  `BEATS` beats unconditionally on sight of a meta head -- no per-beat valid check, no interleaving
  of two entries' beats, no partial entry ever visible. Every other property here is subordinate to
  it.
- **Entry accounting starts at the FIRST BEAT PUSH and ends at the META POP.** Counting from the
  first beat rather than from the meta push is what makes the gate sound for a producer that accepts
  its next operation on the same cycle its previous meta lands -- which `lsu_agen` does, at its
  BEATS+1 accept cadence. Counting on the meta would leave that in-flight entry invisible for a whole
  walk and admit one entry too many. The first beat of an entry is identified WITHOUT a beat counter
  (`in_entry_q` is set by a beat push and cleared by a meta push), so the accounting assumes nothing
  about `BEATS` and re-synchronizes on every meta.
- **Freeing on the meta pop is what bounds the beat queue.** A counted entry contributes at most
  `BEATS` resident rows and an uncounted one contributes none, provided a meta pop never PRECEDES its
  entry's last beat pop (an input contract; `lsu_coalescer` rides `mh_pop` on the last unload beat,
  the tightest a conforming consumer may be). Resident rows are therefore bounded by the beat
  queue's own depth and `fifo_ram` can never go full -- both queues' `full_q` / `size_q` and the beat
  queue's `pushes_q` are left unconnected under a `PINCONNECTEMPTY` waiver. The META queue's
  `pushes_q` is the one sub-queue observable that leaves the unit, as `meta_pushes_q`.
- **Status / ladder:** L0 (`rtl_lint_lsu_addr_fifo`, `rtl_lint_lsu_addr_fifo_wide_beat`,
  `rtl_lint_lsu_addr_fifo_deep`, `rtl_yosys_smoke_lsu_addr_fifo`); L1 **SMOKE only** --
  `tb/lsu_addr_fifo/`, both `--x-assign` modes, which additionally verilates `lsu_agen` and wires the
  real producer in so the packing table is checked against its author rather than against a copy.
  Owed at settle: the meta-last and meta-pop-ordering properties as SVA, mutation arms, L2/L3.
  **L4: shared with `lsu_agen` under P24 (the pair is one probe) -- 13 M10K / 0 DSP, +1.144 ns.**
  The 13 is the budget row: 512 b exceeds the M10K's widest x40 SDP mode 12.8-fold, so the store
  width-slices into `ceil(512/40)` blocks at 6.25% occupancy each.

### `core/lsu_coalescer.sv`

The **COALESCING UNIT** (spec §5.2, §5.2.1's claim gate, §5.3.3's coalescing<->cache boundary). It
stands between the address-generation FIFO and the L1 and answers one question per working cycle:
which 128-byte line does this warp touch next, and which of its lanes ride it. It carries TWO
symmetric entry slots, so the next entry's unload and election run underneath the current entry's
attempt on the cache face. **Standalone** -- it instantiates nothing, and every state element is
deliberately fabric. Sim mirror: `CoalescingUnit` (`sim/src/timing/coalescing_unit.cpp`), whose
`leader_match_mask()` is the single source of truth for the GROUPING -- one election here is one
iteration of that function, with the sim's single-tick pull, claim and line request each becoming a
cycle with a published schedule.

| Contract point | Value |
|---|---|
| Working registers | TWO, one per slot: one warp's 32 addresses each, unloaded from the FIFO `BEAT_LANES` at a time over a SHARED unload path (one slot fills at a time). A slot's register is the sim's `current_entry_` and the **ONLY copy of that warp's address vector in this unit** -- the per-lane byte offsets on the command face are pure bit-slices of the PRESENTING slot's register, WARP-CONSTANT for the whole entry, so the ~1 K flops a per-request packing register would cost do not exist. The cache reads only the lanes `cmd_mask_q` names, so the other groups' lanes are ignored rather than wrong. The matching STORE WORDS are not in either register: they are the shared LUTRAM bank below, warp-constant in the same sense but delivered a row at a time |
| Slot roles | **SENIOR** = the slot holding the older entry, and the sole owner of the cache face: PRESENT/WAIT, the valid/retry/outcome protocol, and the re-elections of a multi-group entry all run on the senior's own registers. **JUNIOR** = the slot preparing the next entry: it owns the unload path and its own early election and then parks at READY. A junior NEVER presents before the senior's final retire, which is what keeps line requests in FIFO ENTRY ORDER |
| Start gate | A new entry starts only when a slot is EMPTY (or frees on this cycle's final retire), the unload path is idle, the §5.2.1 gather hazard is clear for a load -- **the warp's ENTRIES-bit busy slice is not all ones** -- AND the head's warp matches NO occupied slot's warp. The vacancy the gate reads (`slot_open`) is EMPTY-or-final-retire and deliberately omits the seed-empty-unload arm: that arm holds only while a slot is in `SL_UNLOAD` and every consumer is ANDed with `unload_idle`, so the omission cannot change an admission, and it keeps the meta head's 32-input `seed_empty` reduction out of the gate. The admission is applied as a TAIL OVERRIDE on the next-state decode (`admit_oh` implies the case's own answer is EMPTY), so the gate is one LUT rank from the state register; `idle_q` is `both vacant && !start_fire`, the same fact one rank earlier than a decode of the next state. The set-full term is the same mux depth class as the single-bit form it replaces (the warp-indexed select hands out a slice, an AND-reduce sits behind it). The same-warp term is load-bearing twice: it is §5.2's per-warp blocking, now an explicit gate rather than a consequence of the serial FSM, and it closes the `gb_busy_q` registered-lag race -- re-derived for entry sets, a stale "not full" answer can only belong to a warp whose in-flight claim came from a slot this unit still occupies, and that warp is same-warp-blocked anyway |
| Residual | Per slot: the lanes not yet serviced, seeded from the entry's §2.6 ACTIVE mask at unload and cleared per retired line request. It moves ONLY at the unload's seeding edge and at a retire's outcome edge -- never inside the election -- so no outcome pin appears in the election cone |
| Election | Per slot, cut in two at the leader's line address, with the leader ONE-HOT pre-encoded at the seed edges. **SEED**: `leader_oh_q` is priority-encoded from the residual the ELECT cycle that reads it belongs to, on an edge that residual was already taking -- 32 flops and no cycle. The three mutually exclusive seed masks (an unload's `mh_mask_q`, the shadow-seed/fallback `residual_q & ~mask_q`, the promote's `residual_q & ~mask_q & ~shadow_mask_q`) are each folded and ENCODED IN PARALLEL, with one 2:1 rank selecting between the encoded ONE-HOTS at the register's D input -- selecting the MASK instead put a select rank plus the retire's residual reduction in series ahead of the 32-lane prefix-zero network, which P25 measured at 8 levels / 6.957 ns. The unload arm is shared between the slots (one FIFO head, one unload at a time). **ELECT**: the leader's line address AND-ORed out of the address columns against the registered one-hot -- `LINE_ADDR_W` one-bit reductions, not a 25-bit 32:1 mux -- registered into the slot's line-address register, so the presentation's own line pin doubles as the leader-line register. **MATCH**: 32 parallel equality compares against that registered line, ANDed with the residual into the slot's mask register -- a 1-to-N broadcast, never the associative matching §5.2 forbids |
| Shadow election | Per slot, the NEXT group's ELECT/MATCH pair run in the SHADOW of the standing group's attempt, so a retire only has to PROMOTE it and the intra-entry cadence becomes the cache's own (6 granted / 5 alloc-only) instead of the election's 8/7. It rests on `residual_q & ~mask_q` being settled from the slot's MATCH edge to its outcome, and on `leader_oh_q` being architecturally dead after that MATCH edge -- so the one-hot register and the ELECT cone are RE-USED on idle cycles (destination steering into a second `shadow_line_q`, no mux at the cone's head) and only the 32-lane compare bank is DUPLICATED, into `shadow_mask_q`. Walk: `SH_SEED` one cycle after MATCH (encoding two REGISTERED operands -- seeding ON the MATCH edge would put the ~2.1 ns encode in series with the binding 5.55 ns compare bank), then `SH_ELECT`, `SH_MATCH`, `SH_VALID`. A promote loads both presentation halves from the pair, commits the residual, re-seeds the one-hot for the group AFTER next from `residual_q & ~mask_q & ~shadow_mask_q` (that arm's OWN parallel encode -- see Election), restates the last-group bit from the same value, and raises valid at OUTCOME+1; a RETRY leaves the whole walk untouched. **The committed OUTCOME+3 election stays reachable** as the fallback for an outcome that beats its own pair -- `lsu_l1`'s retire floors (allocate C+4, grant C+5) leave 1 cycle of margin on an entry's FIRST group and 2 on every promoted one. Cost: 59 flops per slot (25 line + 32 mask + a 3-bit walk) |
| Last-group bit | `last_group_q[slot]`, the REGISTERED form of "this retire ends the entry" (`residual_q & ~mask_q == 0`). The test is a 32-input reduction and it is the head of the widest fan-out in the unit -- the seat handover, the start gate's vacancy, the promote decision, the state decode and the entry-retire pulse -- so it is taken on the SHADOW SEED edge (one cycle after MATCH, off the same two settled registers the shadow seed encodes) and restated on the PROMOTE edge (as `shadow_residual == 0`, the successor pair's own residual). A retire is then one AND of two flops. Settled before every outcome that reads it: MATCH+1 against an earliest retire of MATCH+2, and the promote writes it on the outcome edge itself |
| Entry-retire out | `eret_valid_q` / `eret_warp_q`, REGISTERED forward, one cycle per completed entry **that has NO GATHER-FILE OBSERVABLE**, naming its warp: every STORE (it claims no buffer and writes back nothing) and a SEED-EMPTY LOAD (it arms no claim, so no writeback can retire it either -- a §4.3 counter waiting on one would leak a budget slot per such entry, permanently). A load with live lanes publishes nothing here and is retired by its gather writeback, so the two observables partition the entries exactly once each, matching the timing model's `CoalescingUnit::retire_entry` event set. §4.3's per-warp LSU-outstanding issue gate is the consumer (not built yet). Three publishing edges over two shapes -- a STORE's final retire (from that slot's LATCHED meta) and a seed-empty unload of EITHER direction (from the FIFO's meta HEAD, no meta being latched yet) -- and the two shapes CAN share an edge, so the unload half is held one cycle in a single pending register. That register cannot be overrun: after a shared edge both slots are free and the unload path was busy through it, so the next unload's last beat is >= BEATS cycles out and the next final retire >= 5, and the cycle after always carries the drain alone. Widening the pulse from STORE-only removed a direction test from the seed arm and added no edge, so the argument is the one the store-only form already had |
| Cache-face select | A registered SENIOR-SELECT bit steers a 2:1 mux from the two slots' presentation registers and meta onto `cmd_off_q` / `cmd_line_addr_q` / `cmd_mask_q` / meta. It is the ONLY logic now behind the command pins, and it lands on the flop -> rank-load path where slack exists. The two slot lines and the seat are ALSO exported unmuxed (`cmd_line_addr_lo_q` / `cmd_line_addr_hi_q` / `cmd_line_sel_q`) so the cache's live compares -- `lsu_l1`'s write-record aliases and `l1_mshr`'s merge scan -- run on both and select the verdict, keeping the seat's 2:1 out of the head of that cone. The PAYLOAD pin does not cross it: its slot bit is the low bit of a LUTRAM address, so the selection happens inside the bank's own decode |
| Store-word bank | One `prim_ram_mlab` of `{slot, beat}` = 8 rows x 256 b (13 MLABs), replacing both slots' 1,024-bit `lane_data_q` halves and the 1,024-ALUT seat select over them. An unload beat writes row `{filling slot, beat_cnt_q}`; the pin `cmd_wbeat_q` is the bank's ASYNCHRONOUS read of the registered address `{slot, dptr_q}`. `dptr_q` is 0 while a command is presented, so **beat 0 stands with the command**; `cmd_dtake` (COMBINATIONAL backward from the cache) starts the walk 1, 2, 3 and back to 0, so beat `p` stands during dtake+`p`. The address's slot bit is a 2:1 between the SEAT (no walk running) and `dsel_q`, the seat CAPTURED at the dtake edge — the entry-ending retire hands the seat over two cycles into the walk, and a live seat would switch the stream to the other slot. Same-address discharge: steady state reads the senior while the unload writes the junior (different slot bit), and in the freed-slot refill window the read runs TWO rows ahead of the refill's writes throughout -- the outcome that frees the seat lands one cycle after the dtake, so the earliest refill beat writes row 0 while the burst is already reading row 2 |
| Client face out | `cmd_*_q`, REGISTERED forward -- **this unit's flops ARE §5.3.3's command slot** and the cache keeps no copy. `cmd_stall` COMBINATIONAL backward; ACCEPTANCE is `cmd_valid_q && !cmd_stall`, which is exactly the cache's internal `lu_accept` and so cannot disagree. `cmd_tag_q` carries the PRESENTING (senior) slot's warp AND gather entry -- `{zeros, entry, warp}`, the convention `lsu_gather_file` unpacks (a change to one is a change to both) |
| Outcome in | `cmd_done_q` / `cmd_retry_q` / `cmd_reason_q`, REGISTERED forward, one pulse per resolved attempt, consumed by the senior slot |
| Claim out | `gcl_*_q`, a one-cycle REGISTERED pulse carrying warp, **entry**, destination and active mask, GUARANTEED-ACCEPT; it fires at the FILLING slot's `unload_last` and its fields come from that slot's own warp/entry/dest registers, which is why the claim's warp register is separate from `cmd_tag_q`'s. The backward wire is `gb_busy_q`, read a cycle earlier at the start gate |
| Entry choice | At the FILLING slot's `unload_last`, the LOWEST FREE entry of the claiming warp's set -- `~gb_busy_q[warp slice]` through the same flat priority-encode idiom the leader election uses, `ENTRIES` bits wide -- latched into `meta_entry_q[slot]` (2 flops per slot). A store latches it and never uses it. The latch is what makes the claim's entry and EVERY one of that entry's command tags one register, so a fill can never reach a row the claim did not arm. The same-warp term closes the read's lag window from the other end: no claim of this warp's can land between the start decision and the unload's last beat |

- **VALID FALLS AT ACCEPTANCE + 1; THE FIELDS DO NOT.** `cmd_stall` covers the whole attempt and
  falls again on the OUTCOME cycle, by which point the cache's `busy_q` has already cleared -- so a
  valid still standing there would be accepted a SECOND time, and a registered producer cannot
  withdraw it on the outcome cycle itself. This unit therefore drops `cmd_valid_q` the cycle after
  acceptance and holds every DATA field unchanged until the outcome. That is not belt and braces:
  `lsu_l1` copies the whole wide record into the MSHR at its allocate and into the array's operand
  record at its grant, both strictly inside the window, and replays those copies cycles later. The
  held fields are the senior slot's own registers, which the junior cannot disturb.
- **BOTH OUTCOMES RE-PRESENT AT OUTCOME+1, for different reasons.** `LINE_PINNED` / `TAG_STALE`
  re-raise valid with the senior's presentation registers deliberately untouched -- which is what
  makes the retry path the cheap one -- while a RETIRE clears the matched lanes and PROMOTES the
  pair its own attempt window already elected. The intra-entry cadence is therefore the cache's
  ~6-cycle client recurrence rather than the election's, and the OUTCOME+3 committed-election path
  survives only as the fallback for an outcome faster than the shadow pair.
- **THE ELECTION IS DUPLICATED, NOT MUXED.** Each slot has its own ELECT column AND-OR and its own
  MATCH comparator bank reading its own working register. Sharing one election between the slots
  would put a slot-select mux inside the two cones P25 measured at the shipped shape -- ELECT
  4.54 ns and MATCH 5.55 ns against the 6.667 ns period, MATCH being the binding cone -- so the
  duplicate spends area to keep both cones at their measured level count. Where the one-cut form
  would have run 10.64 ns of retire-fold -> encode -> select -> compare in a single cycle, and where
  registering the one-hot one edge earlier bought the second cut for 32 flops and no cycle, the
  same reasoning applies unchanged per slot. **The shadow election obeys the same rule**: it re-uses
  the ELECT cone on cycles it is idle (a second destination register, not a mux at that cone's head)
  and duplicates the compare bank rather than putting a 2:1 on the committed bank's 25-bit line
  broadcast, so the 4.54 / 5.55 measurements still describe the committed cones unchanged. Its own
  longest cone is the duplicate MATCH bank, structurally the same three levels off its own
  registered broadcast. **THE SEED ENCODE IS THE ONE PLACE RE-USE WAS REFUTED.** The first shipped
  shape shared one encode between the three seed masks by muxing the MASK, and P25 measured the
  result at 8 levels / 6.957 ns with 726 of 844 violating pairs capturing at `leader_oh_q` -- a
  select rank, and through `promote` the retire's 32-input residual reduction, standing in series
  ahead of a prefix-zero network. The encode is duplicated per ARM instead (five in all, one shared
  unload arm plus two per slot) with the select moved to the encoded one-hots, and the reduction is
  registered as the last-group bit. Same trade as the banks above, at a third of their width. Each
  arm's encode is a `common/prio_lowest_oh` INSTANCE (the free-entry choice is a sixth, four bits
  wide); the module exists to be instantiated many times, and folding these back behind one select
  is the refuted shape above.
- **The §5.2.1 gather hazard is tested at the start gate, once.** A load whose warp's gather entry
  set is FULL does not start its entry at all, so THAT entry stays QUEUED exactly as the sim's
  claim-before-pop leaves it -- the hazard path itself is not a divergence (cross-warp overlap is,
  and is K4 below). A second test at the claim pulse would be dead logic: this unit is the only
  claimer, and the gate's same-warp term already blocks the one warp whose claim could race its own
  gate read. A fully inactive entry (seed == 0) completes at the unload with no line request and no
  claim -- publishing the entry-retire pulse whatever its direction, since it has no writeback
  either; an `x0`-destination load still claims, because §5.2.1's drop rule executes at the gather
  file on completion.
- **Registered divergences vs the timing model** (the cycles are `resources/rtl_units/lsu_coalescer.md`,
  Schedule): **K1** warp pull ->
  first line request is **BEATS + 2** cycles here against the sim's single tick (the gather-busy
  wait is not part of that number on either side), unchanged by the slots -- a cold start still
  walks the single-slot schedule; **K2** steady-state line-request cadence is **6** cycles -- the
  cache's own client cadence, itself already that unit's registered divergence -- for single-group
  entries from distinct warps, against the sim's one accepted request per cycle; **K3** a RETIRED
  request's successor within an entry stands at OUTCOME+1 under the shadow election (intra-entry
  cadence 6 granted / 5 alloc-only, port-paced), a retried one being unaffected; **K4** cross-warp
  entry overlap pops the FIFO's meta and beats for entry k+1 BEFORE
  entry k's outcome, so addr-FIFO occupancy -- which §4.3's issue gate reads -- frees earlier here
  than under the sim's blocking pull did. All four were ADOPTED into the timing model (the one-time
  LSU realignment): the sim carries the two-slot structure, the outcome-relative cadences and the
  early cross-warp FIFO free, and reads the cache's registered outcome channel.
- **K3's OUTCOME+3 / 8-7 form is SUPERSEDED ON BOTH SIDES.** The shadow election reshaped K3 from
  OUTCOME+3 to OUTCOME+1 (intra-entry cadence 8/7 -> 6/5), and the timing model adopted the reshaped
  term, so the two sides agree at OUTCOME+1. The OUTCOME+3 fallback path survives in the RTL only
  where the cache resolves an attempt faster than its own §5.3.3 floors, which is not a case the
  timing model produces.
- **Status / ladder:** L0 (`rtl_lint_lsu_coalescer`, `rtl_yosys_smoke_lsu_coalescer`); L1 **SMOKE
  only** -- `tb/lsu_coalescer/`, both `--x-assign` modes, the TB standing in for both neighbours,
  retimed for the two-slot schedule and covering cadence 6, same-warp blocking, a retry taken during
  junior overlap, junior-never-presents-early, and the claim/tag field split -- under the open
  settle-first window. Owed at settle: directed L1 scenarios, SVA (the no-re-election-on-retry and
  FIFO-order-presentation invariants among them), mutation arms, and L2/L3, which additionally need
  a boundary capture at the coalescer<->cache edge. **L4: PENDING -- a P25-continuation fit round is
  owed for the two-slot shape AND the shadow election** (expect ~+2.2 K regs for the slots and
  ~118 more for the shadows, plus roughly doubled ALM; the `M10K == 0` rule-2 assertion must now
  hold for BOTH 2,048-bit variable-index working registers, the shape at risk, and the new cone to
  watch is the duplicate MATCH bank -- structurally the committed bank's twin, so a violator there
  would say the two banks did not stay independent). Prior round's record: P25 round 3, harvested 2026-08-09 on the single-slot shape, all
  assertions passing -- 0 M10K / 0 DSP / 1,236 ALM / 2,834 regs, +1.272 ns, 150 MHz CLOSED, every
  one of the 100 reported paths positive, the working register in fabric on all three rounds.

### `core/lsu_gather_file.sv`

The **LOAD GATHER BUFFER FILE** (spec §5.2.1): the one assembly point for load data on its
way to the register file. `ENTRIES` buffers per resident warp (**4** shipped), each collecting the
per-lane values of a single in-flight load as the L1 extracts them a beat at a time, and emitting
ONE writeback packet when the load's active lanes are all present. Every structure is indexed by the
FLAT ROW `{warp, entry}` = `warp * ENTRIES + entry`, and nothing in the unit disambiguates by
`dest_reg` -- the entry index rides the client tag, and per-warp WAW safety is the scoreboard's
(§8) and §4.3's issue gate's. Instantiates one `prim/prim_ram_sdp_be` and nothing else. Sim mirror: `LoadGatherBufferFile`
(`sim/include/gpu_sim/timing/load_gather_buffer.h`), whose architectural state is the same field set
§5.2.1 tabulates.

| Contract point | Value |
|---|---|
| Values | ONE `prim_ram_sdp_be` at `NUM_WARPS*ENTRIES` rows x `LANES*WORD_W` bits (**32 x 1,024** shipped), `OUTPUT_REG = 1`, row = `{warp, entry}`. The DEPTH x4 is expected to be free -- the byte-enabled packing rule prices width, and 32 rows sit far inside the 256 a x32 slice holds -- which the standalone fit owns as a hard equality. The write port's PER-BYTE ENABLES are what make a partial fill possible with no read-modify-write: each extraction BEAT writes exactly its served lanes -- `wbb_data_q` replicated across the row, the 8-b serve mask placed at the phase's quarter and expanded to each lane word's four byte lanes, a 4x narrower BE compose than the line-at-a-time face it replaced. 8,192 bits in flops would be most of an ALM budget row spent on a structure written at most once per cycle and read once per load |
| Control | `busy`, `dest_reg`, `expected_mask`, `slot_valid` stay in FLOPS -- narrow, and read every cycle -- now one set per ROW, so the composition is x4: ~2,322 flops against ~614 at one buffer per warp. `gb_busy_q` is the whole `NUM_WARPS*ENTRIES` vector, packed `{warp, entry}`; the coalescer reads a warp's contiguous `ENTRIES`-bit slice |
| Completion | `missing == '0`, not §5.2.1's `filled_count == popcount(...)` and not the mask equality that preceded it: the file holds the lanes still OWED (`missing_q[r] == expected_mask[r] & ~slot_valid[r]`, one-for-one with the `slot_valid` it replaces) and tests `(missing_q[r] & ~wb_mask_q) == '0`. All three agree because a slot bit is only ever set inside the expected mask (a producer obligation). Holding the COMPLEMENT is a timing decision: the equality read three 32-bit operands per row and P27 measured that family at 6.465 ns, while this form reads two and takes `expected_q` out of the completion cone entirely (its only remaining reader is the writeback's mask latch, a cycle later behind a settled index). It is evaluated **ON THE FILL**, into the per-row DISPOSITION bits -- a bank of comparators re-deciding the same fact every cycle put `LANES` bits of test in front of the selection network, which is where P26 round 1 failed. **The fill's row is selected by DECODED ENABLES, not by a mux**: every row computes its own test unconditionally, and the fill's one-hot (the decode `missing_q`'s own update already uses) is only the capture enable. At 32 rows the muxed form would put a 32:1 select in front of it; the decoded form costs a reduction per row and **NO CYCLE**, which is why it was chosen over registering the fill select |
| Disposition | §5.2.1's two dispositions are SPLIT AT THE FILL, into `cand_q` (real destination: presents) and `drop_q` (x0: released), rather than derived from one completion bit by `complete & (dest != 0)` every cycle -- `dest_reg` is settled from the claim, so the completing fill can steer the write. The disposition steers the flops' ENABLE and never their D input, so the completion test's cone gains nothing; the unwritten bit of the pair is provably already clear (a fill may not reach a complete buffer, and both fall together on the claim, the release and the drop). P27 measured the derived form's AND at the HEAD of the 32-candidate select |
| Selection | ROUND-ROBIN **over the flat (warp, entry) space** from a pointer that advances ONLY on a real writeback's accept, to `winner + 1`, written as a BANDED MASKED-PRIORITY select: thin the candidates to the rows at or after the pointer and take the lowest set bit, else the lowest set bit of the whole vector. No adder and no barrel shift -- the rotate/isolate/rotate idiom it replaces cost 7.295 ns for eight bits (P26 round 2). **Widening 8 -> 32 candidates did NOT leave the structure alone**, which P27 refuted at 9 levels / 7.267 ns: a prefix-zero network's width is pure depth and the one-hot-to-binary encode behind it widens too. So each leg is split into `PGROUPS` = 4 bands of 8 rows -- an 8-wide `common/prio_lowest_oh` per band and a 4-wide one over the band-occupancy bits, in parallel -- and the winning row index is taken as `{band index, within-band index}` rather than from a separate encode. The order is bit-identical (the lowest set bit is in the lowest occupied band, and `GROUP_ROWS` being a power of two makes the concatenation the ordinal -- elaboration-guarded). The metadata mux behind it is a 32:1 and **keeps its own cycle** |
| Fill faces in | TWO faces, both REGISTERED forward from `l1_cluster`, GUARANTEED-ACCEPT (the extraction port cannot be backpressured, the cache having already committed the line; **no backward wire exists or is needed** -- the RAM's write port is always free at the walk's cadence, op k's last write and op k+1's earliest first write landing on adjacent edges under the array port's own regrant). The DATA face `wbb_*_q`: one record per beat, each one RAM write. The CONTROL face `wb_valid_q` / `wb_mask_q` / `wb_tag_q`: one pulse per extraction on its LAST beat's cycle, carrying the operation's full lane mask -- the event the control machinery (slot accumulation, completion, drop) keys on, exactly as it did when the face carried the data too. **No arbiter lives here** -- §5.2.1's write port is the L1's single global extraction port, at most one beat per cycle across all warps, resolved inside the cache |
| Tag convention | Jointly owned with `lsu_coalescer` (stated in this unit's header; `lsu_coalescer`'s invariant list points at it): `tag[WARP_W-1:0]` = warp, `tag[WARP_W +: ENTRY_W]` = entry, zero above. Both fill faces unpack it the same way. **The L1 stays opaque** -- widening the routing key from a warp to a (warp, entry) pair cost `lsu_l1` and its MSHR file nothing, the tag already riding the request's meta |
| Claim in | `gcl_valid_q` / `gcl_warp_q` / **`gcl_entry_q`** / `gcl_dest_q` / `gcl_mask_q`, REGISTERED forward, one pulse per load entry. The coalescer picks the entry (lowest free bit of the warp's busy slice); this unit only decodes the row |
| Writeback out | `wbr_*_q`, REGISTERED forward to §4.7's arbiter and held until accept, with `wbr_accept` COMBINATIONAL backward (ILLEGAL while `!wbr_valid_q`). `wbr_warp_q` is the register-file target and is the WARP HALF of the winning row -- the entry half stays internal, this unit's release being its only consumer. **PROVISIONAL** -- the arbiter does not exist in RTL, so the face is this unit's half of that boundary as the spec describes it, consumed by the TB today |
| x0-drop completion out | `gxd_valid_q` / `gxd_warp_q`, REGISTERED forward to §8's scoreboard, a ONE-CYCLE pulse per dropped buffer naming its warp, GUARANTEED-ACCEPT with no backward wire. A live-lane load to `x0` ends its entry at the drop and NEVER PRESENTS, so §4.3's per-warp LSU-outstanding counter has no other observable for it -- without this face each such load leaks one count and `gather_entries` of them wedge the warp's issue gate permanently. It is raised on the same arm that writes `drop_q`, so the two coincide by construction rather than by a re-derivation that could drift, and it is **FREEZE-EXEMPT**: this unit takes no stall at all and the drop reads the registered completion rather than a shared port, so it fires on stalled cycles (the writeback release, by contrast, cannot -- a stalling arbiter grants nothing). ONE PULSE PER CYCLE MAXIMUM: `drop_q[r]` rises only under `fill_oh[r]`, which is one-hot because §5.2.1 gives the machine one line-extraction port, and falls the very next edge |

- **The pick is a stage of its own, and the registered winner IS the RAM address.** `wbr_row_q`
  serves as both the registered winner and the read address, and the winner's metadata mux reads it
  rather than standing in front of it -- which is what deleted the mux from the critical cone. The
  data face is the wrapper's own output register, not a copy of it, which is what keeps 1,024 bits
  of flops out of this unit; it works because the wrapper promises `rdata_q` HOLDS while `ren` is
  low and no second read issues until the present one is accepted.
- **The `x0` drop must not perturb the pointer.** A completed buffer whose `dest_reg` is `x0` writes
  no register (§8), so §5.2.1 drops it the cycle it completes -- released without presenting,
  consuming no writeback-port cycle, and **without advancing the pointer**: an `x0` load never
  competed for the port, so it must not reorder the loads that do. The drop is a pure per-warp flop
  reset, touches no shared resource and traverses no selection, so it costs **+0 pick cycles** and
  contends for nothing on the cycle another buffer's writeback is accepted.
- **The drop is also a COMPLETION, and it leaves the unit.** Releasing without presenting is exactly
  what makes the drop invisible to the composition's `gdec` fold (`wbr_valid_q && wbr_accept`), so
  §4.3's counter needs a face of its own: `gxd_*_q` above. The timing model's mirror decrements on
  both release paths (`LoadGatherBufferFile::release_outstanding`, called from the writeback release
  AND the drop), and the RTL pulse stands on the same cycle the model calls it on the drop path --
  one cycle after the completing fill, the cycle `drop_q` is high and the buffer is released.
- **Read-during-write's undefined corner is unreachable.** `prim_ram_sdp_be` leaves a same-address
  RDW undefined (its artifact 4). A row is read only after its buffer is COMPLETE, and a complete
  buffer receives no further fills -- per-beat writes all land at or before the edge `complete_q`
  sets, and the read issues at least one cycle later -- so the last write lands strictly before the
  read; the only reachable collisions are mixed-address, which the wrapper defines fully. The held
  presentation is the RAM's own output register with `ren` low, so later beats writing other rows
  cannot disturb it.
- **Two schedule points the timing model charges identically:** completion -> writeback request is
  **+3 cycles** (T the completion is visible and the winner is picked, T+1 the read is issued off the
  registered winner, T+2 in flight, T+3 `wbr_valid_q` with data already stable; the sim's
  `LSU_GATHER_WB_REQUEST_CYCLES`) -- the values being in block RAM at `OUTPUT_REG=1` and the
  pick being a pipeline stage; and the CLAIM IS NOT FORWARDED COMBINATIONALLY, `gb_busy_q` being a
  flop output that the sim reads as a REGISTERED level too (unobservable under the producer
  contract either way, the coalescer issuing one claim and then waiting). **NOT a schedule point:**
  writebacks across one warp's
  entries may complete out of order -- §5.2.1 retains ordering only WITHIN an entry, and the WAW
  gate makes concurrent entries of one warp name distinct `rd`, so two packets can never race for
  one register-file target.
- **Status / ladder:** L0 (`rtl_lint_lsu_gather_file`, `rtl_lint_lsu_gather_file_four`,
  `rtl_yosys_smoke_lsu_gather_file`); L1 **SMOKE only** -- `tb/lsu_gather_file/`, both `--x-assign`
  modes -- under the open settle-first window. Owed at settle: directed L1 scenarios, SVA (the
  round-robin pointer's white-box property among them -- `rr_ptr_q` moves only on an accepted
  writeback, which drop-yields-to-accept makes invisible at the ports), mutation arms, L2/L3.
  **L4: P26 round 3 HARVESTED 2026-08-09, all assertions pass -- 32 M10K / 0 DSP / 913 ALM /
  1,706 regs, +0.144 ns, 150 MHz CLOSED but with no margin**; the binding family was the fill
  completion test, and the entry-set round applies its pre-named remedy (decoded fill enables). The
  ENTRIES = 4 shape is **SYNTH-PENDING**: expected 32 M10K EXACT (depth is free), control flops x4,
  ALM up by the widened compare bank and the 32-candidate pick. The 32 blocks are the byte-enabled width rule:
  `prim_ram_sdp_be` pins byte size 8, so x40/x20 are unreachable and the widest legal slice is x32
  -- `ceil(1024/32)` -- which refutes the 26 the planning estimate carried.

### `core/lsu_cluster.sv`

The whole **LOAD/STORE UNIT** as one hierarchy node: `lsu_agen` + `lsu_addr_fifo` + `lsu_coalescer` +
`l1_cluster` (+ its seven members) + `lsu_gather_file`, wired into the single global-memory datapath
spec §5.1--§5.3 / §5.6 describes -- a warp's operand vectors in at one edge, Avalon beats at the
other, a 32-lane writeback packet back. **Wires only**: its sole piece of logic is the `st_idle`
reduction, in the `l1_cluster` / `lsu_mem_cluster` / `tensor_core_cluster` tradition. The
transport's own `st_mem_transport_idle` crosses the node as a WIRE beside that reduction -- the two
are the cache and transport halves of §5.6.1 and are never merged into one pin.

- **Six faces cross the boundary.** DISPATCH / OPERAND COLLECT in (`op_*_q`, `busy_q` out) --
  PROVISIONAL, `lsu_agen`'s port group verbatim with its two producer-owned contracts restated; the
  SHARED-MEMORY PUSH out (`s_*`), §2.4's SHLD/SHST fork exported because the SMEM cluster is not part
  of this node; the COPY-CLIENT face (§5.3.4), `l1_cluster`'s verbatim and WIRES ONLY here -- the
  slot mux, the pop OR and the yield AND all live one level down, where the transport is;
  AVALON-MM (§5.6.1), `l1_cluster`'s verbatim; the WRITEBACK REQUEST out (`wbr_*_q` /
  `wbr_accept`), PROVISIONAL in the same sense; and STATUS out -- the composed quiescence condition
  plus the FIFO occupancy AND its committed push total (`st_fifo_count_q` / `st_fifo_pushes_q`, the
  pair §4.3's issue gate reads together for its in-flight arithmetic -- the push total WRAPS and is
  subtracted modularly; `lsu_addr_fifo` carries the grain note), the coalescer's store-entry-retire pulse
  (`ser_*_q`, exported verbatim for the same absent gate -- the store side of the per-warp
  outstanding accounting the writeback request already carries for loads), and the cache's stall
  vector.
  **`s_entry_free_q` is an INPUT by design** rather than tied high: tying it would hard-code an
  always-ready scratchpad queue into the node and make the AGU's shared-face entry gate untestable.
- **Every internal edge is REGISTERED forward or COMBINATIONAL backward**, with no combinational
  forward data anywhere in the node -- which is what keeps its module boundaries A/B-able against the
  timing model's stage boundaries. AGEN -> FIFO: the beat record and the meta record (guaranteed-
  accept, `entry_free_q` back). FIFO -> COALESCER: the two show-ahead heads, carrying the meta-last
  invariant, with `bh_pop` / `mh_pop` back. COALESCER -> GATHER FILE: the one-cycle claim pulse, with
  the whole `NUM_WARPS*ENTRIES` `gb_busy_q` vector back. COALESCER -> L1: §5.3.3's client slot, `cmd_stall` back, the outcome pulse
  returning. L1 -> GATHER FILE: the per-beat extraction data face (`wbb_*_q`) and the last-beat
  control pulse, both guaranteed-accept.
- **The tag convention is the one thing two non-adjacent leaves share.** The coalescer builds
  `cmd_tag_q` as the claiming warp's id in the low `WARP_W` bits and the claimed gather ENTRY in the
  `ENTRY_W` bits above it; the cache treats the whole field as opaque and echoes it on `wb_tag_q`;
  the gather file unpacks both to name the buffer ROW. That the cache stays opaque is the point --
  widening the routing key from a warp to a (warp, entry) pair cost `lsu_l1` and its MSHR file
  nothing. Everything else the writeback needs -- destination register, expected mask -- travels on
  the CLAIM, which is what keeps the tag narrow and this node's wiring a straight pass-through.
- **Two beat widths meet here and they are not the same knob.** `AGEN_BEAT_LANES` is §5.1's
  address-generation cadence (adders, and therefore lanes per FIFO beat record); `BEAT_LANES` is
  §5.3's `line_port_beat_lanes` (the cache's lane<->line datapath width). The spec sets them equal at
  8 and the shipped defaults do, but they are two architectural parameters and this node keeps them
  separable -- `BEAT_LANES` is pinned to 8 anyway by `l1_cluster`'s transport guard, `AGEN_BEAT_LANES`
  is free.
- **Three elaboration guards pin the geometry** where five parameterizations meet:
  `WARP_W == $clog2(NUM_WARPS)` (the gather file's row index, the coalescer's busy-vector index and
  the AGEN's meta warp field are one quantity, and the tag convention rests on it),
  `CLIENT_TAG_W >= WARP_W + $clog2(ENTRIES)` (the tag has to hold BOTH fields the gather file
  unpacks), and `DEST_W == 5` (RV32's architectural rd width, §2.1).
- **Four END-TO-END latencies are pinned as equalities** on a fully coalesced operation against the
  fixed-latency slave, at the shipped shape: accept -> first external fetch **21**, accept ->
  writeback for a hit **28**, accept -> writeback for a cold miss **56**, accept -> the store's write
  burst **28**. The FRONT END's own share is the same **13** cycles in all four -- 5 the walk, 1 the
  FIFO's show-ahead, 1 the coalescer's IDLE -> UNLOAD decision, 4 its unload beats, 2 the election --
  and everything past it is the cache's, plus the gather file's +3 on the two writeback numbers.
- **Status / ladder:** L0 (`rtl_lint_lsu_cluster`, `rtl_lint_lsu_cluster_four_warp`,
  `rtl_lint_lsu_cluster_deep_fifo`, `rtl_yosys_smoke_lsu_cluster`); L1 **SMOKE only**, but the
  composed kind -- `tb/lsu_cluster/`, both `--x-assign` modes, the whole datapath against a flat
  physical memory and an architectural reference the TB owns, which is the first rung at which
  end-to-end DATA correctness is checkable at all. SVA, mutation arms and L2/L3 wait on the settled
  shape and on boundary captures at the dispatch and coalescer edges. **L4: P27 RESOURCES CLOSED --
  85 M10K exact (40 `l1_cluster` + 13 `lsu_addr_fifo` + 32 `lsu_gather_file`, each separately
  fit-confirmed) and 0 DSP, re-confirmed at the 2026-08-09 MLAB round together with the new
  `mlab == 188` equality; TIMING IS INFORMATIONAL** under the composed-cluster posture of
  P10/P12/P23, read against named violator families rather than a threshold. The MLAB round measured
  **17,021 ALM / 18,410 regs (-4,826 / -12,232) at -2.064 informational slack on the same recorded
  raised-effort basis**, putting the whole LSU at 41% of the device; 97/100 top launches remain
  inside `l1_data_array`, every named regression class is clear, and no cone from either conversion
  appears -- see the probe row.

### `core/lsu_dispatch.sv`

The **LDST dispatch shim** (spec §2.4/§4.4/§4.5/§5.1): the adapter between the broadcast dispatch
face and `lsu_cluster`'s bespoke `op_*_q` operation face. ALU/MULTIPLY/DIVIDE/SFU carry this
translation inside their own dispatch controllers; the LSU has no controller, so it is a named node.
**Adds no cycle** — the presentation is a combinational function of the dispatch face, and §4.3's
LDST occupancy gate and `unit_busy_` spacing countdown are both calibrated to that. Sim mirror:
`LdStUnit::accept` (`sim/src/timing/ldst_unit.cpp`) — the field-for-field copy of the dispatched op
into the AGU's pending slot. No storage wrapper: 0 M10K / 0 MLAB / 0 DSP, but the field hold below is
the block's one wide state (2 × 1,024 b plus the meta fields) and its output select is 2 × 1,024
2:1 muxes — a real ALM cost no fit has priced yet.

**Why the shim has state.** `lsu_cluster`'s face contract has two halves: `op_valid_q` is a one-cycle
presentation, and every other `op_*` field is stable from that cycle through the last cycle `busy_q`
is high — the AGU keeps no copy and reads lanes 8..31 and the meta fields long after the
presentation. The dispatch face cannot supply that (the GPRF read-data registers hold only until the
next dispatched instruction drives new read enables, which is the very next cycle at one issue per
cycle). So the shim holds a rank loaded on the take, and the outputs select between the LIVE face on
the take cycle and that rank thereafter — which is what keeps the presentation cycle free of a
register. The rank is the sim's own boundary state (`pending_entry_`), not an added stage.

| Contract point | Value |
|---|---|
| Dispatch face in | `dp_valid_q`/`dp_bundle_q`/`dp_op_a_q`/`dp_op_b_q`, REGISTERED forward — `opcol`'s sideband rank plus `gprf_file`'s two read-data registers. No `rst_n` port (the `gprf_file` precedent): the hold rank is qualified-by-valid |
| Operation face out | `lsu_cluster`'s `op_*_q` group pin for pin. `op_valid_q` is a ONE-CYCLE pulse; every other pin holds until the next take. The pins keep their `_q` names although the select is combinational — each is a flop output through one level of select, settled for the whole cycle (the `cmd_wbeat_q` convention) |
| `op` decode (§4.5's LDST map) | op[1:0] → `op_size_q`, op[3] → `op_is_store_q`, op[4] → `op_is_shared_q` are plain slices; **`op_signed_q` is an INVERTED slice of op[2]** — the encoding names UNSIGNED (RV32I funct3[2]) while `lsu_cluster`'s pin asserts SIGN-EXTENSION (`l1_data_array`'s `cmd_signed_q`). Stores and the word-only scratchpad pair leave it don't-care either way |
| Operand map | `op_base_q` = `dp_op_a_q` (rs1, the per-lane bases); `op_stdata_q` = `dp_op_b_q` (rs2, the per-lane store data — STALE, never X, for a load) |
| Stall dedup | `wb_stall_q`, REGISTERED backward, NOT forwarded to `lsu_cluster` (freeze-exempt). The take is `dp_valid_q && sel && !wb_stall_q`, firing on the LAST cycle of a held presentation — the derivation is indifferent to the stall being registered, since the face's producer (`opcol`) and this consumer key on the same net. That is the cycle the sim's `LdStUnit::accept()` gate fires (the one place the sim's LDST unit reads the stall), the cycle `alu_unit`/`multiply_unit`'s capture ranks fire, and the cycle the scheduler's own `run` advances its LDST spacing countdown. No `was_frozen_q` pin: that form selects the FIRST cycle and exists for side effects re-evaluated out of a frozen INTERNAL rank, which this shim has none of |

### `core/copy_engine.sv`

The **asynchronous global->SMEM copy engine** (the COPY unit, spec §2.7 / §4.6.2): one command FIFO
of `CPASYNC` descriptors driving a row walker that reads whole cache lines over the SHARED
external-memory transport as an id-range client (§5.3.4), buffers them, and lands each completed row
in the scratchpad through `smem_unit`'s write-network client edge under a port grant it wins by
absolute priority (§5.7). It is the REAL DRIVER of two faces that were previously TB-driven only:
`lsu_mem_if`'s `rd_slot_staged` second client and `smem_unit`'s `eng_cl_*` group. It instantiates
`common/fifo_ram` (the command queue) and BANKS x `prim/prim_ram_sdp` (the line-buffer file, pinned
at `OUTPUT_REG == 0` by an elaboration-time guard on `LB_OUTPUT_REG`: the wrapper's second read rank
has no clock enable, so the formatter's freeze — which holds the line-buffer read with the register
it feeds — is sound only at the un-registered read shape). Sim
mirror: `CopyEngine` (`sim/src/timing/copy_engine.{h,cpp}`); the unit is OFF-ARBITER, presenting
nothing at the writeback arbiter and writing no GPRF.

| Contract point | Value |
|---|---|
| Descriptor accept in | `acc_*_q`, REGISTERED forward -- **PROVISIONAL**: operand collect does not exist in RTL, so the group is the sim's `accept(DispatchInput)` shape as wires. `acc_valid_q` is a one-cycle presentation of the FUNCTIONAL MODEL'S RESOLVED descriptor `{warp, G, D, S, L, R, mode}`, snapshotted at issue (§2.7.1). Descriptors are assumed LEGAL -- the issue-stage `PANIC_COPY_DESC` gate has already rejected `R < 1`, `L < 4`, every misalignment, and every row whose covering-line count exceeds `COPY_MAX_INFLIGHT` (§2.7.2) |
| Occupancy out | `fifo_full_q` / `fifo_size_q` / `fifo_pushes_q`, REGISTERED -- the scheduler's copy-FIFO gate (row 25c). Pushing while full is illegal (the `fifo_ram` contract, carried up); `fifo_pushes_q` is a free-running committed count that WRAPS |
| Transport request out | `mem_rd_req_valid_q` / `_addr_q` / `_id_q`, REGISTERED forward, one-cycle presentation, LINE_BYTES-aligned. **The unit exports the FULL transport id**, not a bare slot index: §5.3.4's id partition is one contract and this unit owns both halves of it -- it screens incoming ids against the same range it emits into -- so the cluster mux stays wires plus one select rather than becoming a second place the id space is known |
| Read-slot peek in | `mem_rd_slot_staged`, COMBINATIONAL backward (asserted = the cache claims the slot = blocking). Produced by the cluster that muxes the two clients (`lsu_mem_if`'s `rd_slot_staged` port comment) as the cache's SAME-CYCLE STAGING decision, so a request staged here can never collide with the cache's at the slot -- which is what makes the strict-priority mux unable to drop one. It therefore carries the same information as the sim's pre-flop peek, one boundary earlier in the RTL's own terms. An idle engine perturbs nothing, which is what makes §5.3.4's inertness property checkable |
| Response head in / pop out | `mem_resp_valid_q` / `mem_resp_id_q` + `mem_resp_pop` (COMBINATIONAL backward). Disjoint head ownership by range: the L1 leaves a copy-range head un-popped and this unit pops exactly those |
| Fill beats in | `fill_beat_*_q`, REGISTERED forward, SINGLE PRESENTATION per beat, guaranteed-accept -- captured into the line-buffer file by id and index. **Capture is the one thing `stall` does not gate** (there is no backward wire to hold a beat with), which is safe because the write's address and lane enables are pure functions of the beat's own id and index |
| The ordering the no-RDW argument BORROWS | "the row has landed" is decided by the metadata pop, and `lsu_mem_if` presents the metadata head and the read's LAST BEAT **on the same cycle** (it pushes into a show-ahead `fifo_reg` on the cycle the wrapper presents that beat, and forwards the beat through one register on the same edge). **There is no margin at the boundary; the margin is this unit's** -- the formatter primes off the COMMITTED `row_ready`, one cycle behind the pop, so the beat's write has committed before the first entry read is issued (divergence D6). What is still BORROWED is only "metadata is never pushed BEFORE a read's last beat": a transport that pushed on acceptance would break the line-buffer file silently -- **an SVA obligation on that boundary at settle**, not a comment |
| Scratchpad write out | `eng_cl_en` / `eng_cl_rec` / `eng_cl_mode` / `eng_cl_value`, the ENG_WRITE_CLIENT group. The records leave COMBINATIONALLY off the formatter's flops and are captured by the write network's own input rank, so no pipeline depth is collapsed; a presented row lands on the bank ports `WNET_LAT = 2` cycles later. `mode` and `value` are CONSTANT ZERO -- the butterfly's identity setting |
| Grant out / busy in | `eng_owned_q` (REGISTERED grant, owned HERE -- the requester holds the register on both of the scratchpad's handshakes) + `eng_acquire` (COMBINATIONAL backward, closing the one-cycle acquisition race in the engine's favour); `eng_wr_port_busy_q` read BEFORE acquiring so a draining `SHST` is never truncated. `strm_owned_q` joins the acquire term only under `SINGLE_PORT` (§5.7's streamer > engine > SIMT fallback) |
| Completion out | `comp_valid_q` / `comp_warp_q`, REGISTERED one-cycle pulse, <=1/cycle, strictly in FIFO ARRIVAL ORDER -- §4.6.2's RTL obligation, which `CPWAIT imm > 0` infers and which has NO functional-simulator symptom. NOT gated by `stall`: its consumer, the scoreboard's outstanding-copy counter, is outside the writeback-stall freeze |
| Drain out | `busy_q` -- a queued descriptor, a started row, or a resident line (§4.6.2 Drain / §6.5). A zero-logic function of committed state |

- **The line-buffer file, and why it is per-lane.** `COPY_MAX_INFLIGHT` (16) buffers of `LINE_BYTES`, as
  `BANKS` per-word lanes of `prim_ram_sdp` at `DEPTH = 2 * COPY_MAX_INFLIGHT` (32); an ENTRY is a HALF
  LINE addressed `{slot, half}`. A beat writes `AVL_DATA_W / WORD_W = BANKS/2` lanes (even beats the
  low half of a bank row, odd beats the high half, plain word writes); one entry read presents
  `BANKS` words = a whole bank-row group in one cycle, which is what sustains §5.7's
  one-group-per-port-owned-cycle contract. M10K simple-dual-port tops out at x40, so ANY single-cycle
  512-bit read face costs >= 13 blocks under any organization; per-lane's 16 buys formatter
  alignment for +3. **No cross-port read-during-write, and the one cycle that buys it**: a slot is
  group-read only after its whole row has landed, is not freed until that row's last group is
  presented, and the formatter's read-ahead is clamped to the front row's own half-lines -- which
  rules out every LATER row. That leaves one collision, with the row's OWN last beat, because the
  transport presents the metadata head and that beat on the same cycle; a single-line row starting in
  its line's UPPER half has its first entry read name exactly the entry that beat writes. The
  formatter therefore primes off the COMMITTED `row_ready` rather than the pop, one cycle behind
  (D6).
- **The source extraction is a lookahead entry plus a word select.** A row starts `rot` words into
  an entry, so a group's `BANKS` words straddle two consecutive entries whenever `rot != 0`; entries
  are read one per cycle in ascending order with the previous one held, and the group's k-th word
  stands `rot + k` words into `{this entry, held entry}` -- `rot` is a per-ROW constant, because
  `16g` never touches the low four bits of the word index. Consecutive groups need consecutive
  entries, so the steady state is one read and one presentation per cycle. **The row-to-row contract, in one statement:** the
  formatter loads on the first cycle it is IDLE and the front row is COMMITTED-ready, which is never
  earlier than one cycle after the previous row's last presentation nor one cycle after the pop that
  completed the row, and two priming entry reads follow. Between back-to-back ALREADY-READY rows
  inside one grant window that is a **2-cycle bubble** (last group at Q, next first group at Q+3) and
  the read-during-write margin is free, because `fmt_active` held the load to Q+1 anyway. On the
  ACQUIRE path -- a cold acquire, or a row that becomes ready after the previous one retired -- a pop
  at P presents at P+3 where it stood at P+2 before the margin, so D6 costs exactly one cycle there
  and the grant's own acquire latency hides inside the priming.
- **The formatter runs in three cycles: COMPUTE, PLACE, PRESENT.** A record's `{destination bank,
  row, valid}` depends only on the descriptor and the `(row, group)` indices and NEVER on line data,
  so all of it is lifted out of the presentation cycle into a TWO-RANK PIPELINE running ahead of it.
  The pipeline accepts ONE GROUP PER CYCLE, which is what mid-window needs -- `present` is asserted
  every cycle there -- so depth buys latency, never throughput. **Rank 1** computes, for each of the
  group's `BANKS` source words, its `BANK_ROW_W` row and its destination bank AS A VALID-ANDED
  ONE-HOT (`st_row_q` / `st_oh_q`), plus the group's end-of-row bit. **Rank 2** places them: because
  rank 1 already decoded the bank, "which word lands at position `p`" is the TRANSPOSE of `st_oh_q`
  -- a wire -- so placement collapses to one `BANKS`:1 one-hot select and the `BANKS` x `BANKS`
  destination-bank equality bank never exists. Out come `pl_valid_q` / `pl_row_q` / `pl_src_q` and
  `pl_last_q`, which `row_pop` reads. **Presentation** is then the entry pair, one word select at the
  registered index, and the record -- row and valid leaving rank 2 with no logic at all.
- **The select is one mux, not two, and the arithmetic is narrow.** The source rotate and the
  destination placement are permutations of the same 16 words and both controls are known ahead of
  the presentation, so they COMPOSE: position `p` takes word `rot + k(p)` of the entry pair, and
  `pl_src_q` stages that composed index. Separately, a destination word address matters only through
  14 bits of significance (bank 4, row 9, out-of-range 1), so the wide base resolves ONCE per group
  into a 9-bit low field, a 4-bit upper and two zero tests of the bits above the scratchpad, and each
  record steps the low field by an elaboration constant -- no record carries a full-width carry
  chain, and the §2.2 swizzle is untouched because both its operands (word-address bits `[4:2]` and
  `[8:6]`) are inside the low field. The out-of-range verdict is the one place the wide base still
  shows: `!pend_hi_zero` when the record does not carry, `!pend_hi_ones` when it does, the second
  test being what preserves the full-width form's behaviour at the wrap of the 30-bit word address.
- **The load cycle is the pipeline's extra beat, and nothing in the pipeline reads the FIFO head.** A
  row's first group must occupy rank 1 at the load cycle to stand placed in rank 2 by its first
  presentation two cycles later, but the formatter's own registers are written at the END of that
  cycle -- so rank 1's source is a mux onto the FRONT-ROW WALKER on the load cycle and onto the
  formatter's registers afterwards, the latter being nothing more than the former stepped by one
  group. The descriptor's mode and row length are likewise SNAPSHOTTED into the front-row walker at
  `fr_load`, beside the bases it already snapshots there: read live, `hd_tile` is an equality over
  the show-ahead head's mode field, launched from the command queue's output bank and fanning out to
  every record's offset and swizzle mux, and it launched the majority of the single-rank stage's
  worst paths. **This whole shape is P30's timing remedy across rounds 2-4 and is
  schedule-invariant** -- presentation cadence, grant protocol, `WNET_LAT` and completion timing are
  unchanged, proven by a cycle-for-cycle port-trace diff against the pre-remedy design, so it makes
  no divergence entry.
- **The steering is registered too, not just the data** -- the round-4 lesson, and the one that
  generalises: splitting a datapath buys nothing while the control that selects into it is still
  being derived when the data arrives. `row_ready`, the predicate `fmt_load` steers on, is a
  `RWIN`:1 mux of the window's outstanding counts at the head pointer plus a zero-compare -- three
  levels standing in FRONT of rank 1 rather than beside it -- so it is evaluated on the window's
  NEXT state (`rw_out_d` / `rw_head_d` / `rw_cnt_d`, factored out as wires the registers assign)
  and flopped beside the window; `eng_acquire` and the grant release read the same flop and get
  faster for free. The out-of-scratchpad zero tests get the same treatment from the other side:
  reduced from `stg_dstw` they are a 17-input OR sitting BEHIND the source select, so each arm
  carries its own registered verdict and only a 1-bit mux survives, folding into the out-of-range
  LUT. **Both are look-aheads over COMMITTED state, not pipeline stages**: `row_ready_q` at T is
  the predicate applied to the state that becomes current at T, equal by induction (base case
  reset, with an empty window making both false; step, the register and the window holding together
  under `stall`). No cycle is added anywhere and divergence D6's read-during-write margin is
  untouched.
- **And the recurrences carry their predicates, not their counters** -- the round-5 lesson,
  which is where registering the predicate leads: once `row_ready` is a flop, its own D-input
  cone is the thing to keep short, and that cone is nothing but comparisons of counters this
  unit owns. Each is carried as a FLAG BESIDE ITS COUNTER, updated on the same event by the
  same increment -- `iw_first_q` / `iw_more_q` for the row counter (the latter being the
  negation of the term the window already computes to mark a descriptor's last row, so no new
  compare is created, and it retires an `R_W`-bit magnitude compare against the FIFO head),
  `rw_z0_q` / `rw_z1_q` per window entry, `rw_cnt_ge1/2/3_q` for the window depth, and
  `iw_un_z0_q` / `iw_un_z1_q` for the unissued count. The per-entry flags also **factor
  `sel_inc` / `sel_dec` out of the `RWIN`:1 mux**: two window invariants (a push implies an
  increment and excludes a decrement; a decrement implies a non-zero entry) make an
  incremented entry never zero next cycle, so at the head both terms are a direct pointer
  compare and the only `line_issue`-carrying term lands as one AND at the END of the
  predicate. **The command FIFO's head cannot be retired from the recurrence completely**:
  `hd_gw` and `hd_words` survive via `row_nlines` on the fresh-row arm, because `fifo_ram`'s
  skid makes a new head valid at pop+1 and the walker legitimately issues that descriptor's
  first line there -- a snapshot would be stale exactly then, and snapshotting instead would
  delay the issue by a cycle, which is a cadence change. Every other descriptor field feeds
  flops only.
- **And what is left after depth is FAN-OUT, which is banded rather than cut** -- the round-6
  lesson, and the end of the ladder. `fmt_load` picks between the two rank-1 arms at every
  per-record input, and the fitter folds each 2:1 into that record's own adder LUT rather than
  building a shared mux, so one net reaches `LO_W` x `BANKS` adder inputs -- a family with
  almost no logic depth in it, which a replicated driver fixes and a pipeline cut cannot.
  `LOAD_REPL` (4) bands it the way `fifo_reg`'s `EN_REPL` bands an entry array: four bands of
  four records, each holding its own `keep`-held copy of the select and of the narrow
  per-group values it steers, with band 0 also serving the consumers that are not per-record.
  It is PHYSICAL ONLY -- bit-for-bit the same logic on the same cycle, invisible to the
  contract and to every TB -- and it costs **no flops at all**, because the replicas are the
  derived select rather than the state behind it.
- **The formatter places, the network does not permute.** Natural source order is NOT in the
  butterfly's XOR/force family for most groups, so the engine drives the controls at identity and
  places each word at the SOURCE SLOT equal to its destination bank; per-record rows are load-bearing
  (a LINEAR group spans up to 2 destination rows, a TILE group up to 4). A word whose destination
  leaves the scratchpad is DROPPED -- the highest-severity obligation on this unit, because the
  record's row field is `BANK_ROW_W` bits and an undropped out-of-range record would truncate
  silently into a live row. Invalid records are driven all-zero so the two `--x-assign` modes cannot
  disagree.
- **No multiplier, anywhere.** Every address steps incrementally or by a shift: the row base by `S`,
  LINEAR's destination by `L` per row and 16 words per group, TILE's by 4 words per row, by `L*4`
  words every sixteenth row (the band) and by 256 words per group, with §2.2's self-keyed swizzle as
  the word-address XOR `dw ^= (dw >> 4) & 0x1C` -- the byte form `d ^= (d >> 4) & 0x70` divided
  through by four. `DSP == 0` is a hard design rule for this unit, not a formality.
- **The freeze has exactly one carve-out.** `stall` -- REGISTERED backward, the arbiter's registered
  stall, asserted = "this cycle is frozen" -- gates the FIFO push, the response pop, the
  read-request staging, the grant, the presentation and the completion at the TOP of the unit
  (§4.6.2's `wr_en && !stall`) -- the engine is the one unit touching ungated shared state. FILL BEAT
  CAPTURE IS EXEMPT: the beat is a single-cycle guaranteed-accept presentation with no backward wire,
  so a frozen cycle refusing one would lose line data; it is safe because the write's address and
  lane enables are pure functions of the beat's own id and index.
- **Where this unit and the timing model agree, and what agreement cost** (the shared schedule is
  `resources/rtl_units/copy_engine.md`, Schedule). They agree cycle for cycle; a difference is a bug in
  one of them. Six points are named here because
  the sim's shape follows this unit's rather than the other way round: the read-slot yield is taken
  off the cache's combinational staging term, one boundary earlier than the transport's registered
  slot but carrying the same information on the same cycle (D1); **a line buffer is held until its
  row is WRITTEN, not until its response returns** — `COPY_MAX_INFLIGHT` RESIDENT lines, the only
  reading that survives the buffers holding real bytes, and the origin of spec §4.6.2's *Line
  buffers* and the §2.7.2 row-length legality rule (D2); a row following an already-ready row inside
  one grant window costs a two-cycle formatter bubble (D3, spec §4.6.2 *Write cadence*); the
  presentation reaches the banks two cycles behind the client edge while BOTH `comp_valid_q` and
  `busy_q` (the §6.5 drain predicate) fire at the PRESENTATION, so both sides call a descriptor done
  at the same edge and moving either to the landing would change what `CPWAIT` means, not what the
  model measures (D4); the row window is bounded at `COPY_MAX_INFLIGHT + 1`, which binds on neither
  side because D2 keeps every live row holding a buffer (D5); and **on the ACQUIRE PATH ONLY** a
  row's first group stands one cycle later than a formatter priming off the pop would put it — the
  read-during-write margin above, P+3 rather than P+2 from the completing pop, and free between
  back-to-back ready rows where D3's bubble already covers it (D6; a lane-wise write-to-read bypass
  on the buffer file is the pre-named remedy if a workload ever needs the cycle).
- **The row-length bound is a DESCRIPTOR-LEGALITY rule, enforced at issue:** a row's covering line
  count must not exceed `COPY_MAX_INFLIGHT`, because a row is written only once it has landed WHOLE
  and its buffers are held until it does. The worst word-aligned offset is `LINE_BYTES - 4`, so the
  bound is `L <= COPY_MAX_INFLIGHT * LINE_BYTES - (LINE_BYTES - 4)` = **1924 bytes** at the shipped
  geometry (`ceil((124 + 1924) / 128) = 16` exactly). Spec §2.7.2 carries it as a legality row and the
  functional model rejects a violating descriptor with `PANIC_COPY_DESC` over the worst row, so this
  unit assumes it exactly as it assumes the alignment rules.
- **The id space is elaboration-guarded** (`g_id_space_guard`): `NUM_MSHRS >= 1` and `NUM_MSHRS +
  COPY_MAX_INFLIGHT <= 2**MEM_ID_W`. Every id expression in the unit is `MEM_ID_W` bits wide -- the
  range base is `NUM_MSHRS` sliced to that width, a request id is base + slot, a response's slot is
  id - base -- so a budget past the field would wrap a copy id onto an MSHR's and misroute lines
  silently. With `MEM_ID_W` derived from `MAX_READ_IDS` the guard holds by construction; it stands for
  a package edit that pins the width by hand.
- **Status / ladder:** L0 (`rtl_lint_copy_engine`, `rtl_lint_copy_engine_single_port`,
  `rtl_lint_copy_engine_shallow_fifo`, `rtl_yosys_smoke_copy_engine`, plus the probe top's own
  `rtl_lint_synth_probe_copy_engine` / `rtl_yosys_smoke_synth_probe_copy_engine`); L1 **SMOKE only** --
  `tb/copy_engine/` standalone plus `tb/copy_mem_smem_cluster/` end to end, both `--x-assign` modes
  -- under the OPEN settle-first window, so directed L1
  scenarios, SVA (in-order completion, grant exclusivity, id-range disjointness, the no-RDW
  obligation) and mutation arms are owed at settle; L2 replays from the copy boundary-capture stream
  and L3 lockstep against the sim `CopyEngine` are owed with them. **One of those owed SVA
  properties now has a bug behind it: `ram_ren` must never rise on a frozen cycle.** The formatter's
  priming arm of `fmt_step` drove the line-buffer read combinationally while `hold_q`'s capture was
  `!stall`-guarded, so a writeback stall on a priming cycle discarded the entry standing on
  `rdata_q` and the lookahead latched the FOLLOWING one -- one bank-row group staged from the wrong
  half-line, right addresses, wrong bytes. `!stall` is now factored to the front of `fmt_step`
  (the other two arms, `fmt_load` and `present`, already carried it), which withholds `ren` across
  the freeze so `prim_ram_sdp` HOLDS the datum per its artifact-4 semantics. No cycle moves. The
  end-to-end guard is `s14_cpasync_wbstall`; the deterministic L1 case and the SVA property ride
  the ladder rebuild. **L4: P30 GATE CLOSED 2026-08-13 (user
  decision) at a SIGNED −0.65 ns SLACK FLOOR** (~140 MHz standalone, raised effort basis; round 6
  −0.602 passes all assertions — final **18 M10K / 0 DSP / 0 MLAB / 5,979 ALM / 3,270 regs**). The
  dominant residual (90/100 worst) is the `stall` freeze input's broadcast — the SM-level
  stall-distribution family already deferred to full-SM floorplanning at the tensor cluster,
  measured here from a harness stimulus flop; ten unit-internal stragglers (five on the M10K
  flow-through launch, the OUTPUT_REG=1 cadence lever declined) ride the same floor. Six rounds,
  −5.943 → −0.602, ALM −32%, every round schedule-invariant (bit-identical port traces). 150 MHz
  re-opens at full-SM integration. Round-by-round record: the P30 row in
  `rtl/synth/probes/README.md` (`synth/probes/copy_engine/` + `synth_probe_copy_engine.f` +
  `submit_copy_engine.sh`). Round 1: **18 M10K** (the line-buffer file
  width-packs to 14, not 16 -- lanes 0-7 / 8-14 / 15 in 7 / 6 / 1 blocks, the P6/P12 same-control
  packing class -- plus the command FIFO's 4; the probe equality and the budget row are re-pinned
  there), **0 DSP**, 0 Memory LABs, 8,808 ALM / 2,309 regs, **timing RED at -5.943** against the
  150 MHz leaf-unit hard gate. The violator family was the formatter's per-record FULL-WIDTH
  destination arithmetic in the presentation cycle -- a 30-bit carry chain per record, then the
  out-of-range compare, then the placement AND-OR -- and NOT the row rotate, which never appeared;
  the pre-sketched output-rank remedy was refuted by that shape (the cone already terminates at
  the record bus). **Round 2 (harvested 2026-08-13) cleared exactly that: 18 M10K / 0 DSP / 0 MLAB
  exact, ALM 8,808 -> 6,657, slack -3.061 -- the presentation cone absent from the violators, but
  the gate still red on the staging cycle it introduced** (69 of 100 worst paths launching from the
  command FIFO's head through a live mode equality, the rest from `fmt_dstw_q` through a one-cycle
  add + bank-equality + one-hot select). **Round 3 (harvested 2026-08-13) snapshotted
  the descriptor fields into the front-row walker and split the stage into the two-rank pipeline
  above: 5,949 ALM, slack -2.978, the staging datapath cleared but the binder rotated to the
  staging CONTROL chain** (all 100 worst paths `rw_head_q` -> `st_oh_q`, through three levels of
  combinational `row_ready` and a 17-input out-of-scratchpad reduction running behind the select it
  depends on). **Round 4 (harvested 2026-08-13) registered both, for +5 flops: 5,994 ALM,
  slack -1.517 (+1.461) -- the look-ahead works and its own D-input cone became the binder**, the
  recurrence having reached back through the walker to an `R_W`-bit magnitude compare against the
  FIFO head. **Round 5 (harvested 2026-08-13) carried every predicate beside its counter
  for +25 flops: 5,952 ALM, slack -0.550 -- the recurrence is done, and the two families left are
  FAN-OUT and LAUNCH rather than depth** (the rank-1 select at fan-out 160, ~2.8 ns of it pure
  interconnect; and the line-buffer M10K's flow-through launch into the record bus, P18's exact
  family, at -0.5..-0.374). **Round 6 (shipped 2026-08-13, re-probe owed) is the campaign's last**:
  `LOAD_REPL = 4` fan-out banding at zero flop cost, plus a probe-side raise to the P27 fitter-effort
  basis -- after which this probe's slack is no longer comparable to the default-effort leaf probes.
  Every round has been schedule-invariant and all six present identically. Closure is estimated at
  roughly -0.1..+0.6; a miss floor-gates the unit at the final number by user decision, with 150 MHz
  re-opened at full-SM integration.

### `core/copy_dispatch.sv`

The **COPY dispatch shim** (spec §2.7/§4.4/§4.5/§4.6.2): `copy_engine`'s descriptor accept face,
plus the **per-warp copy shape register file** §2.7.1 places at the dispatch point. Two jobs in one
module because they share that file — CPSHAPE writes it, CPASYNC snapshots it. **Adds no cycle** —
the descriptor is a combinational assembly and the engine's own push register is the capture. Sim
mirror: `CopyEngine::accept` (`sim/src/timing/copy_engine.cpp`), which reads an ALREADY-RESOLVED
descriptor out of the functional model's trace record; the shape file is the RTL's own realization of
what that oracle resolved at issue, so the sim has no timing-side counterpart for it. Storage is
`NUM_WARPS` × {32 b S, 32 b packed shape} in flops — 0 M10K / 0 MLAB / 0 DSP.

**CPSHAPE is not dispatched here.** §2.7.1 routes it to the ALU as an ordinary no-`rd` arithmetic op
(the SETRPC precedent), so on the dispatch face it is indistinguishable from any other. That is why
`warp_scheduler` exports the `cps_valid_q` MARKER SIDEBAND (spec §2.7.1's RTL note) — the marker, not
a decode, identifies the presentation.

| Contract point | Value |
|---|---|
| Dispatch face in | `dp_valid_q`/`dp_bundle_q`/`dp_op_a_q`/`dp_op_b_q`, REGISTERED forward |
| Marker sideband in | `cps_valid_q`, REGISTERED forward and **UNDELAYED** (it rides the ISSUE face). **This shim owns the operand-collect delay**, the `tmrow_q` mould: one `pipe_delay #(DEPTH 1)` enabled on `!wb_stall_q`. Depth 1 is structural, and the enable is load-bearing — a delay that advanced during a freeze would put the marker on the frozen bundle and write a shape from an unrelated instruction's operands |
| Launch face in | `lch_valid`, §2.7.1's reset clause — clears every warp's entry, so a CPASYNC with no preceding CPSHAPE sees R = L = 0 and fails §2.7.2's legality rules at issue rather than copying nothing silently. The per-warp launch set is not read: the whole file belongs to the launching kernel |
| Shape write (§2.7.1) | On a marked presentation, LANE 0 of the two operand vectors: rs1 = S (global row stride), rs2 = the packed shape, stored VERBATIM (mode [31:28], R [27:16], L [15:0]) and sliced at the snapshot — bit-identical to the sim's `copy_shape_packed` and kernel_cc's `GPU_CP_SHAPE_PACK` |
| Descriptor face out | `copy_engine`'s `acc_*` group pin for pin: `acc_g_q` = lane 0 of rs1 (global source base G), `acc_d_q` = lane 0 of rs2 (SMEM destination base D), `acc_s_q`/`acc_l_q`/`acc_r_q`/`acc_mode_q` from the warp's shape entry. The engine's 16/12/4-bit widths are exactly the packed fields', so the slice is the whole conversion. `acc_valid_q` while the engine's FIFO is full is ILLEGAL (§4.3's occupancy gate) |
| Ordering | Structural, not arbitrated: single-issue through a single-slot in-order operand collector means a CPSHAPE (UNIT_ALU) and a CPASYNC (UNIT_COPY) can never present together, so a warp's shape write always lands at an edge strictly before its next CPASYNC reads it (§2.7.1's program order), and a later CPSHAPE cannot retro-apply because the snapshot goes into the engine's FIFO entry. Different warps use different entries |
| Legality | NOT checked here. §2.7.2 makes it an ISSUE-time fault (PANIC_COPY_DESC, cause 0xB) and `copy_engine`'s input contracts assume it |
| Stall dedup | `wb_stall_q`, REGISTERED backward. Both effects gate on `!wb_stall_q` and fire on the LAST cycle of a held presentation — the sim's commit cycle. A repeated shape write would rewrite the same entry harmlessly but would also mask the write from the slot behind it. No `was_frozen_q` pin (same argument as the other three shims) |

### `core/copy_mem_smem_cluster.sv`

The **COPY PATH END TO END** as one hierarchy node: `copy_engine` + `lsu_cluster` (+ its nine
members, including the whole L1 and its transport) + `smem_unit` at `ENG_WRITE_CLIENT = 1`.
**Wires only, no logic** -- the one piece of arbitration the copy path needs lives one level down, in
`l1_cluster`, where the transport is. Its two reasons to exist are the `lsu_mem_cluster` /
`tensor_smem_cluster` pair's: it is the DUT for the composed testbench, and it is fit probe P31.

- **Two edges are CLOSED here, and each was TB-driven on both sides until now.** The TRANSPORT
  CLIENT (§5.3.4, timing_discipline row 24): the engine's registered request into
  `lsu_cluster`'s `copy_rd_req_*_q`, the yield wire `copy_rd_slot_staged` back into the engine's
  `mem_rd_slot_staged`, the show-ahead response head with the engine's pop, and the broadcast fill
  beats. And the SCRATCHPAD WRITE PORT (§5.7, row 25): the engine's client presentation
  (`eng_cl_*`), its own grant register `eng_owned_q` and combinational `eng_acquire` forward, with
  `eng_wr_port_busy_q` back. The engine's two exclusivity obligations -- records only under the
  committed grant, acquire only against an idle write port -- are **discharged** here rather than
  assumed, because the engine is what drives them.
- **The yield wire is the load-bearing connection.** `copy_rd_slot_staged` reports the cache's
  STAGING decision, so an engine that stages only while it reads low can never present on the same
  cycle the cache does and the strict-priority mux never actually drops a request -- which is what
  makes a read slot with no backward wire safe. It also means the engine's registered divergence D1
  has no cycle-level content at this composition: the peek is produced one boundary earlier, exactly
  as `lsu_mem_if`'s `rd_slot_staged` port comment asks the muxing cluster to do, and means the same thing at the same
  time.
- **Everything else is exported**, because its producer or consumer is a unit that does not exist in
  RTL yet: the engine's dispatch accept, occupancy, completion and `cp_stall` freeze; the LSU's
  dispatch face, writeback request, Avalon-MM master, status group and §2.4 shared-memory push face
  (which deliberately does NOT connect to the scratchpad's queue -- the AGU's beat/meta record and
  `smem_fifo_entry_t` are different shapes, and the adapter is the absent shared-memory front end);
  and the scratchpad's SIMT push edge, writeback edge and tensor-streamer read edge (the mirror of
  `tensor_smem_cluster`, which exports the engine edge for the same reason). The LSU's status group
  and the scratchpad's completion total carry the §4.3 scheduler observables up verbatim
  (`st_fifo_count_q` / `st_fifo_pushes_q`, `sm_completions_q`, `sm_store_path_quiescent_q`).
- **Eleven zero-logic OBSERVABLE taps** (`obs_*`) carry the two closed edges out, including
  `obs_l1_rd_req_valid_q` (the cache's own un-muxed claim, which is what pins the yield term to
  `l1_mshr`'s flop) -- the
  `tensor_smem_cluster` `smem_req` precedent: an observable exported so the handshake it belongs to
  is interpretable at this boundary, and what the arbitration SVAs are written on at settle. None is
  read inside the design.
- **Freeze asymmetry, inherited from both neighbours.** `cp_stall` -- REGISTERED backward, the
  arbiter's registered stall, asserted = "this cycle is frozen" -- reaches only the COPY ENGINE:
  `smem_unit` is structurally exempt from the writeback-stall freeze (§4.7) and `lsu_cluster` has no
  freeze port at all -- its producer spaces presentations instead.
- **Status / ladder:** L0 (`rtl_lint_copy_mem_smem_cluster`,
  `rtl_lint_copy_mem_smem_cluster_shallow`, `rtl_yosys_smoke_copy_mem_smem_cluster`); L1 **SMOKE
  only**, but the composed kind -- `tb/copy_mem_smem_cluster/`, both `--x-assign` modes, the whole
  copy path against a flat physical memory with the scratchpad read back through its own SIMT load
  port. **L4: P31 HARVESTED 2026-08-13, ACCEPTED** -- `m10k == 135` exact
  (**18** engine + 85 LSU + 32 scratchpad, every term fit-measured) / `dsp == 0` / 164 MLAB /
  29,386 ALM / 36,199 regs, fitter Successful; timing informational under the composed-cluster
  posture at −3.687, with the worst family a RECORDED FINDING: pre-registered cone (c), the
  two-client read slot's combinational yield fanning from the coalescer's address selection into
  the engine's walker recurrence — the §5.3.4 yield contract itself, an integration-phase item
  beside the stall-broadcast class. Round record: the P31 row in `rtl/synth/probes/README.md`.

---

### `core/dispatch_pkg.sv`

The issue→dispatch spine's shared package (spec §4.3–§4.5, §4.7, §7): the decoded dispatch bundle
(`dispatch_bundle_t`, 128 b — the SIDEBAND of one issued instruction; the two 1,024-bit operand
vectors travel beside it on the GPRF's read-data ports, never inside it), the `exec_unit_e` encoding
(mirrors the sim's `ExecUnit` enum by value), the GPRF geometry ({warp, reg} bank addressing,
`GPRF_ADDR_W` 8, `OPERAND_W` 1024), the arbiter's fixed-client indices, and the §4.7 stall bank:
the packed struct `wb_stall_bank_t` (one field per freeze consumer, the map every composition level
reads), its width `WB_STALL_W` and the two standalone-cluster floors, beside `WB_SKID_REPL` and the
banded skid select the wide units share (`wb_skid_data` / `wb_skid_mask`). The `op` field is the
unit-local operation select (`OP_W` 10), one statement of each layout: `decode_unit` writes it
through the package's builders (`alu_arith_op`, `alu_branch_op`, `alu_jump_op`, `alu_special_op`,
`muldiv_op`, `ldst_op`, `sfu_op`, `sys_op`, `tn_op`), and `alu_unit`, `reconv_stack` and
`warp_scheduler` read the ALU fields through its accessors (`alu_cls`, `alu_pred_taken`,
`alu_cond`, `alu_sp_sub`, `alu_src2_imm`, `alu_is_jalr`, `alu_fn`, `alu_csr_id`); `writes_rd()` is
§4.7's x0 rule. The
**ALU encoding is FIXED** (spec §4.5: `op[9:8]` class arith/branch/jump/special,
`op[7]` the 1-bit static prediction whose target is always pc+imm, `op[6:4]` condition-or-selects,
`op[3:0]` the arith fn matching the sim's `AluOp` by value + LUI/AUIPC; `ALU_BR_*` name the branch conditions), along with the `alu_cls_e`
/ `alu_join_e` enums and `JOIN_N_W` (5 — the §2.6 31-live-entry bound). The **MULTIPLY and DIVIDE
encodings are FIXED too** (`op[1:0]` = the RV32M funct3[1:0] variant in both — the sim's `MulDivOp`
by value for the products, its low bits for the divisions: DIV 00 / DIVU 01 / REM 10 / REMU 11, so
`op[0]` = unsigned and `op[1]` = remainder), and the divide's narrow-datapath geometry rides beside them
(`DIV_LANES` 4 / `DIV_GROUPS` 8 / `DIV_MAX_ITER` 32 = the sim's `kNumDivideLanes` /
`kDivideLaneGroups` / `kDivideLatency`, `DIV_WC_COMPUTE` 272 = `kDivideWorstCompute`, and
`DIV_DLC_W` 9 — the reserved-slot down-counter's width). TMMA's rd-field-as-source
is a DECODE-side field mux: `rs2` already carries the rd-field register, so the operand collector
has no TMMA special case. Geometry constants restate smem_pkg/tensor_pkg copies
(package-forest rule).

### `core/gprf_file.sv`

The **general-purpose register file** (spec §7): 32 per-lane banks at bank address
`{warp, register_index}` — warp selection is RAM ADDRESSING, never a mux, and lane N maps to bank N
in both directions, so the spine is crossbar-free. Per lane, TWO `prim/prim_ram_sdp` 256×32 /
`OUTPUT_REG=0` instances (2R+1W via replication, spec §7): **64 M10K total, 100% filled**, and the
module holds NO flops — the operand data registers ARE the M10Ks' read-data registers. x0 reads
return zero structurally: rows `{warp, 0}` are never written — the §7 x0-write discard is the WRITE
DRIVER's obligation (`wb_arbiter`'s `gw_en`; this module's input contract is `wr_en` implies
`wr_reg != 0`, so no compare sits between the winner mux and the 64 write-enable pins) — and an
M10K powers up cleared (wrapper artifact 4), so no x0 cone exists on either side.
Sim mirror: **none** — the timing model has no GPRF (`FunctionalRegisterFile` is functional-only,
spec §7 simulator note), so the data plane is verified by TB reference, not cosim.

| Contract point | Value |
|---|---|
| Read ports A/B in | `rd_en_*`/`rd_warp_*`/`rd_reg_*`, COMBINATIONAL forward (synchronous-RAM address-port shape); one shared address per port broadcast to all 32 banks |
| Operand data out | `rd_data_*_q` (1,024 b), REGISTERED forward — 1-cycle read; updates ONLY on an accepted read, holds indefinitely otherwise (the wrapper hold clause carries the §4.7 freeze) |
| Write port in | `wr_en`/`wr_warp`/`wr_reg`/`wr_mask`/`wr_data`, COMBINATIONAL forward (address-port shape, driven by `wb_arbiter`'s winner mux); per-lane enables = the active mask (§2.6 divergence), whole-warp single-cycle commit (§7). INPUT CONTRACT: `wr_en` implies `wr_reg != 0` (the x0 discard is the driver's) |
| Input contract | no same-address read+write in one cycle — the §8 scoreboard pending discipline (mixed-port RDW is UNDEFINED at the wrapper); TB-legality until the scheduler exists, first-class SVA target at settle |

### `core/opcol.sv`

The **operand-collect stage** (spec §4.4): the single-slot uniform 1-cycle gather between issue and
dispatch — structurally one registered sideband rank riding beside the GPRF's own read pipeline.
Drives the GPRF read addresses combinationally off the registered issue face (issue at N → face
presented N+1 → dispatch face complete N+2 → a unit's result after its pipeline depth (the ALU
as landed: 4-stage, arbiter at N+6, the §4.7 offset 6). The §4.7 `wb_stall_q` -- the arbiter's
registered stall -- gates BOTH the sideband rank and the GPRF read enables, so a
frozen cycle holds the dispatch presentation and the banks' read data alike. This stage also owns
the DISPATCH POINT, so §6.5's ECALL retirement is its output: a `deact_*` pulse rides beside the
dispatch face for the warp the hardware marks inactive. Sim mirror:
`OperandCollector` (`sim/src/timing/operand_collector.{h,cpp}`); the retirement's sim peer is
`TimingModel`'s `deactivation_request_` wire (timing row 18).

| Contract point | Value |
|---|---|
| Issue face in | `is_valid_q`/`is_bundle_q`, REGISTERED forward — the warp scheduler's output (composed in `issue_cluster`; TB-driven in the leaf and spine TBs); the producer holds the face frozen through a stall cycle |
| GPRF read drive out | `gr_*`, COMBINATIONAL forward (address-port shape); both ports driven on every issue (§4.4 — unused operand slots read harmlessly) |
| Dispatch face out | `dp_valid_q`/`dp_bundle_q`, REGISTERED forward; the cluster's full dispatch face is this pair PLUS `gprf_file`'s read-data registers, valid the same cycle. Consumers self-select on `dp_bundle_q.unit` (§4.5 pull model); no accept backpressure exists (§4.3 issue bookkeeping) |
| Deactivation face out | `deact_valid_q`/`deact_warp_q`, REGISTERED forward (§6.5) — set by the dispatch rank's own edge on `unit == UNIT_SYSTEM`, which identifies ECALL exactly (every other SYSTEM-opcode instruction is issue-consumed by §4.3 and never reaches a dispatch face). Frozen with the rank, so it stands for exactly one NON-frozen cycle per dispatched ECALL = exactly one consumption, since the scheduler that reads it freezes on the same wire. `deact_warp_q` is `dp_bundle_q.warp`, not a second register |
| Freeze in | `wb_stall_q`, REGISTERED backward — one replica of `wb_arbiter`'s stall bank; panic-drain occupancy query = `dp_valid_q` (timing row 3 — never an issue gate) |

### `core/wb_arbiter.sv`

The **writeback arbiter** (spec §4.7): the single GPRF writeback port's fixed single-winner
priority lattice — gather load > SMEM completion > reserved fixed writeback (a due divide counts
as fixed) > opportunistic divide drain > idle — and the writeback stall. The pick is COMBINATIONAL
over the client faces — the LDST and divide clients registered, each fixed unit's a select off two
adjacent flops; the winner drives the GPRF write port the same cycle and the
committed decision registers into the `cmt_*` pulse (visible +1 = §8's scoreboard-clear timing).
**The stall is REGISTERED backward.** The equation — an LDST-typed source takes the port while a due
reserved writeback holds, never on LDST-vs-LDST — is combinational over the client faces (the fixed
ones already selected inside their own units) and lives on `wb_stall_d`, a **`(* keep = 1 *)`
named node**: it survives in the netlist under its own hierarchical name, so a physical assignment
can be written against the equation itself. Absorbed into the bank's input cones it would leave nothing to constrain, and a constraint written against the
bank's outputs instead reaches the replicas rather than the equation. That one D input registers into
`wb_stall_bank_q`, a `(* dont_merge *)` bank of `STALL_REPL` identical one-rank replicas driving the
`wb_stall_q` port, so the freeze's fan-out splits at the source and every domain member holds
its state at the edge ending the cycle on which it reads a replica high. One rank, replicated, never
re-registered: a consumer taking a second rank would lag two cycles and break the depth the skid rank
is sized for. `was_frozen_q` IS that second rank, exported as the once-per-op dedup key. The lag is
covered INSIDE each fixed unit rather than here: a unit selects between its result rank and the skid
rank behind it under its own stall replica and presents ONE face, `fx_*`, already carrying the entry
it owes the port this cycle — the held entry while frozen, the result rank otherwise. A preempted due
writeback therefore drains on the frozen cycle and its successor the cycle after, leaving the port
schedule cycle-for-cycle what an immediately consumed stall gives, and this module carries no
knowledge of the pair behind the face. What the arrangement costs is one select level ahead of the
stall equation: flop → the unit's 2:1 face select → the equation → the bank flop. The module's
registers NEVER freeze (the port keeps working on a stall cycle — the sim arbiter's ungated commit).
Central input contract: `fx_valid` is ONE-HOT-OR-ZERO per LOGICAL cycle — the §4.3 bitmap guarantee,
which admits at most one due maturation per cycle; TB legality now, first-class SVA target at settle.
The one carve-out is stated in the header: a valid fixed face may coincide with a due divide ONLY
while `wb_stall_q[0]` — a unit presenting its held entry beside a divide that came due during the lag
cycle — which the lattice drains fixed-first, the divide on the next port-free cycle, with no
starvation path. The winner field mux is an order-free one-hot AND-OR over SIX arms (~6 × 1,024 b — the P33 watch cone), split across TWO LEVELS as a routing measure: level 1 merges the four fixed-class faces (the three fixed units and the divide) into one `(* keep = 1 *)` `fc_*` bundle under contract-derived one-hots — `fx_valid` is one-hot-or-zero per §4.3, and `w_div` carries `!fixed_present`, so the divide arm is admitted on exactly the cycles the lattice can grant it — and level 2 is a three-arm AND-OR (gather, SMEM, fixed-class). Only level 2's arms physically reach the GPRF bank columns, so three 1,024-bit sources converge on the write-port neighbourhood instead of six; the `keep` is load-bearing (unkept, synthesis folds the intermediate select back into the arms and the fan-out re-converges). Fields, grants, lattice, stall equation and schedule are identical to a flat six-arm mux — only the netlist topology differs. The write drive's enable carries the §7 x0 discard as per-client dest-nonzero terms computed off the client faces in parallel with the lattice — the P34 finding: a serial (muxed-dest != 0) compare between the mux and the 64 write-enable pins is what cost the composed fit its margin.
Sim mirror: `WritebackArbiter` (`sim/src/timing/writeback_arbiter.{h,cpp}`).

| Contract point | Value |
|---|---|
| Gather client in | `wbr_*_q` + `wbr_accept` backward — pin-for-pin `lsu_gather_file`'s writeback face; TB-driven until integration |
| SMEM client in | `swb_*_q` + `swb_take` backward — pin-for-pin `smem_unit`'s `wb_*` face (no mask: full 32-lane packet; the unit is structurally freeze-exempt, row 20) |
| Fixed clients in | `fx_valid`/`fx_warp`/`fx_dest`/`fx_mask`/`fx_data`, packed client-major ×3 (ALU/MUL/SFU, §4.7) — ONE face per unit, COMBINATIONAL forward: each is that unit's own 2:1 select over its result rank and the skid rank behind it, so what arrives here is already the entry the unit owes the port this cycle. A unit's ranks advance on the freeze, never on a grant (a result rank's overwrite IS the consume), so there is no take: `fx_take` is exported as OBSERVABILITY ONLY and no unit consumes it. An x0-target op presents NOTHING (§4.7) Each unit's select output is a kept node (`fx_*_x`, `(* keep = 1 *)`), so the 2:1 stays inside the unit and one bundle per client reaches this mux rather than the synthesizer folding the select into the winner arms and pulling both ranks' wires here. |
| Fixed input contract | `fx_valid` is ONE-HOT-OR-ZERO per logical cycle (§4.3's one-due-per-cycle bitmap guarantee), so no priority encode is needed among the fixed clients: `w_fixed = !ldst_present ? fx_valid : '0`, one order-free AND-OR arm per client, each masked by its own winner term. The single carve-out: a valid fixed face may coincide with `div_due` only while `wb_stall_q[0]` |
| Divide client in | `dv_*_q` with `due` (§4.6 completion slot) + `dv_take`; due ⇒ tier 3, buffered-not-due ⇒ tier 4 into an idle port only |
| GPRF write drive out | `gw_*`, COMBINATIONAL forward (address-port shape into `gprf_file`) |
| Committed pulse out | `cmt_valid_q`/`cmt_warp_q`/`cmt_dest_q`/`cmt_mask_q`, REGISTERED forward — the future scoreboard's clear input (§8: visible the cycle after selection) |
| Stall out | `wb_stall_q[STALL_REPL-1:0]`, REGISTERED backward — the `(* dont_merge *)` replica bank `wb_stall_bank_q` of the §4.7 equation (an LDST-typed source takes the port while a due reserved writeback holds; NEVER on LDST-vs-LDST), consumed one cycle after it is computed. The equation itself is the KEPT NAMED NODE `wb_stall_d` (`(* keep = 1 *)`) — the one LUT output feeding every replica's D input, and the node a physical assignment targets, since an assignment written against the bank's outputs would reach the replicas instead. Every bit carries the same value on every cycle, so the count is invisible to the contract; each consumer takes one index. There is no combinational stall port, which makes a straggler an elaboration failure rather than a review item |
| Stall history out | `was_frozen_q`, REGISTERED backward (row 17) — `wb_stall_q[0]` one rank behind, "the previous edge was frozen": the dedup key for the once-per-presentation consumers (`alu_unit`'s branch redirect and divergence push, `reconv_stack`'s answer and branch fires) |
| `STALL_REPL` | Replica count, default **1** — standalone probes and TBs take a single bit. The composition's policy is one replica per freeze-domain consumer, and one per clock-enable group of roughly 2K registers or fewer inside the tensor cluster, so no single flop drives more than the size class the fabric routes: `issue_cluster` defaults to **17** and `sm_outer_cluster` to **25** (`dispatch_pkg::WB_STALL_ISSUE_FLOOR` / `WB_STALL_OUTER_FLOOR`, each level's standalone consumer count, which its guard takes as a floor — the wide units' skid faces take `WB_SKID_REPL` = 4 replicas apiece, bits 13..24 for ALU / multiply / SFU, one per eight-lane band of the 1,024-bit skid select) and `sm_top` to **51** = 25 scalar-and-skid consumers + the tensor cluster's 26-wide nested slice. The map is the packed struct `dispatch_pkg::wb_stall_bank_t`. The only other legal value is **1** — one flop for the whole domain, distributed on a dedicated high-fan-out network — where each level's `stall_bank` view fans replica 0 out to every field. The arbiter's own guard admits any value ≥ 1; the composition levels pin the two legal shapes |

### `core/opcol_wb_cluster.sv`

The composed issue→writeback spine: `opcol` + `gprf_file` + `wb_arbiter`, wires only — the GPRF is
the shared resource (opcol owns the read faces, the arbiter's winner mux the write face), and the
cluster's dispatch face is the pair of opcol's sideband rank and the GPRF's read-data registers.
Spine-only composition (campaign decision D2): every client face and the issue face are exported to
the TB; the two pin-for-pin real producers (`lsu_gather_file`, `smem_unit`) compose at integration
as wiring. The three fixed clients are TB-driven here as ONE face each (`fx_*`, packed
client-major) — the shape a real unit presents after its own rank select, so the driver owes the
already-selected entry and no skid pin crosses this boundary. `STALL_REPL` (default 1) passes
through to the arbiter; this spine has exactly one freeze-domain member, `opcol`, which takes
replica 0 — the index this node's `wb_stall_q` export uses. `was_frozen_q` is exported beside it. `opcol`'s §6.5 `deact_*` retirement
pulse is exported here for observability — its real consumer is the warp scheduler, which composes in
`issue_cluster`.

### `core/alu_unit.sv`

The **ALU and its local dispatch controller** (spec §4.5/§4.6): the **four-stage, fully
pipelined** 32-lane integer unit, the branch-resolver home (§4.2/§2.6), and the §4.7 `FIXED_ALU`
writeback client — one module, since the warp-wide ALU's "drain 32 threads" is a single pass down
the pipeline and the controller reduces to the §4.5 self-select plus the single-entry result
buffer. **EX0** (the dispatch-face cycle, N+2): face decode, the pc+4/pc+imm scalars, and the
BROADCAST RANK — rs1 and the **already-muxed operand B** (the src2 imm-vs-rs2 select resolves
here, warp-scalar off the face, so the rank holds the operand rather than rs2 beside a select;
a branch registers rs2 unconditionally, since `op[4]` means "second source is imm" only for the
arith class) plus four `dont_merge`-banded register copies of the remaining narrow controls
(imm/fn/cond/jump-select and the two scalar adders' results, the copy_engine LOAD_REPL idiom
promoted to a stage; P35 rounds 3–6 measured the control/imm fan-out into 1,024 bits of datapath
at ~9.5 ns from ANY launch topology, so it owns a cycle), plus the four BAND-PARTIAL JALR base
ORs (`e0_jbp_q`) — the masked OR of the active lanes' rs1 split eight lanes to a partial, so the
32-source gather never crosses the datapath in one cycle; these four hold *different* values and
so carry no `dont_merge`, unlike the control copies beside them. **EX1 — LANE COMPUTE** (N+3):
every result CANDIDATE and every RAW compare evaluated in parallel off BAND-LOCAL e0 flops — the
lane's operand B is a plain slice of the e0 rank, not a mux — each landing in its own `e1_*` slot
(`e1_addsub_q` / `e1_logic_q` / `e1_shift_q` / `e1_pass_q`, 1,024 b apiece, plus
`e1_eq_q`/`e1_lts_q`/`e1_ltu_q`, 32 b apiece; the compares serve both the §4.2 branch conditions
and SLT/SLTU). **Nothing selects here**: the fn and cond selects are pre-decoded into
`dont_merge`-banded one-hots (`e1_sel_x_q` 5 b × 4 bands + `e1_sltu_x_q`, `e1_cond_x_q`) and
re-registered beside the candidates, so the wide result-select chain never stands behind the
datapath feeding it. The JALR base reduces here too — a 4-way OR of the registered partials
(exact because OR is associative and an empty band's partial is zero; sound by §4.8.3's
agreement-or-panic, UNDEFINED on a violating warp, which faulted at issue) — and its +imm target
registers into `e1_jalr_t_q`. **EX2 — SELECT + REDUCE** (N+4): the per-lane result as a flat
five-way AND-OR of the registered candidates under the band-local one-hot (the SLT word assembled
from `lts`/`ltu`), the per-lane taken bit as a cond select over the registered compares, and the
warp-wide reduction registered as SCALARS — `e2_tk_q` (the taken∧mask vector, downstream's
`dv_push_other_mask`), `e2_diverged_q`, `e2_taken_uniform_q`, and the two JALR PC equalities
`e2_jalr_ne_pci_q`/`e2_jalr_ne_pc4_q` — which leaves the resolve stage pure scalar logic.
**EX3 — RESOLVE** (N+5): the §4.2 PC-compare flush off those registered scalars (never a
direction compare; branch/JAL compares reduce to direction ^ prediction qualified by `imm != 4`,
and JALR's runtime equalities arrive pre-computed), the §2.6 divergent forced-fall-through, the
JOIN outcomes, and the redirect/shadow-clear/push side effects; the fx rank captures at end of
N+5 and presents at N+6 — **the §4.7 offset 6, the unit's divergence-ledger entry D2
(USER-AUTHORIZED 2026-08-13, ADOPTED at the same-day convergence realignment)**, the EX2 rank
splitting the three P35 residual families that all ran compute-and-select in one cycle. The
**sim `ALUUnit`, spec §4.6/§4.7 and the reference traces all carry the four-stage offset-6
shape**; ledger state: **EMPTY** — D1 ADOPTED (rounds 3 + 7, offset 5) and D2 ADOPTED (offset 6),
both realigned 2026-08-13. Redirect at EX3 = execute+3, the branch shadow spanning the five
issue→resolve edges. Iteration latency 0 — 1 op/cycle, four in flight. Side effects dedup on the
arbiter's `was_frozen_q` (row 17) — `was_frozen_q` high exactly identifies a repeat EX3 evaluation,
because a frozen edge holds opcol's hand-off and every internal rank alike; `wb_stall_q` gates all
four ranks, the skid rank and the JOIN drain's advance (the drain ARM is deliberately not
freeze-gated — an op's first EX3 evaluation may itself be a frozen cycle, and the once-per-op arm
must load on that first presentation; the sim's unconditionally-committed Reg). An N≥2 `JOIN_MERGE` defers its shadow clear N−1 cycles through
the drain counter; `bs_clear` is a per-warp vector because a drain's final pop can land beside
another warp's same-cycle resolve. x0/no-rd ops (branches, `SETRPC`, `CPSHAPE`) present nothing
(§4.7). Sim mirror: `ALUUnit`
(`sim/src/timing/alu_unit.{h,cpp}`) — the four-stage offset-6 mirror (three registered slots ahead of the result buffer).

| Contract point | Value |
|---|---|
| Dispatch face in | `dp_valid_q`/`dp_bundle_q` + `dp_rs1_q`/`dp_rs2_q`, REGISTERED forward (opcol's rank + the GPRF read-data registers); self-select on `unit == UNIT_ALU`, no accept backpressure (§4.3) |
| JOIN outcome face in | `jn_valid`/`jn_outcome`/`jn_next_pc`/`jn_drain_n` — **PROVISIONAL** (the reconvergence-stack unit does not exist; TB-driven). Input contract: stands during every JOIN's EX3 (resolve) cycle — three cycles after the dispatch face — held through a stall re-presentation |
| TMEMRD row face | `tmrow_dp_q` in (REGISTERED forward: the §2.2/§2.5 issue-resolved effective row `(tmem_base[warp] + imm12) & 0xFFF`, already delayed by the composition to stand aligned with the dispatch face); `tm_req`/`tm_req_row` out (COMBINATIONAL during EX0 — `tm_req_row` IS `tmrow_dp_q`, never the bundle's raw `imm`: §2.5 applies `TMEMBASE` to `TMEMRD` exactly as to the three writers, and §4.5 ships only the raw literal in `imm[11:0]`); `tm_row` in (row data during EX3 — the producer's window is EX0→EX3, three full cycles). The §4.3 parity schedule remains the tensor front end's at composition |
| §6.4 `num_warps` in | `nwarps_q`, REGISTERED forward from `issue_cluster`'s launch latch — the LAUNCHED warp count (popcount of the §6.2 launch mask), not the elaborated `NUM_WARPS`. Kernel-constant, so it is read where the CSR constant vector is built rather than pipelined; the composition's reset value is the full geometry, which is what a standalone TB or fit probe that never pulses launch reads |
| §6.4 `sm_id` / `num_sms` in | 8-bit STRAP CONSTANTS, threaded `sm_top` → `sm_outer_cluster` → `issue_cluster` → here and read at the CSR constant mux like `nwarps_q`. Tied per instance by the composition (`soc_top` ties sm_id to the generate index; a single-SM top and every fit probe tie 0 and 1 — the probes tie CONSTANTS deliberately, so the fitter folding the two mux arms is the deployed shape being priced). The CSR id is 3 bits (`op[2:0]`; ids 5–7 unencodable, folded onto the warp_id arm) |
| Redirect out | `rdr_valid`/`rdr_warp`/`rdr_target`, COMBINATIONAL backward during EX3 (ledger D2; §4.2 same-cycle consumer = fetch/decode) — **PROVISIONAL** TB-observed |
| Shadow clear out | `bs_clear[NUM_WARPS]`, COMBINATIONAL backward per-warp pulses; fires only on correct-prediction resolves (a flushed warp's clear rides the redirect consumer) — **PROVISIONAL** |
| Divergence push out | `dv_push_*` ({warp, other_pc, other_mask, restore_mask}; the stack unit adds the armed rpc) — **PROVISIONAL** |
| §4.7 client face out | ONE FACE, no take pin. `fx_valid`/`fx_warp`/`fx_dest`/`fx_mask`/`fx_data`, COMBINATIONAL forward, pin-shaped to `wb_arbiter`'s `FIXED_ALU` slice: a 2:1 select keyed by this unit's own `wb_stall_q` between the result rank `fx_*_q` and the skid rank `fxs_*_q` one unfrozen edge behind it — one LUT level off two adjacent flops, presenting the skid rank while frozen and the result rank otherwise. The result rank is overwritten on every unfrozen edge and that overwrite IS the consume (the arbiter's read is pure; no `fx_take` pin exists here); the skid rank holds whatever that overwrite would otherwise have discarded. The skid costs no latency — on an unfrozen run the face IS the result rank and the issue-to-writeback offset stays 6 (ledger D2) |
| Freeze in | `wb_stall_q`, REGISTERED backward (one replica of the arbiter's bank; gates all four ranks and the skid rank, and keys the outgoing face select); `was_frozen_q`, REGISTERED backward one rank behind it (the once-per-branch dedup); panic-drain occupancy = `e0_valid_q \|\| e1_valid_q \|\| e2_valid_q \|\| fx_valid_q \|\| fxs_valid_q` — a preempted result held in the skid rank is still in flight (in-EX0 occupancy is opcol's `dp_valid_q`) |

### `core/multiply_unit.sv`

The **scalar multiply unit and its local dispatch controller** (spec §4.5/§4.6): the
`NUM_LANES`-lane (default 4) pipelined RV32M product datapath — `MUL`/`MULH`/`MULHSU`/`MULHU`,
GPRF-MUL-only per §2.1 — and the §4.7 `FIXED_MUL` writeback client. The lane front end holds
exactly one op while the warp drains through in `GROUPS = 32/NUM_LANES` lane-groups (the
scheduler's §4.3 iteration-latency countdown spaces MULTIPLY issues `GROUPS` apart; accept is
unconditional, mirroring the sim — an unspaced accept clobbers the drain). **FEED**: the
dispatch-face cycle sends lane-group 0 straight off the face into the lane multipliers' operand
registers and captures groups 1..7 GROUP-MAJOR into the `sh_a_q`/`sh_b_q` **shift ranks**
(position k holds group k+1) plus the op sideband into the `cap_*` rank; every later unfrozen
edge shifts the ranks one group toward position 0, so the drain reads position 0 straight into
the lane operand registers — no group-select network, no cursor fan-out into the rank, each
rank flop fed by its group-neighbour or the face. The one-hot drain cursor (`dr_oh_q`, the
tree's beat-counter idiom) marks only the last group. Each lane operand extends
into bit 32 per the §4.5 `op[1:0]` variant (`MUL`/`MULH` signed, `MULHSU` rs1-signed
rs2-unsigned, `MULHU` unsigned), so one signed 33x33 `prim_mult33_s_p3` serves all four
products. **MULT**: the wrapper's three register stages, shadowed by a three-deep
valid/last/high pipe (`s_v_q`/`s_last_q`/`s_high_q[MULT_STAGES:1]`), with the completing op's warp/dest/mask/writes-back
sideband (the `cs_t` struct) delayed beside the last group (`cs_q[1..3]` — needed because the shift ranks may
be overwritten by the next accept one cycle after the last feed at the minimum spacing).
**COLLECT**: the fx rank is the mirror shift rank — the landing group's high-or-low product
words enter at the top group position while the rank shifts one group down on every landing,
so after the eight consecutive landings group g stands at lane-major position g (no per-group
write enables, no landing-data fan-out); the last group's landing raises `fx_valid_q` for exactly one non-stalled cycle and
latches the sideband. Schedule: the §4.7 offset form at the shipped shape is **13** =
`STAGES(4) + 2 + (GROUPS-1)` — the four stages are the wrapper's three registers plus the fx
rank. **Divergence-ledger entry D1 (USER-AUTHORIZED 2026-08-14) — ADOPTED at the same-day
realignment**: the sim's `multiply_pipeline_stages` default is 4, spec §4.6/§4.7 carry the
4-stage offset-13 shape, and reference trace A2 is re-derived (the P36 round-1 fit had
measured the 2-register wrapper red at −1.361 with the 3-block partial combine in the collect
cycle; the group-drain cadence and §4.3 spacing never moved — only the completion offset).
The ledger is EMPTY. `wb_stall_q` gates every rank — the cap rank, the drain cursor, the wrapper
pipelines (their shared `en`), the shadow/sideband ranks, the result rank and the skid rank — and
keys the 2:1 select that turns those two writeback ranks into the unit's one outgoing face; no
`was_frozen_q` pin (the unit has no once-per-op side effects, so it needs no dedup rank). x0/no-rd ops drain normally but
present nothing (§4.7). Sim mirror: `MultiplyUnit` (`sim/src/timing/multiply_unit.{h,cpp}`) —
the four-stage offset-13 mirror.

| Contract point | Value |
|---|---|
| Dispatch face in | `dp_valid_q`/`dp_bundle_q` + `dp_rs1_q`/`dp_rs2_q`, REGISTERED forward (opcol's rank + the GPRF read-data registers); self-select on `unit == UNIT_MULTIPLY`, no accept backpressure (§4.3 spacing = `GROUPS`) |
| §4.7 client face out | ONE FACE, no take pin. `fx_valid`/`fx_warp`/`fx_dest`/`fx_mask`/`fx_data`, COMBINATIONAL forward, pin-shaped to `wb_arbiter`'s `FIXED_MUL` slice: a 2:1 select keyed by this unit's own `wb_stall_q` over the result rank `fx_*_q` — overwritten on every unfrozen edge, never held — and the skid rank `fxs_*_q` behind it (`fxs_valid_q` copies `fx_valid_q` unconditionally, the payload only under `fx_valid_q`), which is what the face presents while frozen, so it carries exactly the entry the freeze preempted; because the copy is an edge copy of the whole pre-edge rank, a following op's first group slice landing at that same edge cannot leak into the held entry. The take is a pure read (no `fx_take` pin). **Cadence expectation, not a contract invariant** (nothing relies on it — the arbiter never sees the pair): at §4.3's `GROUPS`-cycle spacing a second completion cannot mature while a preempted one is still held, so `fxs_valid_q && fx_valid_q` is expected never to hold here — the TB checks it, the unit carries no assertion |
| Freeze in | `wb_stall_q`, REGISTERED backward (one replica of the arbiter's bank; gates the cap rank, the cursor, the wrapper `en`, the shadow/sideband ranks, the fx rank and the skid rank, and keys the outgoing face select); panic-drain occupancy = `dr_act_q \|\| \|s_v_q \|\| fx_valid_q \|\| fxs_valid_q` — a result held in the skid rank is still owed a port cycle (in-FEED occupancy is opcol's `dp_valid_q`) |
| Schedule | face = FEED for group 0; group g's products land end of face+g+3; fx presents during face+`STAGES`+`GROUPS`-1 = issue+13 at the shipped 4-stage shape (ledger D1 ADOPTED — sim, spec §4.6/§4.7 and reference trace A2 all carry offset 13) — the offset the scheduler's bitmap reserves |

### `core/divide_unit.sv`

The **narrow iterative divide unit and its local dispatch controller** (spec §4.5/§4.6): a
`DIV_LANES` (= 4)-lane radix-2 restoring divider serving the warp in `DIV_GROUPS` (= 8)
**sequential lane-groups** with the per-group leading-zero-skip **early-out**, the §4.6 single
completion slot with its reserved-slot down-counter, and the §4.6/§4.7 `dv_*` writeback-arbiter
client — **no completion overlap**: the unit holds one warp end-to-end and reports busy from the
face until the buffered result drains. **FACE**: captures the RAW operand ranks (no arithmetic —
the narrow datapath does its own sign/magnitude work per group), the op sideband, the per-group
active vector (a group participates iff it has an ACTIVE lane; a warp with none degenerates to
group 0 alone, the sim's K = 3 floor) and the first active group's index; the reserved-slot
down-counter loads here. **INIT** (one cycle per group): the group's 4 lanes — PRE-SELECTED
into per-slot `sel_*` registers (operands, active bits, and the operand SIGN flags) a cycle
earlier (at the face for the first group off the dispatch inputs, at the previous group's FIXUP
edge otherwise off the captured ranks; the steer is a ONE-HOT AND-OR off isolate-lowest-set-bit
group bookkeeping, and the same one-hot `grp_oh_q` drives the FIXUP drain-rank write enables), so
the rank select sits off the INIT cone entirely — are converted to
sign/magnitude (the RV32M `INT_MIN` overflow corner falls out of the magnitude arithmetic — no
special case exists anywhere in the unit), and each lane's one-hot **bit cursor** loads at its
dividend's msb (empty for a zero dividend or an INACTIVE lane, §2.6's stale-lane rule), with the
first iteration bit pre-selected and the per-slot fixup flags (signs, divide-by-zero and its
precomputed `dzres_q`) registered. **ITERATE**: each non-stalled cycle every unfinished lane does
one restoring step at its PRE-REGISTERED dividend bit (`abit_q` — the cursor walk is
deterministic, so the bit is selected a cycle early and the loop-carried subtract launches from a
flop, not a select cone), shifts the cursor right, and pre-registers the next bit; the group
advances when all 4 cursors stand at-or-below bit 0 (a 4-lane reduce — no banding needed at this
width), k_g = `clamp(max over the group's active lanes of msb+1, 1, 32)` cycles after its INIT
(an all-done group still spends one iterate cycle, the k_g >= 1 floor). **FIXUP** (one cycle per
group): one conditional negate per result off the lane registers, landing the group's 4 results
DIRECTLY in the drain data register's lanes (`dv_data_q` is consumed only under `dv_valid_q`, so
the progressive loads are invisible and the 1,024-bit rank needs no second copy); the next
group's INIT follows immediately, or after the last group the **PUSH** cycle loads the sideband
and raises `dv_valid_q`. Schedule: face = issue+2; the dedicated operand-SELECT cycle at issue+3; the
group schedule spans issue+4 ..
issue+3+K, K = `Σ over active groups of (k_g + 2)` (worst `DIV_WC_COMPUTE` = 272); PUSH at
issue+4+K; `dv_valid_q` from issue+5+K; the reserved slot is issue+277
(`kIssueToWritebackOffset[DIVIDE]` = `DIV_WC_COMPUTE` + 5), where the worst case arrives already
due. **Divergence ledger: EMPTY** — sim (`DivideUnit`'s group-schedule `compute_cycles`, K+1
occupancy, single-cycle PUSH stage, single completion slot, full-occupancy `current_busy()`),
spec §4.3/§4.6/§4.7 (offset 277, bitmap length 278) and this unit all carry the same narrow
no-overlap schedule. The reserved-slot machinery is a single 9-bit down-counter (`dlc_q`, loaded
`DIV_WC_COMPUTE + 3` = 275 at the face, decrementing once per non-stalled cycle — the same gating
as the scheduler's bitmap — saturating at zero); `dv_due_q` is a true flop capturing "the result
standing next cycle has reached its reserved slot" (counter at-or-below one after the edge's
decrement; the saturated tail mirrors the sim's `>=` robustness). `busy_q` is FULL occupancy
(§4.3/§4.6): set at the face, cleared by `dv_take` — or, for an x0/no-rd op (which computes but
never pushes), at its last FIXUP edge — one of the two surviving scheduler→unit backward reads
(compute occupancy K + 2: the face and SELECT cycles plus the group schedule).
`wb_stall_q` gates every register **except the grant clear**: `dv_valid_q`, `dv_due_q` and `busy_q`
clear on `dv_take` whatever the stall says. That exemption is required, not cosmetic — with the stall
registered the arbiter can grant this unit on a frozen cycle (a held due divide taking the first
LDST-free cycle of a frozen stretch, or an opportunistic drain on the cycle after a collision), and a
gated clear would re-present the same result, drain it twice and wedge the scheduler on a `busy_q`
that never falls. The exempt clear cannot race the unit's own state: `dv_take` demands `dv_valid_q`,
so the slot is occupied, so neither a face take (gated on `!busy_q`) nor a PUSH edge can coincide
with it. On an unfrozen cycle both clears reduce to the ungated behaviour. Sim mirror: `DivideUnit`
(`sim/src/timing/divide_unit.cpp`).

| Contract point | Value |
|---|---|
| Dispatch face in | `dp_valid_q`/`dp_bundle_q` + `dp_rs1_q` (dividends) / `dp_rs2_q` (divisors), REGISTERED forward; self-select on `unit == UNIT_DIVIDE`, no accept backpressure (§4.3: busy-wire gate + `kDivideTravelWindow` spacing) |
| §4.6/§4.7 client face out | `dv_valid_q`/`dv_due_q`/`dv_warp_q`/`dv_dest_q`/`dv_mask_q`/`dv_data_q`, REGISTERED forward, pin-shaped to `wb_arbiter`'s `dv_*` face (all six are the unit's own flops — the completion slot IS the drain register rank) |
| Backward busy out | `busy_q`, REGISTERED — the sim's `DivideUnit::current_busy()` (timing_discipline row 4), FULL occupancy: face through the drain (no completion overlap) |
| Grant in | `dv_take` COMBINATIONAL backward (wb_arbiter's `w_div`; implies `dv_valid_q`, and is LEGAL on a frozen cycle) — clears the completion slot, taking priority over the freeze |
| Freeze in | `wb_stall_q`, REGISTERED backward (one replica of the arbiter's bank; gates the operand ranks, lane state, sequencer, `busy_q`, `dlc_q`, the drain registers and `dv_due_q` — everything but the `dv_take` clear); no `was_frozen_q` pin (no once-per-op side effects); panic-drain occupancy = `busy_q` (in-FACE occupancy is opcol's `dp_valid_q`) |
| Schedule | FACE; the dedicated operand-SELECT cycle; per active group INIT + k_g iterations + FIXUP (K = Σ(k_g+2), inactive groups skipped, K = 3 floor); PUSH at face+2+K; `dv_valid_q` from face+3+K; due at face+275 = issue+277, the bitmap's reserved offset; opportunistic drain any earlier idle port cycle; busy face..drain |

### `core/sfu_unit.sv`

The **piecewise-linear special-function unit and its local dispatch controller** (spec
§2.3/§4.5/§4.6): a `NUM_LANES` (= `dispatch_pkg::SFU_LANES` = 2)-lane evaluator serving the warp
in `GROUPS` (= 16) sequential lane-groups through an 8-stage lane pipe, plus the §4.7 `FIXED_SFU`
writeback client — a result rank `fx_*_q` overwritten on every unfrozen edge (the overwrite is the
consume; no `fx_take` pin), the skid rank `fxs_*_q` one unfrozen edge behind it, and ONE outgoing
face `fx_*`: a 2:1 select presenting the skid rank while the domain is frozen and the result rank
otherwise, so the arbiter sees the entry already chosen. `wb_stall_q`, one replica of the arbiter's
bank, gates every rank including the skid and keys that select; the unit has no once-per-op side
effects and so takes no `was_frozen_q`.
`fxs_valid_q && fx_valid_q` is expected never to hold at the §4.3 accept spacing — an informational
TB check, not an assertion — and panic-drain occupancy is `dr_act_q || |v_q || col_last_q || fx_valid_q || fxs_valid_q`. Both custom-1 instructions route here: raw `TLOOKUP` and the
descriptor-configured PWL families (CLAMP, EXP_SPLIT, CLZ_NORM, CLZ_NORM_EVEN, WRAP). One warp at
a time; the §4.3 countdown spaces accepts by the full occupancy. **The descriptor file is
PRE-DECODED at load time**: the `tl_*` write path decodes each incoming §2.3.3 descriptor word
combinationally (quasi-static, timing-free) into a 169-bit record — class/arm/SYM flags, funnel
shift base, fraction/index masks, the delta-mask carry planes, the CLZ_NORM_EVEN half-index
one-hot, the CLAMP domain bound, table base — held in a 16 × 169 `prim_ram_mlab` whose
ASYNCHRONOUS read serves the face and whose lack of a reset port makes the image survive
`CTRL.RESET` (§6.6); the all-zero power-up contents are bit-for-bit the RAW decode of a zero
word, so an unloaded slot behaves as §2.3.3's unconfigured state from power-up. **DSEL** (the face) is then a pure 16:1 mux over pre-decoded records by
`op[4:1]` plus one variant-qualify AND per flag into the `op_*` rank, stable for the whole drain;
group 0's operands go straight to `sel_q`, the rest of the warp GROUP-MAJOR into the `sh_q`
**shift rank** (position k holds group k+1). **PRE-SELECT** is the rank shifting one group toward
position 0 every unfrozen edge, so groups 1..15 stand at position 0 one per cycle, in order, and
enter `sel_q` from there — no steer network, no cursor fan-out into the rank; the one-hot drain
cursor marks only the last group — borrowing the predecessor's S0 cycle (no schedule cost). **The unifying funnel** is what makes the rest pipelinable and is why the RTL
looks nothing like `sfu_eval.cpp`: every non-raw family reduces to ONE 32-bit bidirectional funnel
shift of a prepared source, producing a word whose low half masks to the Q0.16-aligned fraction
and whose high half masks to the segment index — per-op constant net for CLAMP/EXP_SPLIT/WRAP,
per-lane (`16 + log2segs − e`) for the CLZ families, and **CLZ_NORM_EVEN collapses onto CLZ_NORM**
(normalize against the half-width index, OR the half-index one-hot in when `e` is odd — no second
datapath, no odd/even correction). The unit registers `32 − net` so the funnel is one 64-bit right
shift and the CLZ case is an ADD. **S0 PREP** does the magnitude/clamp compare, the u16 clip and
EXP_SPLIT integer part, the WRAP phase add and quarter-wave fold, the 32-bit prefix leading-one
index, and both shift amounts; **S1 NORM** runs the funnel, the masks, the 10-bit table-base add
and the raw-address mux; **S2/S3** drive the per-lane `prim_ram_sdp` copies (`OUTPUT_REG = 0`, the
freeze requirement) into a unit-owned `rd_q` rank; **S4/S5** decode the entry into the
`prim_mult18x2_s_p2` sum-of-two, which forms the whole interpolation accumulator with the model's
`2^15` rounding constant riding free, so the interpolant is the arithmetic slice `p[33:16]`;
**S6 SHIFT** runs one 35-bit arithmetic funnel that yields the POST-shifted value AND the deferred
round bit (the `(v + 2^(R−1)) >> R == (v >> R) + v[R−1]` identity), pre-muxes the POST value and
registers the S7 arm one-hots; **S7 POST/COLLECT** is one flat AND-OR operand select into ONE
shared 32-bit adder covering every fixup (deferred-round shift = `+roundbit`, ODD/half-wave negate
= `~v+1`, GLU fold = `v + ~|x| + 1`, COMPL fold = `2^15 + ~v + 1`, LOG2 = `(e<<16) + interp`, pass
= `+0`), with the RAW entry and the NORM_PACK exponent OR bypassing it, landing at the TOP group
position of the result **shift rank**, which shifts one group down on every landing (so after
the sixteen consecutive landings group g stands at lane-major position g — no group identity,
no per-group decode, no landing-data fan-out beyond the top slice) under per-(group, lane)
`dont_merge` copies of the landing valid registered a stage ahead (so each 32-bit slice's shift
enable launches from a local flop; the shadow valid pipe is `v0..v6`, the collect enables
standing in for the S7 rank). **No `cs*` completing-sideband chain** (unlike
`multiply_unit`): occupancy-spaced accept proves `cap_*_q` alive at the last landing edge with one
cycle of margin, so S7 reads it directly. The `tl_*` load face is PROVISIONAL (TB-driven until the
CSR/DMA loader lands; `alu_unit`'s `jn_*`/`tm_*` precedent) — words below the table depth write
every lane copy, words at or above it route to the descriptor file through a one-cycle load rank
(the write-time decode runs across its own cycle, so every `tl_*` write lands +1; the face has no
architectural timing contract), and a load concurrent with a drain is UNDEFINED. The pipe's shape is
the shared one: the DSEL face cycle, the S0/S1 PRE split and the S6/S7 POST split give
`SFU_PIPE_DEPTH` = 8, occupancy `GROUPS + 8` = 24 and the §4.7 offset `GROUPS + 10` = 26 in the RTL,
the sim (`sfu::SFU_PIPE_DEPTH`, `compute_sfu_occupancy`) and spec §2.3.4/§4.6/§4.7 alike, and
out-of-range table reads WRAP on both machines (`LookupTable::read` indexes modulo the depth, spec
§2.3.3). Sim mirror: `sfu_evaluate`
(`sim/src/functional/sfu_eval.cpp`, the bit-exact value model) and the SFU occupancy model.

### `core/issue_pkg.sv`

The **issue stage's own package** (spec §4.2/§4.3/§4.7, §8) — the peer of `dispatch_pkg` for the
warp scheduler + scoreboard pair. `dispatch_pkg` holds what the issue stage PRODUCES (the 128-bit
`dispatch_bundle_t` and the unit-local `op` encodings); this holds what it CONSUMES and what it
schedules against, and re-declares no bundle field encoding. Three parts:

- **`IB_PEND_W` and the `IB_PEND_*` field indices** — the three-bit PENDING FACE that rides beside
  every buffered entry (§8, §4.3): the §8 pending bit of that entry's `rs1`, `rs2` and `rd`, in
  `ib_entry_t`'s own field order. `instr_buffer` maintains them incrementally from the scoreboard's
  single set port and single clear port and exports them on `hd*_pend_q`; `warp_scheduler` reads
  them instead of indexing the pending plane, which is what takes three 32:1 muxes per face entry
  (48 in the unit) off the eight-warp-wide eligibility cone. The contract and its induction are in
  `resources/rtl_units/instr_buffer.md`, Invariants; the retiming is behaviour-free.

- **`ib_entry_t`** — one per-warp instruction buffer entry. **The face is TWO ENTRIES DEEP per warp**
  (`hd0_*` the head, `hd1_*` the one behind it) — the D4-REVISED contract fetch/decode inherits, and
  load-bearing rather than a convenience: it is what lets the three-rank issue path register
  eligibility a cycle early without costing same-warp back-to-back issue. One pop advances the pair
  by one, so the producer must present cycle N's `hd1` as cycle N+1's `hd0`. Every
  `dispatch_bundle_t` field except `warp` (implied by which
  buffer the entry came from) and `active_mask` (per-warp divergence state, riding the head face as
  TB-supplied state until the reconvergence unit lands), plus the 1-bit static branch prediction
  (§4.2 — carried as a named bit rather than read out of `op[7]`, because the shadow-setting set
  includes JOIN, whose ALU class does not use that bit) and **17 PRE-DECODED class flags**
  (`is_barrier`, `is_gbarrier`, `is_twait`, `is_cpwait`, `is_tmembase`, `is_ebreak`, `is_invalid`,
  `is_ecall`, `shadow_setting`, `is_tensor_writer`, `is_cpasync`, `is_cpshape`, `is_setrpc`,
  `is_tmemrd`, `is_load`, `is_store`, `is_shared`; `IB_ENTRY_W` = 111). The flags are decode-side work recorded here as the
  contract fetch/decode inherits: the eligibility scan is eight warps wide and every gate is a term
  of one conjunction, so re-deriving a class from an opcode at scan time would put a decoder inside
  that cone once per warp. Each field's comment names its decode source. `is_load`/`is_store` name
  the DIRECTION and `is_shared` the PATH, so a GLOBAL op is `(is_load | is_store) & ~is_shared` —
  the classification is by DECODED TYPE deliberately, since a zero-mask op executes no lane and any
  lane-derived classification would report "not shared" for a fully inactive SHLD and misroute the
  per-warp LSU gate, the occupancy-FIFO choice, the SHLD reservation and §8's fully-inactive-load
  pending suppression alike.
- **Geometry**, pinned at the architectural default (the sim computes these from `SimConfig` at
  runtime; the RTL pins the defaults as localparams, `dispatch_pkg`'s posture for the divide/SFU
  datapath shapes). Every distance is measured from the **ELIG** cycle — the issue stage is
  pipelined elig → select → act, so the dispatch face stands four registered edges after the
  evaluation and each offset is those five edges plus its unit's datapath depth: `WB_OFF_ALU` 8 /
  `WB_OFF_MULTIPLY` 15 / `WB_OFF_SFU` 28 / `WB_OFF_DIVIDE` 279 / `WB_OFF_SHLD` 14 (§4.7's offset
  table — the exact values the binding bitmap reserves against) plus `POP_OFF_SHLD` 9, the SHLD
  fast-path POP distance (elig→accept 4 + addr-gen beats 4 + the FIFO pop 1 — the sim's
  `smem_pop_offset_`): `WB_OFF_SHLD` says WHERE a reserved load's writeback lands, `POP_OFF_SHLD`
  says WHEN that load wants the single-in-flight scratchpad unit, and it is what the pipelined half
  of §4.3's reservability predicate looks ahead by. `BITMAP_LEN` 280 = 1 + the divide's 279, the
  length of the SHIFTING array (bit *i* = "a writeback is promised *i* cycles from now"; it shifts
  one place toward bit 0 every non-frozen cycle, so every position the issue stage touches is a
  compile-time constant index and no head pointer or modular slot arithmetic exists).
  `SPACING_MULTIPLY` 8 / `SPACING_SFU` 24 / `SPACING_LDST` 4 (§4.3's `unit_busy_`
  countdowns; the LDST cadence is SHARED by global and shared-memory ops) and `DIV_TRAVEL_WINDOW` 5
  (§4.3 — exact, not approximate: the window is the only thing refusing a second DIV decided before
  `divide_unit.busy_q` has risen, so the gate is `countdown ∨ busy_q`). The countdowns carry
  an ARMING NOTE: the issue stage arms them from its ACT rank, TWO cycles after the ELIG evaluation
  they belong to, so each is armed with its constant **minus two** and both intervening cycles are
  covered by the stage's depth-2 in-flight bypass instead (the SELECT-rank record at N+1, the
  ACT-rank record at N+2). `OUTSTANDING_W` 8. The §4.3 occupancy-cap defaults `LDST_FIFO_ENTRIES` 4 /
  `SMEM_FIFO_DEPTH` 4 / `TENSOR_FIFO_DEPTH` 128 / `COPY_FIFO_DEPTH` 16 are the defaults of the
  cap parameters of `issue_cluster` and `sm_outer_cluster`, each equal to its producer's depth;
  `sm_top` takes the LDST and COPY defaults from here and the other two from `smem_pkg` /
  `tensor_pkg`, and pins a producer that reads its package's depth by an elaboration guard.
- **`issue_outcome_e`** — the per-warp diagnostic, mirroring the sim's `SchedulerIssueOutcome`
  (`timing/warp_scheduler.h`) VALUE FOR VALUE in declaration order for its first 19 values (0..18,
  `ISO_` prefix — including `ISO_AT_GBARRIER` at 13, §4.9.1's park, which the sim INSERTS beside
  `AT_BARRIER` rather than appends, so every code above it shifts by one), so a diagnostic captured
  from the RTL and one from the timing model compare directly at L2 replay and L3 lockstep.
  `ISO_SMEM_STORE_DRAIN` (19) is APPENDED past the mirror, and the timing model appends its
  `SMEM_STORE_DRAIN` at the same position: it is §5.7's RAW gate, which both machines carry (the
  sim's from the `SharedMemoryUnit`'s `current_store_path_quiescent()` and its own in-transit
  count), so a captured 19 compares directly too. Observability only — no gate reads it.

Geometry constants restate `dispatch_pkg`'s copies (package-forest rule); `WB_OFF_SFU` and
`WB_OFF_DIVIDE` are pinned numerically with their derivations from `SFU_OCCUPANCY` / `DIV_WC_COMPUTE`
written out at each. `issue_cluster` checks the restated copies, the derivations and the entry width at
elaboration.

### `core/scoreboard.sv`

The **§8 state block** as one registered unit: the `NUM_WARPS × NUM_REGS` (8 × 32 = 256-bit) GPRF
PENDING plane and the three per-warp 8-bit OUTSTANDING counter files (tensor §4.6.1, copy §4.6.2,
LSU §5.2/§5.2.1) — 448 flops, no storage wrapper, no arithmetic wider than an 8-bit increment.
Deliberately DUMB: every decision about *whether* a bit should be set lives in the scheduler on the
issue side of the set face (§4.3's RAW/WAW conjunction, the `has_rd && rd != 0` arming rule, §8's
fully-inactive-global-load suppression), and this module owns only the storage and its timing —
staged during N, latched at N's edge, visible N+1, which is §8's clear timing, its peer for sets,
and the source of §4.7's minimum 1-cycle RAW gap.

**The pending plane's consumer is the INSTRUCTION BUFFER, not the scheduler.** §4.3's RAW/WAW read
is answered by three bits riding beside each buffered entry, which `instr_buffer` maintains from
this module's own set and clear ports; `pending_q` leaves `issue_cluster` and crosses to the front
end, where the buffer indexes it once per push. Nothing else in the machine reads it.

**No `wb_stall_q` pin exists** (§8, timing_discipline row 8): the scoreboard commits UN-GATED, the
writeback arbiter's own posture applied to the block that arbiter writes into. Every flop updates
every cycle, so each completion pulse is consumed exactly once whether or not its cycle is stalled;
the composition is safe in the other direction because increments happen at issue and issue is what
the stall freezes, so a stalled cycle carries decrements only. **The x0 test on the clear face is
this module's**, not the arbiter's — `wb_arbiter` pulses `cmt_valid_q` for an x0 winner too — so bit
0 of every warp's pending word is a constant zero and the scheduler's x0 read needs no special case.
**No saturation logic**: each counter is bounded by the issue gate that refuses at its cap
(tensor/copy FIFO occupancy, the per-warp `gather_entries` budget), each held ≤ 255 by configuration
validation, so a clamp would be dead logic hiding a scheduler bug. Sim mirror: `Scoreboard`
(`sim/include/gpu_sim/timing/scoreboard.h`) — the whole `ScoreboardBits` POD in one `Reg<>`.

| Contract point | Value |
|---|---|
| Pending set face in | `sb_set_oh` (`[NUM_WARPS-1:0]`) + `sb_set_reg_w` (`[NUM_WARPS-1:0][DEST_W-1:0]`), REGISTERED-forward style from the scheduler at issue. **PER WARP, ONE-HOT OR ZERO**: at most one bit of `sb_set_oh` may be set on a cycle (one instruction issues per cycle) and `sb_set_reg_w[w]` is meaningful only where that bit is set. Row w's column select is its own 5→32 decode of its own register field — one LUT level, warp-local, with no shared encode-then-decode network tethering the rows to one another. A set naming register 0 is discarded here; every other arming condition is the scheduler's |
| Pending clear face in | `cmt_valid_q`/`cmt_warp_q`/`cmt_dest_q`, REGISTERED forward — pin-for-pin `wb_arbiter`'s committed pulse; clears iff `cmt_valid_q && cmt_dest_q != 0` |
| Outstanding-tensor faces in | `tinc_oh` (`[NUM_WARPS-1:0]`, one-hot or zero) at issue of a TMEM writer; `tcomp_valid`/`tcomp_warp` = `tensor_cmd_fe`'s completion, COMBINATIONAL backward (row 22) |
| Outstanding-copy faces in | `cinc_oh` (`[NUM_WARPS-1:0]`, one-hot or zero) at CPASYNC issue; `ccomp_valid_q`/`ccomp_warp_q` = `copy_engine`'s descriptor completion, REGISTERED forward (row 26), already un-gated at its producer |
| Outstanding-LSU faces in | `linc_oh` (`[NUM_WARPS-1:0]`, one-hot or zero) at the issue of a GLOBAL load or store; THREE decrement edges — `gdec_valid`/`gdec_warp` = the gather file's WRITEBACK RELEASE alone, COMBINATIONAL backward (row 28); `gxd_valid_q`/`gxd_warp_q` = the gather file's §5.2.1 **x0 DROP**, REGISTERED forward and FREEZE-EXEMPT (a live-lane load to `x0` is released without ever presenting, so no release edge will ever name it — omit this arm and the warp's §4.3 gate wedges at `gather_entries` such loads); and `eret_valid_q`/`eret_warp_q` = the coalescer's entry-retire, REGISTERED forward (row 29). The three PARTITION the entries but are INDEPENDENT IN TIME: any pair, or all three, may fire on one cycle, for one warp or for different warps. The counter's next value is one SUM of all its deltas, which is what makes that compose; a priority-encoded rewrite would silently lose coincident edges |
| Committed state out | `pending_q` (`[NUM_WARPS-1:0][NUM_REGS-1:0]`), `outstanding_tensor_q` / `outstanding_copy_q` / `outstanding_lsu_q` (`[NUM_WARPS-1:0][7:0]`), REGISTERED forward — the scheduler's reads are combinational indexes INTO registered state, never a wire race |
| Composition rule | A same-cycle increment and decrement for one warp compose (one sum, not sequenced writes); the LSU family's three decrements compose with each other and an increment (delta ∈ [−3, +1]) |
| Counter update shape | A **precomputed-value select**, not a carry chain with the increment inside it. Each file forms `dec_n` from its registered decrement pulses, then two parallel chains off its own flop — `base = q − dec_n` and `base_p1 = q − dec_n + 1` — and the increment (the latest input on the face, the scheduler's act-rank decision) picks between them with a 2:1 select. Wrap-exact at `CNT_W` against the one-expression sum for every combination of the deltas: only the arrival order of the terms differs |
| Set-vs-clear corner | Same-cycle set and clear of ONE (warp, register) resolves SET-WINS. Unreachable under §4.3's WAW gate (a warp whose `rd` is pending is ineligible); written down rather than left to assignment order |

### `core/warp_scheduler.sv`

The **§4.3 issue stage** as one module, and the producer every other landed unit's TB has been
standing in for: the loose round-robin scan and its gate order, the whole of §4.3's issue
bookkeeping (per-unit spacing countdowns, the binding 280-slot writeback bitmap, the four
FIFO-occupancy gates, the SHLD reserved-writeback gate), the §4.3 branch shadow, the §4.9 barrier
park/release, §4.9.1's grid-barrier park and externally granted release, the §4.8.1
fault-registration arms, and the §2.5 per-warp TMEM base. Outputs the
issue face `opcol` consumes and the set/increment faces `scoreboard` consumes, plus one gate the
sim does not have: **§5.7's shared-store RAW gate** (below). **No storage wrapper is instantiated** -- every structure is flops, because
every one of them is read associatively (eight warps' state feeding one conjunction per cycle),
which is the shape a RAM cannot serve. Sim mirror: `WarpScheduler`
(`sim/src/timing/warp_scheduler.cpp`) -- the gate ORDER (:347-723) and the issue-consumed /
dispatched split are that object's, edge for edge.

**The §5.7 shared-store RAW gate (`tsmem_ok_a_d`).** §5.7 grants that a warp's staging
`SHST`s are visible to its own later `TMMA`/`TMEMLD` operand fetch on program order alone, and names
the scheduler as the place that pays for it; the timing model carries the same two-term gate and
reports its refusals as `SchedulerIssueOutcome::SMEM_STORE_DRAIN`. A candidate of the
scratchpad-reading tensor class (TMMA and TMEMLD;
`TMEMZ` writes a zero row and `TMEMRD` reads TMEM, so neither is gated) is ineligible unless BOTH
terms hold, and neither alone is sound. `sm_store_path_quiescent_q` — `smem_unit`'s committed-state
answer for the current cycle — covers the tail nothing else can see, an op already counted complete
whose bank write is still in `wr_pipe_q`; it CANNOT see a store that has issued but not yet reached
the unit, and across that window it reads QUIESCENT, so a gate on the pin alone is
stale-PERMISSIVE. `ift_q[PC_SMEM]` — this stage's own count of shared ops issued and not yet
completed — closes exactly that window, because nothing can enter the store path that this stage did
not put there. The pair is complete over the predecessor set: `ift_q` read at ELIG cycle E covers
every shared op acting at or before E−1, `!a_inc[PC_SMEM]` covers record A (acting at E) and the
SELECT-rank correction covers record B (acting at E+1, which one warp CAN reach on consecutive
cycles). The one cycle of staleness is conservative by construction: quiescent-at-E,
non-quiescent-at-E+1 requires a store whose op acted at or before E, which the in-flight terms have
already refused. The predicate is SM-global (it waits on every warp's shared traffic) and reports
`ISO_SMEM_STORE_DRAIN` — appended at 19 so 0..18 stay value-for-value with the sim's
`SchedulerIssueOutcome`. `s12_tensor_stage_visibility` is the standing guard.

**Launch face and CPSHAPE sideband (§6.2, §2.7.1).** `lch_valid`/`lch_warps` loads the residency
plane with the launched warp set through `active_d` — so the same-cycle §4.9 barrier-release count
already sees it, and a configured warp count below `NUM_WARPS` leaves the remainder out of that
count; reset stays all-active as the stand-in for standalone harnesses that never pulse the face.
The same pulse clears every warp's `tmem_base_q` (as `rst_n` does), so a kernel that never issues
TMEMBASE resolves its rows as the bare literal after a launch that moved its base (§6.6).
`cps_valid_q` rides beside the issue face marking a dispatched CPSHAPE — which on the dispatch
face is an ordinary no-`rd` ALU op — for the copy dispatch shim's per-warp shape file (the
`tmrow_q` mould; registered here on the issue edge, owed ONE composition rank —
`pipe_delay #(.DEPTH(1))` in the copy dispatch shim — to arrive aligned with the dispatch face).

**The §4.9.1 grid-barrier plane (`gbar_arrived_q`, `gbar_all_arrived_q`, `gbar_release`).** A
SECOND per-warp arrived plane beside §4.9's, independent of it in both directions — a warp parked
at `BARRIER` is not parked at `GBARRIER`, and neither release condition reads the other's bits.
Arrival is §4.9's verbatim (`GBARRIER` joins the issue-consumed set, so the PC advances, the buffer
pops, the cycle's single issue is spent and nothing dispatches) and the park reports
`ISO_AT_GBARRIER`, immediately behind `AT_BARRIER` in the scan order. What differs is the release:
**there is no local release equation at all.** The plane's only clear is `gbar_release`, the sync
node's REGISTERED forward grant.

Three details are load-bearing.
- **The grant is held across a freeze.** The plane rides the same `run` gate as §4.9's, so a grant
  landing on a frozen or panic-inhibited cycle would be lost. `gbar_rel_pend_q` — a flop written on
  every cycle, `run` or not — latches it and the take fires on the first `run` cycle. A `fl_flush`
  drops both the plane and any held grant.
- **The ready predicate is committed-state, not §4.9's one-cycle-ahead pair.** `eq_arr_q`/
  `eq_noarr_q` exist because the barrier's release is consumed in the cycle it is computed; this
  one leaves through a register to a node a cycle away and §4.9.1 makes the release latency an
  unspecified small constant, so `gbar_all_arrived_q` is two popcounts hanging on `gbar_arrived_q`
  and `active_q` — off the pick cone and off the release recurrence entirely. Zero active warps
  reads FALSE deliberately: a fully retired SM has left the join, and the composition supplies that
  arm from `all_inactive`.
- **One forced low per release.** `gbar_rel_take` drives `gbar_all_arrived_q` low for the cycle
  after a grant whatever the plane refills to. Without it a warp whose next instruction is another
  `GBARRIER` (reachable with a single resident warp) re-arms the plane at the very edge the release
  cleared it, ready never falls, and `gbar_sync_node` — which re-arms on seeing ready drop — never
  fires again. Every rank between here and the node is an ungated flop, so the one-cycle low keeps
  its width.

**Three ranks, ELIG then SELECT then ACT — and the TWO-DEEP HEAD FACE is what makes registering
eligibility legal.** A rank boundary between reading a warp's entry and selecting it means
eligibility computed at N describes an entry a selection at N+1 pops; with a ONE-deep face the next
cycle would have to skip that warp and one warp could issue only every other cycle — a THROUGHPUT
divergence, not a latency one, and the reason a register-eligibility-before-select variant is
illegal on a one-deep face. With `hd0`/`hd1` the ELIG rank evaluates BOTH entries and registers a VERDICT
PAIR per warp; the SELECT rank picks whichever the pop left live (`hd1`'s when the previous cycle's
selection popped that warp, `hd0`'s otherwise), and sustained one-issue-per-cycle from a single warp
is recovered exactly.

**The cycle — three ranks.** During N the ELIG rank evaluates every warp's two entries from
COMMITTED state plus the record-A bypass, and lands the committed per-entry verdict pair, the
blocking plane (one column per pick outcome: "if the pick names x, this entry is blocked next cycle
by that decision"), the per-entry class bits and the per-warp verdict planes; ALL the wide
arithmetic is here (the four occupancy sums and their cap compares, the counter threshold compares,
the bitmap refuse tests — the §8 RAW/WAW read is not among them: it rides the buffer's head face
as three pending bits per entry, see `instr_buffer`). During N+1 the SELECT rank reads each warp's
eligibility as ONE AND-OR of the registered decision against the fold of that warp's verdict pair
and plane row (three flop bits per column), applies the four LIVE terms,
resolves the scan as two `prio_lowest_oh` encodes in warp order (over
`elig & rr_mask_q` and over `elig`) and one AND-OR select — AND ENDS THERE: the RAW winner one-hot
and its column-vector twin `wsel_q` register straight off that select,
beside the buffer pop, the pointer, the shadow, the barrier arrival, the TMEM base and the
diagnostics. During N+2 the ACT rank derives the winner's facts (next paragraph), drives the bundle
mux, the scoreboard set/increment faces, the bitmap reservation, the countdown arming, the in-flight
counts and the SHLD deadline stamp — independent flop-to-flop paths, where the un-split stage had
them chained behind the round-robin encode. The issue face stands during N+2. All eight warps'
conjunctions are evaluated in PARALLEL where the sim walks a loop -- exactly equivalent, because the
sim's loop mutates nothing but its diagnostics and every bookkeeping write happens after it, so
every warp in one scan reads identical state.

**THE PICK|RECORD SPLIT — the machine's rank structure is not its schedule.** The winner's
REGISTERED form is the raw one-hot `wr_sel_oh_q` plus NINE PER-WARP LIVE-VERDICT PLANES
(`lvr_res_cls_q`, `lvr_rd_q`, `lvr_arm_q`, `lvr_inc_q`, `lvr_dispatch_q`, `lvr_set_arm_q`,
`lvr_linc_q`, `lvr_fault_q`, `lvr_fault_inv_q`), each warp's OWN facts registered beside the one-hot
under the same `run` gate as the head-face capture — so NO CROSS-WARP MUX stands anywhere on their
input cone, and a frozen cycle holds the one-hot and the planes together (the derived facts can
never pair a one-hot with another cycle's planes). The record's facts `rec_*` are DERIVED the
following cycle as one 8:1 AND-OR of the one-hot against the planes, computed ONCE at the head of
the ACT rank that consumes them and read by the ELIG rank the same cycle. Two consequences carry the
design. First, the pick cycle now ends at the scan's select: everything still hanging off `sel_oh`
at that edge is a per-warp AND / 2:1 or an 8-input OR, never a collection network, and the ~4 ns
one-hot × record-field collection tail that used to run BEFORE the register is gone from the cone.
Second, the WARP-LOCAL bypass terms need no AND-OR at all — "the in-flight record targets warp w" is
`wr_sel_oh_q[w]`, and under that bit its own fact IS `lvr_*_q[w]`, a plain flop read — which is what
keeps the ELIG rank's scoreboard and counter-threshold bypasses at the same depth they had when a
pre-formed record sat there. Only the WARP-INDEPENDENT consumers read the derived `rec_*`: the four
unit countdowns, `smem_path_ok`, the reservation class, and the ACT rank's own set/increment faces. The split is SCHEDULE-NEUTRAL — no rank added, every fact available to its
consumer on exactly the cycle it always was, §4.7 anchors and the pop edge untouched — and it is
proven so rather than argued: the same split applied to the exact-reconciliation base passed both
issue-side TBs completely unchanged in both X modes.

**The record-B corrections read PAIR PLANES, not the collected record.** The two corrections that
depend on both the previous winner AND the candidate — "B armed the countdown unit this entry
wants" and "B reserved into the SHLD slot this entry would reserve" — are not formed by deriving
B's class from `rec_*` and ANDing it against the candidate afterwards. Both operands are known a
cycle earlier (the candidate entry's class is the ELIG rank's `ev_unit_d`/`ev_sld_d`; the potential
winner's class is its live verdict `lv_arm`/`lv_blk_shld`), so their pairwise match registers as
`pc_q[gw][entry][w']` and `ps_q[gw][entry][w']` (128 flops each, under the verdict planes' rank
gate) and each correction is ONE AND-OR of `wr_sel_oh_q` against flops. THAT AND-OR SITS AT THE
ONE-HOT, not in the warp's cone: it is evaluated once beside the one-hot register, for BOTH entries
of every warp (`cb_cd[gw][e] = |(wr_sel_oh_q & pc_q[gw][e])`, `cb_shld` and `cb_smem` likewise — 48
reductions in all), so the 8-bit one-hot never leaves the encoder's
neighbourhood and what crosses to a cone is that cone's own two reduced bits, at fanout 1 each. The
correction is then a 2:1 whose k-select folds into the LUT that consumes it
(`c_cd = k ? cb_cd[gw][1] : cb_cd[gw][0]`, `c_shld_b` likewise — no rank qualifier in front of any
of them, since the one-hot is all-zero on a pick that decided nothing and nothing consumes
eligibility on a frozen or a flush cycle). These three reach only the diagnostic priority chain and
the reservation class, both off the select recurrence — the eligibility term itself sits a rank
upstream (next paragraph). Identity holds term for term
(`v_unit` is `ev_unit_q[gw][k]` is last cycle's `ev_unit_d[gw][k]`; `rec_arm` under
`wr_sel_oh_q[w']` is last cycle's `lv_arm[w']`), and no broadcast node stands between the AND-OR
and the gate that consumes it. The shared-path correction — "B issued a shared op", which forces
the SHLD path predicate and the §5.7 RAW verdict false — is the third such plane, `pm_q`, one plane
serving both consumers because each ANDs its own class bit (`v_reservable = v_sld && smem_ok_a_q &&
!c_smem_b`, `c_tsq = v_tsmem && (!tsmem_ok_a_q || c_smem_b)`), so NO collected-record consumer
remains on the select recurrence's trunk: the derived `rec_*` feed only the ACT rank's own faces and
the ELIG rank's bypasses. One `dont_merge` replica bank remains — `wr_valid_x_q`, per-warp copies of
the validity sharing `wr_valid_q`'s D-input, giving each warp its own `act_w` — because the single
register measured ~1.6 ns of wire on its first hop at fanout 108, and `act_w` now serves only two
readers, `if_warp_oh[gw]` and `ecall_ret_set[gw]`. The one-hot needs no such bank: with its
reductions gathered beside it, `wr_sel_oh_q`'s only consumers are those 48 AND-ORs and the ACT
rank, and the two warp-local readers read bit `[gw]` of it directly.

**ONE AND-OR AT THE HEAD OF THE SELECT LOOP.** The blocking plane `pk_q[gw][entry][x]` — "if
the pick named warp x last cycle, this entry is blocked this cycle by that decision", the countdown
collision, the SHLD deferral and the §5.7 gate's record-B half in one plane, so the combination
levels that stood above those three corrections (`v_reservable` → `c_shld_defer`, and `c_tsq`'s OR)
are off the select recurrence entirely — carries NUM_WARPS + 1 columns because the pick has
NUM_WARPS + 1 outcomes, the extra one (`PK_NONE`) holding the SHLD deferral's no-decision case,
which is the one term a record B can only REMOVE. It registers beside the committed per-entry
verdict `ev_ok_q[gw][entry]` — the ELIG rank's AND of every record-B-INDEPENDENT pass condition
(validity, the structural verdict, the occupancy verdict, the §5.7 gate's committed half, and
entry 1's four intra-face bypass refusals) — and NOTHING is ANDed onto the verdict in the ELIG
cycle: the ELIG cone ends at that flop. The SELECT rank folds the two under its registered
decision in one reduction, `el_w[x] = ev_ok_q[gw][e(x)] && !pk_q[gw][e(x)][x]`, then
`|(wsel_q & el_w)`, where `wsel_q` is the previous cycle's decision as a one-hot over those same
NUM_WARPS + 1 outcomes (`{!issue_any, sel_oh}` under the one-hot's own `pick_en`, reset and flush
landing on the no-decision column). THE VERDICT-PAIR SELECT IS ABSORBED INTO THE CHOICE OF COLUMN:
a warp's live entry is `hd1` exactly when the warp itself won, which is exactly its own diagonal
column (`el_w[gw] = ev_ok_q[gw][1] && !pk_q[gw][1][gw]` — B's block on `hd1` is the `hd1` plane's
diagonal, because there the concurrent winner and the candidate's warp are the same warp), and
every other column, the no-decision one included, reads `hd0`. Each term is three flop bits, so
the whole fold is a two-level reduction — the plane read's own depth. The fold is an IDENTITY, not
an approximation, because `wsel_q[NUM_WARPS-1:0]` IS `pop_prev_q` and `wsel_q[PK_NONE]` IS
`!wr_valid_q` on every cycle by construction of their writes: the pop pulse is `sel_oh` on exactly
the cycles `wsel_q` takes a write, and `sel_oh` is all-zero exactly when nothing was eligible. So
the three selects a loop head would otherwise carry — a winner broadcast into a blocking-plane
AND-OR, a no-decision 2:1 choosing the `PK_NONE` column, and a verdict-pair k-select — are one
reduction here, and the winner one-hot's loop-side fanout collapses with them. `elig_w` is
therefore a FLAT AND of four live per-warp bits, that reduction, the bitmap term and the parity
term, while `outc_w` keeps the same gate order as a priority chain because the diagnostic must name
the FIRST gate that refuses — it is registered before anything derives from it, so only the flat
view is on the loop, and the two views must agree code for code. The three unfolded planes stay for
`outc_w` and the reservation class, both off the loop. (Folding at the ELIG rank instead — a
registered `ev_ok_d && !pk_d` plane — measured worse standalone and in combination: it puts two
LUT levels after the verdict on the ELIG cone for no gain at the loop's head.)

The §4.9 release keeps its two
popcount equalities and the winner's arrival off the pick's tail in the same spirit: the arrival
is captured PER WARP (`arr_oh_q[w] = run && !flush && sel_oh[w] && lv_barrier[w]`, one AND behind
`sel_oh`), both equalities register beside it, and the polarity select is a 2:1 of flops at the
consumer (`rel_eq = |arr_oh_q ? eq_arr_q : eq_noarr_q`). The four occupancy gates' three cap
thresholds are each ONE constant-offset add whose sign bit is the verdict (`base − (cap − k) ≥ 0`),
never a sum followed by serial `+1`s and a compare.

**ONE ISSUE PER CYCLE, SUSTAINED, and the design equivalence.** The ranks are fully pipelined: a
new warp is decided on every non-frozen cycle while the previous decision acts, and the only
feedback the ELIG rank takes from the later ranks is the bypass — a compare against a register, not
a wait. IN STEADY STATE THE PIPELINED MACHINE IS CYCLE-IDENTICAL TO A SINGLE-CYCLE ISSUE STAGE WITH
TWO EXTRA OUTPUT REGISTERS: the ELIG rank at cycle N makes exactly the decision the un-split stage
made at cycle N, for every input sequence, and every consequence lands two cycles later. That
equivalence is what the depth-2 bypass buys and what the +2 on every §4.7 offset pays for. It holds
for every gate this stage OWNS **except the four occupancy gates**, which carry a deliberate
one-entry conservative margin (below), and it does not hold for gates a PRODUCER frees — registering
eligibility a rank early makes every producer-released term one cycle stale, always in the refusing
direction (the `cmt_*` pending clear, the outstanding-counter decrements, occupancy takes, a
`dv_busy_q` fall, a buffer going empty → non-empty). `par_conflict` is the one producer term that
moves in BOTH directions, so it is read LIVE in the SELECT rank on a parity bit the ELIG rank
precomputed; `active_q`, the barrier arrival plane and `shadow_q` are live for the same
free → blocked reason. Reading `par_conflict` in the SELECT rank is what fixes §4.3's PUBLISHED
LOOKAHEAD at **three** rather than the timing model's two: the `TMEMRD` this stage admits at SELECT
presents its row query three registered edges later (SELECT → ACT → operand collect → the ALU face
cycle), so `tensor_drain` publishes a three-ahead parity. The two machines evaluate one predicate at
their own gate ranks and refuse the same `TMEMRD`s; publishing at the other machine's lookahead
INVERTS the verdict here, because the blocked parity alternates every drain cycle.

**THE REDIRECT VOIDS A REGISTERED VERDICT (`rdz_void_q`), and it is the one place the
free → blocked rule above was not applied.** §4.2's redirect empties the named warp's whole
instruction buffer at the same edge it clears that warp's branch shadow, so the head-face validity
`ev_valid_q` -- captured DURING the resolve cycle, before the flush landed -- goes stale in the
BLOCKING direction while every live term the SELECT rank reads has just gone free. The pair opens
together and the warp issues its own pre-flush head: a duplicate when the redirect went to the
fall-through, a wrong-path instruction otherwise. A one-bit-per-warp register set by `rdz_clear`
and retired against the next `run` cycle (so it spans a freeze exactly as the ELIG registers do)
voids the verdict for the one cycle it is stale, reporting `ISO_BUFFER_EMPTY` -- which is what the
flush made true. §4.3 evaluates the head-empty gate AT ISSUE, so this restores the spec's answer
rather than approximating it, and it is exact in both directions: the suppressed cycle is one whose
buffer really is empty, and the next ELIG rank reads the flushed face directly. **Found by
`tb/sm_outer_cluster/`'s closed-loop smoke** -- unreachable at the `warp_scheduler` and
`issue_cluster` tops, whose front-end models drive `rdz_clear` without a flush.

**THE ECALL RETIRES THE WARP BEFORE `active_q` FALLS (`ecall_ret_q`), `rdz_void_q`'s sibling.**
§4.8.3's one carve-out — fetch-ahead padding past a terminating `ECALL` raises no cause-0x2 panic —
is stated against the ECALL's **issue**, while §6.5 writes residency at its **dispatch**: the ACT
rank's issue face (+1), `opcol`'s `deact_*` face (+2), this plane's own edge (+3). Fetch runs
through the whole gap (it masks the retiring warp only from `deact_valid_q` onward), so the buffer
keeps presenting the words behind the ECALL and the scan — reading `active_q`, still set — selects
them. Measured window in the composed machine: TWO instructions issue behind a terminating ECALL,
which is why every compiled program's `fence; li gp,1; ecall; unimp` epilogue landed its `unimp`
inside it. A one-bit-per-warp register set at the **ECALL's own ACT rank** (off the captured entry's
`is_ecall`, the same flag `opcol` turns into the deact face, so the two name one instruction) and
cleared by the §6.2 launch face carries the earlier event forward. It gates the **cause-0x2 arm of
the fault registration alone**: the padding still issues and still pops its entry (issue-consumed,
so the cycle count stays the timing model's), `EBREAK` still panics with its architectural `r31`
cause, and an `INVALID` on any warp that has not ECALLed still registers 0x2. The suppression is one
AND-OR of two registered planes at the head of the ACT rank — no SELECT or ELIG term, so the P43/P44
critical cones are untouched. **Found by the RTL backend's RISC-V compliance run**, which it blocked
in all 46 ELFs; unreachable at the `warp_scheduler` top before this, whose scenarios never followed
an ECALL with padding.

**THE ONE BEHAVIORAL DIVERGENCE — a one-entry conservative occupancy margin.** The four
FIFO-occupancy gates (global addr-gen, shared, tensor, copy) are resolved from committed state a
rank early, so the decision made CONCURRENTLY with that evaluation is invisible to them by
construction — and reconciling it inside the pick is exactly the serial prefix the timing campaign
measured at ~13 ns. Each path's cap compare is therefore evaluated at three thresholds with the
in-flight record's increment bit picking between them AFTER the compares (no record bit ever feeds a
carry chain), and the candidate's verdict demands room for itself PLUS ONE unseen concurrent take:
`in_flight_eff + 2 <= cap` where the exact gate admits at `+ 1`. The knowable case stays EXACT — when
the concurrent winner is the same warp, both instructions are entries of one face and the intra-face
precompute folds hd0's own path class into hd1's verdict. The margin only ever DELAYS: within one op
of a cap an issue may be refused or a different warp selected, but nothing issues early, nothing
issues that the exact machine would refuse, no per-warp ordering moves, and it cannot deadlock (the
margined FIFO drains independently of the warp waiting on it, so committed state always catches up).
**The spacing countdowns and the SHLD path predicate are NOT margined** — each reconciles the
concurrent decision exactly from its registered class facts (`c_cd` tests the unit class that
decision armed; `smem_path_ok` is forced false when it claimed the shared path), so the divergence
is confined to the four occupancy thresholds. **The writeback bitmap is NOT part of it either** — its
collision windows are closed exactly by registered-class guards. Spec §4.3 documents the margin as
RTL behavior; the timing model implements the exact thresholds, and its realignment is gated on
timing closure plus user sign-off.

**The depth-2 bypass**, term by term in scan order — the whole list, because a missing term is a
silently wrong issue decision. A candidate evaluated at ELIG cycle E is selected at E+1 and acts at
E+2, so TWO records are in flight when it is evaluated: RECORD A (ELIG at E−2), whose registered
one-hot and planes the ELIG rank reads through the derived facts, and RECORD B (ELIG at E−1), still
combinational in the SELECT rank and therefore corrected one cycle later — during E+1 the same
`rec_*` facts describe B, and the SELECT rank applies its correction there. *Branch shadow*,
*barrier*, the pop and the pointer: no term needed, because all four are SELECT-rank writes the
SELECT rank itself reads. *Scoreboard RAW/WAW*: (A) the ELIG conjunction ORs in "A targets this warp
and its `rd` matches this candidate's rs1, rs2 or rd", off the same per-warp plane bits the ACT
rank's derived set-arm fires the set with — §8's fully-inactive-global-load suppression included —
so gate and effect cannot disagree; (B) B can only conflict with a candidate of its OWN warp, and
that pair is both entries of one face at one ELIG cycle, so the comparison is precomputed intra-face
and applied at SELECT under `pop_prev_q`. *TWAIT/CPWAIT/LSU budget*: (A) add A's increment when it
names this warp; (B) the same intra-face precompute, evaluated against the counter plus hd0's own
increment. The four terms are carried SEPARATELY rather than merged — each stands at its own
position in §4.3's gate order and owns its own diagnostic code, and merging them made every one of
them report `ISO_SCOREBOARD`. *Unit countdowns*: (A) OR "A targets this unit"; (B) the SELECT rank
ORs the candidate's registered unit one-hot against B's arming bits; the arming value absorbs the
rest (spacing − 2, because the two cycles the bypass covers are two of the spacing's). *The four
occupancy gates*: A's increment picks the threshold, B's is covered by the margin above. *Bitmap*: a
candidate at §4.7 offset OFF collides with an in-flight record at OFF+2 (A) or OFF+1 (B), and both
tests are one AND-OR of the record's registered class one-hot against a CONSTANT class-pair mask
generated from the offset table at elaboration — no record-offset decode and no comparator anywhere.
Written generically so a geometry change cannot silently drop a pair; at the shipped offset set
{8, 14, 15, 28, 279} the only colliding pair is an in-flight MULTIPLY (15) against a candidate SHLD
(14) at +1, and no pair differs by two at all. *SHLD predictor and shared-path-empty*: (A) the
committed predictor is overridden from A's derived facts, with the in-flight deadline recomputed
from the same expression the ACT rank stamps; (B) collapses to one mux on the derived SMEM bit — any
shared op B issues makes the path non-empty and invalidates the prediction. *TMEM base parity*: A's
`TMEMBASE` write lands one cycle after its pick, so hd0's parity bit reads a per-warp 2:1 off the
same enable that drives the write, and hd1's is precomputed against hd0's own immediate whenever
hd0 is a `TMEMBASE`.

**The captured head rank.** The ACT rank cannot read the live head face — the winner's buffer popped
at its own SELECT edge, so by the act cycle that warp's head is the NEXT instruction — so
`hd_ent_r`/`mask_r` hold a copy of the head and mask faces as they stood on the SELECT cycle
(refreshed every non-frozen cycle). The winner is always the LIVE head, which is what keeps that
capture unchanged: the SELECT rank captures `hd0_entry_q` wholesale and the ACT rank muxes it by the
registered one-hot. That one flop rank is what buys the ACT rank a pure flop → mux → flop bundle
path; muxing at SELECT instead would put a 128-bit selection network after the round-robin encode,
the exact serial tail the split exists to remove.

**The freeze is total, with two named exceptions.** `wb_stall_q` -- REGISTERED backward, one replica
of the arbiter's stall bank, high on the frozen cycle itself -- freezes everything: issue, the
pointer, the bitmap shift, the countdowns, the logical clock, the barrier, the side state -- and the
issue register HOLDS (clearing it would lose the issue, which is why the stall is global). The ACT
rank's combinational faces are gated by the same freeze, so a winner's effects land EXACTLY ONCE
however long the stall runs. The scoreboard is never gated by this module (§8, row 8) and increments
cannot reach it on a stalled cycle anyway, because increments happen at issue. The exceptions are
the two inbound shadow clears, `bs_clear` and `rdz_clear`, which land on the cycle they are
asserted: the sim's `BranchShadowTracker` commits un-gated and the ALU's resolve block runs on
stalled cycles, so gating them would cost a just-cleared warp its first post-stall issue slot.

**What is precomputed, and why none of it costs a cycle.** Three things the scan would otherwise
recompute every cycle are carried as state, each a function of committed state this stage can
maintain incrementally: (1) the four OCCUPANCY IN-TRANSIT TERMS are running counters — each rises
when the stage issues to that path and falls when the producer takes one, the take detected as a
CHANGE in the producer's own free-running total (each admits ≤1/cycle, so the delta is 0 or 1 and an
inequality is the whole detector) — the ARITHMETIC is exact and immune to the totals' wrap because
only deltas are read; the conservatism lives in the threshold, not here; (2) the SHLD PREDICTOR is a
countdown, so §4.3's `lc_now + POP_OFF >= pred_free` becomes a compare against a constant on a
counter no wider than the reserved distance instead of a 16-bit add and a 16-bit modular subtract
(armed with the reserved distance MINUS ONE, which absorbs the extra rank of arming delay so the
predicate is the un-split stage's term for term), with the absolute deadline surviving only where it
is genuinely needed (the ACT rank's `swb_deadline_q`); (3) §4.9's RELEASE POPCOUNT EQUALITY is
computed one cycle ahead in both polarities, off the stage's own next-state vectors, with the
winner's own possible arrival — at most one bit, provably disjoint from the parked set — picking
between them, so the release fires on exactly the cycle it always did with only §5.7's quiescence
pin ANDed live.

**The scan is two first-set-bit encodes and a select, in warp order.** Position *i* inspects warp
`(rr_ptr + i) mod NUM_WARPS` — the first eligible warp at or past the pointer wins, else the first
from zero. The pointer is the common `rr_ptr` instance `u_rr`; the unit keeps only
`rr_mask_q[w] = (w >= rr_ptr)`, committed from the pointer's next value `ptr_adv`
(the pointer advances unconditionally, so next cycle's scan order is committed state), and the two
`prio_lowest_oh` encodes run side by side over `elig & rr_mask_q` and over `elig`, the winner being
the first unless it is empty (`sel_oh = pick_hi | (!any_hi & pick_lo)`). Nothing is rotated in
either direction, the winner one-hot needs no index arithmetic and no decoder, and the form counts
correctly at any `NUM_WARPS` (the earlier barrel rotate at both ends — log2(NUM_WARPS) mux ranks
each way, each steered by a pointer bit fanning to every position — was the same function at more
than twice the depth, ~3.9 ns of the select recurrence, and needed a power-of-two warp count).
`fetch_unit`'s scan has since gone two steps further -- a registered pointer-priority PLANE whose
AND-OR reduction is ITSELF registered as per-warp partials, so the pick is ONE lookup off flops with
no encoder anywhere -- which is an unspent lever here, priced against this stage's own select
recurrence rather than against a memory address. The
one-hot is the LAST thing in the pick cycle: it registers raw, and the winner's narrow
fields — destination, set arming with §8's suppression, the reservation class, the increments and
arming classes, the fault disposition — are read from the per-warp planes rather than muxed behind
the encode. Re-deriving those fields in the ACT rank from the WIDE CAPTURED ENTRY instead (which
that rank already muxes for the bundle) was tried, fitted and **refuted**: it puts the capture mux
at the FRONT of the next cycle's bypass chain, which feeds the occupancy arithmetic and hence the
whole select cone, trading ~2.6 ns at the tail for ~5.2 at the head. The per-warp planes are what
make the same trade without that head cost — the bypass still reads flops.

**Structures worth naming.** The writeback bitmap is a SHIFT REGISTER WITH FIVE CONSTANT TAPS:
bit *i* means "a writeback is promised *i* cycles from now", the array shifts one place toward bit 0
every non-frozen cycle (retiring bit 0 exactly as its cycle arrives), the refuse test for a unit is
the single bit at its own §4.7 offset, and the reservation is a bit-set at `offset − 3` (the ACT
rank writes the next-state array, which stands one shift and two ranks past the evaluation). No head
pointer, no modular slot arithmetic, no wide indexed read. The divide's own refuse test reads the
top bit and is STRUCTURALLY VACUOUS — nothing reserves further out than the divide itself — and is
written out anyway because it is the §4.7 rule and costs one constant. The four occupancy gates are
one construction -- ONE SUM PER PATH (the producer's published depth plus the running in-transit
count, at that path's OWN width), three CONSTANT COMPARES on that sum, the in-flight increment
selecting among them after the compares, and one entry of margin demanded for the concurrent
decision -- with the counts split per path (global vs shared) because the RTL producers publish
per-path totals where the sim has one combined push counter. `base + k + 1 > cap` is
`base >= cap − k`, so the three thresholds cost no chain of their own, and the compares are
expanded into slice-OR / slice-AND logic (`ge_const`, a compare against a compile-time constant)
rather than comparators, leaving the narrow sum as the only carry chain on any occupancy path. Each
path is sized to the population IT can hold rather than to a width shared with the 128-deep tensor
FIFO: the in-transit count is bounded by the gate that admits into it (an op is admitted only with
room for itself, and exactly three records can act between an evaluation and that op's own commit),
so the cap-4 paths sum and compare at three and four bits. In-transit weight above a path's width is
unreachable and is ORed into the verdict anyway, which makes the narrowing self-guarding in the safe
direction. The TMEMRD
parity gate needs only the resolved row's LOW BIT, which is the XOR of the base's and the
immediate's low bits, so the eight-wide scan carries no adder at all; the ACT rank forms the full
row for the sideband, where it is one adder rather than eight.

**The counter holds are the same discipline on the other side.** Every §2.5 / §2.7.3 / §5.2.1 hold
is `counter + inc RELATION threshold`, where `inc` is the in-flight record's increment and the
LATEST thing the ELIG rank reads (it carries the cycle's `run` through the record's warp one-hot).
Each is therefore split into a magnitude compare of the COMMITTED counter against the threshold —
both operands early, one a flop and one an instruction-buffer face field — with `inc` applied at the
closing OR: `count + inc > imm` is `(count > imm) || (inc && count == imm)`, the intra-face form
folds its own +1 into the threshold as `count + inc >= imm`, and the §5.2.1 budget's threshold is a
constant, so its whole case analysis resolves at elaboration. The immediate is 12 bits and the
counter narrower, so the compare is the counter's width under a zero test on the immediate's high
bits. Nothing late enters a carry chain anywhere in the rank.

**Fit status (P43, `rtl-warp-scheduler`).** Resources **0 M10K / 0 MLAB / 0 DSP EXACT** — the pair
instantiates no wrapper — at **3,462 ALM / 7,240 registers**, fitter Successful. **TIMING IS RED:**
−4.405 ns (slow −40 °C) / −4.736 (slow 100 °C) worst setup slack against the 6.667 ns period, the
best of the campaign but 4.405 ns short of the 150 MHz gate, so the unit is NOT settled and its
exploration window stays open. The binder is the decision recurrence itself — registered one-hot →
derived record → a class guard → the live conjunction → the pick core → a SELECT-rank write — with
the derived-record AND-OR at 1.92 ns, the countdown guard 1.34, the conjunction 1.08, the pick core
3.33 and the §4.9 release tail 2.44; 59.8% of it is interconnect, which makes placement (physical
clustering / raised effort, never tried on this unit) the honest next physical lever alongside the
release form and a narrower derived-record head. The composed `issue_cluster` fit (P44) was NOT
resubmitted for this shape — the port list is byte-identical and the hard resource gates cannot move
on a flop-only interior change — so P44's standing numbers describe an earlier leaf netlist.

| Contract point | Value |
|---|---|
| Buffer pop out | `hd_pop`, COMBINATIONAL backward, a SELECT-rank pulse on the selected warp (issue-consumed arms included; nothing pops on a frozen or inhibited cycle) — the winner's buffer must present its next instruction to the very next scan, exactly as the un-split stage's did |
| Head face in | `hd0_valid_q`/`hd0_entry_q` **and** `hd1_valid_q`/`hd1_entry_q`, each a FLAT `NUM_WARPS × IB_ENTRY_W` vector, REGISTERED forward — **PROVISIONAL** (fetch/decode is D4-deferred as revised; the TB stands in for decode). **TWO ENTRIES DEEP per warp**: the ELIG rank evaluates both and registers a verdict pair, and one `hd_pop` advances the pair by one, so the producer presents cycle N's `hd1` as cycle N+1's `hd0`. Sliced into a SCALAR `ib_entry_t` per (warp, entry): a member select of an ARRAY ELEMENT (packed or unpacked) is outside the frontend-intersection subset — the yosys default frontend silently invents an implicitly-declared net for `ent[w].field` instead of failing |
| Active mask in | `mask_q` (`[NUM_WARPS-1:0][31:0]`), REGISTERED forward — **PROVISIONAL** (divergence storage is D3-deferred). Read for exactly two things: the issued bundle's `active_mask`, and §8's fully-inactive-global-load suppression |
| Issue face out | `is_valid_q` + `is_bundle_q` (`dispatch_pkg::dispatch_bundle_t`), REGISTERED forward — `opcol`'s input face (opcol.sv:36-40), held frozen through a stall. Written by the ACT rank, so it stands at decide + 2 |
| Scoreboard write faces out | `sb_set_oh` + `sb_set_reg_w` (§8's whole arming rule except the x0 term, which is the scoreboard's — including THE ONE SUPPRESSION, a fully inactive GLOBAL LOAD), `tinc_oh`, `cinc_oh`, `linc_oh`. **ALL PER WARP, ONE-HOT OR ZERO, NEVER ENCODED**: each is the winner one-hot ANDed with that warp's own registered verdict bit (`act_w[w] && wr_sel_oh_q[w] && lvr_*_q[w]`), and the destination register rides beside it per warp, so the warp id reaches the scoreboard as the one-hot the record already holds and no 8:1 collection of the id or of `rd` survives on any of these faces. `linc_oh` counts GLOBAL ops only and is NOT mask-suppressed — the op really occupies a coalescer entry |
| The same set face, delayed one cycle, out | `set_prev_valid_q`/`set_prev_warp_q`/`set_prev_reg_q`, REGISTERED forward — the set the scoreboard applied at the LAST edge, consumed by `instr_buffer` to complete the pending bits it maintains. The stage holds the same fact a second time PER WARP (`set_prev_oh_q` / `set_prev_rd_q`) for its own §4.3 read, because that compare is warp-local and must stay a plain flop read; the per-warp bank is provably the collected face under `wr_sel_oh_q`'s one-hot, and both banks are un-gated by the freeze because the scoreboard they describe is |
| Scoreboard query in | the three outstanding planes, REGISTERED forward; every read is a combinational index INTO registered state. **THE PENDING PLANE IS NOT A PORT OF THIS MODULE.** §4.3's RAW/WAW read arrives on `hd0_pend_q`/`hd1_pend_q` beside the entries themselves — three bits per entry, the §8 pending bit of its `rs1`/`rs2`/`rd`, which `instr_buffer` maintains incrementally (its section carries the induction). What the face carries at ELIG cycle E is `pending(E-1) & ~clr(E-1)`; the set that landed at that same edge comes from this module's own `set_prev_*_q` bank, and the OR of the two is `pending(E)` exactly, because §8 commits clear-then-set and set-wins is what an OR reproduces. Behaviour-free retiming: it takes three 32:1 muxes per face entry (48 in the unit) off the widest cone in the stage |
| Occupancy pins in | `dv_busy_q` (row 4); `ten_size_q`/`ten_pushes_q`; `cp_size_q`/`cp_pushes_q`/`cp_full_q` (the engine's own full flag ORed in as producer-authoritative belt and braces); `st_fifo_count_q`/`st_fifo_pushes_q`; `sm_fifo_size_q`/`sm_completions_q` (row 30a) |
| Barrier release | `arrived_count == active_count > 0` **AND** `sm_store_path_quiescent_q` — the §5.7 AND, spec-mandated; the sim's `WarpScheduler` ANDs the same predicate (`SharedMemoryUnit::current_store_path_quiescent()`, counting withheld cycles in `barrier_smem_drain_hold_cycles`), so the two release schedules agree whenever their store paths do |
| TMEM parity in | `par_conflict[1:0]` — the orchestrator's published 2-ahead drain-read parity, indexed by the candidate's own resolved row parity. **PROVISIONAL**: the lookahead pin does not exist on `tensor_cmd_fe` yet |
| Shadow clears in | `bs_clear` (the ALU's correct-resolve, a real pin at composition) and `rdz_clear` (fetch's redirect-applied — **PROVISIONAL**), COMBINATIONAL backward, both exempt from the freeze |
| Residency in | `deact_valid_q`/`deact_warp_q` — ECALL's §6.5 retirement. **PROVISIONAL**: `opcol` gains the face at composition. Reset is ALL-ACTIVE (kernel-launch residency is the host interface's) and `fl_flush` does not touch it |
| Copy shape — NOT here | §2.7.1's `{S, R, L, mode}` file is DISPATCH-side state and is not in this module: CPSHAPE writes it from two GPR operand VALUES and CPASYNC snapshots them, so both effects live where operand values first exist (§4.4). The single-slot IN-ORDER operand collector makes the program order exact there — a same-warp CPSHAPE issued at N (dispatching N+2) is seen by a CPASYNC issued at N+1 (dispatching N+3), the case an issue-stage snapshot gets wrong. What the issue stage keeps for a CPASYNC is `cinc_*` (§8) and the copy-FIFO occupancy gate (§4.3) |
| Sidebands out | `tmrow_q` (the §2.2/§7.1 effective TMEM row, loaded on EVERY dispatched bundle rather than on a writer-only qualifier — §2.5 resolves the base for all four TMEM row references and they do not share a consumer: the three writers reach `tensor_cmd_fe` through `tensor_dispatch`, while `TMEMRD` is a §4.5 ALU special-class op and reaches TMEM through `alu_unit`'s `tm_req_row` side file; the value is don't-care on any other op's slot and every consumer qualifies it with its own decode); `swb_valid_q`/`swb_deadline_q` + `logical_cycle_q` (the §4.3/§4.7 reserved-SHLD deadline and its clock). All REGISTERED — each is registered on the issue edge and owes ONE composition rank (`pipe_delay #(.DEPTH(1))` in its consuming shim) to arrive aligned with the dispatch face. `smem_unit` ships with NO deadline-hold face (row 30b), so the reservation is implemented in full (slot, deferral, predictor) and only the hold is missing; the sim's "deadline 0 = unreserved" sentinel does not transplant to a modular clock, hence the explicit valid bit |
| Fault face out | `pf_valid_q`/`pf_warp_q`/`pf_cause_q`, REGISTERED, **PROVISIONAL** (the panic controller is D5-deferred). §4.8.3 hardware cause 0x2 for INVALID; 0x0 for EBREAK, which is NOT the architectural cause — §4.8.2 has the controller read `r31` lane 0 from the GPRF, a port this stage does not have |
| Panic control in | `panic_issue_inhibit` (COMBINATIONAL, top-of-cycle, row 23) and `fl_flush` (REGISTERED). An inhibited cycle mutates nothing but the logical clock and HOLDS the issue face, mirroring the sim — the controller's same-cycle flush is what discards it (§4.8.1 steps 2-3 are one cycle), which is a TB-legality obligation while the controller is deferred |
| Flush scope (D5) | Clears the scheduling state (shadow, barrier, the WINNER RECORD, issue face + sidebands, fault face, diagnostics, bitmap, countdowns, pointer, logical clock, predictor) — clearing the record is what stops a decision taken in the §4.8.1 boundary window from ever acting. Does NOT clear `active_q` (§4.8.1 step 6 is the controller's, after the drain), `tmem_base_q` (§6.6's launch clear), or THE FOUR ISSUED TOTALS — no RTL producer has a flush port, so clearing one half of a modular pair would corrupt the difference for the rest of the run (a deliberate deviation from the sim's full `reset()`) |
| Diagnostics out | `diag_q` (`[NUM_WARPS-1:0][4:0]`, `issue_pkg::issue_outcome_e`), REGISTERED — observability only, value-comparable with the sim's `current_diagnostics()` for codes 0..18 **one cycle later than the decision's own effects** (cycle N reports at edge N+2: the scan's raw verdicts — every warp's outcome, `hd_pop`, `win_arr` — register in the pick cycle as `dg_*_q` and the code is one LUT of flops the cycle after, so the diagnostic stays out of the select recurrence, whose tail binder it was; both ranks advance under `run`, a flush clears both); code 19 (`ISO_SMEM_STORE_DRAIN`) is §5.7's RAW gate, appended past `ISSUED` at both ends so it is value-comparable too |
| Decode contracts inherited | unused source fields read x0 (both pending bits are read unconditionally, as `opcol` drives both GPRF ports unconditionally; bit 0 of every pending word is a constant zero and both scoreboard faces discard a register-0 name, so an x0 field tracks zero forever); a UNIT_SYSTEM op carries `has_rd = 0`; TWAIT/CPWAIT immediates are zero-extended into `imm[11:0]` |
| Ledgered divergences | (1) the global occupancy gate is up to ONE ENTRY more conservative than the sim's mid-walk, because `st_fifo_count_q` opens an entry at its first beat push while `st_fifo_pushes_q` counts at the meta push; (2) the shared gate is likewise up to one entry more conservative, its in-transit term being measured from completions rather than pushes; (3) the §5.7 barrier-release AND and the §5.7 shared-store RAW issue gate on `TMMA`/`TMEMLD` are both carried by the timing model as well (`current_store_path_quiescent()` ANDed into its all-arrived condition; the two-term RAW gate reported as `SMEM_STORE_DRAIN`), so neither is a divergence; (4) **the one-entry conservative margin on all four occupancy gates** (above) — user-approved, spec §4.3, conservative-only and deadlock-free, with the sim realignment gated on timing closure plus sign-off; (5) every gate a PRODUCER frees is honored one cycle late, always in the refusing direction, because eligibility registers a rank early |

### `core/reconv_stack.sv`

The **§2.6 warp-divergence state block**: the per-warp active mask, armed rpc and parked-group
stack, held as architectural state exactly as the register file holds the GPRs. The one unit in
this tree whose golden model is the **functional** model rather than a timing-model stage — §2.6
gives the timing model no mask or stack registers at all, so there is nothing at unit granularity
to lockstep against and the L3 reference is `FunctionalModel::active_mask_` / `armed_rpc_` /
`div_stack_`.

Six faces. The **arm** (`ar_*`, REGISTERED forward) comes off `warp_scheduler`'s ACT rank rather
than the dispatch face, because the issue-consumed ops (`BARRIER`, `TMEMBASE`) clear the armed rpc
too and never reach dispatch; a conditional branch is excluded from that clear and its own EX3
resolve clears it instead. The **dispatch snoop** (`dp_valid_q` / `dp_bundle_q` / `wb_stall_q` /
`was_frozen_q`, both REGISTERED backward off `wb_arbiter`) drives three shadow ranks that mirror
`alu_unit`'s `e0/e1/e2` with the ALU's own advance rule, which is how the unit knows which cycle is a
`JOIN`'s EX3. `wb_stall_q` holds the shadow pipe and the drain walk exactly as it holds the ALU's
ranks and the scheduler's bitmap; `was_frozen_q`, one rank behind it, is the once-per-op dedup key
this unit shares with `alu_unit`'s `side_fire` — `jn_fire` and `br_fire` both qualify on
`!was_frozen_q`, so an answer's state change fires on the first cycle its op is presented and is
suppressed on every frozen re-presentation. The answer LEVEL stands through those re-presentations
and that is the whole of the contract: the fields a re-presentation carries are the held pre-update
verdict and mean nothing, so every consumer sits behind the same dedup rank. The **ALU resolve faces**
(`dv_push_*` in, `jn_*` out) are COMBINATIONAL on that cycle and mutually exclusive by construction —
and the answer is read off flops: **the resolve is asked one rank early.** The shadow pipe knows the
`JOIN`'s warp and address at `s1`, so every question about the resolving warp's own state
(`top.rpc == A`, top live, run, `below_take`, the switch target) is answered there from per-warp
compares off flops and registered as a verdict beside `s2` (`s2_match_q` … `s2_nextpc_q`; "is the top live" is a per-warp
registered `toplive_q` flag written at `top_q`'s three write sites, and the switch target is selected
per warp before the s1 select); the
resolve step is `jn_fire && warp-match && <verdict bit>` and `jn_*` is flops plus one level. Exact
because the resolving warp's stack is quiescent across the `s1 → s2` edge — its only mutators (its
own push, resolve, walk) all set or hold its branch shadow. `mask_q` goes out REGISTERED forward to
the scheduler; the walk's **deep-drain redirect** (`rdr_*`) goes out REGISTERED forward from a
per-warp slot (below).

Storage is **eight per-warp `prim_ram_mlab` arrays** (`DEPTH` × 135 b) under a **two-deep flop
cache** of each warp's top two entries — 56 MLABs / 0 M10K / 0 DSP at the defaults. Both choices
are forced by §2.6's drain loop rather than preferred: two-deep, because a `JOIN` can pop spent
entries and then switch into a live one, and at a spent run of 1 (every iteration of §2.6's worked
example 3) the entry it switches into is the second cached one; per-warp, because a shared block
would need a port arbiter, staleness bits, a posted-write buffer and a deferred-resolve record to
serialize warps that never interact, while eight arrays make them independent by construction. The
MLAB's asynchronous read makes the cache refill land in the popping cycle itself, and its read
address is a function of the stack pointer alone (`sp-3`, parked at `DEPTH-1` below `sp == 3` where
no write can reach and the refill is never consumed — the artifact-4 no-collision rule by
arithmetic, with no compare against the write address), so the read starts at the edge.

`alu_unit` arms its drain countdown from `jn_drain_n` in one shot, so the spent-run length is
maintained incrementally from a `run_below` field written once per entry at push time — exact,
because an entry can only become spent while it is the top, so nothing below a live entry changes
state underneath it. The same argument carries a one-bit `below_take` per entry ("the entry beneath
me is live and tagged with my rpc"), which answers the drain loop's last question — does the run's
final pop land on a live entry to switch into — with one flop at both the resolve and the walk's
final pop, so the walk carries no copy of the `JOIN`'s address at all. `rc_hold` vetoes the scheduler's shadow clear while a warp's drain has not
finished and `rc_clear` pulses on the cycle it does, together closing the hole
`alu_unit`'s drain-busy fallback would otherwise open (that fallback is harmless in the timing
model, which has no stack to pop). Both halves are needed: a veto alone would swallow the
fallback's only clear and hang the warp.

The unit's D1 redirect goes out through a **per-warp registered slot** (§2.6): §4.2 carries one
redirect per cycle end to end, and a walk's switch-ending final pop can collide with the ALU's own
redirect (another warp resolving that cycle — the `rdr_busy` input, wired to `alu_unit`'s
`rdr_valid` at composition) or with another walk's final pop (walks are per-warp and concurrent).
The final pop completes unconditionally and loads its warp's slot; the slots present behind the
ALU, lowest index first (one `prio_lowest_oh` over the slot valids), a slot that is not granted
holds with `rc_hold` spanning its life, and `rc_clear` pulses on the cycle it goes out — so the
unit's `rdr_valid` is a flop bank behind one gate, at-most-one warp and never concurrent with the
ALU's (the two faces compose as a plain OR), and `rdr_busy` reaches nothing but that gate: the walk
reads no ALU transient. Merge-ending final pops load no slot and never wait; deferral is bounded
(each walk claims once, and a claiming warp then leaves resolve for its whole refill window).

THE WALK, THE MASK AND THE HOLD (shared with the timing model's `ALUUnit`, whose per-warp
`walk_left_` / `walk_switch_` and registered redirect slot are the same three): **W1** — a spent run
of ≥ 2 that terminates in a switch costs `run` cycles (plus the redirect slot's cycle and any cycles
it waits for the channel) on both machines; the functional model reports the spent run of a
`JOIN_SWITCH` and the sim's ALU walks it one pop per unfrozen cycle; run == 1 resolves in one cycle.
**W2** — the mask update is registered (the `dv_push` precedent), unobservable under the branch
shadow. **W3** — the `rc_hold` / `rc_clear` pair keeps the shadow set for the whole walk; the sim's
per-warp walk clears the shadow on its final pop and charges a second multi-merge its full run,
the same observable.

### `core/issue_cluster.sv`

The composed **issue→execute→writeback loop** (spec §4.3–§4.7, §8): `warp_scheduler` +
`scoreboard` + the spine (`opcol` + `gprf_file` + `wb_arbiter`) + `alu_unit` + `divide_unit`, wires
only — the first DUT in the tree that closes the machine's own loop, so an instruction is selected,
collects operands, executes, arbitrates, commits into the register file and clears its own pending
bit with no modeled scheduler, arbiter or register image in the path. The P44 fit probe's design.

Two members beyond the units: the one `pipe_delay` rank that carries the scheduler's §2.2 TMEM row
sideband from the issue face to the dispatch face, and the **§6.4 launched-warp latch** — a
`WARP_W+1`-bit register holding `popcount(lch_warps)`, loaded on the §6.2 launch pulse and read by
`alu_unit`'s CSR constant mux on `nwarps_q`. The latch lives here because this is where §6.2's launch
face and its CSR consumer meet, and it loads on the same edge and off the same word as
`warp_scheduler`'s residency plane, so the CSR and §4.3 eligibility can never disagree about who is
resident. §6.2 permits the launch pulse only from machine-idle, so the value is kernel-constant and
needs no alignment with any pipeline rank; its reset value is the full `NUM_WARPS` geometry, mirroring
the residency plane's reset-all-active convention.

**The §4.3 pending read is a face, not a plane index.** This node exports `pending_q`, the
arbiter's `cmt_*` clear and the scheduler's once-delayed `set_prev_*_q` set, and takes
`hd0_pend_q`/`hd1_pend_q` back on its head face; `sm_outer_cluster` is where the two directions
join. The buffers maintain the per-entry bits (see `core/instr_buffer.sv`) and the scheduler reads
them, so nothing in this cluster indexes the plane at all.

Three contracts that were TB-legality obligations in every earlier composition become **mechanical**
here: §4.7's ≤1-due arbiter input contract (enforced by the real §4.3 writeback bitmap — including
the depth-2 in-flight bypass the scheduler's three-rank split needs, since the bitmap bit for an
adjacent decision has not been written yet; the composed TB asserts the invariant on every cycle
and it holds at the +2 offsets), §7's no-same-address-read-and-write GPRF contract (enforced by the real §8 pending
discipline), and the closure of the §4.3 branch shadow through `alu_unit`'s real `bs_clear` and of
§6.5's retirement through `opcol`'s real `deact_*`.

Storage is the members': **64 M10K** (`gprf_file`'s bank replicas), 0 MLAB, 0 DSP. The node itself
holds no logic — its only non-instantiation statements are the packed client-major assembly of the
arbiter's three-wide fixed-client vectors, the deactivation-warp alias, and the §6.3
argument-preload mux ahead of the GPRF write port (preload priority; legal only from
machine-idle, so it never arbitrates live traffic). Beyond the seven units it instantiates one
`common/pipe_delay.sv`: the single rank that carries the scheduler's §2.2 TMEM row sideband
`tmrow_q` from the issue face to the dispatch face, where `alu_unit`'s `TMEMRD` query
(`tmrow_dp_q`) reads it. The scheduler's sideband port comment assigns that rank to the
composition, and this node is the composition for the `TMEMRD` path exactly as `tensor_dispatch`
is for the three TMEM writers; the enable is `!wb_stall_q`, off this rank's own replica — the same
wire that freezes `opcol`'s own sideband rank.

**The freeze bank is exported whole.** `wb_arbiter` (inside this node) emits `wb_stall_q` as a bank
of `STALL_REPL` identical one-rank replicas, and every consumer in the composition reads its own field
of the packed struct `dispatch_pkg::wb_stall_bank_t` through this node's `stall_bank` view (the map,
its field order and the floors are the package's; the node header states the rule). `STALL_REPL`
defaults to `dispatch_pkg::WB_STALL_ISSUE_FLOOR` (**17**), which the elaboration guard takes as a
floor, or is **1**, where the view replicates the one flop into every field. `was_frozen_q` is
exported beside the bank.

**Package agreement is checked at elaboration.** Beside the `STALL_REPL` guard, ten guards in the same
idiom tie the copies and derivations the two packages carry: `OP_W`, `UNIT_W` (against the bundle's
`unit` field) and `NUM_REGS` agree between `issue_pkg` and `dispatch_pkg`; `IB_ENTRY_W` and
`BUNDLE_W` equal the widths of `ib_entry_t` and the dispatch bundle; `WB_OFF_SFU`, `WB_OFF_DIVIDE` and
`WB_OFF_MULTIPLY` equal their written-out derivations; `BITMAP_LEN` is `WB_OFF_DIVIDE + 1`; and
`SPACING_SFU` is `SFU_OCCUPANCY`.

| Contract point | Value |
|---|---|
| Internal edges | issue face (`is_valid_q`/`is_bundle_q` → `opcol`); GPRF read drive and the read-data registers → the dispatch face; dispatch face → `alu_unit` and `divide_unit` (§4.5 self-select); the ALU's selected `fx_*` face → the arbiter's `FIXED_ALU` slice; divide's `dv_*` → the divide slot with `dv_take` back; arbiter's `gw_*` → the GPRF write port; `wb_stall_q[0..4]` → opcol, scheduler, ALU, divide, the `tmrow_q` rank; `tmrow_q` → the node's `pipe_delay` rank → the ALU's `tmrow_dp_q`; `was_frozen_q` → ALU (row 17); `cmt_*` → scoreboard clear (§8); scheduler set/increment faces → scoreboard; scoreboard's committed planes → scheduler; ALU `bs_clear` → scheduler shadow; opcol `deact_*` → scheduler residency; divide `busy_q` → the §4.3 DIVIDE gate |
| Not composed (TB-driven at the edge) | MULTIPLY, SFU, LDST, SMEM, TENSOR, COPY. Their dispatch-side consumption is the exported broadcast dispatch face (a unit that is not here simply does not self-select); their backward faces are pin-for-pin exports — the four occupancy pin pairs + `par_conflict`, the four scoreboard completion faces, the arbiter's gather and SMEM clients, and the two UNUSED fixed clients as ONE face each — `mul_fx_*` (MUL) and `sfu_fx_*` (SFU), packed client-major into the arbiter's `fx_*` vectors exactly as the ALU's face is. The rank pair behind a face lives inside a real unit, so a driver here presents the already-selected entry, and owes the §4.3 bitmap discipline with it: present only at the slot the issue that produced the result reserved |
| Front-end faces (PROVISIONAL) | the per-warp head face + masks + `hd_pop` (D4/D3), `rdz_clear`, `panic_issue_inhibit`/`fl_flush` (D5), the ALU's `jn_*` JOIN answer and `tm_row` (D3 / tensor) |
| Host control-plane faces in (§6.2/§6.3) | `lch_valid`/`lch_warps` → the scheduler's residency plane, and the argument-preload face `pl_we`/`pl_warp`/`pl_reg`/`pl_data` (one whole-warp register per pulse, the value replicated to all lanes, muxed ahead of the arbiter's GPRF write drive). Harness-driven until the control plane lands; both legal only from machine-idle |
| Renamed at the edge | the scheduler's reserved-SHLD deadline pair `swb_valid_q`/`swb_deadline_q` is exported as `shld_valid_q`/`shld_deadline_q`, so the arbiter's SMEM writeback client keeps the unambiguous `swb_*` name (row 30b: no consumer exists for the deadline — `smem_unit` ships without a hold face) |
| Observability out | `fx_valid` (the packed 3-wide vector of the units' selected faces, `FIXED_ALU` = the composed ALU's), `dv_valid_q`/`dv_due_q`/`dv_take`/`dv_busy_q`, the grants, `cmt_*`, `was_frozen_q`, the whole `wb_stall_q` bank, the issue face, `diag_q`, the fault face, `tmrow_q`, `cps_valid_q` (§2.7.1's CPSHAPE marker sideband), `logical_cycle_q`, the scoreboard set face — `sb_set_oh` + `sb_set_reg_w`, the per-warp shape the pair exchanges internally, exported for observation only — and all four committed planes |
| Parameter constraint | `NUM_WARPS` must equal `dispatch_pkg::NUM_WARPS` — the spine and the execution units read that copy; a mismatch is a port-width error at the instantiation. The four occupancy caps and `GATHER_ENTRIES` forward to `warp_scheduler` verbatim |

### `core/rv_pkg.sv`

The instruction-word encoding `fetch_unit` and `decode_unit` share (spec §2.1-§2.7): the RV32IM and
custom-0..3 opcodes (`OPC_*`), the B- and J-format immediates `imm_b` / `imm_j` (sign-extended and
byte-scaled, taken over instruction bits [31:7]) and `br_f3_ok`, the BRANCH funct3 legality. Fetch
reads it for the §4.2 static branch prediction, decode for the full map. Sim mirror:
`sim/include/gpu_sim/isa.h`.

- **Status / ladder:** constants and functions only; L0 transitively through every `.f` that
  carries it.

### `core/decode_unit.sv`

The §4.2 **decode stage**: the instruction-word decode map **split across two cycles by the `dq`
rank**, the pending-entry slot, and the `busy_q` backpressure bit that stalls fetch. Sim mirror:
`DecodeStage`, whose reference map is `Decoder::decode` (`sim/src/decoder.cpp`); the authority
behind both is spec §2 (the ISA), §4.2 and §4.5 (the unit-local `op` encodings).

**The rank, and why the split falls where it does.** `fd_instr_q` is the instruction image's M10K
read register: a path it launches affords about two lookup levels (see
`resources/rtl_units/decode_unit.md`, Why this shape). Cycle 1 therefore computes off the raw word
only the decode KEY and the 32 legality-qualified FORM TERMS (`t_d`, indexed by `term_e`) that read it -- two levels, and
nothing deeper is captured. The rank `dq` holds those terms beside the word bits the fields still
need (`dq_word_q`, bits 31:7 in the instruction's own numbering -- nothing past the terms reads the
opcode), the PC, the warp as binary AND as a one-hot, and the valid. Cycle 2 forms the immediates,
`alu_fn`, the unit/op masked ORs, the sources, the class flags and `legal`/`dec_invalid` off flops,
then the pend/fresh push mux and the buffer's write select: **four levels from `dq_*` to `entry_q`**.

The map is still **flat**: one-hot form terms and masked ORs, no mux chain and no post-decode
override on any field's path. Two structures hold the depth. `legal` is the OR of the 32 terms in
**two levels and no more**, written as six `(* keep *)`-ed partials sized to a six-input lookup so
synthesis cannot build the disjunction on top of an immediate select that happens to share terms.
And `dec_invalid` (= `!legal`) stands one level later than a masked field, so the four entry bits a
positive `INVALID` must set -- the two set bits of `unit`'s `UNIT_SYSTEM` and the two of `op`'s
`SYS_OP_INVALID` -- would be five levels from the rank; they are held at four by **folding each
field's last OR into the push mux** (`push_bit = pend_valid_q ? pend_bit : (partial_or |
(dec_invalid & K))`). `dec_entry`, whose consumer is the pending slot's flop input, keeps the
unfolded form. There is no control store: the ROM alternative was priced against the measured map
and left unspent (see the verdict register in `resources/project_status.md`).

**Decode has no fault role** (§4.2, §4.8.4 point 2). `EBREAK` and the no-legal-decode `INVALID`
are enrolled like any other instruction and register their panic at ISSUE, behind the branch-shadow
gate -- which is exactly what makes a speculatively fetched `EBREAK` in a branch shadow harmless.
No panic, no halt and no special deferral exists anywhere in this unit.

| Contract point | Value |
|---|---|
| Fetch register in (REGISTERED forward, §4.2) | `fd_valid_q` / `fd_oh_q` / `fd_warp_q` / `fd_pc_q` / `fd_instr_q` -- the sim's `FetchStage::current_output` -- with **`fd_live` riding beside them COMBINATIONAL**: the producer's own doom mask, low for a word a redirect or a squashed sequential prefetch has invalidated, so a dead word never enters this unit at all. This is the unit's whole input bar the §8 group below: decode reads no architectural state and holds none but its two staging slots |
| Push face out (the buffer's write port) | `push_oh` / `push_entry` / `push_pend_bits`, COMBINATIONAL off the `dq` rank and the pending slot, because **the buffer's flops ARE this stage's output register**: a word standing on `fd_instr_q` during cycle N is an `ib_entry_t` in the buffer at N+1's edge. **TWO registered edges** -- the rank and the buffer |
| The accept is a ONE-HOT | `push_oh[w] = (pend_oh_q[w] \| (dq_oh_q[w] & ~busy_q)) & ~full_q[w] & ~rdr_oh_q[w]` -- ONE adaptive LUT of five REGISTERED inputs, and exact against the scalar `push_valid`/`push_warp` form it replaces because both staging one-hots carry their own emptiness (below). The scalar form put an eight-wide doom AND-OR, a scalar accept, a warp DECODE of it inside the buffer and then the write select in front of every entry flop -- four lookups on a path launched by the registered redirect; the per-warp product answers the same question with no reduction and no decode, so the redirect reaches an entry flop through TWO lookups. Wide AND-OR forms survive only where the bookkeeping genuinely needs a scalar (`pend_valid_d`, `pend_load`, both feeding single flops). There is no `push_valid` and no `push_warp`: the §8 compares use each slot's OWN binary warp id, never the pushed one |
| Backpressure out (REGISTERED backward, §4.2) | `busy_q` is the pending slot's valid bit read straight off the flop -- the sim's `current_busy()`. Being registered, it does not fall in the cycle the pending entry finally pushes; it falls at that cycle's edge. Fetch consumes it as a full stall and must HOLD its word while it is set |
| In-flight exports out (REGISTERED forward, §4.2) | `dq_oh_q` / `pend_oh_q`, the warp each staging slot holds THIS cycle as a one-hot, **all-zero when the slot is empty**. Each is the register itself with ZERO logic between flop and pin: the zero is maintained at the D input, where the same adaptive LUT that chooses between loading and holding writes it, so the §4.2 fetch scan needs no valid companion and no AND of its own -- emptiness is IN the vector. Per bit, `dq_oh_q[w] <= fd_take ? fd_oh_q[w] : (busy_q & dq_oh_q[w] & ~rdr_oh_q[w])` and `pend_oh_q[w] <= pend_load ? dq_oh_q[w] : (pend_oh_q[w] & ~rdr_oh_q[w] & full_q[w])`, five inputs each. The invariants `\|dq_oh_q == dq_valid_q` and `\|pend_oh_q == busy_q` are what make the encoding sound, and they hold term for term against the flow above. There is deliberately no `pend_valid_q` port -- `busy_q` IS the slot's valid bit unmodified |
| The pull condition | `fd_take = fd_valid_q && fd_live && !busy_q`: decode loads the rank only while the pending slot is empty as of the start of the cycle -- **the same bit it exports as `busy_q`**, and the same bit that freezes the rank. The stall, the pull and the hold must be one flop: a pull gated on anything narrower than the exported stall lets a fetch that is correctly honouring §4.2 backpressure re-present its held word, and the word enrolls twice (the bug the authored L1 suite caught -- see the Test-Yield Log) |
| §8 pre-read in (REGISTERED forward, from `instr_buffer`) | `pre_rs1_h_q` / `pre_rs2_h_q` / `pre_rd_h_q` -- **two bits per RAW register field**, one per half of the register file, carrying `(pending & ~clr)` as of the cycle the word stood on the fetch register. `fd_take` is the enable of that rank. A push-time read of the plane does not close (the entry's fields are themselves two levels of masked OR off `dq`, and an indexed read behind them is a 256:1 mux plus the clear compare plus the write select, ending at every pending flop of the warp), so the read moves a cycle earlier and this unit MAINTAINS what came back across both staging slots. Cycle 2 applies the §4.5 form rules to the READ rather than to the address -- `rs1` reads x0 unless `use_rs1`, and TMMA's rs2 slot takes the rd-field read (§4.4) -- and the top field bit picks between the two halves, one LUT level after the flops. See `resources/rtl_units/decode_unit.md`, Why this shape, for the induction and its three cases; `dq_fresh_q` (a plain flop of `fd_take`) is what picks the pre-read on a slot's first cycle and the maintained bit on every later one |
| §8 maintenance in (REGISTERED forward) | `cmt_*` and `set_prev_*_q`, the same two narrow ports `instr_buffer` maintains its own slots from, applied here to the staging slots. `upd(t) = (V(t-1) \| set_match(t)) & ~clr_match(t)` is BOTH the value a slot takes for cycle t+1 and the value it writes if it pushes at t -- one expression serves both. `pend` stores its three bits and three register ids DECODED (its form is known); `dq` keeps the RAW fields, because its form is not known when it loads |
| Backward control in | `full_q`, `instr_buffer`'s committed per-warp fullness (COMBINATIONAL backward), and `rdr_oh_q`, the §4.2 branch redirect as a **REGISTERED one-hot-or-zero** produced at the front end's boundary register |
| Redirect (§4.2 "Branch handling" point 3) | In the cycle `rdr_oh_q` stands it drops the `dq` entry AND the pending entry of its warp, and the same vector flushes that warp's buffer -- one cycle, one vector, no compare anywhere on the path. The doom mask is per slot and must be, because the one-hot stands for one cycle only: under `busy_q` the rank's hold term is `dq_live`, not `dq_valid_q`, so a redirect arriving while the rank is frozen kills the entry then and there rather than letting it push after the vector has fallen. A doomed FETCH word never reaches this unit -- `fd_live` is already masked |
| Source zeroing (§7, §8) | `ib_entry_t` carries no source-count field and the scoreboard reads `rs1`/`rs2` unconditionally, excluding only x0, so every form whose source-field bit positions are really immediate bits -- `LUI`, `AUIPC`, `JAL`, the issue-consumed control ops, `FENCE`, and **every illegal word** -- leaves both at x0. The map defaults both fields to x0 and each arm opts in; the count that gates the sim's scoreboard check is that opt-in. §4.8.3 states the rule for the illegal case |
| The one field mux (§4.4) | `TMMA` carries the **rd-field** register in `rs2` with `has_rd = 0` -- the weight scratchpad base. Decode-side, because no third GPRF read port exists and the operand collector has no TMMA case |
| Storage | the two staging slots: the `dq` rank (32 form terms + `dq_word_q` 25 + PC 32 + warp 3 + one-hot 8 + valid + `dq_fresh_q` + 3 §8 bits = **105 flops**) and the pending slot (111-bit entry + warp 3 + one-hot 8 + valid + 3 §8 bits + three decoded 5-bit register ids = **141**), **246 flops** at the default geometry. No prim wrapper, no RAM, no arithmetic wider than a 5-bit register-id equality |

### `core/instr_buffer.sv`

The §4.2 **per-warp instruction buffers**, the whole set of them as one module: `NUM_WARPS`
independent FIFOs of `DEPTH` entries (8 x 3 at the default geometry) between decode and the §4.3
warp scheduler. Sim mirror: the `InstructionBuffer` each `WarpState` owns -- the same aggregate,
one module here because the head face the scheduler consumes is a single flattened per-warp vector.

**Shift-style, and that is the load-bearing structural decision.** A warp's entries live in a
PACKED array whose slot 0 is always the head: a pop shifts every entry one place toward slot 0 and
a push writes the lowest slot the shift leaves free. The head face is therefore a pure wire off
slot 0's and slot 1's flops and the only selection network in the unit sits on the WRITE side. The
alternative -- a pointer FIFO with a head index -- would put a `DEPTH`-to-1, 111-bit read mux
between the storage and the head face, i.e. directly in front of the scheduler's eight-warp-wide
eligibility conjunction, which is the issue stage's critical path and has no room for it (P43 is
still red). Pushing the mux to the write side puts it on a path fed by a registered decode output
whose only consumer is a flop input. The price is stated plainly: every entry flop of a warp is
re-written on that warp's pop, so storage is `DEPTH * IB_ENTRY_W` flops per warp with a two-input
mux apiece -- 8 x 3 x 111 = 2,664 entry flops plus 24 valid bits -- rather than a single-write
RAM-like array.

**The packed invariant** is what the structure buys. A warp's valid bits are always contiguous from
slot 0 (reachable states 000, 100, 110, 111), and every transition preserves it: the shift drops
slot 0 from a contiguous set, the write targets the first free slot, and a flush zeroes the whole
set. Three properties follow BY CONSTRUCTION, with no logic asserting them -- `hd0` is slot 0 and
`hd1` slot 1 always (so §4.2's producer contract, *hd1 of a popping cycle is hd0 of the next*, is
exactly what a one-place shift does); a warp holding one instruction presents it as `hd0` with
`hd1` invalid and an empty warp presents both invalid; and `full_q` is slot `DEPTH-1`'s valid bit,
a bare flop output, of which the exported `occ_q` array is the rest -- contiguity makes
`occ_q[w][k-1]` mean exactly *warp w holds at least k entries*, so a consumer asking about room for
more than one instruction asks with a bit index and no arithmetic.

| Contract point | Value |
|---|---|
| Push in (REGISTERED forward, §4.2) | one entry per cycle naming its target warp as a **ONE-HOT-or-zero** (`push_oh`); it lands in the lowest free slot of that warp. The one-hot rather than a valid plus an index is decode's timing decision and this unit's gain: `push_oh` IS the per-warp write enable, so the accept reaches the write select (`push_oh[w] & wr_oh[w][i]`) with no decode in between. The entry travels as an OPAQUE vector on the DATA path -- the storage is a plain packed array rather than an array of structs -- and **no member of it is read anywhere in this unit any more**: the three §8 bits arrive already formed on `push_pend_bits` |
| Head face out (REGISTERED forward, §4.2/§4.3) | `hd0_valid_q`/`hd0_entry_q` and `hd1_valid_q`/`hd1_entry_q`, TWO entries per warp, flattened warp-major (warp w at bits `[w*IB_ENTRY_W +: IB_ENTRY_W]`) -- pin-for-pin `issue_cluster`'s head inputs. An entry vector's contents are meaningful only while its valid bit is set |
| Pending face out (REGISTERED forward, §8/§4.3) | `hd0_pend_q`/`hd1_pend_q`, `IB_PEND_W` = 3 bits per warp per entry, flattened warp-major on the same footing (`[w*IB_PEND_W +: IB_PEND_W]`, indexed by `issue_pkg::IB_PEND_RS1`/`_RS2`/`_RD`): the §8 PENDING bit of that entry's three register fields. What stands during cycle t is `(pending(t-1) & ~clr(t-1))` -- the committed word with the previous cycle's clear applied and WITHOUT its set, which `warp_scheduler` supplies from its own `set_prev_*_q` bank. Qualified by the entry's valid bit like the entry itself |
| Pending source in (REGISTERED forward, §8) | `pending_q` (the scoreboard's committed plane, read ONLY by the pre-read rank below), `cmt_valid_q`/`cmt_warp_q`/`cmt_dest_q` (the arbiter's committed-writeback clear, pin-for-pin as the scoreboard sees it, x0 discard included) and `set_prev_valid_q`/`set_prev_warp_q`/`set_prev_reg_q` (the issue stage's set face registered once). All three cross the cluster boundary from `issue_cluster`, so the buffer and the issue stage exchange a face in each direction |
| The §8 pre-read rank (REGISTERED forward, to decode) | **the machine's ONE indexed read of the pending plane**, and it happens a full cycle before the push that consumes it. `pre_take` (decode's `fd_take`) is the enable; `pre_warp` and the word's three RAW register fields (`pre_rs1_ix` / `pre_rs2_ix` / `pre_rd_ix`, no decode applied -- the form is not known until the next cycle) address it; `pre_rs1_h_q` / `pre_rs2_h_q` / `pre_rd_h_q` hand back BOTH halves of the register file per field, index `[k]` being register `{k, field}`. The two selects are deliberately unequal: the warp select `pending_q[pre_warp]` and the clear mask read flops only and resolve early, while the register select -- the only part the instruction image's read register launches -- is ONE 16:1 per half (16 data + 4 select = two adaptive-LUT levels) with the fifth field bit DEFERRED to decode. What leaves the rank is `(pending & ~clr)` as of the pre-read cycle: the clear is applied HERE, at the plane word, which is why no delayed copy of the clear port is needed on either side, and `set_prev` is deliberately absent because the plane presented this cycle already contains that set. The split exists because both selects of a push-time read are late -- the warp select would ride behind decode's push mux and the register select behind two levels of masked OR -- on a path ending at every pending flop of the warp |
| Pending maintenance (the induction) | the pending word moves through ONE set port and ONE clear port, and a slot's contents move by hold, shift-from-k+1, or push, so each bit is one AND-OR of its own previous value against two register compares -- 3 slots x 3 fields per warp. HOLD takes `(pend \| set_prev) & ~clr` against the slot's own fields; SHIFT takes slot k+1's copy of that expression; PUSH takes **`push_pend_bits` as presented**, the finished triple decode formed from this unit's own pre-read and carried through its staging slots (`decode_unit`'s header states the contract; `resources/rtl_units/decode_unit.md`, Why this shape, its three cases). RESET zeroes the bits; a FLUSH leaves them, exactly as it leaves entry data, because validity gates every read and a slot re-entering the valid set is either pushed (written) or shifted into from a valid slot (carried). Register 0 is a constant zero on both faces, so a field reading x0 tracks zero forever. The bits carry NO clock enable where the entry flops carry one: the scoreboard commits un-gated (§8), so they move on cycles the slot itself does not |
| `full_q` out (REGISTERED forward, §4.2) | slot `DEPTH-1`'s valid bit: COMMITTED state read start-of-cycle with **no same-cycle pop credit**, so a warp full at the start of a cycle reports full for that whole cycle even if the scheduler pops it. That conservatism is the sim's `is_full()`, and it is what makes decode's backpressure test a read of a flop rather than a function of the scheduler's decision |
| `occ_q` out (REGISTERED forward, §4.2) | the whole per-warp valid array behind `full_q`, slot 0 = head, under the same committed no-credit rule, read by the §4.2 fetch eligibility scan. The scan needs more than `full_q` because a warp can already be owed instructions that have left the stream and not reached a slot -- one in decode's rank, one in decode's pending slot, one in the fetch register -- and each takes a slot ahead of anything fetched now; the packed invariant turns *is there room with n in flight* into the single bit `occ_q[w][DEPTH-1-n]`, of which `full_q` is the n = 0 case. Pure fan-out of the valid flops: no storage and no logic of its own -- and therefore the SAME classification as `full_q` above, which is one bit of it. Both are committed state this unit PUBLISHES, read by their consumers on the following cycle, which is what REGISTERED forward means; that `full_q`'s consumer sits downstream and `occ_q`'s sits upstream is a fact about the topology, not about the discipline the pins obey. The consumer's own port list is tagged from the reader's view (`fetch_unit`'s "decode-side committed state in" group), which is this tree's standing convention for an input group |
| Pop / flush in (backward) | `hd_pop`, the §4.3 scheduler's per-warp pulse applied at the same edge it is presented (COMBINATIONAL; at most one bit set in the machine, though nothing here depends on that); `flush_oh`, the §4.2 redirect as a **REGISTERED one-hot-or-zero** from the front end's boundary register, clearing the named warp's valids at that same edge. The vector IS the per-warp flush enable, so no compare and no decode stands between either backward port and the flops it gates |
| Same-cycle priority (§4.2) | **flush beats both** -- a push and a pop presented with a flush of that warp are discarded with the rest of the warp's state, since the redirect means everything the warp holds, including the entry decode was about to push, is wrong-path. (Decode drops its own staged entries off the same registered one-hot, so in the machine no such push is presented at all; the priority is what makes the unit's behaviour defined regardless.) Otherwise pop and push COMPOSE in one edge, pop first: the shift frees a slot and the push lands in it, so a warp at `DEPTH-1` that pops and pushes on one cycle stays at `DEPTH-1`. The next-state order shift -> write -> flush **is** that priority |
| Input contract (not a gate) | a push presented while that warp's `full_q` is set is a producer-contract violation -- decode's backpressure exists to prevent it. The behavior is DEFINED rather than left to chance: the write targets the lowest slot free after the shift, so such a push is accepted if a same-cycle pop freed a slot and silently dropped if none is free. The sim's `stage_push` drops it in both cases; the divergence is unreachable while decode honours `full_q` and is documented rather than gated, the `smem_unit` precedent |
| Parameter constraint | `DEPTH >= 2` -- the head face is two entries deep, so a shallower buffer cannot present it |
| Storage | fabric only: the entry flops + 24 valid bits + 72 pending bits (3 per slot) + the pre-read rank's 6 half-bits at the default geometry. No prim wrapper. It cannot be a RAM by construction -- the head face is sixteen simultaneous reads with no address |

### `core/decode_cluster.sv`

The composition: `decode_unit` + `instr_buffer`, **wires only** -- wholly combinational as a node,
every flop in it belonging to one of the two members. Sim mirror: `DecodeStage` together with the
per-warp `InstructionBuffer`s. The P45 fit probe's design.

The node exists for its **fetch-side face**, which is the SM's instruction-stream entry point:
everything downstream of `fd_valid_q`/`fd_oh_q`/`fd_warp_q`/`fd_pc_q`/`fd_instr_q` -- with `fd_live`,
the producer's own doom mask, riding beside them -- consumes decoded entries, so any producer that
can present one 32-bit word per cycle with a warp tag and a PC -- the fetch stage and the
instruction BRAM, or a bring-up stimulus generator standing in for them -- drives the machine from
here with nothing else wired. `busy_q` is the only obligation on that producer: while it is set the
word on `fd_instr_q` must be HELD, since decode does not consume one that cycle.
Facing that producer the other way are the THREE committed exports its own eligibility scan reads
back -- `dq_oh_q` and `pend_oh_q` (the warps decode's two staging slots hold, all-zero when a slot
is empty) and `ib_occ_q` -- because a producer choosing which warp to fetch next has to count the
words already on their way to a warp against the room that warp's buffer has left. All three are
bare flop outputs, so it reads a bit per warp with no logic between the register and the pin.

| Contract point | Value |
|---|---|
| The two internal faces, and neither is a combinational loop | **The push face**, decode -> buffer: `push_oh` (the accept as a per-warp one-hot, which is the buffer's write enable with no decode in between), `push_entry`, and `push_pend_bits` (the §8 triple of the entry being pushed -- decode forms it because only decode knows which staging slot is pushing and what the form made of the word's register fields). **The §8 pre-read**, buffer -> decode: `fd_take` enables the buffer's pre-read rank on the cycle a word enters decode's rank, and the rank hands back six registered bits, two halves of the register file per raw field. Both directions cross a registered boundary, so the pair is a pipeline and not a loop. Beside them: `instr_buffer`'s `full_q` -> `decode_unit`'s backpressure test (and out of the node as `ib_full_q`); `rdr_oh_q` fanning to both members |
| Head face out | `instr_buffer`'s outputs unchanged, pin-for-pin `issue_cluster`'s head inputs including the warp-major flattening, so the two clusters compose by name with no adaptation. `hd0_pend_q`/`hd1_pend_q` ride with the entries: the §8 pending bit of each entry's three register fields |
| Pending source in (REGISTERED forward, §8) | `pending_q` reaches `instr_buffer` alone, where the pre-read rank performs the machine's one indexed read of the plane; the two narrow ports `cmt_*` and `set_prev_*_q` reach BOTH members, because the buffer maintains the bits of the entries it holds and decode maintains the bits of the entries still in its own two staging slots. All three are `issue_cluster` exports, so this node's head face and this group cross the same cluster boundary in opposite directions -- which is the §4.3 RAW/WAW read moving to where the entry lives |
| `ib_full_q` out | the buffer's committed per-warp fullness, exported because the §4.2 fetch scan reads buffer occupancy to pick its next warp |
| Fetch-scan state out (REGISTERED forward, §4.2) | `ib_occ_q`, `instr_buffer`'s whole committed per-warp valid array (slot 0 = head), of which `ib_full_q` is bit `IB_DEPTH-1`; and `dq_oh_q` / `pend_oh_q`, the warps `decode_unit`'s rank and pending slot hold, as one-hots so the scan reads a bit per warp, **all-zero when the slot is empty and therefore needing no valid companion**. Together they are what the §4.2 scan needs to answer *would warp w's buffer overflow if I fetched for it now* while instructions are already in flight toward w -- a bit index into `ib_occ_q` rather than an adder (see `core/instr_buffer.sv`). All three are wires through the node |
| The redirect path is ONE REGISTERED VECTOR, and that is a contract | `rdr_oh_q` -- the §4.2 redirect as a one-hot-or-zero, registered once at the front end's boundary one level up -- reaches `instr_buffer`'s flush port and BOTH of `decode_unit`'s staging slots as the same bare wire, so the buffer flush and both staged drops land in the cycle the vector stands (§4.2 "Branch handling" point 3). A SECOND registered slot anywhere inside this node would enroll one more wrong-path instruction than the front end's own boundary register already does |
| Not composed (TB-driven at this node's edge) | `hd_pop` and `rdr_oh_q` on the backward side (the §4.3 scheduler and the ALU's EX3 resolve as the boundary register presents it, both of which exist as units but are not composed with this node yet). The fetch stage and the instruction BRAM ARE composed one level up, in `frontend_cluster`, which is also where the redirect is registered |
| Registered divergences from the sim | (1) `INVALID` routes to `UNIT_SYSTEM` where the sim leaves it at `ExecUnit::NONE`, which does not fit the 3-bit `exec_unit_e`; inert, since issue consumes it off `is_invalid` (§4.5 states the routing as an encoding convenience). (2) The RTL forces `rs1 = rs2 = x0`, `has_rd = 0`, `imm = 0` on **every** illegal word (§4.8.3); the sim, reached through partially-filled arms, may check a residual source and stall an `INVALID`'s issue by a few cycles. Observable effect is bounded to WHICH CYCLE the panic registers -- `PANIC_WARP`/`PANIC_PC`/`PANIC_CAUSE` are identical -- and it is carried in the L7 realignment ledger. (3) The buffer's over-cap push contract above. **(4) THE DECODE RANK (ledger D2).** A word standing on the fetch register at cycle N is an entry in the buffer at N+1's edge where the timing model enrols it at N's, so fetch→buffer latency is one cycle longer and the rank is an additional in-flight stage in §4.2's capacity gate -- a deliberate schedule change, taken to hold the M10K-launched decode cone to two lookup levels. **The campaign has converged and the one-time sim realignment is OWED, not done**: priced in the sim at −0.17 % / +0.85 % / +0.58 % on the three GPT-2 flagships at `IB_DEPTH = 3`, where a SINGLE warp's streaming fetch is capped at 0.75 words/cycle (three slots over a three-cycle fetch→slot pipe); `IB_DEPTH = 4` restores 1.00 and is the owner's geometry decision, default 3 |

### `core/instr_mem.sv`

§4.1's (restated by §5.5) preloaded instruction BRAM: `WORDS × 32`, read-only at runtime, with a
second write port used only while the host loads the program. Sim mirror:
`gpu_sim::InstructionMemory`. It owns storage and nothing else -- no PC, no warp, no address
translation; §4.2's fetch stage slices the word index out of the selected warp's PC and drives the
read port.

| Contract point | Value |
|---|---|
| Parameter | `WORDS` (default 8192 = §4.1's 32 KB image). Need not be a power of two; the address width follows `$clog2` either way and a non-power-of-two image simply leaves the tail of the top block unaddressable. One elaboration guard: `WORDS >= 2` (one word cannot be addressed and cannot hold a program) |
| Load port in (REGISTERED forward, §4.1) | `we` / `waddr` / `wdata` -- the second BRAM port, "idle during execution", whose eventual producer is the §6.7 DMA engine writing sequential words from address 0 and whose producer today is the harness. Accepted unconditionally on every cycle `we` is high: no backpressure and nothing to refuse. **Not reset-qualified** -- the RAM has no reset, so a write during reset would land, and the producer must hold `we` low until it means it |
| Fetch port (REGISTERED forward, §4.2) | `ren` / `raddr` in, `rdata_q` out. `ren` accepts a read at this cycle's edge and is the ONLY thing that moves `rdata_q`, so dropping it is §4.2's decode backpressure hold |
| Address is a WORD INDEX | `pc[$clog2(WORDS)+1:2]`, the producer's slice to take. A PC past the end therefore **aliases** into the image rather than reading past it, where the sim's `read_relaxed()` returns 0. Both are architecturally inert on the speculative path (§4.2: fetch has no fault role); the difference is confined to the committed-path runaway §4.8.2 registers as cause `0x8`, which is detected at issue and which this module has no port to signal |
| Storage | one `prim_ram_sdp` at `OUTPUT_REG = 0` (contract rule 2). At the §4.1 default `WORDS = 8192`: **32 M10K / 0 MLAB / 0 DSP, a geometry estimate unconfirmed by fit** (the 8K × 1 SDP mode, one bit of every word per block), with the 13-bit read address fanning to all 32 blocks — the timing question P46's refit answers. The measured shape below is the previous 2048-word default, kept because the rule and the budget it describes carry over. At `WORDS = 2048`: **7 M10K / 0 MLAB / 0 DSP, FIT-CONFIRMED by P46 (exact in every round through the closing round 6)**, with **0.0 ALM** of surrounding fabric -- the wrapper instantiation and nothing else. The count is 7 rather than the predicted 8 because the fitter does not depth-cascade the wrapper's pinned 256-deep ×32 shape at this depth: at 2,048 words the M10K's SDP mode is ×5, so the array is sliced by WIDTH -- ⌈32/5⌉ = 7 blocks, each carrying 5 of the 32 bits across all 2,048 words. `fpga_resource_budget.md`'s IMEM row and `prim_ram_sdp` ledger row carry the rule; the consequence that matters here is that **each block holds its own copy of the 11-bit read address**, so the address net fans to all seven -- and, on the launch side, that a path leaving `rdata_q` starts with the block's ~2.66 ns clock-to-out against a clock column that arrives ~1.24 ns late relative to the LAB flops. Those two facts are the whole physical budget the front end's shape is built to: an image-launched path affords about two lookup levels, and the image's address must be produced from flops in four |
| Relied on, from the wrapper's artifact 4 | power-up contents and output ZERO (so an unwritten word reads `0x0000_0000`, not a legal RV32 encoding, hence `INVALID` -- the same answer the sim gives for an out-of-range fetch, and the reason there is no reset port); the ONE-CYCLE read, whose single register **is** §4.2's fetch→decode register for the instruction word; and `rdata_q` HOLDING while `ren` is low, which is what makes §4.2's decode backpressure cost no extra flop |
| NOT relied on | the same-address read-during-write case, which the wrapper documents as UNDEFINED. Unreachable by construction rather than refused by logic: §4.1 makes the write port idle during execution, so `we` and `ren` are never asserted together by the intended producers. Different-address concurrency is fully defined and is not restricted here |

- **Ladder: L0 + SMOKE.** The front end's exploration window is OPEN (`UNTESTED.md`): L0 both
  frontends plus `tb/instr_mem/` in both X modes. **L2 replay is owed** for the front end as a
  whole, and it is blocked on collateral that does not exist -- there is no sim-side fetch/decode
  boundary-trace capture.
- **Fit: the 7 M10K above is a MEASUREMENT, reproduced in every P46 round.** This unit's own
  entity costs **0.0 ALM / 0 regs** and carries every block of the composed probe's storage. The
  front-end timing campaign that surrounded it (probe P46,
  `project-plans/gamely-gating-gannet.md`) **CLOSED at +0.067 ns (100 °C) / +0.130 (m40c) on
  2026-08-27**, and the closing shape is built entirely around this unit's two device facts: no
  M10K-launched family survives in the census, and the image's address is reached from flops in
  three levels. The round ledger and the closed-shape census live in
  `resources/project_status.md` and the P46 row of `rtl/synth/probes/README.md`. What this unit
  contributes is fixed and structural: the launch penalty and the address fan-out in the Storage
  row above.

### `core/fetch_unit.sv`

§4.2's fetch stage: the per-warp **next-fetch address file** (its **sole writer**), the round-robin
eligibility scan, the static branch predictor, the redirect apply and the fetch→decode register's
sideband. Sim mirror: `FetchStage` plus `StaticDirectionalBranchPredictor`. It holds **no
instruction word** -- `instr_mem`'s read register is the fetch→decode register for the word, so this
unit registers only `fd_valid_q` / `fd_oh_q` / `fd_warp_q` / `fd_pc_q` beside it.

**The whole shape answers two device facts about the M10K the image lives in** (see
`resources/rtl_units/fetch_unit.md`, Why this shape): a path the image's read data launches affords about
two lookup levels, and the image's address must be produced from flops in four. Hence the three
ranks the unit runs -- a PICK rank that reads a registered eligibility plane and its registered
"somebody ahead of me" partials in ONE lookup and drives one two-level address mux, an ARRIVAL
rank that captures the word raw and forms its verdict the next cycle, and a PRECOMPUTE rank that
forms the next cycle's eligibility and those partials -- and hence the one
consequence taken deliberately: **there is no path from the arriving word to the image's address**,
so the fetch loop is closed by sequential prefetch and a squash instead of a bypass.

| Contract point | Value |
|---|---|
| Parameters and elaboration guards | `NUM_WARPS` / `WARP_W` (from `issue_pkg`), `IB_DEPTH` (default 3 -- **must equal the depth of the `instr_buffer` whose `occ_q` arrives here**, since the threshold selects are indexed from it) and `IMEM_WORDS` (default 8192). Two guards, each a static-assert instance that fails elaboration under its own name: `IB_DEPTH >= 2` (§4.2's own floor -- the head face is two deep irrespective of the depth parameter), and `IMEM_WORDS` addressable with its word index fitting in a PC. `NUM_WARPS` need NOT be a power of two: the priority plane and the wrap-safe pointer increment count correctly at any width |
| Eligibility is REGISTERED, and it is EXACT | `elig_q[w]` is computed at cycle N for cycle N+1 out of **committed state alone** -- no next-state face is read anywhere. §4.2's gate is `S = size + inflight >= IB_DEPTH`, and the unit MAINTAINS `S` rather than recomputing it: `T(N)[w] = size + dq + pend + fd` (the buffer's `occ_q`, decode's `dq_oh_q` / `pend_oh_q`, this unit's own `fd_oh_q`) is everything belonging to w anywhere in the front end, and every front-end transition either MOVES an instruction (push, rank load, refusal, hold -- T unchanged) or is one of three deltas: `S(N+1) = T − hd_pop[w] − dead[w] + (!hold && sel_oh[w])`, with `dead = fd_oh_q & doomed_spec` the standing word leaving without enrolling. A redirected warp's `S` is forced to 0. The conservation argument -- nothing can be lost, because a refused rank entry always finds the pending slot free and the register's live word always reaches the rank -- is stated and proved in `resources/rtl_units/fetch_unit.md`, Invariants (The maintained quantity); it is what makes the precompute exact rather than approximate, and therefore not a divergence |
| Implemented as FOUR THRESHOLDS, not an adder | expanding the gate over the three delta terms leaves only `tge[i] = (T >= IB_DEPTH − 1 + i)` for i in 0..3. Each is a function of `occ_q[w]` and the three in-flight bits alone -- six inputs at the default depth, **ONE lookup off flops** -- because the packed invariant turns `T >= m` into `size >= m − n` with `n = dq + pend + fd`, i.e. one occupancy bit selected by how many in-flight slots are set. A negative index is the tautology `size >= 0` and an index past the depth is impossible, so both ends are constants and no degenerate depth needs a forced answer |
| The final lookup is ONE LEVEL BEHIND THE PICK | the fetch term depends on this cycle's own pick, so both answers are formed in PARALLEL with it -- `blk_fetch[w]` assuming w is picked, `blk_nofetch[w]` assuming it is not -- and `elig_d` is one six-input lookup over `act_d`, `rdr_oh_q[w]`, the two blocked answers, `hold` and `sel_oh[w]` |
| NOTHING is applied live | the pick reads `elig_q` and its registered partials alone. A redirect or a retirement standing on this cycle reaches eligibility only through `elig_d`, i.e. from the NEXT cycle, so there is no live kill mask, no merged `kill_oh_q` vector and no transient compare of any kind on the pick's path. §4.2 point 4 and §6.5 are met at the level that matters -- no word of a redirected or retiring warp is ever ENROLLED -- rather than by masking the scan: the one fetch such a warp can still win is doomed at its arrival (THE DOOMED WORD row). The unit takes the transients as `rdr_valid_q` / `rdr_oh_q` / `rdr_tgt_q` / `deact_oh_q`, each a bare registered one-hot from the cluster boundary |
| The pick is a POINTER-PRIORITY PLANE whose reduction is REGISTERED: the winner in ONE lookup | the scan order is the relation `prio_d[w][v]` = "v precedes w in the NEXT cycle's scan order" = `pos(v) < pos(w)` with `pos(x) = (x − rr_d) mod NUM_WARPS`, formed from `rr_d` because the pointer's next value is known a cycle ahead (it advances unconditionally). The scan is "eligible, and no eligible warp precedes me", and **the whole of the right-hand reduction is evaluated a cycle early**: `elig_d` and `prio_d` are both available then, so the AND-OR is committed as `pblk_q[w]` -- `PGRPS` = ⌈NUM_WARPS/3⌉ partials per warp, each one adaptive lookup over three (eligible, precedes) pairs. What is left at the pick is `sel_oh[w] = elig_q[w] & ~\|pblk_q[w]`: **ONE lookup from flops, no encoder, no rotation, no second-chance select**, and with the two-level address mux behind it **the image's address is reached in THREE levels**. There is no `prio_q` plane register any more -- the partials replace it. The result is one-hot or all-zero because the relation is a strict total order, and it is already in warp order for the address mux. `sel_warp` encodes it to binary for the fetch register's sideband only; it feeds a flop and nothing on the address path. The pointer is the common `rr_ptr` instance `u_rr` (`rr_q` its output, read only by the bound SVA) and advances **every cycle regardless** -- fetch, skip and hold alike |
| All-flop address candidates | `nxt_q[w]` is a plain flop, so the mux behind `sel_oh` selects between registers and nothing else. Its shape is PINNED to two levels: three (select, candidate) pairs per first-level lookup -- six inputs -- and one OR of `(* keep *)`-ed group partials behind them, because left alone synthesis emits the eight-way OR as a chain. **Three levels flop → image address** (one for the pick, two for the mux). The mux's output is 32 bits wide and both consumers take it: `im_raddr` is the word-index slice `addr_sel[AW+1:2]`, and `fd_pc_q` takes the whole thing, so the PC file needs no read port |
| The fetch loop: SEQUENTIAL PREFETCH WITH SQUASH | `nxt_q[w]`'s writers, in priority order, are launch (§6.2 step 4) > redirect (§4.2 point 3) > taken arrival > sequential increment. The first three are EARLY -- every term in them is a flop or one lookup off one -- so they are **pre-merged into one value and one "any of them fired" bit in parallel with the pick**, and the pick chooses between that and this warp's own `+4` in a single four-input lookup per bit. The register is always enabled and the retain case rides as DATA (`early_val` defaults to `nxt_q[gw]`), so the pick reaches a LUT input and never a clock-enable net; the sequential term is `sel_oh[gw] && !hold` rather than `fetch_go`, keeping the wide reduction and its fan-out off this warp's write. The increment is taken off the warp's OWN flop, so it is a per-warp adder in parallel with the pick and not a rank behind it |
| The arrival rank, and the one thing decoded at the image's edge | the word standing on `im_rdata_q` is captured RAW -- `arr_word_q`, `arr_pc_q`, `arr_oh_q`, `arr_valid_q`, zero levels, and **nothing else reads `im_rdata_q`** -- except §4.2's DIRECTION BIT, `arr_taken_raw_q`, decoded in two levels at the word's own edge because it is the term the squash, the hold, `fd_live`, `im_ren` and the eligibility precompute all stand behind. The target is NOT: the immediates and their adders are wide and reach only `nxt_q` and `arr_next_pc`, both flop-to-flop, so they run the next cycle where the whole word is available. A word's arrival is captured ONCE -- `fd_new_q <= !hold`, and `arr_valid_q` takes `fd_live & fd_new_q` -- so a word held under backpressure does not write the address file twice and revert a sequential increment issued behind it |
| The two squashes | arm 4 is a guess, and two cycles of fetch can use it before the correction lands. `spec_q` marks a fetch issued while its own warp's word was ARRIVING (no warp compare is needed: it is formed as `sel_oh & fd_oh_q`, and `arr_oh_q` is that same `fd_oh_q`); `spec2_q` marks a fetch issued in the cycle a taken arrival was being RESOLVED for the same warp, which read the stale `nxt_q`. `doomed_spec = (spec_q & arr_taken) \| spec2_q`, and a doomed word is treated as absent by every consumer exactly as a redirect-doomed one is. Single-warp cost: a taken word arriving at A whose warp is re-picked at A and A+1 produces two dead words and fetches its target at A+2; with other warps filling those slots there are none. A REDIRECT needs no second doom -- the warp is killed for the cycle the target is written, so the next fetch of it reads the target |
| The doomed word, and `fd_live` | because the transients are NOT in the pick, a warp whose redirect or retirement stands has TWO dead words to retire: the one already in the fetch register, and the one that cycle's unmasked pick may still have fetched from the stale address. Both are covered by widening each transient to a **two-cycle doom window** -- `kill_win_oh = rdr_oh_q \| rdr_oh_q2 \| deact_oh_q \| deact_oh_q2` (`*_q2` being the same one-hot one cycle later), `doomed_rdr = \|(fd_oh_q & kill_win_oh)`. The second cycle catches exactly the fetch issued during the first and nothing else: on that cycle the register holds either the word fetched while the live transient stood, or a word HELD from it -- and a held word cannot be that warp's, because a doomed word is never held (the hold is guarded by `fd_live`). The register's Q does not change mid-cycle; instead `fd_live` -- `fd_valid_q` with BOTH dooms masked -- is exported COMBINATIONAL as "there is a word here worth taking", and decode gates its rank load on it. Masking at the consumer is the synthesis-faithful encoding of "the committed slot is treated as cleared"; a producer that cleared the register itself would be describing a latch |
| Backpressure hold, and its guard | `hold = busy_q && fd_live`: no fetch, the sideband flops retain, `skip_backpressure` pulses, and `rr_q` STILL advances. The guard is load-bearing -- an EMPTY or doomed register is refilled even while `busy_q` stands, and missing it costs a fetch slot on every bubble |
| `im_ren = !hold`, NOT `fetch_go` | the read enable reaches the image's own address register and shares the address's four-level budget, so the pick's "did anything win" reduction is kept out of it. A read accepted with nothing picked lands a word `fd_valid_q` marks absent, and every consumer of a word is qualified by `fd_valid_q` or `fd_live` -- the arrival rank through `arr_valid_q`, decode through `fd_live`. The word it overwrites is never one anyone still wants: on an unheld cycle the standing word was either taken by decode or doomed. Pin-visible, no cycle effect at any face |
| Shadow clear out (REGISTERED forward, §4.3) | `rdz_clear` **is `rdr_oh_q`**, and it carries that input's rank. §4.2 point 3 ends the fetch stage's redirect apply with "and the `branch_in_flight` bit is cleared", so fetch remains the architectural applier of the redirect; because the redirect reaches this unit through the front end's boundary register, the scheduler sees the shadow clear one cycle after the ALU resolves -- conservative, and `sm_outer_cluster` defers the other clears that can accompany a redirecting resolve onto it |
| Observability out (no consumer) | `skip_backpressure` and `skip_all_full`, §4.2's two skip events, mutually exclusive by construction; `active_q`, this unit's residency copy; `all_inactive`, the §6.5 termination condition the control plane will publish as `STATUS.DONE` (committed state -- true the cycle AFTER the last retirement commits); and `arr_taken` / `arr_next_pc`, the ARRIVAL RANK's verdict on the word that stood in the fetch register LAST cycle -- the static prediction that writes the address file -- **qualified by the arrival's own valid**, so behind anything that was not live and new they are inert. `arr_taken_raw_q` duplicates the same map one cycle earlier on the same bits, and the bound checker pins the two against each other outright |
| Address-file writers, in priority order | launch (§6.2 step 4) > redirect (§4.2 point 3) > taken arrival > sequential increment. The arrival is tied to the WORD, not to the fetch decision, and is gated on neither the hold nor `fetch_go`; the redirect beats it by construction, since the word a redirect retires must not write the PC it predicted |
| Predecode / prediction (§4.2) | a DELIBERATE duplicate of the two lines `decode_unit` spends on the same question, run in the arrival rank off `arr_word_q` + `arr_pc_q` (and, for the direction bit alone, off `im_rdata_q` one cycle earlier). Backward legal conditional branch taken (the B-immediate's sign IS instruction bit 31, so no adder decides direction), JAL taken, JALR fall-through, everything else -- `SETRPC`, `JOIN`, illegal words -- fall-through. **Legality-qualified exactly as decode is**: a reserved BRANCH `funct3` is `INVALID`, not a branch, so it predicts not-taken however its sign bit reads. `arr_taken` is exported so a TB can prove the two predecodes agree on every word fetched |
| Residency, and why it is duplicated | reset ALL-INACTIVE per §6.6, so a launch pulse is required before anything fetches. `warp_scheduler` keeps a second copy reset ALL-ACTIVE as a launch stand-in; both are driven by the identical registered retirement pulse and agree from the launch pulse onward. The duplication exists so that owning the address file does not require re-plumbing the scheduler, and it collapses when the control plane lands. The two copies apply the LAUNCH differently (set here, replace there) -- invisible only because §6.2's launch is a whole-kernel operation from machine idle |
| NOT frozen by the writeback stall | §4.2 says so outright and the timing model runs `fetch_->evaluate()`/`commit()` unconditionally, so there is no `wb_stall_q` input and adding one would be a divergence -- a frozen front end would drop the redirect apply of a branch resolving into a stalled cycle. The §4.7 stall reaches this unit only indirectly, as decode backpressure once the buffers back up |
| Speculation never faults | a wrong-path or past-the-end PC is ordinary speculation (§4.2, §4.8.4): no fault port, no range check. `instr_mem` takes the low word-index bits, so a past-the-end PC ALIASES within the image; an illegal word reaching the committed path panics at ISSUE as cause `0x2` |
| Storage | fabric only: `nxt_q` (`NUM_WARPS × 32` = 256), the pick's registered partials `pblk_q` (`NUM_WARPS × PGRPS` = 24), `elig_q` (8), the residency bits (8), `rr_q` (3, inside `u_rr`), the two one-cycle-later transient copies `rdr_oh_q2` / `deact_oh_q2` that widen the doom window (16), the arrival rank (`arr_word_q` 32 + `arr_pc_q` 32 + `arr_oh_q` 8 + `arr_valid_q` + `arr_taken_raw_q` + `fd_new_q` = 75), the two squash marks (2) and the sideband flops including the one-hot `fd_oh_q` (44) -- **436 flops exactly** at the default geometry, because the unit holds no instruction word. 0 M10K / 0 MLAB / 0 DSP |
| The schedule the timing model shares (`FetchStage`) | **D1** the redirect and the retirement are registered once at the front-end boundary, so the flush, the address write, the doomed word and `rdz_clear` all land one cycle after the ALU asserts (+1 cycle of mispredict refill; the sim's `redirect_q_` / `deact_q_` and their two-cycle doom windows). **D3** sequential prefetch replaces the same-cycle next-PC bypass: a same-warp re-pick while its own word is arriving fetches `pc + 4` and is squashed if that word predicts taken, so the target is fetchable two cycles after the arrival (the sim's arrival rank `arr_` and its `spec_` / `spec2_` squash marks). **D5** `im_ren = !hold` -- the image is read on every non-held cycle and a word landing with nothing picked is marked absent; pin-visible, no cycle effect at any face. **D1-ext** the pick reads registered partials, so a warp is NOT masked in the cycle its own registered transient stands: it may win that slot once and the word is doomed (the sim's scan reads committed eligibility the same way). **D6** the word standing in the fetch register when the registered retirement stands is doomed rather than enrolled on both machines (everything after the retiring `ECALL` is dead code, §6.5). §4.2 describes the registered redirect and the prefetch-with-squash image read |

- **Ladder: L0 + SMOKE + L1 + SVA, with L2 owed and L3 PARKED.** The exploration window is
  OPEN (`UNTESTED.md`), but unusually for a unit in one, the authoring rungs are discharged:
  `tb/fetch_unit/` (smoke, both X modes), `tb/fetch_unit_l1/` (the authored directed suite at
  three buffer depths × both X modes) with `formal/fetch_unit_sva.sv` bound in -- authored at
  bring-up by plan decision, because the fetch stage's contract is spec-level rather than
  structure-coupled, and re-pinned rather than re-derived as the shape changed.
  **L2 workload trace replay is owed and is blocked on a capture that does not exist** (the
  sim-side boundary traces are tensor, issue, copy and memory). **L3 is PARKED**:
  `tb/lockstep/lockstep_fetch_unit.cpp` is still BUILT but its ctest is DISABLED: it was parked
  while the two sides closed the fetch loop differently, and now that `FetchStage` guesses `pc + 4`
  and corrects at its arrival rank exactly as this unit does, re-deriving the comparison against the
  realigned model and un-parking the ctest is the owed step; its two mutation ctests pass VACUOUSLY
  while it stays parked (the comparison is not run, so a mutant cannot be told apart).
- **Fit: P46 CLOSED (2026-08-27) -- resources are rules and hold (0 M10K / 0 MLAB / 0 DSP for
  this entity), and the composed probe closes the 150 MHz leaf gate at +0.067 ns (100 °C) /
  +0.130 (m40c) with ZERO negative pairs of 5,000 at either corner.** This entity's own cost at
  the closed shape is **~750 ALM**. The campaign contract, the full round ledger and the census
  live in `resources/project_status.md`, the P46 row of `rtl/synth/probes/README.md` and
  `rtl/synth/probes/frontend_cluster/expected.json`; the plan is
  `project-plans/gamely-gating-gannet.md`. Three standing results are worth carrying out of the
  campaign rather than looking up.
  **(1)** The pick core is no longer this unit's binder: the rotate → `prio_lowest_oh` → unrotate
  idiom (~4.9 ns of the round-1 worst path, and still `warp_scheduler`'s) and the pointer-mask
  double encode that replaced it are both gone, and the registered plane with its registered
  partials answers the same §4.2 scan in ONE lookup. **(2)** The next-PC bypass is **physically
  dead at 150 MHz on this device** and its deletion was forced, not chosen: image read data →
  predecode → `+imm` → address mux → image address setup is an M10K-to-M10K path whose arithmetic
  alone exceeds the period, so no cycle-exact answer exists at this frequency -- sequential
  prefetch with squash is what replaced it. **(3)** What the unit spends its budget on is stated in
  `resources/rtl_units/fetch_unit.md`, Why this shape, and measured: an image-launched capture must land within two lookup levels, and the
  address must be reached from flops in no more than four (this shape reaches it in three).
  **The exploration window stays OPEN** for the ladder rungs still owed above (the L2 capture, the
  parked L3); the fit half of the settle rule and the sim realignment are both discharged.

### `core/frontend_cluster.sv`

The composition: `fetch_unit` + `instr_mem` + `decode_cluster`, **plus ONE registered stage of its
own at the boundary** -- the only node in the front end that is not wires. Given a preloaded image
and a launch pulse it presents the two-deep decoded head face §4.3's scheduler consumes with nothing
upstream of it. Sim mirror: `FetchStage` + `DecodeStage` + the per-warp `InstructionBuffer`s, with
`InstructionMemory` behind them.

**The transient boundary register** is what the node adds. The redirect (`rdr_*`, the ALU's EX3
transient) and the retirement pulse (`deact_*`) are registered here, as one-hots, before anything in
the front end reads them: `rdr_valid_q` / `rdr_oh_q` / `rdr_tgt_q` and `deact_oh_q`. **No merged
kill vector is formed** -- the fetch scan applies nothing live at all, so there is nothing to merge;
each one-hot reaches its consumers bare. Every consumer downstream -- the address write, the doomed
word, the buffer flush, the staged drops, the residency clear -- reads a flop.
The price is stated plainly: **the front end applies a redirect one cycle after the ALU asserts it**,
and because the pick is committed a further cycle ahead of that, the redirected (or retiring) warp
may be fetched once more from its stale address; every such word is doomed at its arrival -- the
fetch unit widens each transient to a two-cycle doom window for exactly that reason -- so none is
ever enrolled. `rdz_clear` acquires the same
registered timing, which keeps the warp out of issue for one extra cycle and nothing else. The
timing model registers the redirect and the retirement at the same boundary (`FetchStage`'s
`redirect_q_` / `deact_q_`) and applies them a cycle after the resolve; the register is here so that
no combinational redirect cone reaches the instruction image's
address. **It must remain the only registered slot on the redirect path**: a producer that registered
its own redirect ahead of this node would put two cycles on it.

| Contract point | Value |
|---|---|
| Launch in (REGISTERED forward, §6.2 step 4) | `lch_valid` / `lch_pc` / `lch_warps` -- the ONE piece of the host interface the front end implements, because `fetch_unit` owns the address file and cannot be exercised without it. `all_inactive` goes back out for the §6.5 `STATUS.DONE` the control plane will publish. Argument preload (§6.3) and `CTRL.RESET` (§6.6) are the control plane's |
| Pending source in (REGISTERED forward, §8) | `pending_q`, `cmt_*` and `set_prev_*_q`, wires through `decode_cluster`. `pending_q` reaches `instr_buffer`'s §8 pre-read rank alone; the two narrow ports reach both decode-half members. All three are `issue_cluster` exports, so this node's head face and this group cross the same cluster boundary in opposite directions |
| Image load in (REGISTERED forward, §4.1) | `im_we` / `im_waddr` / `im_wdata`, `instr_mem`'s second port. The §6.7 DMA engine's eventual shape (sequential word writes from address 0), harness-driven today; accepted unconditionally, no backpressure |
| Head face out + `hd_pop` back | `decode_cluster`'s outputs unchanged, pin-for-pin `issue_cluster`'s head inputs including the warp-major flattening, so the two clusters compose by name with no adaptation. `hd0_pend_q`/`hd1_pend_q` ride with the entries. This join is what the node exists to make available. `hd_pop` reaches `fetch_unit` as well as the buffers -- it is the `−pop` term of the fetch gate's maintained quantity -- as the same bare wire. Two more pins leave the node for observability rather than for a consumer: `ib_full_q`, the committed per-warp buffer fullness decode consumes INTERNALLY, and `active_q`, `fetch_unit`'s residency copy |
| Redirect in / shadow clear out | `rdr_*` and `deact_*` arrive COMBINATIONAL and are registered at the boundary above; `rdr_oh_q` then fans to its consumers as flops -- the address write and the doom window in `fetch_unit`, the buffer flush and the two staged drops in `decode_cluster`. `rdz_clear` is `fetch_unit`'s answer (`= rdr_oh_q`) and `issue_cluster`'s matching PROVISIONAL input, now REGISTERED |
| The wires between the halves | the fetch scan's eligibility is a registered precompute of §4.2's gate maintained from the decode side's COMMITTED state -- the buffer's `occ_q`, and decode's `dq_oh_q` / `pend_oh_q`, each all-zero when its slot is empty -- plus `hd_pop`. Going the other way, `fd_live` (the fetch register's valid with the redirect-doomed and squashed words masked) gates decode's rank load, so a dead word never enters decode |
| The internal fetch→decode face is EXPORTED, and it is not a cluster edge | `fd_*` and `busy_q` are wired member-to-member; they leave the node only so a TB can watch the boundary the ladder is built around. `fd_instr_q` IS `instr_mem`'s `rdata_q`, so the instruction is never stored twice. `arr_taken` / `arr_next_pc` -- the arrival rank's verdict, one cycle behind the word it describes -- and the two skip pulses are exported on the same footing |
| The buffer depth is shared STRUCTURALLY | `IB_DEPTH` is forwarded to both `fetch_unit` and `decode_cluster` from one parameter, and the `occ_q` wire between them is declared from the same one. The §4.2 gate indexes a bit of the buffer's own occupancy vector, so the depths agreeing is a correctness requirement -- this makes it impossible to override one without the other |
| Decode backpressure is UNREACHABLE in this composition | the fetch gate reserves a buffer slot for every in-flight STAGE -- decode's rank and its pending slot alike -- so the pending slot never fills and `busy_q` never asserts here. The §4.2 hold is therefore presentable only at the `fetch_unit` top, where `busy_q` is a driven pin -- which is why the front end carries TWO smoke TBs |
| Not composed (TB-driven at the edge) | `hd_pop` and `rdr_*` on the backward side; `deact_*` (REGISTERED **forward**, §6.5 -- `opcol`'s retirement pulse) and the launch and image-load ports on the forward side. **That follow-on has landed: `core/sm_outer_cluster.sv` composes this node with `issue_cluster`, `reconv_stack` and the two remaining GPRF-writing units, closing the machine's outer loop** |
| Storage | **7 M10K / 0 MLAB / 0 DSP, FIT-CONFIRMED (P46, exact in every round through the closing round 6)** -- every block of it `instr_mem`'s image; decode, the buffers and the address file are all flops, as the `mlab == 0` result confirms. The boundary register adds 49 flops (`rdr_valid_q` 1 + `rdr_oh_q` 8 + `rdr_tgt_q` 32 + `deact_oh_q` 8) and no storage |

- **Ladder: L0 + SMOKE, with the members carrying the authored rungs.** `tb/frontend_cluster/` in
  both X modes composes the node; the directed L1 suite and the SVA pair live at the `fetch_unit`
  top (see its Ladder bullet), which is also the only top where the §4.2 backpressure hold is
  presentable -- see the unreachability row above. **Owed:** L2 replay at the node's boundaries,
  and a cluster-scope lockstep against `FetchStage` + `DecodeStage` + `InstructionBuffer` together;
  the unit-scope fetch lockstep is parked (ctest DISABLED, still built) pending its re-derivation
  against the realigned `FetchStage`.
- **Fit: P46 CLOSED 2026-08-27 -- storage is a rule and holds, and the 150 MHz leaf gate is MET.**
  This node is the campaign's DUT (`rtl/synth/probes/frontend_cluster/`, job
  `rtl-frontend-cluster`), gated at 150 MHz leaf posture, standard effort, `--parallel=1`, with
  **7 M10K / 0 MLAB / 0 DSP exact** as a rule rather than a measurement: nothing in the node but
  the image may infer memory, and the address file, the priority plane and its partials, the
  decode rank, the pending slot, the pre-read half-bits and the buffers' entry array are all fabric
  by construction. The closing round measures **+0.067 ns (100 °C) / +0.130 (m40c), zero negative
  pairs of 5,000 at either corner, fitter Successful, 3,808 ALM / 6,696 regs whole probe** (DUT
  ≈ 3,050: `instr_buffer` ≈ 2,100, `fetch_unit` ≈ 750, `decode_unit` ≈ 215, `instr_mem` 0) --
  from **−3.668 / −3.482** at 3,313 ALM / 6,200 regs for the same tree the same day. The walk:
  the v3 shape as one structural change (fetch v3 ∥ the decode rank ∥ this boundary register)
  −0.504 / −0.431, then single levers, then the four adopted ones together at −0.092 / −0.067,
  then the registered pick partials to closure. The plan is
  `project-plans/gamely-gating-gannet.md`; the full round ledger, the census at the closed shape,
  the per-entity decomposition and the divergence ledger live in `resources/project_status.md`,
  the P46 row of `rtl/synth/probes/README.md` and the probe's own `expected.json`. **The
  exploration window stays OPEN** for the ladder rungs above and
  the `SYNTH-PENDING` re-fits the reshaped faces owe (P45 on the new decode shape; P48 / the
  whole SM on the changed `sm_outer_cluster`); the sim realignment is discharged.

### `core/sm_outer_cluster.sv`

The SM's **outer loop** composed as one node: `frontend_cluster` + `issue_cluster` +
`reconv_stack` + `multiply_unit` + `sfu_unit`. Given a preloaded image and a launch pulse, a real
RV32 program runs fetch → decode → issue → operand collect → execute → writeback →
redirect/retire → fetch with **no model of any stage in the path** -- the PC file, the instruction
buffers, the scheduler, the scoreboard, the register file, the arbiter, the divergence stack and
four execution units are all the real ones. This is the composition `frontend_cluster`'s "not
composed" row named as the follow-on effort. Sim mirror: `FetchStage` + `DecodeStage` +
`InstructionBuffer` + `IssueStage` + `Scoreboard` + `OperandCollector` + `RegisterFile` +
`WritebackArbiter` + the four unit models, with `FunctionalModel`'s §2.6 divergence state beside
them.

Three contracts become **mechanical** here that were TB obligations in the member compositions:
the §4.2 two-deep head-face advance ("hd1 of a popping cycle is hd0 of the next") is now
`instr_buffer`'s shift structure rather than a TB's construction; the §4.2 redirect closes through
the real address file, buffer flush and staged-entry drops, with `fetch_unit`'s `rdz_clear` answer
reaching the scheduler's shadow tracker one cycle later -- `frontend_cluster` registers the redirect
at its boundary, and the deferral below is what keeps the shadow from falling ahead of the flush; and §4.7's ≤1-due arbiter contract is
finally checkable against **three real fixed clients** (ALU, MULTIPLY, SFU) rather than two
TB-driven ones. The per-warp active mask the scheduler stamps on each issued bundle is §2.6's mask
and not a constant.

**The node's only logic is the redirect merge and the shadow-clear deferral that follows from it.**
Everything else is a wire.

**The freeze replica bank passes through whole.** The bank crosses this node untouched; the three
consumers that live here (`reconv_stack`, the multiply unit, the SFU, the last two with their skid
slices) read their fields of `dispatch_pkg::wb_stall_bank_t` through this node's `stall_bank` view.
`STALL_REPL` defaults to `dispatch_pkg::WB_STALL_OUTER_FLOOR` (**25**), the guard's floor, or is the
collapsed **1**.
`was_frozen_q` — the arbiter's second rank — is the dedup key `alu_unit` (inside `issue_cluster`) and
`reconv_stack` MUST share, since the two units resolve the same JOIN and a once-per-presentation side
effect has to fire on the first cycle of a hold in both.

| Contract point | Value |
|---|---|
| THE GLUE: §4.2's single redirect channel | Two producers meet here for the first time -- `issue_cluster`'s `rdr_*` (`alu_unit`'s EX3 transient: a mispredict, a jump, or a `JOIN_SWITCH`) and `reconv_stack`'s `rdr_*` (the deep-drain redirect a walk owes from the final pop of a ≥ 2-entry merge ending at a live parked group, presented from the stack's registered slot the cycle after that pop). They merge as a **plain OR** because they are disjoint by construction, and the construction is the stack's own registered redirect slot: `rdr_busy` is wired to the ALU's `rdr_valid`, so a slot holding a walk's redirect does not present while that stands (`rc_hold` spanning every pending cycle), and the slots present one warp at a time. The merge is written as a priority select whose priority arm can never actually arbitrate -- the ALU is named first because it is the side with no deferral mechanism. Both claimants' valids (`rdr_alu_valid` / `rdr_walk_valid`) leave the node so the invariant is assertable |
| The shadow clear FOLLOWS the registered redirect | `frontend_cluster` registers the redirect once at its boundary, so the buffer flush and `rdz_clear` land one cycle after the resolve. Every OTHER clear of the branch shadow that can accompany a redirecting resolve -- the stack's `rc_clear` on the completing pop of a walk that ends in a switch, and the ALU's own drain-pop clear when its counter finishes on the same cycle -- must therefore be deferred onto that registered clear, or the scheduler would see the shadow fall a cycle before the buffer is flushed and issue one wrong-path instruction from the stale head. The glue is two lines: `rdr_now_oh` is the resolving warp's one-hot, `rc_hold_eff = rc_hold \| rdr_now_oh` vetoes the ALU-side clears for the redirect's own cycle and `rc_clear_eff = rc_clear & ~rdr_now_oh` masks the stack's, and `rdz_clear` -- which stands the next cycle, when the veto is gone -- is the clear that lands. A NON-redirecting resolve is untouched: its clear lands in its own cycle exactly as before |
| Launch fan-out (§6.2 step 4) | One `lch_valid`/`lch_pc`/`lch_warps` pulse, THREE consumers: `fetch_unit`'s PC file and residency, `warp_scheduler`'s residency plane, and `reconv_stack`'s per-warp mask/arm/stack reset. A PARTIAL launch is what makes the fan-out load-bearing -- an unlaunched warp must be absent from both the fetch scan and §4.9's barrier-release target, and one pulse to three consumers is what makes those answers agree. Note the two residency copies apply the pulse differently (set vs. replace); see `resources/rtl_units/fetch_unit.md`, Why this shape |
| Internal edges | head face (`hd0/hd1_valid_q` + entries + `hd0/hd1_pend_q` + `ib_full_q`) → issue, `hd_pop` back; the §8 pending source (`pending_q`, `cmt_*`, `set_prev_*_q`) → the front end, which is where the §4.3 RAW/WAW read CLOSES: the buffers maintain the pending bits that ride with each entry, and this node is the only place the loop's two directions meet. Every wire of it is a flop output, so there is no cycle in the logic; `rdz_clear` → issue's shadow tracker; `reconv_stack`'s `mask_q` → the scheduler; issue's `ar_*` arm face → the stack; issue's `dv_push*` → the stack; the stack's `jn_*` answer → `alu_unit`; `rc_hold`/`rc_clear` → the scheduler's shadow clear, through the `rc_hold_eff` / `rc_clear_eff` deferral above; the dispatch face + `wb_stall_q[5]` + `was_frozen_q` → the stack's shadow pipe; `wb_stall_q[6]`/`[7]` → the multiply and SFU ranks; the two units' `fx_*` faces → `issue_cluster`'s `mul_*`/`sfu_*` passthroughs; `deact_*` → BOTH residency copies; the dispatch face → `multiply_unit` and `sfu_unit` (§4.5 self-select), their `fx_*` → the arbiter's `FIXED_MUL` / `FIXED_SFU` slices |
| The fixed client array is FULL | `issue_cluster`'s two UNUSED fixed writeback clients are `multiply_unit`'s and `sfu_unit`'s, and each is wired here as the ONE face its unit presents — `fx_*`, that unit's own select over its result rank and the skid rank behind it — so nothing drives them from outside. The §4.3 bitmap discipline they owed a driver -- present only at the slot the issue that produced the result reserved -- is enforced by the real units against the real bitmap |
| The execution-unit shapes are NOT parameters | `multiply_unit`'s and `sfu_unit`'s `NUM_LANES` are left at their own defaults rather than forwarded. Each sets its unit's §4.7 offset (the group drain is `LANES / NUM_LANES`), and those offsets are PINNED CONSTANTS in `issue_pkg` (`WB_OFF_MULTIPLY` 15, `WB_OFF_SFU` 28) that the binding bitmap reserves against, so a parameter here could move a unit's real completion off its reserved slot -- a silent writeback collision rather than an elaboration error |
| Not composed (TB-driven at the edge) | LDST, SMEM, TENSOR, COPY. Their dispatch-side consumption is the exported broadcast dispatch face; their backward faces are pin-for-pin exports -- the four occupancy pin pairs + `par_conflict`, the four scoreboard completion faces, the arbiter's gather and SMEM clients, and the TMEMRD row face (`tm_req`/`tm_req_row` out, `tm_row` in). The panic controller (D5) is absent, so `panic_issue_inhibit`/`fl_flush` and the two panic REPORT faces (`pf_*` from issue, `pn_*` from the stack) are PROVISIONAL. The host control plane is absent, so its three load/launch faces -- the §4.1 image port, the §6.3 argument preload and the §2.3.3 SFU table image -- are harness-driven |
| Observability out | the members' own exports carried through: the whole issue-stage plane (`is_*`, `diag_q`, `tmrow_q`, `cps_valid_q`, the SHLD deadline pair, `logical_cycle_q`, the per-warp scoreboard set face and all four committed planes), the arbiter's grants and `cmt_*`, the whole `wb_stall_q` bank and `was_frozen_q`, the packed `fx_valid` vector of the units' selected faces, the front end's `fd_*`/`busy_q`/`arr_taken`/`arr_next_pc`/skip pulses/`ib_full_q`/`rdz_clear`, `active_q`/`all_inactive`, and the §2.6 plane (`mask_q`, `rc_hold`, `rc_clear`, `jn_valid`, `dv_push`). The head face's VALID vectors and `hd_pop` leave the node too -- internal edges exported so a TB can watch the join; the 880-bit entry payloads do not |
| Storage | the members': **96 M10K** (`gprf_file`'s 64 bank replicas + `instr_mem`'s image, 32 blocks at the default 8192 words by the width-slicing rule — an estimate; it was 7 fit-confirmed blocks at 2048 words) plus the SFU's table/descriptor image, `reconv_stack`'s **56 MLABs**, and the multiply/SFU DSP paths. No block of it this node's |

- **Ladder: L0 + CLOSED-LOOP SMOKE.** `tb/sm_outer_cluster/` in both X modes, 13 scenarios /
  152 assertions: an ADDI/ADD chain to retirement, taken and not-taken branches through the real
  PC file, MULTIPLY / DIVIDE / TLOOKUP through their real units, the three §6.4 identity CSRs, a
  **three-level ragged divergence** whose stack reaches a spent run of two ending in a switch (the
  one shape whose final pop redirects from the stack itself), the redirect-channel collision arm,
  §4.9's barrier at full and partial residency, eight interleaved warps, and a writeback-stall
  storm. Architectural results are read back through the DISPATCH FACE -- a probe `ADD x0, rs1,
  rs2` whose `dp_op_a_q`/`dp_op_b_q` are `gprf_file`'s read-data registers -- and the per-warp
  sequence of dispatched PCs is an exact execution trace, because the §4.3 branch shadow makes it
  impossible for a wrong-path instruction to reach dispatch. **Owed:** the full ladder at the
  node's boundaries once the members settle (directed L1 + SVA, L2 replay, L3 lockstep).
- **Fit: P48 HARVESTED 2026-08-24 -- THE WHOLE SM FITS THE LARGEST CYCLONE V.** The probe
  (`rtl/synth/probes/submit_sm_top.sh`, job `rtl-sm-top-a9`) fits `sm_top` itself -- no probe
  top, every port but `clk` virtual, the file set read from `rtl/sm_top.f` at project time -- on
  the E-series A9 `5CEBA9F31C7` (113,560 ALM / 342 DSP / 1,220 M10K, speed grade 7 at the C7
  85 C slow corner), because the A6 target cannot hold the composition before area optimization.
  **Fitter Successful at 71,504 ALM (63%) / 105,301 regs / 267 M10K / 220 MLAB / 270 DSP**;
  round 1 placed but failed ROUTING on one hot-spot until the writeback stall (21K fan-out) and
  `rst_n` were promoted to global networks (physical-only QSF divergence, recorded in the probe's
  setup.tcl). The composed storage sums are CLEAN (m10k one below the members' 268 -- two
  `tensor_cmd_fe` command-FIFO blocks synthesized away in context; mlab 220 exact); the DSP
  count is NOT the members' 126 -- the array's 3-per-block packing is pressure-dependent and
  does not happen at 79% of the A9. Timing is deep red as one architectural family (worst
  -13.2 ns at round 3, -17.6 with a redundant second global hop; the exec-completion -> stall ->
  `reconv_stack` -> §4.2 redirect -> fetch pick -> `im_raddr` single-cycle cone).
  **Those rounds measure a netlist that no longer exists at either end of that cone.** The design
  now registers the stall into the `wb_stall_q` replica bank, which takes the stall head out of it
  and leaves a global on `rst_n` alone in the probe's `setup.tcl`; and `frontend_cluster` registers
  the redirect at its own boundary, which cuts the tail -- no combinational path runs from the
  redirect merge to `im_raddr` any more, so what remains of the family is the merge into the
  boundary register on one side and the fetch pick out of it on the other. Every number above is
  owed a re-fit at the current shape.
  Numbers and the per-round story: `resources/project_status.md`
  § RTL Bring-Up Status and the P48 row of `rtl/synth/probes/README.md`.

### `core/sm_top.sv`

**The whole single-SM GPU as one hierarchy node**: `sm_outer_cluster` + the four dispatch shims
(`lsu_dispatch`, `smem_front`, `tensor_dispatch`, `copy_dispatch`) + `copy_mem_smem_cluster` +
`tensor_core_cluster`. Every architectural structure the spec defines now stands in one elaboration:
the PC file, the instruction image, the decode map, the scheduler, the scoreboard, the register
file, the writeback arbiter, the divergence stack, all six execution units, the L1 with its Avalon
master, the scratchpad, the copy engine, the tensor array and TMEM. Sim mirror: the whole of
`TimingModel`. The node is **wires only** apart from three folds, each a producer face reshaped
into the form its consumer's port declares.

| Contract point | Value |
|---|---|
| Dispatch (§4.4/§4.5's broadcast pull model) | `dp_valid_q`/`dp_bundle_q`/`dp_op_a_q`/`dp_op_b_q` fan to all four shims, each self-selecting on `dp_bundle_q.unit`; `tmrow_q` → `tensor_dispatch` and `cps_valid_q` → `copy_dispatch` UNDELAYED (each shim owns its own `pipe_delay` rank for the operand-collect delay, per its header), and `lch_valid` → `copy_dispatch`'s §2.7.1 shape-file clear. The shims' outputs land pin-for-pin: `op_*_q` → the memory cluster's LDST face, `disp_valid_q`/`disp_cmd_q` → the tensor cluster, `acc_*_q` → the copy engine's descriptor face |
| Shared-memory route (§2.4/§5.1/§5.7) | `smem_front` sits BETWEEN the two clusters: the memory cluster's `s_beat_*_q`/`s_meta_*_q` in, `s_entry_free_q` back, `fifo_push`/`fifo_entry` out to the scratchpad's SIMT queue, and the scratchpad's `sm_fifo_size_q` back as the gate's committed-occupancy input. `sm_fifo_full_q` has no consumer here -- the gate counts against the size, not the full flag |
| Writeback clients (§4.7) | the memory cluster's gather `wbr_*_q` ↔ the arbiter's `wbr_accept`, and the scratchpad's `sm_wb_*_q` ↔ the issue-side `swb_*` client + `swb_take`. Exported as `gwb_valid_q`/`gwb_accept` and `swb_valid_q`/`swb_take` so the two tier-1 invariants stay assertable |
| Completions (§4.6.1/§4.6.2/§5.2/§5.2.1, §8) | `comp_valid`/`comp_warp` (tensor, COMBINATIONAL, row 22) → `tcomp_*`; `cp_comp_*_q` (copy, REGISTERED, row 26) → `ccomp_*_q`; `eret_*_q` (the coalescer's entry-retire, row 29); `gxd_*_q` (the gather file's §5.2.1 x0 drop, REGISTERED, wires the whole way and folded nowhere — the release fold below cannot see it). `comp_op` has no scoreboard consumer and is an open pin under a `PINCONNECTEMPTY` waiver |
| §4.3 occupancy gates | `size_q`/`pushes_q` (tensor) → `ten_*`; `cp_fifo_size_q`/`cp_fifo_pushes_q`/`cp_fifo_full_q` → `cp_*`; `st_fifo_count_q`/`st_fifo_pushes_q` (LSU) → the LDST pair; `sm_fifo_size_q`/`sm_completions_q`/`sm_store_path_quiescent_q` (scratchpad) → the SMEM group. **Every width matches on both sides** at the defaults; the cross-package agreements the wiring assumes are pinned by seven elaboration guards (warp width across all five packages, resident-warp count, `DEST_W`, lane geometry, §5.7's queue depth vs. the issue-side cap, the TMEM row's width and index, the streamer's read-port geometry) |
| **FOLD 1 -- the §4.3/§7.1 parity pair** | `tensor_drain` publishes one valid + one parity bit, three cycles ahead of the accumulate read (§4.3's published lookahead, set by the scheduler's SELECT-rank gate); `warp_scheduler` reads a two-bit vector INDEXED BY THE CANDIDATE'S OWN resolved row parity (`par_conflict[v_par]`, `v_par` = the row's LSB). The fold is the one-hot decode: `par_conflict = {valid && parity, valid && !parity}` -- bit 1 = the ODD slice claimed, bit 0 = the EVEN. Both bits zero while the drain publishes nothing, which is the correct idle posture |
| **FOLD 2 -- the §5.2.1 gather release** | `scoreboard`'s `gdec_*` is COMBINATIONAL backward and `lsu_gather_file` publishes no release pin -- the grant IS the event -- so `gdec_valid = gwb_valid_q && gwb_accept`, `gdec_warp = wbr_warp_q`. **Known gap:** §5.2.1's `x0` DROP is the edge's second source (the sim decrements on both, `LoadGatherBufferFile::release_outstanding`) and the RTL gather file drops internally with nothing on the boundary, so an `x0`-destination global load with a live lane leaks one LSU-outstanding count. Flagged, not patched -- the fix is a drop pulse on `lsu_gather_file`'s face, which is that unit's change |
| **THE §4.9.1 GRID BARRIER** | Two new boundary pins and one internal reduction. `gbar_ready_q` (REGISTERED out) = `issue_cluster`'s `gbar_all_arrived_q` AND `gbar_drained`, the §6.5 drain predicate MINUS warp-inactivity: `lsu_idle && !lsu_busy_q && mem_transport_idle && smem_store_quiescent_q && !copy_busy_q && tensor_empty && !tmem_zero_busy_q` and the three `any_outstanding_*` bits clear. Every operand is this node's own internal status wire — the same one the matching output port exports — so a drain source added to §6.5's termination is added to the epoch boundary by the same edit. `all_inactive` is deliberately absent from the ready reduction: a parked warp is resident, and a fully retired SM joins through the retired arm instead. That conjunction is stated ONCE and has TWO consumers, each with its own output register: `gbar_ready_q`, and `gbar_drained_q`, which the sync node ANDs with `all_inactive` to form §4.9.1's retired drop-out (DONE, not bare residency — `all_inactive` rises at the ECALL's dispatch, before that SM's stores have landed). `gbar_release` (REGISTERED in) has TWO consumers off the SAME pin with no rank between them — the scheduler's plane clear and `copy_mem_smem_cluster`'s `flash_inv` down to `l1_tag_array`'s valid vector — which is §4.9.1's "the clear and the invalidate are the release event, not a follow-on sequence". The cycle argument: the invalidate commits at the edge ending the release cycle R, the earliest a released warp can be picked is R itself, and its load is four registered ranks from the tag lookup (issue → opcol → dispatch → AGEN → coalescer → L1), so validity is clear strictly before any post-release lookup. A freeze at R only DELAYS the plane clear (the scheduler holds the grant); the invalidate firing early costs misses and nothing else, because no warp can issue in the gap |
| **FOLD 3 -- the §6.5 drain predicates** | the three per-warp outstanding planes reduced to `any_outstanding_tensor` / `_copy` / `_lsu`, with the planes exported beside them: the folded bit says the machine is not quiet, the plane says which warp is holding it up |
| TMEMRD side file (§4.6/§7.1) | `alu_unit`'s `tm_req`/`tm_req_row` (COMBINATIONAL forward, EX0; the row is the issue-resolved effective row off `issue_cluster`'s `tmrow_q` rank, not the bundle's raw literal) → `tensor_core_cluster`'s `rd_valid_q`/`rd_row_q`; `rd_data_q` → **the composition-owned, freeze-gated return rank** → `tm_row`. `rd_stall` and `rd_data_valid_q` have no ALU-side pin and leave as observables. The rank closes the round-trip off-by-one the wiring review found: the port answers in **2** cycles ("grant at c0 → slice data at c1 → captured and presented at c2") while `alu_unit` consumes `tm_row` at **EX3**, three cycles after its EX0 query -- an isolated read survived on `rd_data_q`'s hold, but two TMEMRDs one cycle apart overwrote the older row before its capture. The rank sits on the RETURN side (delaying the grant would shift the read against §7.1's request-cycle-keyed drain-parity publication and void the no-collision guarantee) and advances under `!wb_stall` (both endpoints live in freeze-gated logical time; a free-running copy would advance past a row whose EX3 capture is frozen behind it). Gated: grant +2 (port) +1 (rank) = EX3 exactly, every pattern |
| Scratchpad streamer (§5.7, row 21(a)) | pin for pin: `smem_rd_en`/`smem_rd_addr` → `sm_strm_rd_en`/`sm_strm_rd_addr`, `sm_strm_rd_data_q` → `smem_rd_data_q`, `smem_owned_q` → `sm_strm_owned_q`, `smem_acquire` → `sm_strm_acquire`, `sm_strm_port_busy_q` → `smem_port_busy_q`. `smem_req` has no scratchpad-side port and is re-exported as an observable (the `tensor_smem_cluster` precedent) |
| **THE FREEZE BANK** | The freeze is REGISTERED: `wb_arbiter` lands the §4.7 equation in a bank of identical one-rank replicas (`wb_stall_repl_q` at this level), so the whole domain holds its state at the edge ending the cycle AFTER the collision and the lag is covered inside the fixed units by their skid ranks. The bank is what makes the wire routable at whole-SM scale -- a combinational cone cannot be register-duplicated, a registered one can. The top-level `STALL_REPL` is **51** = `25 + TENSOR_STALL_REPL` (13 scalar consumers, then the three wide units' `WB_SKID_REPL` = 4 skid-select replicas apiece at 13..24), and the tensor term is itself `DIM + 5 + TS_STALL_REPL` = **26** (16 array dot-product units, `tensor_cmd_fe`, `tensor_stage`'s `2*SLOTS + 1` = 5, `tensor_seq`, `tensor_drain`, `tensor_mem`'s 2). One replica per consumer, and one per clock-enable group of roughly 2K registers or fewer inside the tensor cluster, so no single flop drives more than the size class the fabric routes; every consumer takes exactly ONE replica (a second rank anywhere would lag two cycles and break the depth the skid is sized for). The scalar and skid fields are named in `dispatch_pkg::wb_stall_bank_t`, read here through the `stall_bank` view (this node's five: the LDST, TENSOR and COPY shims' gates, the copy engine's `cp_stall` and the TMEMRD return rank below), and `tensor_core_cluster`'s `stall` is a CONTIGUOUS SLICE from `dispatch_pkg::WB_STALL_W` (bits 25..50) -- the cluster holds more frozen registers than the rest of the SM together, so it takes one replica per sub-unit and one per array dot-product unit rather than one for the whole cluster, and `tensor_stage` splits its own share further, one per tile store (`tensor_core_cluster`'s FREEZE map holds that inner assignment and `tensor_stage`'s the map inside it). The single-bit `wb_stall_q` export is replica 0 -- `opcol`'s field -- so which one leaves the node is observability, not semantics. **`STALL_REPL == 1` is the other legal shape**, chosen by this parameter: one flop for the whole domain, carried by a dedicated high-fan-out distribution network instead of by replication. The `stall_bank` view replicates replica 0 into every field and the tensor slice becomes a fan-out of replica 0, so the map is written the one way and the collapse is a width choice made here; `wb_arbiter` keeps the stall EQUATION a named node in either shape, so a physical assignment can target the equation rather than its replicas. The asymmetry below is untouched by the choice |
| **THE FREEZE ASYMMETRY (load-bearing)** | The bank reaches EXACTLY TWO whole-unit freezes from this node: `tensor_core_cluster`'s `stall` and the copy engine's `cp_stall`. `lsu_cluster` HAS NO FREEZE PORT (its producer spaces presentations; a synthesized freeze would drop queue entries mid-walk); `smem_unit` is STRUCTURALLY EXEMPT (§4.7's exemption bullet -- it is a loser-holds client of the same arbiter, so freezing it would deadlock the stall it is party to). The three remaining shims take `wb_stall_q` as a once-per-presentation DEDUP gate, not a freeze -- `!wb_stall_q` selects the one cycle of a held presentation on which the one-cycle push fires, a derivation indifferent to the registration because the face's producer keys on the same net -- and `smem_front` has no such pin at all because its input is already deduplicated by `lsu_dispatch`. The gather file's §5.2.1 x0 DROP is deliberately outside the freeze on the same principle: neither `lsu_cluster` nor `scoreboard` takes the stall, and the drop fires on frozen cycles (unlike the release, which cannot -- an arbiter that preempts a due writeback grants nothing to the gather file). Making the fan-out uniform in either direction is a bug, not a cleanup |
| Harness port surface (the host control plane is still absent) | IN: `lch_valid`/`lch_pc`/`lch_warps` (§6.2), `im_we`/`im_waddr`/`im_wdata` (§4.1), `pl_we`/`pl_warp`/`pl_reg`/`pl_data` (§6.3), `tl_wen`/`tl_addr`/`tl_data` (§2.3.3), `zero_start` (§6.6's TMEM sweep -- carried rather than tied off, since its producer is the same absent control plane), `panic_issue_inhibit`/`fl_flush` (§4.8.1, PROVISIONAL, harness-tied low), `gbar_release` (§4.9.1 — driven by `soc_top`'s sync node, or by `SmTopHarness` playing the platform on a standalone SM), and the Avalon slave side. OUT: the Avalon-MM master (§5.6.1), `gbar_ready_q` (§4.9.1), the §6.5/§6.6 status group (`active_q`, `all_inactive`, `lsu_idle`, `mem_transport_idle`, `lsu_busy_q`, `smem_store_quiescent_q`, `copy_busy_q`, `tensor_empty`, `tmem_zero_busy_q`, the three `any_outstanding_*` bits + all four committed planes), the two panic REPORT faces (`pf_*`, `pn_*`), `gbar_drained_q` (§4.9.1's retired arm), and the observability group (the dispatch face, the head/pop/`ib_full_q` vectors, `diag_q`, `mask_q`, the merged redirect + both claimants, the arbiter grants and `cmt_*`, the packed `fx_valid` client vector, the single-bit `wb_stall_q`, and the three cross-cluster observables) |
| Storage | the members', **no block of it this node's**: 72 M10K in the outer loop (the GPRF's 64 bank replicas + the 8-block image) plus the SFU's table/descriptor image, 135 M10K in the copy/memory/scratchpad cluster (P31, fit-confirmed), TMEM's `prim_ram_sdp` slices, `reconv_stack`'s 56 MLABs plus the MSHR/write-queue MLABs, and the multiply / SFU / tensor-array DSP paths |

- **Ladder: L0 + STRUCTURAL SMOKE.** `tb/sm_top/` in both X modes, 5 scenarios / 105 assertions.
  The TB's job is narrow by design: prove the composition is WIRED, not that the SM is correct.
  Scenarios: reset leaves every member idle with all status folds quiescent; a PARTIAL 2-of-8
  launch makes exactly the named warps resident and no other warp ever pops; an ADDI/ADD chain
  runs to §6.5's all-inactive condition with a result read back through the dispatch face; the
  §4.1 image port, the §2.3.3 SFU table image and the §6.3 argument preload all reach their units
  through one TLOOKUP program; and eight interleaved warps retire with distinct register images.
  The sharpest standing invariant is **the Avalon master must never present a command** -- no
  program here executes a memory op, so a crossed dispatch-shim self-select or a spurious unit
  start wakes it. Beside it run the redirect-disjointness, one-grant-per-cycle, gather-wins-tier-1,
  no-inactive-issue, nothing-on-a-frozen-cycle and no-panic checks.
- **Ladder: + BEHAVIOURAL SMOKE.** `tb/sm_top_harness/` in both X modes, 8 scenarios / 1,900
  assertions, driven through the `harness/sm_top/` library: loads and stores through the shims,
  the clusters and the Avalon transport into a real backing store, with results read out of memory
  and out of the register file. **This is where the composition first computed anything**, and it
  cost two findings immediately -- the drain predicate's shape (see `harness/sm_top/`) and a
  **multi-warp defect that surfaced as the §5.2 entry-retire pulse naming the WRONG WARP**, wedging
  §4.3's LSU-outstanding gate on two warps at once (`diag_q` = `ISO_LSU_OUTSTANDING`, counters
  ending `{0xFF, 0x01}` instead of `{0, 0}` on the minimal two-warp / one-`sw`-each reproducer).
  **FIXED 2026-08-22, and the root cause was `lsu_agen`'s, not the coalescer's:** the AGU's add rank
  read the producer's raw `op_*` pins one cycle after a back-to-back successor was accepted onto
  them, so the completing entry's meta record was tagged with the NEXT operation's warp; the pulse
  itself was always correct for the entry it was given. A single warp cannot expose it because
  abutting operations then carry the same warp id. The four-warp store arm is now a normal passing
  case, and the same round found two further defects of the identical shape (the walk's immediate
  and its push face) -- see `core/lsu_agen.sv` and `tb/lsu_agen/`.
  **Owed:** shared-memory ops, CPASYNC descriptors and TMMA tiles through the shims (the rest of
  the behavioural ladder), and the full rungs -- directed L1 + SVA at this node's boundaries,
  L2 replay, L3 lockstep -- once the members settle.
- **Fit: P48 HARVESTED 2026-08-24 -- THE WHOLE SM FITS THE LARGEST CYCLONE V.** The probe
  (`rtl/synth/probes/submit_sm_top.sh`, job `rtl-sm-top-a9`) fits `sm_top` itself -- no probe
  top, every port but `clk` virtual, the file set read from `rtl/sm_top.f` at project time -- on
  the E-series A9 `5CEBA9F31C7` (113,560 ALM / 342 DSP / 1,220 M10K, speed grade 7 at the C7
  85 C slow corner), because the A6 target cannot hold the composition before area optimization.
  **Fitter Successful at 71,504 ALM (63%) / 105,301 regs / 267 M10K / 220 MLAB / 270 DSP**;
  round 1 placed but failed ROUTING on one hot-spot until the writeback stall (21K fan-out) and
  `rst_n` were promoted to global networks (physical-only QSF divergence, recorded in the probe's
  setup.tcl). The composed storage sums are CLEAN (m10k one below the members' 268 -- two
  `tensor_cmd_fe` command-FIFO blocks synthesized away in context; mlab 220 exact); the DSP
  count is NOT the members' 126 -- the array's 3-per-block packing is pressure-dependent and
  does not happen at 79% of the A9. Timing is deep red as one architectural family (worst
  -13.2 ns at round 3, -17.6 with a redundant second global hop; the exec-completion -> stall ->
  `reconv_stack` -> §4.2 redirect -> fetch pick -> `im_raddr` single-cycle cone).
  **Those rounds measure a netlist that no longer exists at either end of that cone.** The design
  now registers the stall into the `wb_stall_q` replica bank, which takes the stall head out of it
  and leaves a global on `rst_n` alone in the probe's `setup.tcl`; and `frontend_cluster` registers
  the redirect at its own boundary, which cuts the tail -- no combinational path runs from the
  redirect merge to `im_raddr` any more, so what remains of the family is the merge into the
  boundary register on one side and the fetch pick out of it on the other. Every number above is
  owed a re-fit at the current shape.
  Numbers and the per-round story: `resources/project_status.md`
  § RTL Bring-Up Status and the P48 row of `rtl/synth/probes/README.md`.

## `rtl/formal/` -- SVA properties and their binds

Never synthesized. Each unit contributes a **pair**: `<unit>_sva.sv` (the checker module) and
`<unit>_bind.sv` (a `bind` statement attaching it to every instance, with parameters resolving in the
bound instance's scope so one bind covers every parameterization in a multi-model TB build). Bind
files are added **only** to Verilated TB sources and to future SymbiYosys file lists -- never to a
synthesis file list.

| Pair | Load-bearing content |
|------|---------------------|
| `fifo_ram_sva` / `_bind` | the show-ahead contract; occupancy and push-count models are **independent re-derivations** from the port handshake, knowing nothing of the skid/bus/RAM |
| `fifo_reg_sva` / `_bind` | the same obligations (the contract is identical); only the structural clause differs |
| `fifo_mlab_sva` / `_bind` | the same obligations again; the structural clauses are the ring census, **`p_no_captured_rdw_collision`** (the captured read never names the slot being written — `prim_ram_mlab`'s artifact-4 obligation discharged structurally) and the bypass-coherence equality |
| `tensor_array_sva` / `_bind` | parameterized on `SLOTS`; run state shadowed from the port alone (beat counter, row 0's slot, the commit-due cycle, captures per run); valid/idx pipes re-implemented independently of the DUT's (latency restated as 1 + 3 + 2 at the port); the driver obligations **`a_arun_contiguous`** (runs of exactly `DIM` accepted beats), **`a_slot_constant`** (every beat of a run carries row 0's slot) and **`a_stall_uniform`** (the per-unit freeze vector all-low or all-high, the whole content of the replica contract stated at the port); the commit contract on three bound internal registers (`commit_q`, `slot_q`, `cnt_q`): **`p_commit_after_row0`** (every commit replica high on exactly the unfrozen cycle after an accepted row 0, held across a freeze, never elsewhere), `p_one_capture_per_run`, `p_commit_slot`, **`p_cnt_in_phase`** (the unit's beat counter equals the port-derived one) and `p_reset_row0` (not disabled by reset). Eight covers, whose reachability the testbench enforces with its own coverage counts |
| `tensor_mem_sva` / `_bind` | pipeline models re-implemented in a *different form* (magnitude comparators and hex masks where the DUT uses bit-reductions) for structural diversity; the driver contract as `a_*` assumptions, **`a_stall_uniform`** among them (the accumulate and move/read replicas both low or both high) |
| `tensor_cmd_fe_sva` / `_bind` | one arrival-ordered shadow queue and two cursor indices; **`p_comp_identity`** -- the completion port always carries the oldest accepted, not-yet-completed op, i.e. the `wait_group` contract in its strongest form |
| `tensor_stage_sva` / `_bind` | **`a_stall_uniform`** (every per-tile-store replica carrying the same level, the assumption the whole checker's single `stall_level` rests on); the whole SMEM-facing behavior re-derived from the admit stream alone; **`p_fill_read_addr`** -- the pinned fill read order; a shadow TMEMLD burst tracker parameterized on `tensor_pkg::TENSOR_TMEMLD_BURST` (2 beats at the default 16-bank geometry) with **`p_burst_addr`** (consecutive beats address consecutive bank rows), **`p_fill_burst_exclusive`** (a fill and a burst never drive `smem_rd_en` the same cycle) and **`p_burst_data_valid`**; **the weight planes** against a shadow rebuilt from the fill shadow and `smem_rd_data_q` alone with §2.2's row formula: **`p_plane_row_is_fill`** (every known row equals the shadow, so a row landing a cycle early or late, swizzled or in the wrong slot fails on its tick), `p_plane_row_moves_only_on_its_write` / `p_plane_isolated` (a row changes only across the unfrozen tick that wrote it, in its own slot), `p_plane_stable_while_held` and **`p_no_fill_into_held_slot`** (the hold through S + DIM), `p_plane_frozen_holds`, and `p_plane_whole_at_commit` |
| `tensor_seq_sva` / `_bind` | invariants rather than equalities: run shape, take-once, and the **grant obligation** (a TMEMLD is never taken without the committed grant -- `tensor_stage` carries the mirror as an assumption); **the array-side slot** against a shadow that samples `str_slot` on the run's first index and pipes it `RD_LEAD` deep on unfrozen cycles: **`p_row_slot_is_commit_slot`** (every beat, frozen cycles included), `p_row_slot_constant_in_run` (the slot changes only on a beat 0), `p_row_slot_frozen_holds`, under the driver assumption `a_beat_latency` (a beat is on the port exactly when the pipe says one is due) |
| `fetch_unit_sva` / `_bind` | every model is an independent re-derivation in a *different shape* from the DUT's: the eligibility gate as §4.2's own ARITHMETIC (a population count over `occ_q[w]` plus the in-flight bits, compared against `IB_DEPTH`) where the unit reads one bit of a packed vector under a maintained quantity, so **`p_elig_matches_the_gate`** checks the threshold arithmetic AND the packed-invariant equivalence; the scan as a ROTATING LOOP where the unit reads registered partials of a priority relation, which is what makes **`p_pick_partials_match_the_plane`** (the model re-derives the relation from `rr_q` and compares the whole expression `elig_q & ~mdl_pblk` against `sel_oh`, at the port the rest of the unit reads rather than at an internal) / **`p_pick_matches_the_scan`** / **`p_pick_onehot0`** / **`p_selected_warp_is_the_scan_winner`** a diversity check rather than a mirror; the prediction map as a case over the opcode with the reserved BRANCH `funct3` values excluded by set membership; residency as a loop where the unit uses a per-warp generate. The producer contracts on the registered one-hots are stated at the port and are load-bearing, because the unit reads every one of them bare: **`p_rdr_onehot0`** / **`p_rdr_valid_matches_oh`** / **`p_deact_onehot0`**, **`p_dq_onehot0`** / **`p_pend_onehot0`** / **`p_pend_needs_busy`** on decode's in-flight exports, **`p_fd_onehot_is_its_binary_twin`**, and **`p_pop_only_on_an_occupied_warp`** (a pop of an empty warp would credit an entry that never existed, and the maintained gate would drift). Then the unit's own obligations: **`p_backpressure_is_live_hold`** and **`p_empty_register_is_not_live`** (the hold's guard -- an empty or doomed register refills under `busy_q`), **`p_ren_is_hold_complement`** (`im_ren = !hold`, the read accepted on every non-hold cycle), **`p_hold_retains_face`** / **`p_hold_retains_word`** / **`p_edge_carries_the_address`** / **`p_edge_loads_decision`** (the one registered edge, stated from both sides), **`p_rdz_is_the_redirect_onehot`**, **`p_transient_dooms_its_word`** and -- stated separately because the reshaped pick is what made it necessary -- **`p_stale_pick_word_is_not_live`** (the word standing while a warp's redirect or retirement is ONE CYCLE OLD is the word that warp's unmasked pick fetched, and it must not reach decode), **`p_live_implies_valid`** on the squash (liveness is a mask on the valid, never a source of one), **`p_taken_bit_matches_the_word`** (the direction bit decoded at the image's edge against the map applied to the captured word a cycle later -- a divergence between them would send the address file somewhere the exported verdict never claimed), **`p_verdict_matches_model`** / **`p_verdict_inert_without_a_new_live_word`** on the arrival rank, and **`p_resume_pc_after_launch_or_redirect`** (the first word the register presents for a warp after a launch or a redirect carries that event's PC -- the only place the address file's write priority is observable at this boundary). The bind passes `IB_DEPTH` / `IMEM_WORDS` through from the bound instance's scope, so one bind covers all three depth parameterizations. Bound into the L1 build only, never the lockstep's |
| `tensor_drain_sva` / `_bind` | run shape and abutment, the **fold never aliases onto a live row**, and the `PAR_LOOK`-logical-cycle lead of the §4.3 status (3, §4.3's published lookahead) |
| `tensor_core_cluster_sva` / `_bind` | the cross-unit arguments of the cluster's design note, stated across its internal edges with the run start taken from the sequencer's side (a TMMA on `str_take` is S): **row-counter phase** (`p_beat0_follows_take`, `p_phase_at_run_start`, `p_phase_in_run`, `p_no_stray_beat`, `p_runs_never_overlap`), **commit alignment** (`p_commit_after_beat0`, `p_commit_only_then`), **slot agreement** through a shadow FIFO matching fills to takes (`p_take_has_fill`, `p_take_slot_is_fill_slot`, `p_fill_queue_bounded`, `p_slot_constant_in_run`), **plane residency** (`p_plane_not_written_at_commit`, `p_plane_is_the_fill`, `p_slot_held_at_commit`, `p_slot_held_through_run`), **drain/array pairing** (`p_acc_pairs_array`, `p_acc_last_pairs_array`), **overwrite/burst pairing** (`p_tmemld_drive_meets_burst`, `p_tmemz_drive_no_burst`, `p_burst_has_drive`) and `a_stall_uniform` over the whole replica vector. The bind reaches `u_array`'s `cnt_q` / `commit_q` / `slot_q` and `u_stage`'s fill-write and slot-busy state by hierarchical name. Each of its 11 covers also counts into a `hit_*` register the cluster testbench reads back |
| `mem_bus_wrapper_sva` / `_bind` | the §5.6.1 command face as invariants: **`p_stall_is_command`** (`req_stall == (avl_read \|\| avl_write)` -- the combinational stall clause stated at the ports) and **`p_wr_beat_taken_is_accept`** (the other backward wire, as an equality with a write beat's ACCEPTANCE: a wire that were `avl_write` alone would advance the producer through a refused beat and lose it, one that lagged a cycle would repeat one), the hold-while-`waitrequest` rule, a burst that is exactly `LINE_BEATS` accepted beats at one CAPTURED address and is never abandoned, **`p_write_beat_is_presented`** (the beat on the bus carries the producer's own data AND its own byte enables -- the masked-burst clause a written-around store miss rests on) against `p_read_be_all_ones`, **`p_burst_ends_at_last_beat`** (a posted write has no completion to assert, so what ends a burst is the engine idling and freeing the command register), and the read return stated PER BEAT: **`p_beat_is_readdatavalid`** (an equality one cycle after each accepted `readdatavalid`, so a wrapper presenting once per line, on every cycle, or a cycle late all fail as one property), **`p_beat_index_in_order`** and **`p_beat_id_in_order`** off an independent shadow beat counter and shadow pending-id queue, plus `p_id_stable_within_line` (the head is popped by the LAST beat, so one id spans a line). Covers reach a fully-masked beat, a partial mask, a beat gap, the queue at its exact depth, and a return presented on the very cycle a write beat goes out |
| `mem_port_splitter_sva` / `_bind` | the §6.8 port-seam contract as invariants, shadowed ENTIRELY from the two Avalon faces (13 `a_*` = the unit's by-construction legalities, 25 `p_*`, 11 `c_*`; the bind is parameterized so one file covers the 4-channel and degenerate 1-channel elaborations): **`p_beat_is_head_ticket_beat`** (I1 as a DATA equality against an independent shadow reorder model — ticket queue + per-channel beat queues rebuilt from acceptances and returns alone), `p_beat_is_owed`/`p_beat_owes_ticket`, **`p_skid_occupancy`**/`p_ch_cmd_is_staged`/`p_ch_burst_contiguous` (I2 subsequence order + burst contiguity), `p_ch_route` (the address bit-field, every cycle), **`p_up_waitrequest_exact`** and **`p_idle_exact`** (both stated as EQUALITIES against shadow occupancy/counter state -- the stop against the checker's own input-skid shadow, loaded by its admission rule on the beat at hand -- so a spurious stall, a stall on the wrong cycle or a glitch-high idle fails, not just the missing kind), `p_stop_follows_acceptance` (the registered form from the face alone: a stop only ever stands the cycle after a face acceptance or continues one), `p_idle_low_after_acceptance` (the drain fold's no-gap half), `p_idle_no_stranded_beats` (the ticket-empty-implies-beats-presented argument as its observable consequence), the write-counter family (`p_wr_counter_bounded`/`_no_underflow`, `p_wr_gate_holds_at_bound`, **`p_wr_gate_never_mid_burst`**, `p_read_never_gated`), the Avalon hold rules, and `p_reset_quiet` (not disabled during reset). Non-vacuity is mutation-proven: every `mem_port_splitter_mut.sv` arm was re-killed with the checker as SOLE judge |
| `lsu_mem_if_sva` / `_bind` | the transport's two faces from the handshakes alone: **`p_stall_is_full`** (`wr_req_stall` == the re-derived write-queue occupancy at capacity, with the shadow popping where the unit pops -- at the last beat's LOAD into the presenter -- so the property pins the pop point as well as the depth), **`p_command_held`** and **`p_burst_holds_command`** (no preemption of a command in flight, and a write holds the register for its WHOLE burst because the register is the burst's source), the exhaustive arbitration cases **`p_read_priority`** / `p_write_when_no_eligible_read` / `p_idle_when_empty` stated against a SHADOW VERDICT REGISTER, because the screen's five-way any-match OR is flopped and the arbiter reads only the resulting {valid, match} pair: the shadow mirrors the clear-on-pop that keeps a verdict tied to its own head, so the properties re-derive onto the registered schedule rather than onto the comparator. Plus **`p_screened_read_yields`** (a head whose REGISTERED verdict says MATCH loses the channel and the write goes instead, which is §5.4's store->load order and its progress argument in one clause), **`p_warmup_takes_nothing`** (while a head is present and its verdict is not yet in, NEITHER take may fire -- the read because the verdict is not its own yet, the write because a queued write must not steal the port from a head about to be found eligible; without it a transport that let the write through during the warm-up satisfies every other clause here) and **`p_read_command_payload`** (the reloaded command is the chosen queue's HEAD, so a queue that reordered would fail even while the priority held), **`p_write_beat_payload`** (every presented beat is the chosen record's own quarter at the beat pointer, data and enables together -- no-loss and no-duplication stated per beat against a shadow of the record the arbiter took), the metadata head as the oldest completion carrying its ISSUED address and pushed by the read's LAST beat (two independent shadow queues), show-ahead stability of that head under a pop at leisure, and **`p_fill_is_beat`** / `p_fill_tags` (the single-cycle presentation PER BEAT, carrying that beat's id and index). There is no write-completion clause: Avalon-MM posts writes and the transport synthesizes none. Covers reach the screen holding a read, the screen firing on the registered slot alone before the entry reaches the queue, the WARM-UP cycle reached with a write already queued behind it (the corner a combinational verdict could never produce), genuine arbitration contention, and a fill beat landing during a write burst |

Naming convention: `a_*` are **assumptions** on the driver (the legality preconditions the unit
headers declare unguarded), `p_*` are the unit's **obligations**, `c_*` are reachability **covers**
(meaningful under a formal engine; Verilator collects them only under `--coverage`).

The scratchpad contributes **no pair at present**: its predecessor's two files were retired with the
datapath they described, and the successor's properties are authored against the fit-confirmed shape
(see `UNTESTED.md`). The **issue stage** likewise contributes
none while its exploration window is open -- its properties are owed at settle, against the shape
the timing campaign leaves behind. The **front end** contributes exactly one pair, `fetch_unit`'s,
and it was authored DURING that unit's open window rather than deferred to settle: the fetch
stage's claims are spec-fixed (round-robin fairness, an eligibility predicate, a redirect that
lands whole in the cycle its vector stands) rather than shape-dependent, so a timing reshape
re-pins them rather than forcing a re-derivation -- which is what the front-end reshape did, the
models staying as they were while the ports they read moved. The decode half's properties are still owed at settle.

**Status: bound under Verilator, not formally proven.** These properties run as runtime checks inside
the L1 TB builds (`--assert`). No SymbiYosys run has been executed; property runs are a tier-2
activity per `rtl/CLAUDE.md`, and the bind files are written to be added to a SymbiYosys file list
unchanged when that lands.

---

### `common/ctrl_pipe.sv`

**The DEPTH-rank register chain with a synchronous active-low reset on every rank, the reset carried
down the chain on a ladder of reset-less flops**: `q` reproduces `d` after DEPTH cycles. The control
plane's die-crossing building block in `soc_top` -- pulses, levels, addresses and an SM's reset all
pass through in shape, each delayed by the same DEPTH, so ordering among everything one chain carries
is preserved exactly. Distinct from `pipe_delay` (enable-gated, reset-less datapath delay) because
every bit here IS control and must be a defined zero out of reset. **The reset is in-band**: rank k
resets from `rst_n` delayed k cycles (ladder element k), so every rank's reset pin is driven by a flop
beside it and no reset net fans out across a die boundary; the exact contract is `q(c) = d(c - DEPTH)`
if `rst_n` was high during `c - DEPTH - 1`, else zero -- samples presented before a reset fell are
delivered, exactly those presented while it was low are blanked. The ladder has no reset (a reset for
the reset would re-create the fan-out), so the chain's contents are defined only after `rst_n` has
been held `DEPTH + 1` cycles at power-up (a parent's obligation; both X modes prove nothing depends on
the window). No logic between ranks, so a chain spanning die boundaries can have one rank per boundary
at the boundary's register columns; a parent pins one rank by instantiating a DEPTH = 1 chain for it.
Pinned to fabric flops by attribute in both toolchains (`shreg_extract`/`srl_style` beside the Quartus
`AUTO_SHIFT_REGISTER_RECOGNITION OFF`). L0 at DEPTH 1 and 3; L1 = `tb/ctrl_pipe/tb_ctrl_pipe.cpp`
(latency exact after a held reset, zero through a held reset and for DEPTH + 1 cycles after release,
a one-cycle reset blanks exactly the sample presented the cycle after it fell), both X modes. Sim
mirror: `CtrlPipe` (`sim/include/gpu_sim/timing/ctrl_pipe.h`), the multi-SM timing model's
control-plane ranks (latency and ordering only; the reset ladder has no timing-model counterpart).

### `common/skid_reg.sv`

A registered output stage with a one-entry skid, for a producer gated by a registered stop:
`in_valid` stays low while `in_stop_q` (REGISTERED backward, the skid's valid) is high, `out_*_q`
are REGISTERED forward and hold while `out_stall` (COMBINATIONAL backward) is high; order is strict
and nothing taken is dropped (the header's invariant list). Data registers carry no reset (consumed
only under their valids). Consumer: `mem_port_link_far` (`u_skid`, the far end's presentation
stage). No sim counterpart; 0 RAM / 0 DSP. L0 (`rtl_lint_skid_reg`, `rtl_yosys_smoke_skid_reg`,
`rtl_slang_skid_reg`); L1 = `tb/skid_reg/` smoke at `WIDTH` 16 (in order, lossless and stable under
random stall, against a queue of the words taken), both X modes. No standalone probe.

### `common/wrap_counter.sv`

An enable-gated up-counter that resets to zero and wraps from `LAST` to zero: `count_q` REGISTERED,
within [0, `LAST`], changing only while `en` is high; `WIDTH >= 1` and `LAST < 2**WIDTH` are
elaboration-guarded. Consumers: `mem_port_splitter` (`u_up_beat`, `u_pres_beat`) and
`avl_axi3_bridge` (`u_wr_beat`, and the outstanding-write ring's `u_owr_tail` / `u_owr_head`). No
sim counterpart; 0 RAM / 0 DSP. L0 (`rtl_lint_wrap_counter`, `rtl_yosys_smoke_wrap_counter`,
`rtl_slang_wrap_counter`); L1 = `tb/wrap_counter/` smoke at `WIDTH` 4 / `LAST` 9 (a wrap point below
`2**WIDTH - 1`), both X modes. No standalone probe.

### `core/gbar_sync_node.sv`

**The §4.9.1 grid-barrier join**, and the whole of the cross-SM logic in the multi-SM composition:
an AND over every SM's ready-or-retired signal and a registered release broadcast. No datapath, no
memory path, no storage wrapper — three flops per SM plus a two-state handshake, so 0 M10K / 0 MLAB
/ 0 DSP by construction. Instantiated once by `soc_top`. **No sim mirror:** the simulator's epoch
rotation performs the join in the host loop (`perf_sim_backend`), not in a modelled node, and
§4.9.1's simulator note is explicit that cross-SM wait cycles are not modelled at all. In `soc_top` its per-SM inputs arrive through the outbound control pipes (ready and drained ANDed at the control-plane end with the seam terms, registered once there as `seam_far_idle_q`) and its release reaches each SM through that SM's inbound pipe, so the round trip carries `2 · (LINK_STAGES + 1)` more cycles than the node alone -- the same for every SM, and unconstrained by §4.9.1.

| Contract point | Value |
|---|---|
| Inputs (REGISTERED forward) | `sm_ready_q[NUM_SMS]` — each `sm_top`'s §4.9.1 ready — plus the two halves of §4.9.1's retired drop-out: `sm_inactive[NUM_SMS]` (the `all_inactive` plane) and `sm_drained_q[NUM_SMS]` (that SM's own §6.5 drain conjunction). All three are re-registered at the node's own input rank: §4.9.1 requires the cross-SM signalling to be registered in BOTH directions, and `all_inactive` is combinational at its producer |
| Output (REGISTERED forward) | `release_q`, one cycle wide, BROADCAST to every SM including retired ones — a grant to an SM with an empty plane clears nothing and invalidates a cache nobody will read, so a per-SM decode would cost a term and buy nothing |
| Fire condition | `armed && (\|ready) && &(ready \| (inactive && drained))`. The `\|ready` term is NOT redundant: the reduction alone is satisfied by a machine in which every SM has retired, where there is no epoch boundary to cross. A retired SM never presents ready (the SM-local predicate is false at zero resident warps), so the ready and retired states are disjoint |
| **The retired arm is `inactive && drained`** | §4.9.1's drop-out is an SM that is §6.5 `DONE` — warps retired AND the SM drained — and the two halves are several cycles apart: `all_inactive` rises at the ECALL's DISPATCH while that SM's last store reaches external memory later. Firing on the bare residency bit would release the grid before a retiring SM's bytes landed, and a sibling's post-release read of them would be stale, which is precisely the guarantee the barrier exists to give. The sim golden agrees by construction: a slice that returns `Finished` is fully drained before the epoch rotation continues. `sm_drained_q` is the same conjunction the SM's own `gbar_ready_q` ANDs, so the two arms cannot disagree |
| **Single fire** | Registered readies linger while the release propagates, so a bare level-AND double-fires and each extra grant clears a plane the released warps had begun to refill. The node arms once per epoch: FIRE clears `armed_q`, and `cleared_q` — a PER-SM sticky record of "this SM's ready has been observed low since the fire" — re-arms it when full. The record is per SM rather than one `!(\|ready)` test because two SMs' not-ready windows need not overlap: a fast SM can be parked at the NEXT barrier before a slow sibling has consumed this release. **The retired arm does not enter the re-arm and does not need to:** the record is keyed on ready alone, so a retired SM (ready low forever) is recorded cleared at the fire itself, and that stays correct because `inactive && drained` is MONOTONE once true — a retired warp never becomes resident again within a launch, and once the last warp has retired the SM issues nothing, so no drain term can go from quiet back to busy |
| The ordering, with the ranks counted | Fire at node cycle F → `release_q` stands at every `sm_top` pin during F+1 =: R (`soc_top` wires it straight) → the scheduler clears its plane at edge R and forces its ready predicate low for R+1 → `sm_top`'s registered ready is low for R+2 → the node's input rank shows it low at R+3, where `cleared_q` records it. Every rank on that path is an UNGATED flop, so the one-cycle low keeps its width and no writeback stall can swallow it. The converse — an SM raising ready for the NEXT epoch before the node saw the low — is impossible for the same reason: a warp can only re-arrive after its plane cleared at edge R, and the forced low already occupies R+1 |
| Freeze | None. A frozen SM delays its own consumption (the scheduler holds the grant), which delays that SM's low and therefore the re-arm. §4.9.1 makes the release latency an unspecified small constant, so no architectural behaviour depends on when the node fires |
| Reset (§6.6) | Every flop — input ranks, release, handshake — clears, and the node comes up ARMED, so no SM comes out of reset presenting a stale ready or holding a stale release |
| Elaboration guard | `NUM_SMS >= 1`. One SM is legal and degenerate: the node then fires whenever that SM is ready, which is the `num_sms == 1` self-release |

- **Ladder: L0 + SMOKE.** `rtl_lint_gbar_sync_node` (+ a `NUM_SMS=8` variant), the yosys parse
  smoke, and `tb/gbar_sync_node/` in both X modes — ten scenarios hand-derived from §4.9.1 and
  this unit's header: reset arms silently, a partial join never fires, an all-retired machine never
  fires, exactly one pulse per epoch while ready lingers, the pulse is one cycle, re-arm needs every
  SM's low (including the non-overlapping-windows case), and a retired SM is cleared at the fire
  itself — plus the two retired-arm arms: a retired-but-NOT-drained SM holds the
  grid while its sibling is ready and the join fires exactly once when its drain
  rises (with the re-arm still keyed on ready alone), and an all-retired machine
  never fires whether drained or not. The unit is inside its exploration window; the full rungs (directed L1 + SVA, L2 replay,
  L3 lockstep against the sim's epoch rotation) are owed at settle.

### `core/mem_port_splitter.sv`

**The per-SM 1:C external-memory port splitter** (spec §6.8's RTL note), one instance per SM inside
`soc_top`, in the SM clock domain. Its upstream face is an exact §5.6.1 Avalon-MM slave -- the mirror
of `mem_bus_wrapper`'s master -- and its downstream face is `NUM_CHANNELS` identical Avalon-MM master
planes plus a per-channel `wr_complete` pulse input. It exists so that widening a port across
physical channels changes nothing inside `sm_top`: `lsu_mem_if`'s issue-order-dependent response
recovery and `mem_bus_wrapper`'s tagless beat-counting attribution both keep reading a strictly
in-order return stream.

| Contract point | Value |
|---|---|
| **I1 -- issue-order presentation** | Read-return beats reach the upstream face in exact per-SM read-issue order, ascending beat index, at most one beat per cycle, exactly `LINE_BEATS` beats per read. Everything above the seam attributes returns by ORDER ALONE, so a violation is silent fill corruption -- the tree's highest-severity bug class, and the reason this unit exists at all |
| **I2 -- same-line traffic shares a channel, in order** | The line -> channel map is a pure function of the address at >= line granularity (`addr[CH_SEL_LSB +: $clog2(NUM_CHANNELS)]`, elaboration-guarded at `CH_SEL_LSB >= $clog2(LINE_BYTES)`), so a burst can never straddle two channels; per-channel command order is a subsequence of upstream arrival order. §5.4's store->load guarantee therefore carries PER CHANNEL, and the §5.3.2 read-ordering screen upstream is unchanged and unaware |
| **I3 -- cross-channel reordering touches only different-line traffic** | Whose mutual order §5.4 does not promise -- the same legality argument the screen itself rests on |
| **I4 -- the drain sees the splitter** | `idle` (nothing staged either way -- the input skid included -- ticket queue empty, outstanding-posted-write counter zero, presenter empty, no write burst mid-admission) is ANDed at the `soc_top` seam into three consumers: BOTH of the sync node's per-SM join inputs -- the ready arm and the drained arm, since `sm_top` computes `gbar_ready_q` internally and a ready-arm without the fold could release with a store still in the splitter -- and the exported `mem_transport_idle[s]` plane (§6.5's DONE drain). The exported `gbar_ready_q` observability plane stays the SM's own raw predicate. Idle plus the write counting below is what makes "every store of the epoch is in external memory" true ACROSS channels, where a final beat accepted at the SM's own port face means only that the splitter took it |
| Request path | A one-entry INPUT SKID behind a REGISTERED stop, then an admission decision (an address decode plus room in the target channel's 1-deep skid, and the write-admission gate) in front of one skid per channel: the upstream face is already serialized (one read-command cycle, or `LINE_BEATS` write-beat cycles), and the channel skid is what decouples a `waitrequest`-ing channel from a request bound elsewhere -- cross-channel read overlap being the whole point of widening. A write burst's beats stream into the channel its command address named |
| Upstream `waitrequest` -- the registered stop | A flop, exactly "the input skid holds a beat" (the §4.7 registered-backward form: the admission cone reaches through a channel's downstream `waitrequest` -- on the F2 target the bridge's posted-write address compare -- and must not terminate on the link far end's 332-bit presentation-register enables across a die boundary). A beat presented while the stop is low is ALWAYS taken that cycle: admitted straight into its channel's skid, or parked in the input skid with the stop raised for the next cycle. The admission rule is evaluated on the BEAT AT HAND -- the parked beat while there is one, else the live face -- in strict order, at most one admission per cycle; a live beat presented while the stop stands is held by the master. The stop falls the cycle after the parked beat is admitted, and the held beat is taken then. Everything the splitter accounts for (the write-burst position, the gate, the ticket push, the posted-write count) is evaluated AT ADMISSION into a channel skid, never at the face, so a beat 0 the gate holds waits in the input skid uncounted, where `idle` sees it. Backward latency: a refusal is observed one cycle late (against the master's next beat); forward, nothing is added on the unstalled path |
| Response path -- the reorder core | Three pieces, and no random-access reorder buffer anywhere: a **ticket FIFO** (`fifo_reg`, depth `TICKET_DEPTH`, entry = channel index) pushed in upstream read-acceptance order, which is the issue-order record -- the splitter never sees or needs a read id; **per-channel beat FIFOs** (`fifo_ram`, `AVL_DATA_W` wide, `RESP_FIFO_LINES x LINE_BEATS` deep), one per channel because up to `NUM_CHANNELS` returns can land at once; and a **presenter** that reads the ticket head, drains that channel's FIFO at <= 1 beat/cycle through one presentation register (cut-through), and pops the ticket on the final beat. One beat/cycle upstream is no new ceiling -- the SM face is one inbound beat per cycle already |
| Why the response side is deadlock-free | At the default `RESP_FIFO_LINES` = `MAX_READ_IDS` the beat FIFOs are **guaranteed-accept**: the worst case is every outstanding read landing on one channel while an older ticket is pending elsewhere, and sizing to it removes response-side backpressure entirely. With no cross-channel wait anywhere, the presenter loop is trivially live. A smaller depth needs real response backpressure and is deferred to the AXI3 era (RREADY) |
| Write completion (the seam's visibility observable) | One outstanding-posted-write counter: incremented at burst ADMISSION -- the cycle the burst's first beat is admitted into its channel's skid (the cycle it is taken at the face, or the cycle a parked beat 0 gets through), which is what lets the gate bound the counter exactly (a downstream-launch count would leave up to `NUM_CHANNELS` staged bursts uncounted at the gate; a face count would let a beat 0 taken during the stop's lag cross the bound) and is the stricter drain term -- decremented by the `wr_complete` pulses -- a POPCOUNT over the channels, since up to `NUM_CHANNELS` may pulse on one cycle -- composing same-cycle increment and decrement in the staged value (the scoreboard-counter idiom). An **admission gate** holds a new write burst while the counter is at `MAX_OUTSTANDING_WR`, which bounds the counter width and turns an adapter that never completes into visible backpressure rather than a silent wrap |
| Parameters | `NUM_CHANNELS` (4; power of two, 1 legal as a degenerate pass-through), `CH_SEL_LSB` (29 = the 512 MB PC slices of the deployment map; the local Verilated build overrides it low so the e2e kernels actually span channels), `TICKET_DEPTH` (`lsu_pkg::MAX_READ_IDS` = 20, the exact ceiling -- read ids are unique while outstanding), `RESP_FIFO_LINES` (20 per channel, so an 80-beat `fifo_ram` per channel), `MAX_OUTSTANDING_WR` (16). Both queue depths are elaboration-guarded at `>= MAX_READ_IDS`: the FIFOs push unguarded, so an under-sized queue would silently overflow into misattributed fills |
| Latency | ~1 cycle outbound (the command skid; the input skid adds nothing on the unstalled path) and ~1-2 inbound (the beat FIFO's registered head plus the presentation register) versus a direct wire-through seam, plus the registered stop's one-cycle lag on a refusal -- mirrored by the multi-SM timing model's `MemPortSplitter` (line-level commands, one-beat-per-cycle presentation; the refusal's one-cycle lag is not modelled, spec §6.8's simulator note) |
| Reset / panic posture | Reset abandons splitter state, `mem_bus_wrapper`'s contract verbatim: legal under the one-launch-per-power-up harness contract, and a future persistent control plane must observe `idle` before relaunching |

- **Sim counterpart: `MemPortSplitter`** (`sim/src/timing/mem_port_splitter.cpp`: line-level
  commands, one-beat-per-cycle presentation). The unit's own reference stays its documented contract,
  exercised against slave models with independent latency skew (the `mem_bus_wrapper` posture, one
  seam further out); no L2 capture or L3 lockstep is built against the mirror.
- **Ladder: DONE — window CLOSED 2026-08-31.** L0 (lint at C∈{1,4,8} + the yosys parse smoke over
  `mem_port_splitter.f`); L1 = the smoke, the directed suite and the bound SVA checker with 7
  mutation arms (the three `tb/mem_port_splitter/` rows and the `formal/` row), all in both X
  modes; **L2 replay and L3 lockstep are N/A by construction** — the unit has no timing-model
  counterpart to capture from or lockstep against, so its L2/L3-equivalent is the contract-vs-slave
  exercise above, exactly the `rtl/prim/` exception the ladder states; L4 = the V4 Vivado probe,
  harvested with every pre-registered assertion passing (`rtl/synth/vivado/README.md`). Fit home is
  the xcku5p -- this module never enters the single-SM Cyclone V build, so the A6 M10K/DSP ledger
  is untouched.

### `core/mem_port_link.sv` and `core/mem_port_link_far.sv`

**The per-SM pipelined Avalon-MM link at `soc_top`'s port seam** (spec §6.8's RTL note), one
instance per SM between the SM's §5.6.1 master face and its `mem_port_splitter`, in the SM clock
domain. It exists for the multi-die deployment part: the only SM-to-splitter wires that close
timing across a die boundary are register-to-register with no logic on them, and the bare seam's
backward `waitrequest`, registered or not, has no rank per boundary to ride (the free-placement 8-SM
VU47P round's worst path: −6.9 ns, 90 % route, splitter in SLR0 to an L1 in SLR2). The unit is two
files because the floorplan pins only half of it: `mem_port_link` holds the register ranks and
is left free so a placer can spread them one per boundary; `mem_port_link_far` holds the command
FIFO, the stop flag and both capture ranks and is pinned beside the splitter (`u_link/u_far` in
the CL floorplans).

| Contract point | Value |
|---|---|
| Forward | Rank 0 captures the SM's command on its acceptance edge (the same edge the SM's transport advances on), then `STAGES − 1` pure ranks, then the far end's capture rank and its `fifo_mlab` (16 × 332 b). commands and write beats pass in order at one per cycle. The head reaches the splitter through a presentation register with a one-entry skid (the common `skid_reg`, instance `u_skid` of the far half, so it stays inside the pinned `u_link/u_far`): the pop reads registered terms only (head valid, skid empty), and the splitter's `waitrequest` -- itself a registered stop (the splitter's own input skid absorbs its lag) -- steers the two registers' enables flop-to-flop. Latency SM-accept → splitter-presented = `STAGES + 3` = 5 cycles |
| Backward -- the registered stop | `stop_q` is registered off the occupancy the FIFO will hold after the cycle's push and pop, at `STOP_AT` (10); it reaches the SM as `up_waitrequest` through `STAGES` pure ranks, i.e. stale by `STAGES + 1` cycles. The headroom guard `FIFO_DEPTH ≥ STOP_AT + 2·STAGES + 1` (elaboration-checked) holds the `STAGES + 1` commands already in flight plus the `STAGES` the SM still sends, so push-while-full is structurally impossible and every command the SM counts as accepted is accepted: the §5.6.1 contract inside the SM is untouched. The bound is exact -- against a stall that never clears the SM is stopped after exactly 17 accepted beats at the defaults — the FIFO's 15 plus the two entries its presentation register and skid pop out of it before the stall is seen, so the guard is conservative by those two slots |
| Response | The far end's capture rank then `STAGES` pure ranks; guaranteed-accept (the splitter's presenter already is), no flow control. Latency splitter-presented → SM = `STAGES + 1` = 3 cycles |
| `far_idle` (the drain fold) and `idle` | `far_idle` is low while the far end holds anything (its capture rank, the FIFO, the skid and presentation registers, its response capture) and is the term ANDed at the `soc_top` seam beside the splitter's `idle` into both grid-barrier join arms and `mem_transport_idle`; the near ranks are covered by depth (the SM's own idle reaches the seam through a control pipe as deep as the forward ranks). `idle` is the whole link -- low while a command sits in any rank or the FIFO or a response beat in any return rank -- the testbench's observable, unconnected in `soc_top`. A read outstanding at the splitter is the splitter's ticket (and the SM's MSHR), not the link's -- between the splitter's acceptance and its return the link is genuinely empty and says so |
| Fabric flops by attribute | Every data rank (the near forward and response ranks, the far capture and response capture) carries `shreg_extract`/`srl_style` beside the Quartus `AUTO_SHIFT_REGISTER_RECOGNITION OFF`: a reset-less, enable-less rank chain is SRL-shaped, and the 2-SM SLR2 experiment's placed census found the whole response chain folded into one 3-deep SRL per bit at one end of the crossing (`rsp_data_reg[2][*]_srl3`), which no earlier fit's worst set had reached |
| Resets | Two, one per die: `rst_n` resets the far end (the capture rank, the FIFO, the response capture -- with the splitter, on the far die); `near_rst_n` resets the near ranks (in `soc_top`, the SM's own pipelined reset, the last rank of its inbound `ctrl_pipe`), so no reset net crosses a boundary to reach a rank. The two fall and rise `STAGES + 1` cycles apart; the header's invariant list states why both orders are safe. The unit TB ties the two together; the ordering is `soc_top`'s composition claim |
| Uniformity | One `STAGES` for every SM, a `soc_top` parameter (`LINK_STAGES` / `LINK_FIFO_DEPTH` / `LINK_STOP_AT`): no SM's memory latency depends on where it is placed. The Verilator gates and the CL build elaborate the same value |
| Latency | +5 cycles on every command and write burst, +3 on every response versus the bare seam -- mirrored a beat at a time by the multi-SM timing model's `MemPortLink` (`sim/src/timing/mem_port_link.cpp`; contract in spec §6.8's simulator note) |

- **Sim counterpart: `MemPortLink`** (a beat at a time, above). The unit's reference stays the
  documented contract, exercised against the shared `AvalonSlave` model.
- **Ladder: window OPEN (new unit, 2026-09-03).** L0 (lint at `STAGES` ∈ {1, 2, 3} + the yosys parse
  smoke over `mem_port_link.f`); L1 = `tb/mem_port_link/tb_mem_port_link.cpp` in both X modes with
  the `fifo_mlab` SVA bound in (conservation and order under a storm slave, both latencies
  cycle-exact, the headroom bound exact with delivery after release, the two idle windows,
  reset-quiet); no L2 capture or L3 lockstep is built against the sim mirror; L4 = the 6-SM VU47P build
  (`SYNTH-PENDING`, `UNTESTED.md`), then the xcku5p `soc_top` probe re-fit. No mutation arms and
  no SVA of the link's own claims yet.

### `core/bus_pkg.sv`

The AXI3 port bundles of the F2 memory path (spec §5.6.2): `axi3_req_t` carries every signal a
master drives (AR, AW, W and the two readies), `axi3_rsp_t` every signal the slave drives, over the
widths `AXI3_ADDR_W` 34 / `AXI3_ID_W` 6 / `AXI3_DATA_W` 256 / `AXI3_STRB_W` 32. `avl_axi3_bridge`,
`hbm_port_mux` and `host_data_bridge` take their AXI3 faces as these bundles, and `cl_core` wires
them. The data and strobe widths restate `lsu_pkg`'s Avalon widths (package-forest rule) and the
address and ID widths restate `cl_core`'s parameters; `cl_core`'s `BAD_BUS` guard checks all four
(the header's invariant list). No sim counterpart.

- **Status / ladder:** types and constants only; L0 transitively through every `.f` that carries it.

### `core/avl_axi3_bridge.sv`

**The per-channel Avalon→AXI3 protocol adapter with clock domain crossing** (spec §5.6.2), the
F2 memory path's seam: upstream an exact §5.6.1 Avalon-MM slave (the mirror of one
`mem_port_splitter` downstream channel plane, in the SM's clock domain), downstream an AXI3 master
in the AXI port's domain (the deployment target's HBM pseudo-channel port at up to 450 MHz).
Nothing above the seam changes — the splitter, `mem_bus_wrapper` and `lsu_mem_if` are unaware the
attach is AXI. The reference is the documented contract A-I1..A-I7, exercised by
`tb/mem_common/axi3_slave.h`; the C++ timing model carries the same contract as the `hbm_f2`
backend's per-channel `HbmF2Channel` (spec §5.6's *F2 HBM path in the simulator*), which pins the
crossings' arithmetic and the bridge's admission rules cycle for cycle — the composed RTL gates
still compare memory images, not cycles.

| Contract point | Value |
|---|---|
| **A-I1 — the same-address read-after-write hold** (load-bearing) | AXI3 orders nothing between a read and a prior write, so §5.4's store→load guarantee is rebuilt here: a read whose LINE matches any outstanding write (admitted, BRESP not returned) is refused via `avl_waitrequest` until it completes. Bookkeeping = an in-order ring of line tags (bounded by `MAX_OUTSTANDING_WR`, popped in order because BRESPs on one ID return in AW order) + a parallel tag compare — the DRAMSim3 backend's §5.6.1 hold, in hardware. Address-compared, not any-outstanding: the §5.3.2 screen upstream makes write-then-read-same-line the common case (every spill reload). The converse (write behind a prior same-line read) is deliberately NOT bought — the L1 cannot produce it (§5.3.1 store secondaries) and the copy engine's exposure is §5.4's recorded non-guarantee |
| **A-I2 — one constant ID per port** | All reads on one ARID, all writes on one AWID: the AXI same-ID rules return R beats in AR order and complete writes in AW order, which is what the splitter's I1 premise and A-I1's in-order ring rest on |
| **A-I3 — burst mapping** | One line burst = one INCR burst of `LINE_BEATS` beats (AxLEN=3, AxSIZE=5); per-beat Avalon byteenables map 1:1 onto WSTRB. ECC OFF on the deployment HBM (DM masking, no RMW) — board litmus at bring-up, fallback pre-declared (per-touched-run bursts, bridge-local) |
| **A-I4 — wr_complete = BRESP** | The splitter's `ch_wr_complete` pulse is a B handshake crossed back (the event-only B FIFO), one pulse per burst, ≤1 per SM cycle |
| **A-I5 — guaranteed-accept response path** | RREADY tied high; the response crossing is sized `RESP_FIFO_LINES >= MAX_READ_IDS` lines (elab-guarded; 20 lines = 80 beats at the shipped budget, rounded up to `fifo_async`'s power of two, 128) — the ceiling on beats every outstanding read can produce, since an id is held until its beats reach the SM. The splitter's sizing argument, carried down; no response backpressure exists |
| **A-I6 — the fast domain is FIFO-to-register only** | 450 MHz on a −2 UltraScale+ part is ~2.2 ns: the AXI domain holds five `fifo_async` port faces and the handshake wires. The RAW ring, gates, address extension and counters all live in the SM domain |
| **A-I7 — idle** | No read beats owed (`rd_beats_q`), no write un-BRESP'd (`owr_cnt_q`), no burst mid-capture (`wr_beat_q`) — ANDed at the soc seam into the same three drain consumers as the splitter's idle, and the quiesce predicate a control-plane reset must observe first (an in-flight AXI read cannot be abandoned) |
| Address extension | `SLICE_REMAP=1` (deployment): `axi_addr = {slice_base[addr[31]], addr[28:0]}` — the channel's two 512 MB halves at host-programmed PC-slice bases; `slice_base` is quasi-static (writable only while idle, the control plane's gate), so it crosses no domain. `SLICE_REMAP=0` (the local harness build): zero-extension |
| Structure | SM domain: admission (waitrequest = target-crossing full ∥ RAW hold ∥ first-beat gates), the RAW ring, two counters, the write-beat position. Five crossings: AR (addr), AW (addr, at burst admission), W ({last, strb, data} per beat), R (one beat per entry, unguarded push), B (event-only, width 1). Fast domain: heads → AXI valids, constants, `RREADY`/`BREADY` high, a sticky RRESP/BRESP error flag synchronized out as `axi_err_q` |
| Error observability | RESP codes are outside every architectural contract (a completed handshake is the completion); a nonzero code latches the sticky `axi_err_q` for the control plane |
| Reset posture | Both domains reset together at bring-up (the fifo_async contract); a LIVE reset is gated on `idle` by the control plane — this module does not defend a mid-flight reset, exactly as `mem_bus_wrapper` does not |

- **Ladder: exploration window OPEN** (`UNTESTED.md`): L0 at both shapes (remap + passthrough) plus
  the two-clock smoke TB in both X modes; directed L1 + SVA + mutation arms owed at settle. L4 is a
  Vivado xcku5p probe (SYNTH-PENDING) — this module never enters the single-SM Cyclone V build.

### `core/soc_top.sv`

**The multi-SM machine as one hierarchy node** (spec §6.8): `NUM_SMS` complete `sm_top`
instances in a generate loop, each behind its own port seam (one `mem_port_link` then one
`mem_port_splitter`) and its own control-plane pipe pair (`ctrl_pipe`), and the §4.9.1 sync node —
**the seams and the node are the only non-wire logic here**, and none of it is an interconnect: the
seams are per SM (the link pipelines one port, the splitter fans it out), the node carries no
memory traffic at all, and there is still nothing arbitrating between SMs. Each SM's §5.6.1 Avalon
master reaches the top level THROUGH its link and splitter, so the port planes carry a channel dimension —
`avl_*[NUM_SMS-1:0][NUM_CHANNELS-1:0]` out, with an `avl_wr_complete[NUM_SMS-1:0][NUM_CHANNELS-1:0]`
pulse plane in (the seam's write-visibility observable; `resources/aws_f2_target.md` for the
deployment mapping it serves). Each seam's terms (the link's `far_idle` and the splitter's `idle`)
are ANDed into that SM's exported `mem_transport_idle` and into BOTH per-SM inputs the sync node
joins on — the ready arm and the drained arm (`sm_top` computes ready internally, so a
drained-arm-only fold would let a release fire with a store still in the splitter) — which is what
keeps §6.5's DONE join and §4.9.1's release honest once a port fans out. The fold is evaluated at
the control-plane end from the SM's terms as they arrive through its outbound pipe, ANDed with the
seam's terms **registered once per SM** (`seam_far_idle_q`, on `rst_n` with the units it samples,
reset to busy) so the CSR's settle counter and the node's join arms read the seam through a flop
rather than the splitter's ticket/counter reductions; it is coherent because that pipe is exactly
as deep as the link's forward ranks and the SM never reports idle on its own acceptance cycle: a
final beat accepted in cycle `t` is in the far capture during `t + LINK_STAGES + 1`, and the SM's
earliest idle snapshot (`t + 1`) reaches the fold in `t + LINK_STAGES + 2`, where the registered
seam term is the far-capture cycle's — busy. Exactly one cycle of margin, spent by the register
(spec §6.8 is the cycle-by-cycle statement; the header's invariant list cites it). Its one cost: a seam that is the last
term to go quiet is seen a cycle later than live (a delayed rising level; no consumer depends on a
rising edge's cycle). Each instance's §6.4 `sm_id` strap is its generate index, the
§6.2 load faces (`im_*`/`tl_*`/`pl_*`/`zero_start`) broadcast to every SM, `lch_valid` is
per-SM with a shared PC/mask, and the status/panic/quiet-window faces re-export per-SM planes of
exactly the harness-consumed subset (`sm_top_synth`'s lint-off drop covers the rest) -- including
the `mem_transport_idle` plane beside `lsu_idle`, the two halves of each SM's §5.6.1 condition, and
the `gbar_ready_q` plane (§4.9.1), re-exported as observability so a harness can tell a machine hung
AT a grid barrier from one hung anywhere else (the exported plane is each SM's own raw predicate,
BEFORE the seam fold). The node, on the control-plane die, takes the two seam-folded joins (ready
`&` seam idle, drained `&` seam idle) and `all_inactive` — ready, plus the two halves of §4.9.1's
DONE drop-out — and returns one `gbar_release`, which reaches every instance through its inbound
pipe. One
elaboration guard of its own (`NUM_SMS` in [1, 255], the strap width); the channel parameters
(`NUM_CHANNELS`, `CH_SEL_LSB`) pass through to each splitter, which carries their guards. Sim mirror: the perf sim's
`MultiSmMachine` (`sim/src/timing/multi_sm_machine.cpp`; spec §6.8's simulator note); the
functional golden for a multi-SM run stays the perf_sim backend's sequential per-SM slices.
Fit status: Vivado xcku5p only (the multi-SM tree's declared physical home; Quartus/A6 authority
does not extend here). The control pipes: each SM's control faces -- launch, loads, preload, flush,
inhibit, its reset and the barrier grant inbound; every status and observability plane outbound --
cross through one `ctrl_pipe` pair (a pinned capture rank at the control-plane end plus
`LINK_STAGES` free ranks each way, `LINK_STAGES + 1` cycles per direction), so every wire between
an SM and the rest of the machine is flop-to-flop at one latency for every SM. The broadcast faces
are replicated per SM on purpose (each chain reaches its own die). `LINK_STAGES` is one `soc_top`
parameter for every SM, and the pipes ride a separate always-on `ctl_rst_n`, never the reset they
carry -- down `ctrl_pipe`'s own in-band ladder, so no reset net crosses a boundary; the memory link's
near ranks likewise reset from the SM's pipelined reset (`near_rst_n`). The two pipe words are
`typedef struct packed` types (`ctl_in_t` / `ctl_out_t`), so the pack and the unpack are one
declaration and no two same-width fields can be transposed.

### `core/soc_csr.sv`

**The soc-scope host control plane** (spec §6.1.1/§6.2/§6.5/§6.6; the F2 plan's Track B1): an
AXI4-Lite slave (single outstanding per direction, WSTRB ignored) carrying the CSR file, the
launch FSM, the §6.5 join, the first-fault latch, and the quiesce-gated reset sequence. NO SIM
COUNTERPART (§6's simulator note); reference = §6.1.1's register map + the FSM contract in the
header, exercised by `tb/cl_core/`. The load-bearing pieces:

- **The launch FSM** (IDLE → PRELOAD → LAUNCH → RUNNING → DONE/PANICKED): PRELOAD is the sweep
  that makes RELAUNCH correct — x1..x6 := ARGs, x7..x31 := 0 for every launched warp over the
  broadcast `pl_*` face (§6.3's zero-init is power-up-only in silicon), ~NUM_WARPS×31 cycles;
  LAUNCH is one broadcast `lch_valid` pulse. START is legal from IDLE and from DONE — the
  latter the **relaunch** (§6.2's relaunch note): DONE → RELAUNCH (`soc_rst_n` held for
  RST_HOLD_CYCLES, the reset sequence's RESET phase with no QUIESCE — DONE is already quiesced —
  and no TMEM sweep — a launch is not promised zeroed TMEM) → PRELOAD, under STATUS.BUSY. The
  reset is what a launch from DONE needs beyond the launch pulse: the L1's validity and the
  front end's per-warp state (the instruction buffers keep the fetch-ahead padding behind each
  terminating ECALL; a reset-free relaunch issued it and panicked with cause 0x2 in the
  `tb/cl_core/` relaunch arm). The launch registers (NUM_WARPS, START_PC, ARG0–5) are writable
  in IDLE and DONE; the image window and the slice map stay IDLE-only, so a changed image or map
  rides `CTRL.RESET`. START is refused (sticky CFG_ERR) while busy, from PANICKED and during the
  reset sequence, **and only accepted while the `hbm_ready` input stands**, the external memory's already-synchronized
  initialization-done, which also reads back as STATUS.HBM_READY (bit 8). Both refusals share
  one posture: sticky CFG_ERR, no state change. The block is never held in reset for the init
  window — the ocl face must answer host reads throughout it, which is exactly why readiness is
  an input here rather than a reset gate above. Local compositions tie the input 1.
- **DONE is the §6.5 join in hardware**: per SM, the same drain terms `SocTopHarness::
  machine_quiet()` ANDs (the status folds, the pipeline faces, `fx_valid`, `hd_pop`) plus every
  §5.6.2 bridge's idle, held for SETTLE_CYCLES (64) consecutive cycles — the harness's settle
  window, in flops.
- **The panic halt** (§6.8): `panic_issue_inhibit` is asserted in PANICKED as well as QUIESCE,
  so a fault on any SM stops issue on every SM while the host reads post-mortem state; it drops
  in RESET on the same pipe word as the reset rises.
- **The reset sequence** (QUIESCE → RESET → ZERO): quiesce asserts `panic_issue_inhibit` and
  waits for every bridge's idle AND the §6.7 host data window's (A-I7 — in-flight AXI cannot be
  abandoned, and the host's window is no more abandonable than an SM's; sticky RESET_TIMEOUT
  instead of a silent hang), then holds `soc_rst_n` (the bridges are NOT reset), then runs the
  §6.6 TMEM sweep — `zero_start` fired only AFTER the reset releases (a pulse inside reset would
  be consumed by a unit still held in reset) with a guard counter covering the busy bits' rise.
- **The first-fault latch**: lowest asserting SM on the first cycle (via `prio_lowest_oh`, the
  reuse rule); PANIC_PC populated only from the walk-panic face — the issue-side fault face
  exports no PC (`UNTESTED.md`).
- The §5.6.2 slice map as a flat register file (identity-reset, IDLE-only writes) restored to its
  (sm, channel, half) structure by elaboration-constant generate wiring. An elaboration guard
  requires the identity map's largest base, `2*NUM_CHANNELS - 1`, to fit `BASE_W`.
- **Two gate levels out, off the same state decode, with different sets.** `cfg_allowed` is IDLE
  only (image loads); `host_allow` is IDLE, DONE **or** PANICKED — §6.7's
  "exclusive host access" rule keyed on STATUS.BUSY's complement minus the reset states, because
  a launch's results are read back out of HBM while the machine sits in DONE, before any reset,
  and a panic post-mortem reads memory from PANICKED. No new CSR field: it is one continuous
  assign, consumed by `host_data_bridge`'s admission screen alone — `hbm_port_mux`'s grant is
  deliberately drain-driven and does not read it (its section below).

- **Ladder: exploration window OPEN** (`UNTESTED.md`); L0 + the `tb/cl_core/` lifecycle smoke.
  Fit home Vivado xcku5p; never enters the Cyclone V build.

### `core/load_bridge.sv`

**The image-load window** (spec §6.7's F2 revision; Track B2): an AXI4 write slave on the
dma_pcis decode that unpacks wide host write bursts one word per cycle onto the broadcast
`im_*`/`tl_*` faces — images travel host→FPGA directly, never touching HBM, replacing §6.7's
DMA-from-external-memory engine (which would need its own memory port in the multi-SM
composition). Window map: IMEM word w at 4w, SFU word w at 0x100000+4w. Gated by soc_csr's
`cfg_allowed`; a burst arriving gated or mis-shaped is consumed and discarded with SLVERR + one
`load_err` pulse (AXI forbids refusing a burst mid-protocol); partially-strobed words are a
silent skip (an image tail that does not fill a beat), out-of-range indices drop with the error.
The read path answers zeros so a stray read cannot hang the interconnect. NO SIM COUNTERPART;
exercised by `tb/cl_core/`. Window OPEN, Vivado-home.

### `core/load_router.sv`

**The dma_pcis window demux** (spec §6.7's F2 revision): the shell's 512-bit DMA face carries two
windows of ours, split on address bit `WIN_BIT` (36) — 0 = the image-load window (`load_bridge`
sees `addr[31:0]` unchanged), 1 = the 16 GB HBM data window (`host_data_bridge`, which is handed
the whole address so it can screen the bits between the two maps). PURE STEERING: nothing is
decoded, checked or answered here, and the module's whole state is a route pair (which window,
read or write). ONE OUTSTANDING TRANSACTION ACROSS THE FACE — a new command's ready is held until
the in-flight one completes, a write and a read never overlap — which is the bring-up posture and
a stated performance caveat (both hosts on this face are blocking, and window bursts are long, so
the cost is a per-burst turnaround, not bandwidth). The one-cycle command capture (IDLE → AW/AR
before any downstream valid is presented) is what keeps the AXI valid-held rule true at both
master faces: a late AW arriving beside an already-presented AR cannot pull the AR's valid down.
NO SIM COUNTERPART; exercised by `tb/cl_core/`. Window OPEN, Vivado-home.

### `core/host_data_bridge.sv`

**The HBM data window** (spec §6.7's F2 revision, §6.8's shared address space): how the host
stages inputs into HBM before a launch and extracts results after one — the only path to memory
on the deployment target. AXI4 512-bit slave in the shell domain, AXI3 256-bit master in the HBM
port domain, sharing SM 0 channel 0's port through `hbm_port_mux`. Addresses are RAW 34-bit
physical HBM bytes, deliberately NOT put through §5.6.2's slice map (the host programmed it, so
the host translates through it). Legality at AW/AR — the `load_bridge` `aw_bad` idiom — screens
`host_allow` and, through one function (`cmd_illegal`) both channels share, AxSIZE 6, INCR-or-single-FIXED, 64-byte alignment and the whole burst inside the
window; an illegal command is consumed and discarded (beats dropped, SLVERR on B; a refused read
answered with the right number of zero beats and SLVERR). The **burst chopper** on the fast side
turns one dma command into AXI3 sub-bursts each ending at the next 512-byte-aligned address: 16
32-byte beats is exactly the AXI3 cap, 512 divides 4096 so the 4 KB rule holds a fortiori, and a
64-byte-aligned start makes every sub-burst an even beat count so the 512-bit reassembly never
straddles one. One sub-burst outstanding at a time (bandwidth: the slow-side splitter's
3-cycles-per-512-bit-beat pace ≈ 5.3 GB/s is the fabric ceiling, below PCIe; a splitter skid is
the named lever if staging speed ever matters). Four `fifo_async` crossings: command, the
{strb, data} W beat record (one dma beat split low-half-first; no last flag — sub-burst WLAST
comes from the chopper's own counter), the R response and a one-entry-per-command B summary
carrying the worst BRESP. **RREADY is real backpressure here**, unlike §5.6.2's A-I5: the
consumer is the host's R channel, which may stall indefinitely, so the fast side holds RREADY
against the crossing's full flag rather than assuming room. **Two exported levels, both
REGISTERED** (they cross into the AXI domain through `sync_2ff`, and an asynchronous sampling
edge can land on a combinational decode's glitch): `idle` — no command in flight, discard paths
included, the §6.6 quiesce term — and `port_idle` — no ADMITTED command in flight, the level the
port mux keys its grant on, deliberately narrower because a refused command's SLVERR discard
drops `idle` while presenting nothing at the AXI face. Both are slow-domain views needing no
crossing back — for a write the slow side waits on the summary (pushed after the final BRESP)
and for a read until the last beat has left the R crossing, so the fast side is provably done
first. Drives a constant AXI ID distinct from the bridges' zero. NO SIM COUNTERPART; exercised by `tb/cl_core/` and the CL-core harness's window
methods. Window OPEN, Vivado-home.

### `core/hbm_port_mux.sv`

**The 2:1 AXI3 owner mux on the shared HBM port** (spec §5.6.2, §6.7 at soc scope): all 32 ports
of the deployment target are consumed by 8 SMs × 4 channels, so the host data window shares SM 0
channel 0's rather than claiming one — the crossbar gives one port global reach and PCIe is an
order slower than one pseudo-channel. **Ownership changes only at idle**, which is what preserves
A-I2's ordering argument across the sharing: each master drives one constant ID, and in-order
returns only follow if the two IDs are never in flight together. The owner register moves when the
current owner's crossed `idle` is high AND its command faces are quiet this cycle — the crossing
(`sync_2ff`, single-bit levels) is conservative in the right direction, since a master's idle
falls in the SM domain the cycle it accepts a command while that command needs a full async-FIFO
crossing to reach the AXI face, and the face-quiet term closes the window from the other side.
The grant is **drain-driven, not policy-driven**: §6.7's exclusive-access rule is enforced at
`host_data_bridge`'s ADMISSION screen (only a command admitted while the machine was not running
can be pending here), so the host acquires on (admitted command pending) && (bridge idle) — no
allow term. The host-side level is the bridge's `port_idle` (admitted work), NOT its full drain
export: a refused command's SLVERR discard drops the drain level while presenting nothing at the
AXI face, and a grant keyed on it would hand the port to a master with nothing to send. Both
crossed levels are source-registered flops (an asynchronous sampling edge can land on a
combinational decode's glitch — a hazard zero-delay simulation never shows). Re-checking the policy at grant time would be redundant and would wedge the machine:
a command admitted at DONE whose `CTRL.RESET` lands inside the synchronizer latency would sit
ungranted forever while the §6.6 quiesce waited on the window's drain (an unrecoverable
RESET_TIMEOUT). Every admitted operation therefore completes; a `CTRL.START` racing one merely
stalls SM 0 channel 0 for its length, the SM backpressuring through its own crossings. Non-owner
valids are masked toward the port and readies masked back. NO SIM COUNTERPART; exercised by `tb/cl_core/`, whose
port-0 slave model is the only one allowed to see two IDs. Window OPEN, Vivado-home.

### `core/cl_core.sv`

**The F2 CL core — everything of the custom logic that is ours** (the plan's Track D1 minus the
vendor shell): `soc_csr` + the two dma_pcis windows (`load_router` → `load_bridge` /
`host_data_bridge`) + `soc_top` + one `avl_axi3_bridge` per (SM, channel), with `hbm_port_mux`
on the SM 0 channel 0 port the host window shares. It exports the ocl AXI4-Lite face, the
64-bit-addressed dma_pcis AXI4 face (bit 36 selects the window) and NUM_SMS×NUM_CHANNELS AXI3
master planes in the AXI clock domain; inside, the bridges, `hbm_port_mux` and `host_data_bridge`
meet on `bus_pkg`'s AXI3 bundles. WIRING ONLY except reset distribution and four elaboration
guards (below): `soc_top` runs on
soc_csr's quiesce-gated `soc_rst_n` while the bridges, the windows and the control block run on
the power-on `rst_n` — a §6.6 reset must not reset anything whose in-flight AXI traffic is what
the quiesce waits out. One further scalar input, `hbm_ready`, passes straight to `soc_csr`: the
external memory's initialization-done, already synchronized into the `clk` domain by the
composition above (on the deployment target, the HBM IP's `apb_complete`), gating CTRL.START and
reading back as STATUS.HBM_READY. The core is deliberately NOT held in reset until it rises, so
the ocl face answers host reads through the whole init window; every local driver ties it 1.
On the deployment target a thin vendor wrapper adds only the shell and the
HBM IP + MMCM; locally `tb/cl_core/` drives the two host faces exactly as the fpga runner will.
Window OPEN, Vivado-home. Lint-gated at three shapes: the default, the passthrough-addressing
harness shape, and the **deployment shape** (`cl_core_deploy`, `-GNUM_SMS=8 -GLD_ID_W=16` — the
eight-SM elaboration and the shell's 16-bit dma_pcis IDs, an L0-only gate since an 8-SM
Verilation is a tier-2 cost). It hands `soc_top` two resets: `soc_rst_n` (the CSR's quiesce-gated machine reset, which each SM receives through its inbound control pipe) and the CL's own `rst_n` as `ctl_rst_n` for the seam pipes themselves.
`RST_HOLD_CYCLES` (default 8) and `SETTLE_CYCLES` (default 64) pass through to `soc_csr`, and the
guards tie them and the addressing to the control-pipe depth: `SLICE_REMAP != 0` needs the channel
field at address bits [30:29] (`CH_SEL_LSB == 29` and `CH_SEL_LSB + $clog2(NUM_CHANNELS) == 31`),
`RST_HOLD_CYCLES >= LINK_STAGES + 2`, `SETTLE_CYCLES > 2 * (LINK_STAGES + 1)`, the launch round
trip, and `BAD_BUS`: `AXI_ADDR_W` / `AXI_ID_W` equal `bus_pkg`'s, and `bus_pkg`'s restated data and
strobe widths equal `lsu_pkg`'s `AVL_DATA_W` / `AVL_BE_W`.

## `rtl/tb/` -- testbenches and harness libraries

Never synthesized. Three layers: per-unit directed suites (L1), the workload trace replay library
(L2), and the random lockstep library (L3).

### Shared L1 pieces

| File | Purpose |
|------|---------|
| `tb/fifo_common/fifo_tb_common.h` | The shared scenario suite for both FIFOs, templated on the Verilated model class so one suite runs against either -- itself part of the contract under test. The reference is the contract restated as a plain queue (no skid, no bus, no register file); the two 1-cycle latency clauses are encoded in the order of operations in `step()`, so **the model IS the latency check**. Every cycle also checks that no registered output moved before the edge, and the harness *refuses* to drive an illegal push/pop. |
| `tb/smem_common/smem_tb_common.h` | The shared helpers for the scratchpad TB family (`butterfly_net`, `smem_route_detect`, `smem_serial_drain`, `smem_unit`): the flat-vector `get_field`/`set_field` port convention, `smem_routed_bank()` restating the butterfly control encoding once (source/lane position, per-stage `{mode, value}` controls, over 4 stages by default -- the scratchpad's `BANK_SEL_W`), and `SmemTbRng`, the deterministic LCG-plus-xorshift-multiply PRNG the random sweeps share (per-suite seeds, so the sweeps still explore different corners). |
| `tb/l1_common/l1_phased_walk.h` | The shared §5.3 fixed-phase-walk mirror for the L1 TB family (`l1_data_array`, `lsu_l1`, `l1_cluster`): `l1walk::phased_beats()` restates `l1_fixed_phase_beat_count`'s count and `l1walk::phased_walk()` enumerates the walk itself — per beat `{phase, quarter, served-lane set}`, phases ascending, quarters ascending within a phase, an empty phase as one idle beat, identity presence for fills and for every op at `BANKED = 0`. Written from the spec text and the sim classifier, never from DUT behavior. The served set is the single source for every expectation: a tap beat's byte enables are its served lanes' bytes (quarter confinement falls out by construction), a gather beat's result-rank writes are its served lanes' slots. |
| `tb/mem_common/avalon_slave.h` | The shared Avalon-MM slave model for the external-memory path (`mem_bus_wrapper`, `lsu_mem_cluster`), templated on the Verilated model class -- the only coupling is that both DUTs name their port signals `avl_*`. Written from the §5.6.1 contract, never from observed DUT behavior, which is the whole posture on this path (the units have no sim counterpart at the bus face). **Three modes, one protocol and one monitor.** STORM (`AvalonSlave(dut, seed, wait_pct, gap_pct, latency)`) is the directed TBs' mode: seeded `waitrequest`, inter-beat gaps and latency jitter, so the master's hold-under-stall obligations are actually exercised. FIXED (`AvalonSlave(dut, FixedLatencyMode{delay})`) is the L2/L3 harnesses' mode: no `waitrequest`, no gaps, no jitter, beat 0 exactly `delay` cycles after command acceptance and the remaining beats back to back -- a memory with ONE latency constant, which is what makes the composed transport's latency comparable against `FixedLatencyMemory` or against a capture taken from it. FIXED schedules on an absolute cycle counter, so two reads accepted closer together than `LINE_BEATS` serialize on the return channel at exactly the port's bandwidth rather than at a per-job countdown. DRAM (`AvalonSlave(dut, DramLatencyMode{...})`, and `RuntimeMode` where the mode is chosen at run time) is the PERFORMANCE mode: the slave owns a `dramsim3::MemorySystem` and lets it decide when every beat comes back. One Avalon beat is exactly one DDR3 burst (`AVL_DATA_W`/8 = 32 B = the simulator backend's own `dramsim3_bytes_per_burst`), so nothing is re-chunked on either side; `WillAcceptTransaction` refusing is what raises `avl_waitrequest`, and a fabric/DRAM clock-ratio accumulator ticks the controller once per fabric cycle with a one-fabric-cycle CDC leg in each direction. Two properties are load-bearing rather than incidental: DRAMSim3 completes across banks in any order while `mem_bus_wrapper` attributes beats by COUNTING them against an in-order pending-id queue, so the slave holds completions and releases them strictly from the head of its acceptance-ordered job list (which is also what the f2h MPFE does, §5.6.1); and a read's payload is SNAPSHOT AT ACCEPTANCE rather than sampled at presentation, because the port's "overlapping addresses execute in order" rule is stated over RECEIVED transactions and a consumer applies write beats into its store as they are taken. The mode also respects the two command shapes' asymmetry -- a read is one acceptance owing `LINE_BEATS` DRAM reads, a write burst is `LINE_BEATS` acceptances each owing ONE, at that beat's own offset. It cannot back a lockstep or a replay (`kStructReadDepth`'s calibration presumes one latency constant), so FIXED stays the correctness mode. **Two calibration rules live in this header, one per reference boundary**: `kStructReadDepth` (9) with the lockstep/replay rule `DELAY = (L + 1) - 9` for `lsu_mem_cluster` against the sim's `FixedLatencyMemory` object alone; and `sm_fixed_delay_for_sim_latency(L) = L - kSmFixedDelayOffset` (offset 6) for a FIXED slave behind the whole `sm_top` / `soc_top`, measured on the Verilated SM so a global load's miss-over-hit round trip is the same on both machines — the rule every whole-SM consumer (both harness defaults, both runner RTL backends, the benches' `--rtl` launch runner) converts a `SimConfig` latency through, with the measurement table beside it. All three modes provide deterministic per-(addr, beat, word) data and run the same monitor of the master's two obligations every cycle: read and write never asserted together, and every command output held unchanged across a refused beat. |
| `tb/mem_common/axi3_slave.h` | The shared AXI3 slave model for the F2 memory path (spec §5.6.2), templated on a port class exposing the scalar `axi_*` names (the only coupling) — in every consumer an `Axi3PortView` the bench fills from the DUT's struct or plane ports — written from the AXI3 ordering rules and the bridge's stated contract, never from observed DUT behavior (the avalon_slave posture, one seam further down). Provides ready jitter on AR/AW/W, in-order burst-atomic R returns with latency + gaps, write assembly tolerant of W-before-AW (the two channels cross separate CDC FIFOs), bytes applied into its `mem` under WSTRB at burst completion, BRESP scheduling with a manual `b_stall` park (how a TB walks the A-I1 hold and the admission gate to their bounds) and one-shot SLVERR injection. ENFORCES: the A-I1 monitor (an AR whose BYTE RANGE overlaps any accepted-but-not-BRESP-handshaken write is an ordering violation), A-I2 and A-I3 in one of **two port modes**, the AXI valid-held rule on all three master channels, and WLAST placement. **The two modes** (`Axi3Config::muxed_port`, default false): STRICT is the ordinary port driven by one `avl_axi3_bridge` — one constant ID for the port's whole life, every burst one §5.6.1 line (AxLEN == kBeats-1, line-aligned). MUXED is the ONE port the §6.7 host data window shares with SM 0 channel 0 through `hbm_port_mux` — the ID may change ONLY while nothing is outstanding in either direction (which is exactly the property the mux's grant rule is supposed to guarantee, so it is a check and not a waiver), and the burst shape relaxes PER MASTER, keyed on the ID (`Axi3Config::line_id`, the bridge's constant zero): the line master's own bursts keep the strict §5.6.1 line shape — sharing the port must not relax the bridge's contract — while any other ID gets the AXI3 rules the window's chopper obeys (1..16 beats, beat-aligned, INCR, no 4 KB crossing). Burst assembly is length-general in both modes: a read job carries its own beat count, and a write burst's length comes from AWLEN when the AW has landed and from WLAST otherwise, so a leading W stream is still assembled correctly. Read payloads are SNAPSHOT AT AR ACCEPTANCE — under A-I1 that is the architecturally correct value, and it doubles as an adversary: a leaked AR reads stale bytes and fails the upstream data compare. Deliberate limits documented in the header: one-ID universe (asserted, not modeled around), burst-atomic R, no WID plurality. Two composition pieces: `Axi3PortView` (the scalar face for a DUT whose AXI ports are `bus_pkg` structs or (SM, channel) planes — the AvlPortView pattern; a bench copies struct fields or plane slices ↔ views around each fast edge) and the shared-map constructor (every port bound to ONE `std::map` — §6.8's shared global address space, the soc harness's one-BackingStore shape). **The bytes are PLUGGABLE**: every read and write inside the model goes through a `byte_reader` / `byte_writer` pair (the `avalon_slave.h` `word_source` idiom at byte granularity), defaulting to the `mem` map over `word_source`'s background pattern so a consumer that leaves them alone is untouched, and rebound by a consumer whose memory image lives elsewhere — `ClCoreHarnessT` points every channel's model at one `BackingStore` that way, with `mem` then unused. **EXTERNAL TIMING** (`external`, a per-port `Axi3ExternalTiming` the consumer refreshes before each `drive()`; null = the model's own engine): the readies and the R / B ticks come from another model — the CL-core harness's HBM fabric mode, where the simulator's `gpu_sim::HbmAxiFaces` decides them — while the bytes, the acceptance-time read snapshot and every monitor stay; the latency/gap/jitter knobs and `b_stall` go unused, and the external model is itself checked: a fire with nothing owed, an R beat whose index or RLAST is out of step with the oldest accepted read, or a fired beat the master refuses (the external model assumes the bridge's constant RREADY / BREADY) latches `error` |
| `tb/mem_common/rv32_witness_kernels.h` | The RV32 encoders (assembled from §2.1's field layouts, never by a toolchain — a bench whose expectations come from the spec must not take its stimulus from a compiler; `lw` beside `sw` is what lets a bench write a copy kernel) and the two witness kernel bodies the F2 host-surface benches share: the IDENTITY witness (every lane stores `(num_sms<<24)\|(sm_id<<16)\|(warp<<8)\|lane` at its §6.4 SM-global thread slot, dirtying x10–x18 on the way) and the GPR-ZERO witness (stores x17 WITHOUT writing it, so a zero readback is the §6.3 relaunch sweep working and a witness word is a relaunch inheriting the previous kernel's registers). Consumers: `tb/cl_core/` and `tb/cl_core_harness/` |
| `tb/mem_common/plane_bits.h` | Generic bit accessors over Verilator port storage, for the benches and harnesses that slice per-port fields out of packed PLANES. Verilator gives a packed port a scalar up to 64 bits and a word array above that, and which one a given plane gets is a width accident of the elaborated geometry — so `plane_bits()` reads a field of up to 64 bits from either, picking the form from the port's C++ type at compile time, over `get_bits` (word array) and `get_scalar` / `set_scalar` (scalar), which stay callable directly. Consumers: `tb/mem_common/axi3_planes.h` (the direct forms) and `harness/soc_top/soc_top_harness_impl.h` (`plane_bits()`) |
| `tb/mem_common/axi3_planes.h` | The plane <-> view copies for a DUT whose AXI3 ports are per-(SM, channel) packed planes (`cl_core`'s `hbm_*` faces): `pull_axi3_planes` / `push_axi3_planes`, templated on the Verilated model and the port count. The packed-plane bit and word order (port index = `sm * num_channels + channel`, per-port field widths as named constants) is stated HERE ONCE — a divergence between hand-held copies of it would be a silent mis-wire, not a compile error — and a geometry that pushes a scalar plane past 64 bits fails to compile rather than misreading. Consumers: `tb/cl_core/` and `harness/cl_core/` |
| `tb/dispatch_common/dispatch_tb_common.h` | The shared helpers for the issue→writeback spine TB family (`gprf_file`, `opcol`, `wb_arbiter`, `opcol_wb_cluster`, `issue_cluster`): the `dispatch_bundle_t` pack/unpack mirroring `dispatch_pkg`'s packed layout bit for bit (the layout comment names the field windows; a layout change moves both files), the `LaneVec` 1,024-bit operand accessors over Verilator wide ports, the geometry constants, and the xorshift `Rng` the sweeps share. |
| `tb/issue_common/issue_tb_common.h` | The shared helpers for the ISSUE-side TB family (`warp_scheduler`'s P43 pair, `issue_cluster`'s P44 loop): the `issue_pkg::ib_entry_t` packing (the layout comment names the LSB-first field offsets; a struct change moves both files), one entry constructor per instruction class the §4.3 scan distinguishes (barrier / twait / cpwait / tmembase / ebreak / invalid / ecall / branch / the four memory classes / tmma / cpasync / tmemrd / plain ALU + unit ops), `issue_pkg::issue_outcome_e` restated by value, and `is_consumed()` — the §2.5/§2.7.3/§4.8.1/§4.9 issue-consumed set, which is what lets a driver tell a decision that engages opcol from one the issue stage retires (both pop the buffer at decide; only the former reaches the issue face). Includes `dispatch_tb_common.h` for the `Unit` encoding — the two headers are the issue and dispatch halves of one face. |
| `tb/fetch_common/fetch_tb_common.h` | The shared helpers for the FETCH-side TB family -- `fetch_unit`'s smoke and L1 suites, the `frontend_cluster` smoke TB and the front-end lockstep, all four: the RV32 encodings the fetch tier needs, built from §2.1's formats -- the control-flow set (the B- and J-immediate scatters, the reserved BRANCH `funct3` values, JALR at an arbitrary `funct3`) plus the fall-through filler an arm's program needs around it (`addi`, `lui`, `ecall`, `ebreak`) -- §4.2's static prediction policy restated as a pure function (`predict_taken` / `predict_next`), and the `occ_q` packing the eligibility gate reads. Everything in it is hand-derived from the spec, never from a DUT and never from the simulator's `FetchStage` or `Decoder` -- which is what makes the L1 rung able to catch a mistake both implementations share, and what makes the cluster TB's predecode cross-check a check against the SAME statement of §4.2's policy the unit TB is judged against rather than a second one that could drift from it. It also carries the DRIVER PRIMITIVES the family shares, templated on the Verilated top: the clock edge, the `fetch_unit` idle vector, its reset sequence, the §6.2 launch pulse, and the two transients in their REGISTERED ONE-HOT form (`drive_redirect` / `clear_redirect` set `rdr_valid_q` / `rdr_oh_q` / `rdr_tgt_q` together so a driver cannot present a valid without its one-hot; `drive_deact` / `clear_deact` set `deact_oh_q`). There is no merged kill vector to form any more -- the unit applies nothing live -- so each pin is driven bare. That lifting is a correctness property, not tidiness -- a pin added to `fetch_unit` is one edit here rather than one per driver, and a pin missed in one driver would leave a floating input in that build alone, which `--x-assign unique` surfaces as a difference nothing in the RTL explains. |
| `tb/copy_common/copy_ref.h` | The CPASYNC descriptor expanded from the SPEC, once, for the copy-engine TB family (`copy_engine`, `copy_mem_smem_cluster`) -- the peer of the two above. Restates §4.6.2's covering aligned line reads (rows in order, lines within a row in order, **no reuse across rows**, which is a spec-pinned property and therefore part of the expectation), §2.7.2's LINEAR and TILE destination addresses including the §2.2 self-keyed XOR row swizzle and §5.7's clamp-tolerant OOB drop, the descriptor's whole effect on the scratchpad as a word map, and the presented client records group by group. The group builder **refuses to overwrite on a bank collision**, returning the clash rather than silently producing an expectation the DUT's own OR would agree with by coincidence -- a group's destination banks are distinct by descriptor legality, and that is exactly what the client write form rests on. |
| `tb/common/expect_tb_failure.sh` | The mutation gate's assertion wrapper: requires both a nonzero exit AND a Catch2 assertion report. A filter matching no test is itself a failure. Used by every mutation-gated unit, through `add_rtl_mutation_gate()`. |
| `tb/mutant_drift_guard.py` | The mutation gate's *staleness* wrapper: collapses a `mutants/*_mut.sv` copy's `ifdef MUT_*` constructs to their `else` arms, normalizes the module name, and diffs the code against `core/<unit>.sv` -- comments and blank lines ignored, via `tools/comment_strip.py`. Refuses any conditional it cannot collapse -- a construct the guard cannot read is a construct that could hide drift. Registered as `rtl_mutant_drift_<unit>`, one per mutation-gated unit. |

### Per-unit TB directories

| Directory | Files | Reference |
|-----------|-------|-----------|
| `tb/gprf_file/` | `tb_gprf_file.cpp` | a flat `regs[8][32][32]` reference array under the module's input contracts (no same-address read+write; `wr_en` implies `wr_reg != 0`): power-up zeros, 1-cycle read, masked whole-warp writes, never-written x0 rows, replica coherence, the wrapper hold rule, a randomized isolation sweep |
| `tb/opcol/` | `tb_opcol.cpp` | a two-register mirror of the §4.4 stage (rank + read drive): gather/dispatch timing, the §4.7 freeze holding both the sideband rank and the RAM enables, the §6.5 `deact_*` retirement pulse riding the dispatch rank (set on a dispatched UNIT_SYSTEM op, held through a stall with the rank, falling with it), a randomized issue/stall stream |
| `tb/wb_arbiter/` | `tb_wb_arbiter.cpp` | an independent restatement of the §4.7 lattice + stall over the driven faces: each tier alone, loser-holds re-presentation, the registered `wb_stall_q`/`was_frozen_q` phasing against the equation (`wb_stall_q(w) = s(w-1)`, `was_frozen_q(w) = s(w-2)`), the fixed units' two-ranks-behind-one-face discipline modelled TB-side so the driven `fx_*` carries exactly the entry the lattice may pick, the x0 belt-and-braces (a dest-0 winner is granted but drives no GPRF write), randomized legal contention |
| `tb/opcol_wb_cluster/` | `tb_opcol_wb_cluster.cpp` | the closed-loop composed smoke: a TB-modeled §4.3 bitmap ring + unit pipelines at the §4.7 offsets drive dispatched ops back around through the arbiter and the GPRF, with continuous register-image equality on every dispatch presentation, a freeze-coverage floor, and a final 256-address sweep through the real read path |
| `tb/alu_unit/` | `tb_alu_unit.cpp` | hand-derived RV32I/§4.2/§2.6/§4.7 references (never the sim), on the four-stage (EX0/EX1/EX2/EX3, offset-6 — ledger D2) schedule: the R/I fn sweep at 1 op/cycle with four ops in flight, the PC-compare flush rule at EX3 (incl. the imm==4 direction-vs-PC counterfactual), divergent forced-fall-through + push fields, the §4.8.3 agreed-base JALR (stale inactive-lane counterfactual), the TMEMRD EX0-query/EX3-row cadence, all four JOIN outcomes incl. the N−1 drain / collision fallback / stall-stretched drain, x0 suppression, the all-ranks freeze + `was_frozen_q` dedup |
| `tb/multiply_unit/` | `tb_multiply_unit.cpp` | hand-derived §2.1/§4.5/§4.6/§4.7 references (never the sim), on the group-drain offset-13 schedule (the unit's ledger D1): all four RV32M variants value+latency+one-cycle-valid, sign corners placed across the lane groups (the drain-path extension counterfactual), x0/no-rd silent drain, non-MULTIPLY face traffic ignored, mid-drain and present-cycle `wb_stall_q` freezes (a preempted result moves to the skid rank; the result rank is not held), back-to-back ops at the §4.3 spacing (the cap-rank-overwrite / sideband-delay counterfactual), mask pass-through |
| `tb/divide_unit/` | `tb_divide_unit.cpp` | hand-derived §2.1/§4.5/§4.6/§4.7 references (never the sim), on the narrow group schedule: all four RV32M variants with the corner set (INT_MIN/−1, /0, 0/0, ±1) rotated across lanes, value + EXACT-K latency folded into every run (K = Σ over active groups of (k_g+2); the warp-wide-count and divisor-dependent-count counterfactuals), the per-group k ladder incl. the signed-magnitude rule (dividend −1: K = 24 under DIV, 272 under DIVU), fully-inactive-group skipping (group 0 alone, a single high-group lane, sparse masks) and the stale-inactive-lane exclusion, the reserved slot (due exactly 274 ticks after the face; the K = 272 case arriving already due), the NO-OVERLAP busy contract (busy held through a 60-cycle withheld take; the successor entering only after the drain), x0/no-rd silent compute with the exact K-tick busy span, non-DIVIDE face traffic ignored, freeze bursts mid-compute under a partial mask / across the due window / on the due cycle (the counter-freeze counterfactual), mask pass-through |
| `tb/reconv_stack/` | `tb_reconv_stack.cpp` | window-scoped smoke, reference hand-transcribed from spec §2.6's semantics table and drain loop — never the DUT and never the sim (an unusually load-bearing independence here, since §2.6 puts this state in the functional model, which is also the eventual L3 golden model): launch/reset convergence and the empty-stack `JOIN_NOP`, the cause-0x6 no-arm panic with the push suppressed, arm set/clear incl. the branch's exclusion from the issue-side clear, §2.6 worked example 1 (compare chain: nop → switch → merge) and worked example 3 (ragged loop, incl. the run == 1 **merge-then-switch** the two-deep cache exists for), a two-entry merge reporting `jn_drain_n == 2` and walking it out, the deep **merge-then-switch** (a spent run over a live entry — the D1 redirect) deferring across a claimed redirect channel (`rdr_busy` held two cycles: no redirect, shadow held, then completion exactly once), **two concurrent walks** whose switch-ending final pops land on one cycle and serialize on the grant (lowest index first, the loser held with its shadow), and a randomized interleaved-warp sweep with per-warp reconvergence addresses and a full mask compare every round. Both X modes |
| `tb/prim_mult8_s/` | `tb_prim_mult8_s.cpp` | exhaustive 65,536-product sweep vs. C++ integer multiply (artifact 1 vs artifact 4) |
| `tb/prim_mult33_s_p3/` | `tb_prim_mult33_s_p3.cpp` | corner (every RV32M extension boundary) + 4,000-vector random 3-stage pipelined sweep vs. 128-bit C++ multiply, plus en-gating freeze (artifact 1 vs artifact 4) |
| `tb/prim_mult18x2_s_p2/` | `tb_prim_mult18x2_s_p2.cpp` | the full corner cross-product over all four operand positions (sign/magnitude boundaries incl. both products simultaneously at -2^17, the case needing bit 36) + a 4,000-vector random back-to-back sweep vs a 64-bit C++ reference, plus the en-gating freeze and a single-cycle mid-stream deassert (artifact 1 vs artifact 4). Both X modes |
| `tb/sfu_unit/` | `tb_sfu_unit.cpp` | window-scoped smoke (15 scenarios), references hand-derived from spec §2.3/§2.3.1-§2.3.3/§4.5-§4.7 over a ~100-word hand-built image loaded through the provisional `tl_*` face — never the sim, never the DUT: all five PRE families and every POST/SYM arm with the three locked constants as literals, the ledger-D4 out-of-range WRAP against non-zero pattern words, unconfigured-descriptor RAW, x0 drain, foreign traffic, `wb_stall` bursts incl. inside the `OUTPUT_REG=0` RAM address/data window, back-to-back at exactly the minimum spacing, mask ride-through with masked-off lanes' data checked. Both X modes × both lane shapes (NUM_LANES 2 and 4, schedule constants derived from `SFU_TB_NUM_LANES`) |
| `tb/scoreboard/` | `tb_scoreboard.cpp` | window-scoped smoke (10 scenarios), reference hand-derived from spec §8 alone — never the sim, never the DUT: the N+1 visibility of both faces (every check reads the committed planes BEFORE the edge that consumes the same cycle's inputs, so a combinationally-leaked set fails on its presenting cycle), x0 on both faces (a set naming reg 0; the arbiter's x0 `cmt_valid_q` pulse releasing nothing; bit 0 of every warp's word checked zero on every cycle), per-(warp,register) independence, all three counter families with same-cycle increment+decrement composition, the LSU family's two decrement edges alone / together / together with an increment, the un-gated commit (the decrement-only traffic a stalled window produces, with no stall pin existing to defer it), and a 4,000-cycle randomized legal stream against the reference. Both X modes |
| `tb/warp_scheduler/` | `ws_sb_pair.sv` + `tb_warp_scheduler.cpp` | window-scoped smoke (77 scenarios), every expectation hand-derived from spec §4.3/§4.7/§4.9/§8 (plus §2.5, §2.7.1, §5.7) — never the sim, never the DUT. The DUT is the P43 PAIR: `ws_sb_pair.sv` is a TESTBENCH-ONLY wiring node (Verilator takes one top; the synthesizable node that carries this wiring is `issue_cluster.sv`). Covers the three-rank ELIG → SELECT → ACT schedule (eligibility evaluated at N, the pick and the buffer pop at N+1, the act-rank faces at N+2, the issue face standing at N+3) with the pick|record split, loose-RR rotation incl. the pointer advancing on idle and issue-consumed cycles, every gate class by its own diagnostic code, the bitmap's four offsets incl. the divide-vs-ALU collision 271 cycles apart and the MULTIPLY-then-SHLD adjacency the in-flight bypass owns, all four spacing countdowns (ALU's absence included), the occupancy gates incl. a 256-cycle stream that wraps the LDST counters, the per-warp gather budget, RAW/RAW/WAW + the x0 read, TWAIT/CPWAIT incl. imm=0, all four shadow-setting classes and both clear paths, the barrier (arrival, park, release, the §5.7 quiescence AND, retired-warp dropout), **wb_stall × barrier** and **wb_stall × counter-decrement** (the two interactions no sim test covers), §8's suppression and its scoping, TMEMBASE + the `tmrow_q` sideband with 12-bit wrap, the CPASYNC boundary (`cinc` + the occupancy gate + no shape sideband at issue — shape resolution is dispatch-side per §2.7.1), the TMEMRD parity gate, the SHLD reservation/deferral/unreserved trio, the fault arms and the panic inhibit + flush, and §4.8.3's fetch-ahead carve-out (padding behind a terminating ECALL issues and raises no cause-0x2 fault -- at BOTH head depths and across a `wb_stall` freeze -- with the four controls that keep the suppression narrow: an INVALID on a warp that has not ECALLed still faults, an EBREAK behind an ECALL still panics, a deactivated warp's padding is refused at the gate instead, and a relaunched warp faults again). Retimed to the three ranks: `cycle()` is one cycle, `issued()` reports THAT cycle's SELECT-rank verdict (the buffer pop) while the §4.7 offsets are measured from the ELIG cycle one earlier, `settle_act()` runs the one further cycle that makes a decision's act-rank effects readable, and the driver captures every rank's combinational faces per cycle. Three arms exist only for the pipelined shape: the sustained one-decision-per-cycle rate, the RAW/WAW bypass at the tightest possible spacing (a producer and its own next instruction on consecutive cycles, with the negative controls — a different register, a different warp, and a §8-suppressed set that must NOT block), and the TWAIT/CPWAIT holds against an in-flight counter increment. Both X modes. The entry packing, class constructors and diagnostic codes come from `tb/issue_common/issue_tb_common.h` |
| `tb/issue_cluster/` | `tb_issue_cluster.cpp` | window-scoped CLOSED-LOOP smoke (9 scenarios), every expectation hand-derived from spec §4.3/§4.4/§4.6/§4.7/§4.9/§6.5/§8 — never the sim, never the DUT. The TB is only the front end (a per-warp program model driving the head face), the un-composed units' faces, and a functional reference: `regs_[warp][lane][reg]` updated at each `cmt_*` pulse naming a program destination, checked against EVERY dispatch presentation's operand vectors through the real read path, plus a pending-plane mirror and a per-(warp,reg) writeback queue. **The ≤1-due arbiter invariant (§4.7) runs on every cycle of every scenario** — the gate `UNTESTED.md` recorded as unbuildable until the scheduler existed. Scenarios: reset quiet; the divide 279-slot vs an ALU issued 271 cycles later (refused, then admitted); the §8 minimum RAW latency measured end to end (blocked exactly 7 cycles, issuing at clear+1) and its WAW twin; the §4.9 barrier release frozen by a REAL `wb_stall` (a gather client preempting a due ALU result) and releasing atomically after; ECALL retirement through opcol's real `deact_*` with the retired warp dropping out of the release count; the divide's travel-window→`busy_q` handoff with an opportunistic drain, and a second arm where the port is held so the result becomes due at exactly ELIG+279; and an eight-warp mixed program (~2,900 cycles, TB-modeled MUL/SFU results presented at their reserved slots, randomized gather/SMEM preemption, divergent masks, issue-consumed arms, an x0 op) ending in a full read-back of the register image. Both X modes |
| `tb/instr_buffer/` | `tb_instr_buffer.cpp` | **SMOKE only** (the front end's exploration window): the reference is hand-derived from spec §4.2 alone -- the per-warp FIFO, the head-consuming scheduler, decode backpressure on a full buffer, the redirect's buffer flush -- plus the head-face producer contract stated in `issue_pkg.sv`; never read off the DUT and never off the sim's `InstructionBuffer`. Five contract points: **the face is REGISTERED** (a push, pop or flush presented during cycle N is invisible on `hd0_*`/`hd1_*`/`full_q` for the whole of N and takes effect at N's edge -- every check reads the face BEFORE the edge that consumes the same cycle's inputs, so any combinational input-to-face path fails on its presenting cycle, which is why the buffer is shift-style at all); **the producer contract** asserted on EVERY cycle of every arm via `issue_tb::check_advance` -- the same assertion the two issue-side TBs place on their hand-written face driver, applied here to the real producer -- together with hd0/hd1 legality (one entry presents as hd0 with hd1 invalid; hd1 valid without hd0 valid is never legal); **`full_q` as committed state with no same-cycle pop credit**; **same-cycle priority** (flush beats a push and a pop and discards both; absent a flush the pop composes ahead of the push, so a warp at capacity−1 that pops and pushes stays there and the new entry lands behind the survivors); and per-warp independence, flushes included. The push and flush ports are driven in their ONE-HOT form, which is what the unit now takes. **11 cases / 74,381 assertions per X mode**, both X modes |
| `tb/decode_unit/` | `tb_decode_unit.cpp` | the **authored L1 directed suite** for the §4.2 decode stage, run through `decode_cluster` (Verilator takes one top and the cluster is the real composition). Every expectation is hand-derived from spec §2, §4.2, §4.4, §4.5, §4.8.3, §4.8.4 and §8 plus the class-flag decode sources named inline in `issue_pkg.sv` -- nothing captured from the DUT and nothing read off the sim's `Decoder`, which is the whole reason this rung exists beside the equivalence gate: an error the two implementations SHARE is invisible there and visible here. Contract points pinned: **TWO registered edges** (a word on the fetch register during cycle N is captured by the rank at N's edge, is an entry in the buffer at N+1's edge, and is on the head face from N+2 -- never earlier and never later, the rank being a PIPELINE stage rather than a bubble, so consecutive words still enrol one per cycle); the decode map, one arm per instruction with every entry field asserted, every illegal arm §4.8.3 defines, the §4.4 TMMA field mux, the immediate forms at their sign boundaries, the zero-extended row/base/threshold immediates and the 5-bit shamt mask; source zeroing on every form whose source-field bits are really immediate bits; the pending/`busy_q` backpressure path; the redirect dropping BOTH staged entries and flushing the buffer in the cycle its one-hot stands, with a doomed fetch word masked by its producer on `fd_live` so it never enters the rank at all; **the in-flight exports** (`dq_oh_q` / `pend_oh_q` all-zero when a slot is empty), mirrored from the INPUTS alone by a driver-side model of §4.2's flow and checked on every cycle of every arm -- a stale bit is a warp that never becomes eligible again and a missing one is an instruction the scan does not know is coming; **the §8 pending bits that ride with the pushed entry**, driven through the plane and both narrow write ports and read back off the head face, with a plane word chosen so every check DISCRIMINATES (a bit set for a register each form must NOT read, and clear for one it must), covering the form pick, both register-file halves, the §4.4 rd-field source, a set and a clear landing on the push cycle the pre-read never saw, per-warp isolation, and the long way round through a multi-cycle stall in the pending slot; and the two-deep head face's producer contract under sustained same-warp pops. **39 cases / 60,951 assertions**, both X modes. This suite caught the decode duplication bug; a recorded 13-mutation catch table stands beside it as a one-off, unregistered result -- no mutant copies live in the tree |
| `tb/decode_equiv/` | `tb_decode_equiv.cpp`, `decode_ref_map.h` | the **RTL-vs-sim decode equivalence gate**: every field of the `ib_entry_t` `decode_cluster` produces for a 32-bit word, compared against `gpu_sim::Decoder::decode()` for the same word through the explicit mapping in `decode_ref_map.h`. A decode map is a pure function of 32 bits with no state and no sequencing, so this is the one gate in the tree that is EXHAUSTIVE over its input space rather than a sample of it. The stage is now TWO registered edges deep, which costs the harness nothing: the in-flight queue that matches words to entries simply carries two words instead of one, and the ordered word-to-entry match is untouched. Five deterministic arms: a key sweep (every opcode × every funct3 × the three architecturally meaningful funct7 values plus a random one, over several random fills), SYSTEM `imm12` exhaustive (the ECALL/EBREAK `imm12 ∈ {0,1}` test, the identity-CSR window and its neighbours, the `CSRRS`-with-`rs1 != x0` rejection, every reserved SYSTEM funct3 -- the densest cluster of legality checks in the map), custom-1 `imm12` exhaustive (the whole `imm12[11:4] != 0` reserved-bit rule plus all 16 function ids), structured random, and uniform random (mostly illegal, which is the point -- the illegal fall-through is the arm no directed test enumerates). A best-effort corpus arm over real program `.text` reports SKIPPED when images are absent. **The default CTest run is 6 of 51 arms at ~2.1 M words**; the 100 M-word `[.long]` sweep and the `[.exhaustive]` walk of ALL 2^32 words are HIDDEN by their Catch tags so neither is ever a default gate. The full 2^32 sweep has been run in both X modes and on more than one netlist the timing campaign produced, with ZERO divergences throughout -- which is what lets those shapes be called equivalent over the whole encoding space rather than merely sampled -- alongside a mutation check proving the gate non-vacuous. What it does NOT prove: that either side is RIGHT -- both are implementations of §2/§4.2/§4.5/§4.8.3 and a shared error passes silently, which is `tb/decode_unit/`'s job. A divergence is triaged against the spec before either side moves |
| `tb/instr_mem/` | `tb_instr_mem.cpp` | **SMOKE only** (the front end's exploration window): every expectation hand-derived from spec §4.1/§5.5 and `prim_ram_sdp`'s documented artifact-4 M10K semantics, never off the DUT and never off the sim's `InstructionMemory`. Seven contract points: power-up contents zero **at this depth** (the whole 8,192-word image swept, because the wrapper's own TB proves it at 256 and this instantiation is a fitter-sliced set of blocks); the read is one cycle and a word must NOT be visible during its presenting cycle (a combinational read would be a working simulation and an unsynthesizable memory, and it would collapse the §4.2 registered edge); `ren` as the backpressure hold, the held word surviving a moving `raddr`, load writes, and the write of the very word held; one fetch per cycle sustained, the output stream the address stream delayed by exactly one; load-and-fetch to different addresses independent; per-address independence; and a loaded word reading back at both ends of the image. Same-address read-during-write is **deliberately not tested** -- the wrapper leaves it undefined and §4.1 makes it unreachable. **7 cases / 10,327 assertions per X mode**, both X modes |
| `tb/fetch_unit/` | `tb_fetch_unit.cpp` | the **SMOKE tier** (the L1 tier above it is `tb/fetch_unit_l1/`): every expectation hand-derived from spec §4.2, §6.2 step 4, §6.5 and §6.6 plus the wrapper's one-cycle read, never off the DUT and never off the sim's `FetchStage`. Driven at the UNIT top because the composed front end cannot present half the contract: the fetch gate reserves a buffer slot for every in-flight stage, so `busy_q` never asserts in `frontend_cluster` and §4.2's backpressure hold is reachable only where `busy_q` / `occ_q` / `dq_oh_q` / `pend_oh_q` are driven pins. The face it drives is the current one: `im_ren` is the hold's complement, so "a warp was picked" is `im_ren && !skip_all_full`; the decode-side faces are COMMITTED, so an arm presents state on the cycle whose EDGE commits the eligibility it means to test; and `fd_live` is the valid with both dooms masked. Contract points: reset leaves every warp inactive so nothing fetches without a launch; the fetch decision at N is the fetch register at N+1; **the round-robin pointer advances every cycle regardless** -- proved indirectly, by arranging that the winner of a later scan differs depending on whether the pointer moved through the intervening skip or hold cycles; the hold's live-word guard, both halves; the redirect's same-cycle parts (address, scan mask, shadow clear) driven in the registered one-hot form the boundary register produces; the prediction map legality-qualified (the reserved-`funct3` word that looks like a backward branch must fall through); **sequential prefetch** walking a straight line with no dead slots, and a taken word **squashing the two fetches issued off the stale guess**; the eligibility bit select at its exact boundary in each reachable in-flight case, and a same-cycle pop crediting the warp a slot. `im_ren` is cross-checked every cycle against the two skip pulses' complement. **13 cases / 645 assertions per X mode**, both X modes |
| `tb/fetch_unit_l1/` | `tb_fetch_unit_l1.cpp` | the **directed L1 tier** over the `fetch_unit` top, adversarial from §4.1/§4.2/§4.8.4/§6.2/§6.5/§6.6 and from nothing else -- one arm per timing claim, with `formal/fetch_unit_sva.sv` bound in. **`step()` is a per-cycle contract monitor, not a clock helper**, so every arm polices the whole boundary while it exercises its own corner: the skip/fetch partition, `im_ren` as the hold's complement, the hold's live-word guard, `fd_live` and the one-hot twin `fd_oh_q`, the shadow clear, the residency NOR, the arrival verdict (it describes the word that stood LAST cycle and is inert with no live new word behind it), and the one-registered-edge boundary in both directions. The architectural sequence it pins is ENROLLMENT, not the fetch register: an **enrollment ledger** records every consumed (warp, PC) and an **independent model of §4.2's PC rule** -- the next word w enrolls is at `predict_next` of the last word w enrolled, unless a redirect or launch has since named w -- rides on it, so a squash that failed to fire, or fired when it should not have, breaks it immediately, while the ledger says nothing about which addresses were speculatively read. Beyond the smoke tier: **the pick's exhaustive identity**, all 8 × 256 = **2,048 (pointer, eligible-set) pairs** presented to the DUT and compared against a rotating scan -- the whole input space of the pick, run at every depth above the floor; the round-robin advance proved two-sidedly over its whole range (through skips, holds, redirect-only cycles and cycles with no warp resident); the prediction map over all eight BRANCH `funct3` values in both directions, both immediate extremes of both formats, JALR at every `funct3`, and `0x0`/`0xFFFFFFFF`; the squash arms (the two fetches off a stale guess, a squashed word crediting its warp a slot, a warp not re-selected during the verdict window losing none, a held taken word writing its target exactly once, and a warp's address advancing by four at the edge of its own fetch); §4.1's past-the-end aliasing with the PC itself untruncated; and the eligibility boundary at every size for each in-flight case -- **including two and three slots in flight, which the decode rank makes REACHABLE** where the earlier two-slot shape left the deepest arm unreachable by construction. Built at **three buffer depths** (2, 3, 4) × both X modes. **33 cases / ~108 K assertions per binary** at the default depth. A non-vacuity sweep of 11 single-change perturbations of `core/fetch_unit.sv` was caught 11/11 -- a **one-off, unregistered** result taken against an earlier shape of the unit, not a standing gate: no mutant copies live in the tree, there is no `rtl_tb_fetch_unit_l1_mutate_*` and no `rtl_mutant_drift_fetch_unit`, so re-running it means re-applying perturbations by hand |
| `tb/frontend_cluster/` | `tb_frontend_cluster.cpp` | **SMOKE only**: the whole front end from a preloaded image and a launch pulse to the head face, every expectation hand-derived from spec §4.1/§4.2/§6.2/§6.5 plus `issue_pkg.sv`'s head-face producer contract. Its header states the **three shape facts every cycle count in it rests on**, each owned by a member unit rather than by the spec: the TRANSIENT BOUNDARY REGISTER (a redirect or retirement takes effect the cycle after it is driven, and in the drive cycle the named warp is an ordinary warp that may still be picked from its stale address), the DECODE RANK (a word standing in the fetch register at N is an entry at N+2, and the rank is an in-flight stage in §4.2's capacity gate), and NO NEXT-PC BYPASS (a fetch issued while the warp's own previous word is in flight uses `pc + 4` and is squashed if that word predicts taken, the target arriving two cycles after the word stood). Two standing cross-checks run on EVERY cycle of every arm, and they are what this top adds over the unit TB: **(A)** whenever the fetch register is valid, `fd_instr_q` must be the image word at `fd_pc_q`, doomed and squashed words included -- the register's contents are what they are, and it is the consumers that treat a dead word as absent; **(B)** the DUPLICATED PREDECODE agrees -- fetch's `arr_taken`/`arr_next_pc`, matched against the word the register held LAST cycle and qualified by that word having been live and new, and decode's independently stamped `predicted_taken` on the entry built from the same word, both checked against the TB's own §4.2 policy, with the verdict's INERTNESS behind anything else checked in its own right. The TB carries its own model of liveness and freshness (the two dooms and the decode hold), derived from §4.2 and those shape facts -- the DUT exports neither. Arms: launch fills one warp in program order and the gate stops it at exactly the depth accounted for (buffered, in the rank, or in the register); the scan walks the resident warps round-robin and each warp's stream stays ordered under sustained pops; a redirect flushes the buffer, both staged entries and the doomed word together and refetches from the target; a taken word squashes the sequential guess behind it; residency clears on the retirement pulse. **6 cases / 648 assertions per X mode**, both X modes |
| `tb/sm_outer_cluster/` | `tb_sm_outer_cluster.cpp` | **CLOSED-LOOP SMOKE, and the first TB in the tree that runs REAL RV32 PROGRAMS**: an image is loaded through the §4.1 port, a launch pulse goes out, and every word from there is fetched, decoded, selected, collected, executed, arbitrated and committed by the real units. Every expectation is hand-derived from spec §2.1's formats, §2.3's TLOOKUP, §2.6's divergence semantics and drain loop, §4.2/§4.3/§4.5/§4.7, §4.9, §6.2-§6.5 -- the programs are assembled from the field layouts, never by a tool. **Architectural results are read back through the DISPATCH FACE**: a probe `ADD x0, rs1, rs2` reserves no writeback slot and sets no scoreboard bit, so its `dp_op_a_q`/`dp_op_b_q` are `gprf_file`'s read-data registers for the committed values -- and because §4.3's branch shadow makes a wrong-path dispatch impossible, the per-warp sequence of `dp_bundle_q.pc` is an EXACT execution trace (bounded exception: ECALL is not shadow-setting, so up to three padded NOPs follow it). Standing per-cycle invariants: **never both redirect claimants on one cycle** (the plain-OR merge's whole soundness argument), §4.7's <=1-due with all THREE fixed clients real, one grant per cycle with the gather winning tier 1, one pop per cycle from a warp with a valid head, nothing issuing on a frozen cycle, **no INACTIVE warp issuing**, and no panic on either face. Scenarios: reset idle; an ADDI/ADD chain to retirement; taken/not-taken branches with an exact redirect list; MULTIPLY, DIVIDE and TLOOKUP through their real units; the three §6.4 identity CSRs; a **three-level ragged divergence** whose 24-instruction trace, 9-step mask history and 6 redirects (5 ALU + the one ledger-D1 walk redirect) are all asserted exactly; the redirect-collision arm (that divergence against seven mispredicting warps, 19 ALU claims + 1 walk claim, nothing lost); §4.9's barrier at full residency and at a PARTIAL 2-of-8 launch; eight interleaved warps with distinct register images; and a writeback-stall storm. **13 cases / 152 assertions per X mode**, both X modes. Yield: **one DUT bug** -- the `warp_scheduler` redirect/stale-verdict defect (see its section) |
| `tb/gbar_sync_node/` | `tb_gbar_sync_node.cpp` | window-scoped smoke (10 scenarios) for the §4.9.1 join, every expectation hand-derived from §4.9.1 and the unit's header — never the DUT, never the sim: reset arms the node silently and the first all-ready window still fires; a partial join (one SM parked, one neither ready nor retired — §4.9.1's deadlock, a program contract) never fires; an ALL-RETIRED machine never fires, while one parked SM beside a retired one does; exactly one pulse per epoch while the registered readies linger behind the release (the double-fire a level-AND would produce); the pulse is one cycle wide; the re-arm needs EVERY SM's ready seen low since the fire, including the case where the two SMs' not-ready windows never overlap (the per-SM sticky record's reason to exist); a retired SM is cleared at the fire itself rather than waited on forever; a retired-but-NOT-DRAINED SM holds the grid while its sibling is ready and the join fires exactly once when its drain rises (§4.9.1's DONE arm — `all_inactive` alone would release before that SM's stores landed); and an all-retired machine never fires whether drained or not, so the drain plane cannot become a second way to satisfy `\|ready`. Both X modes |
| `tb/mem_port_splitter/` | `tb_mem_port_splitter.cpp` | window-scoped smoke for the §6.8 port seam, every expectation hand-derived from §5.6.1's Avalon contract and the unit's own documented invariants — never the DUT and never the sim, which has no counterpart here. A stimulus master drives the upstream face while `NUM_CHANNELS` slave models with INDEPENDENTLY SEEDED latency and `waitrequest` storms serve the downstream planes: uniform latency would make the reorder path dead code, so the skew is the condition under which the smoke means anything. The golden model is a trivial issue-order queue. What the smoke actually covers (4 cases / 1,404 assertions): the issue-order presentation with per-beat DATA checks against the slaves' pattern function (every read's beats in ticket order, exactly `LINE_BEATS` per read), the routing map with command-count conservation (every command on its address's channel, downstream count equal to accepted-upstream count), write bytes landing in the reference memory under their enables, one directed admission-gate arm (a new burst's beat 0 taken at the face but held in the input skid at exactly `MAX_OUTSTANDING_WR` with completions withheld, the registered stop standing against beat 1 until released), `idle` sampled low-while-outstanding and high-after-quiesce, and the single-channel comeback arm. The smoke build carries the SVA bind, so the checker rides its cycles too. Both X modes |
| `tb/mem_port_splitter/` (directed) | `tb_mem_port_splitter_directed.cpp` + `splitter_directed.h` | **the L1 directed suite** (the window-closing authoring pass): 8 cases / 405,258 assertions per X mode over two elaborations (C=4 and the degenerate C=1), both faces driven by hand off the shared scenario library, with the SVA bound in on every cycle. The cycle-exact claims that cannot be every-cycle invariants live here: the cut-through/work-conserving presenter (a head-channel beat presented at exactly T+2, back-to-back beats, a channel gap neither widened nor absorbed); the registered stop's lag on both edges (a second request to a stalled channel taken at the face and parked, the stop rising the next cycle and refusing even a request for an idle channel behind it, the parked beat admitted the cycle the channel frees and the stop falling the cycle after); the admission-gate arm extended past the smoke's (a READ accepted and fully returned while the write counter stands at the bound — reads are never gated; the held burst's beat 0 parked uncounted, admitted the cycle after one completion with beat 1 taken the cycle after that and beats 2–3 one per cycle behind it, all at the bound; 16 whole bursts admitted); the guaranteed-accept worst case (`/UNTESTED.md`'s named claim: one withheld read + 11 on one channel = 44 beats buffered, zero presentations until release, then all 48 in issue order); `up_waitrequest`/`idle` equality against the bench's own shadow every cycle; reset + full quiesce; and the seeded constrained-random storm against a golden reorder model (2 seeds × 4,000 cycles at C=4, 1 × 3,000 at C=1). Two stimulus-side drafts were themselves caught by the checker's `a_up_cmd_held_under_wait` (a withdrawn refused command) — the assumptions police the bench too. Both X modes |
| `tb/mem_port_splitter/mutants/` | `mem_port_splitter_mut.sv` + `tb_mem_port_splitter_mutant.cpp` | 7 `ifdef MUT_*` arms, code-identical to the unit outside the points (`rtl_mutant_drift_mem_port_splitter`): CH_DECODE_SHIFT, SKID_ROOM_ANY, NO_WR_HOLD, ADMIT_EVERY_BEAT, PRESENT_ANY_CHANNEL, TICKET_POP_EARLY, IDLE_NO_WR — each pre-registered against the named directed scenario that kills it AND independently re-killed with the SVA checker as the sole judge (the non-vacuity proof). Baseline (no define) green at 316,217 assertions |
| `tb/avl_axi3_bridge/` | `tb_avl_axi3_bridge.cpp` | window-scoped smoke for the §5.6.2 seam (7 cases / ~29 K assertions per X mode), every expectation hand-derived from the module's contract A-I1..A-I7 and the AXI3 ordering rules — never the DUT, never the sim (no counterpart exists). **The first two-clock TB in the tree**: the SM and AXI clocks run at the deployment ratio 250:450 (5:9 in ticks, coincident once per 90), so every CDC crossing drifts through all nine phase alignments; each domain follows the drive→eval→observe→edge→post_edge discipline against its own clock. The bench plays one splitter channel plane upstream (held commands, LINE_BEATS-beat bursts over a held address) and the `axi3_slave.h` model downstream. Covers: reads whole and in issue order under ready jitter + latency + gaps, data equal to the acceptance-time overlay; writes landing under per-beat strobes with exactly one `wr_complete` each; the A-I1 hold (same-line read refused 60 straight cycles against a parked BRESP, different-line read flowing past, the slave's own ordering monitor armed throughout, the released read observing the written bytes); the admission gate binding at exactly `MAX_OUTSTANDING_WR`; `idle` low-in-flight / high-after-quiesce; the SLVERR sticky observable; and a 120-op mixed storm (which never writes a line with a read outstanding — the bridge deliberately does not order that direction, and the SM cannot produce the race). Built in the passthrough shape (`-GSLICE_REMAP=0`), both X modes |
| `tb/cl_core/` | `tb_cl_core.cpp` | **the composed F2 lifecycle smoke** (window-scoped), and the first gate anywhere that runs MULTIPLE LAUNCHES ON ONE POWERED-UP INSTANCE — every prior launch path constructs a fresh Verilated instance per launch. The lifecycle chain is the first case, driven EXACTLY AS THE HOST WILL (ocl CSR pokes, dma_pcis load bursts, results from the AXI3 slaves' one shared map — no bare-port driving anywhere): geometry/ID register discovery → the identity-witness kernel (2 SMs × 2 warps × 32 lanes through the splitters and bridges, per-port latency skew keeping the reorder cores live) with CYCLE_COUNT and GBAR_CYCLES read back → the config gates while DONE (a load burst answered SLVERR + sticky LOAD_ERR, a slice-map write refused + sticky CFG_ERR — both stay IDLE-only) → CTRL.RESET (quiesce → soc reset → TMEM sweep, stickies cleared) → the GPR-ZERO WITNESS kernel (stores x17, which launch 1 dirtied to a nonzero witness word in every launched lane; 128 zero readbacks = the §6.3 relaunch sweep working) → RESET → an EBREAK kernel (STATUS.PANIC with DONE, PANIC_SM=0 first-fault, PANIC_CAUSE=0 — r31 itself swept — and PANIC_PC=0, the pf-face export gap this TB caught) → RESET → the identity kernel again at a fresh base (full recovery). A second and third case cover **the HBM data window**: the round trip that is the path's whole point (the host stages a 2 KB pattern through the window pre-launch from a 64-byte-aligned but NOT 512-aligned base — the shape that runs the burst chopper's every arm: a short first sub-burst, three full 16-beat ones, a short tail, and the retirement walk between them, on the write and again on the read-backs; an 8-warp copy kernel `lw`/`sw`s it lane by lane; the host reads the results back THROUGH THE WINDOW at DONE, with a window read checked byte for byte against the shared-map peek), the while-BUSY admission refusal (the sole hardware enforcement of §6.7's exclusive-access rule now that the mux grant is drain-driven: a data-window write poked between START and DONE is answered SLVERR and reaches no memory), and the refusal arms (a misaligned start and a burst spanning out of the 16 GB window are each consumed and answered SLVERR with nothing reaching memory and no sticky bit set; a refused read still returns its full beat count; the image window still behaves on the same widened face). Three further cases cover **the START-from-DONE relaunch and the panic halt**: a relaunch of the same image with new arguments and NO reset (the second launch delivers the source words the host REWROTE through the data window while the machine sat in DONE — a stale L1 would hand back the first launch's — and its GPR-zero witness reads 0 where the first launch left a nonzero x20, then a changed image is refused from DONE and runs after a RESET); START refused while RUNNING (CFG_ERR, the running copy kernel unharmed) and from PANICKED (CFG_ERR, the machine stays PANICKED, the launch registers unwritable), recovery through RESET; and **the §6.8 panic halt** — SM 0 faults after a countdown while SM 1 spins in an endless store loop, and SM 1's issue pops (the per-SM `hd_pop` plane and the CSR's `panic_issue_inhibit`, made readable in this build alone by `tb/cl_core/cl_core_probe.vlt`, never an RTL edit) must stop within the control pipes' round trip (2 × (LINK_STAGES + 1) cycles at the CSR end) of the inhibit, with SM 1's counter in memory frozen once its pre-halt stores drain. Port 0's slave model carries the `muxed_port` flag; the other seven stay strict. Every expectation hand-derived from §2.1/§5.6.2/§6.1.1–§6.8; two real clocks at 5:9; both X modes. Its RV32 encoders, witness kernel bodies and plane <-> view copies live in `tb/mem_common/` (`rv32_witness_kernels.h`, `axi3_planes.h`), shared with the CL-core harness |
| `tb/sm_top/` | `tb_sm_top.cpp` | **STRUCTURAL SMOKE over the whole SM.** Its job is narrow by design -- prove the composition is WIRED, not that the SM is correct; the behavioural S0-S3 ladder (loads, stores, shared-memory ops, CPASYNC, TMMA through the shims and clusters) belongs to the harness phase. Every expectation is hand-derived from spec §2.1's formats, §2.3's TLOOKUP, §4.7's arbiter contract, §5.6.1's Avalon contract, §6.2/§6.3/§6.4/§6.5 -- never off the DUT and never off the simulator. Architectural results are read back through the DISPATCH FACE, the `tb/sm_outer_cluster/` technique. The sharpest standing invariant is **the Avalon master must never present a command**: no program here executes a memory operation, so `avl_read`/`avl_write` rising is a crossed dispatch-shim self-select or a spurious unit start -- the single best mis-wire detector this composition has. Beside it: never both redirect claimants on one cycle, one writeback grant per cycle with the gather winning tier 1, at most one pop, no INACTIVE warp issuing, nothing issuing on a frozen cycle, and no panic on either face. Scenarios: reset leaves every member idle with all thirteen status/quiescence folds at their idle values; a PARTIAL 2-of-8 launch makes exactly the named warps resident; an ADDI/ADD chain retires with its result probed; the §4.1 image port, the §2.3.3 SFU table image and the §6.3 argument preload all reach their units through one TLOOKUP program; and eight interleaved warps retire with distinct register images. **5 cases / 105 assertions per X mode**, both X modes. Yield: **no DUT bug** -- the two defects this composition surfaced (the TMEMRD round-trip off-by-one and the §5.2.1 `x0`-drop leak) were both found by wiring review, not by this TB |
| `tb/sm_top_harness/` | `tb_sm_top_harness.cpp` | **THE S0-S3 BEHAVIOURAL SMOKE**, and the first TB in the tree that drives the SM the way a HOST does -- a parsed `ProgramImage`, a §6.3 preload, a §6.2 launch pulse, an external memory that really stores what the kernel writes, and §6.5's drain predicate deciding when the kernel is done. It links the `harness/sm_top/` library rather than driving pins itself, so the launch surface it exercises is the one a runner RTL backend will use. What it adds over `tb/sm_top/`: that composition proves the SM is WIRED on programs chosen so the Avalon master must never wake up; this one proves it COMPUTES -- stores land in external memory at the addresses the kernel names, a load reads back what an earlier store put there, the register file holds the values the program derived (read through the `.vlt` probe, not inferred from the dispatch face), and the machine settles with every structure drained AND the bus quiet. Every expectation is hand-derived from §2.1's formats (assembled from the field layouts, never by a toolchain), §5.3's write-through/no-write-allocate policy, §5.4's store->load ordering, §6.3, §6.4 and §6.5 -- never off the DUT and never off the simulator. Arms: an ADDI/ADD chain end to end with x1-x6, x0, an untouched register and an unlaunched warp's file all checked; the store-stride loop's 256 words plus both region boundaries; the store/load round trip with a LANE ROTATION between (a rotated, not identity, coalescing pattern, so a load returning its own lane's value or a stale line folds to a different sum), cross-checked in memory AND in the register file; four warps retiring an arithmetic kernel with per-warp §6.4 identity; EBREAK reporting a panic on the issue face; §4.8.3's fetch-ahead carve-out end to end (a terminating ECALL with `unimp` as the very next word runs to completion with no panic -- the shape every compiled program's epilogue has); and a self-branching kernel timing out (the NEGATIVE arm of the completion predicate -- without it a predicate that never fires looks like a slow kernel). The standing invariants of `tb/sm_top/` run inside the harness on every cycle. **8 cases / 1,900 assertions per X mode**, both X modes, all arms passing. Yield: **two defects** -- the two drain-predicate failure modes, and the multi-warp entry mis-tag whose root cause turned out to be `lsu_agen`'s add-rank pin read (fixed 2026-08-22; the four-warp store arm is the regression guard and no longer carries `[!shouldfail]`) |
| `tb/prim_mult8_s_p3/` | `tb_prim_mult8_s_p3.cpp` | artifact 1 against artifact 4: the exhaustive 65,536-product sweep through the 3-stage pipe, `en` freezing all three stages together, a 20 K-cycle random `en`/`b_en` stream against a reference model of the separately enabled weight register, the latency in both directions (the product on `p` after exactly the third edge and on no other), and a frozen edge with `b_en` high leaving `b` uncaptured. Both X modes |
| `tb/prim_ram_sdp/` | `tb_prim_ram_sdp.cpp` | the documented M10K semantics: power-up zeros, the `OUTPUT_REG` latency table, the "`rdata_q` only moves on an accepted read" hold rule. Same-address RDW is **deliberately not tested** -- the contract leaves it undefined |
| `tb/prim_ram_sdp_be/` | `tb_prim_ram_sdp_be.cpp` | the same documented-M10K-semantics reference plus the byte-enable delta: every one of the 16 masks over a fresh background, each single lane in isolation, a 2,000-write random stream against a software merge model, `wen` gating the write whatever `wben` says, and `wen && wben == 0` as a defined no-op (specifically not a zero-fill); plus three artifact-4 timing cases from the settle pass: the read output moving only at a clock edge (both `OUTPUT_REG` values), a masked write visible to the **next accepted** read (the tightest case the mixed-port contract does define), and neighbour-address independence. Same-address RDW is **deliberately not tested** -- masked lanes included, the contract leaves the whole word undefined |
| `tb/prim_ram_mlab/` | `tb_prim_ram_mlab.cpp` | the documented MLAB semantics, and specifically the clauses that differ from `prim_ram_sdp`: power-up presenting all-zero CONTENTS through an unregistered output, the read following `raddr` **within the cycle** (no clock edge between address and data), a write visible to a read the cycle after its edge, address independence, one write plus one NON-COLLIDING read every cycle, and `rdata` having **no state of its own** (no enable, no hold). Same-address RDW is **deliberately not tested** -- the contract leaves it undefined and states it as an obligation on the consumer |
| `tb/pipe_delay/` | `tb_pipe_delay.cpp` | the documented contract at WIDTH=8/DEPTH=4; the `DEPTH=0` passthrough branch has no instance in the tree and is not covered |
| `tb/prio_lowest_oh/` | `tb_prio_lowest_oh.cpp` | the encoder's contract against `v & -v` as an independent reference: EXHAUSTIVE at WIDTH 8 (all 256 inputs), and at WIDTH 32 every single-bit vector, every adjacent pair (the cases that separate "lowest" from "highest"), the two ends, all-ones, and a 20 K randomized sweep mixing dense and sparse vectors; the zero-in/zero-out clause explicitly at both widths. Both widths in one binary (separate elaborations), both X modes |
| `tb/rr_ptr/`, `tb/skid_reg/`, `tb/wrap_counter/` | `tb_{rr_ptr,skid_reg,wrap_counter}.cpp` | smoke against each module header's contract: `rr_ptr` against a modulo counter at N 8 and N 5 (`clr` beats `adv`); `skid_reg` against a queue of the words taken under random offer and stall; `wrap_counter` at `WIDTH` 4 / `LAST` 9 (reset, enable-gated step, wrap at `LAST`) |
| `tb/fifo_ram/`, `tb/fifo_reg/`, `tb/fifo_mlab/` | `tb_fifo_{ram,reg,mlab}.cpp` | the same `fifo_common` scenarios, instantiated per module (`fifo_mlab` at its own legal-DEPTH parameterizations — 4/8/16/32, the last the MLAB ring's full-bank shape) |
| `tb/fifo_equiv/` | `tb_fifo_equiv.cpp` | the **interchangeability claim** checked directly: one stimulus, all three DUTs, every registered output compared every cycle -- the one property no unit TB can establish alone |
| `tb/tensor_array/` | `tb_tensor_array_common.h`, `tb_....cpp`, `tb_..._mutant.cpp`, `mutants/tensor_array_mut.sv`, `mutants/tensor_dpu_mut.sv` | values against an independent restatement of the §4.6.1 port mapping, itself cross-checked against `execute_tmma_tile()`; the RTL-truth constants (port entry -> output flops 1 + 3 + 2 = 6) for timing; per-cycle expected output streams compared on the whole output face (valid low on every cycle with no expected row, every output held on a frozen cycle). Fourteen scenarios: reset mid-run, latency from idle, back-to-back tiles on rotating slots, one slot only, abutting runs repeating and changing slots, gapped runs, signed extremes, a one-hot orientation tile, abutting seams with alternating weights, 200 randomized tiles, stall storms, forced freezes on commit cycles and tile boundaries, a frozen commit of every length 1..7, and one freeze at every logical cycle of an abutting pair. **The plane contract** is enforced on every cycle: every weight plane carries random garbage except on a run's unfrozen commit cycle, where only the run's slot carries its tile, and the activation data and slot are garbage between beats. Run at four shapes (`A_IN_REPL` 4, 1, 16; `SLOTS` 4) in both X modes, plus a negative test that the bound checker rejects a slot change inside a run. **Mutation gate**: 21 arms over both mutant copies (15 in the array, 6 in the dot-product unit, selected by `MUT_DPU`), each killed by a named scenario, with a drift guard per copy |
| `tb/tensor_mem/` | `tb_tensor_mem.cpp` | oracle `FunctionalTensorMemory` for architectural state; the pinned RMW/read-port schedule for timing; stalls injected transparently |
| `tb/tensor_cmd_fe/` | `tensor_cmd_fe_model.h`, `tb_..._common.h`, `tb_....cpp`, `tb_..._mutant.cpp`, `mutants/tensor_cmd_fe_mut.sv` | the contract restated as **two queues** |
| `tb/tensor_stage/` | `tensor_stage_model.h`, `tb_..._common.h`, `tb_....cpp`, `tb_..._mutant.cpp`, `mutants/tensor_stage_mut.sv` | the contract restated as a fill engine, a slot ledger, an admit queue, a swizzled activation read-out and the weight planes, compared row by row wherever a fill has written them; two scenarios go further and pin an **explicit** expected sequence written from the spec text and `isa.h`. Two more pin the plane's schedule at `SLOTS` 2 and 4: a refill decided on its computed cycle behind the hold, each refilled row showing the old tile until the read that carries it lands and the new tile from that cycle ("not whole one cycle earlier" included), every other plane unchanged throughout; and the same with frozen cycles placed on pending weight writes. 19 mutation arms, six of them on the plane (a weight write that ignores its freeze replica, lands un-swizzled, lands a cycle late or in both slots, and a slot released one or two cycles early) |
| `tb/tensor_seq/` | `tensor_seq_model.h`, `tb_..._common.h`, `tb_..._echo.h`, `tb_....cpp`, `tb_..._mutant.cpp`, `mutants/tensor_seq_mut.sv` | the contract restated in **absolute cycle numbers** rather than the unit's two countdowns. `tb_tensor_seq_echo.h` stands in for `tensor_stage`'s read-out, answering the DUT's own index port with a slot/row-keyed pattern, against which the beats and `a_row_slot_q` are checked. Two scenarios pin the slot changeover from S alone at `SLOTS` 2 and 4: on back-to-back tiles of alternating slots, beats 13..15 still carry the current tile's slot after the next commit and beat 0 of the next run carries the next tile's, and a three-cycle freeze swept across the changeover leaves every beat on its slot. 19 mutation arms, five of them on the slot pipe (one stage short or long, not freeze-gated, taken from the live head, loaded at the take) |
| `tb/tensor_drain/` | `tensor_drain_model.h`, `tb_..._common.h`, `tb_....cpp`, `tb_..._mutant.cpp`, `mutants/tensor_drain_mut.sv` | the contract restated as an **absolute-cycle event map** built the moment a descriptor is seen |
| `tb/smem_bank_array/` | `tb_smem_bank_array.cpp` | the `prim_ram_sdp` contract carried up through the port flattening: power-up zeros over all 8192 words, the 1-cycle read checked in **both** directions (nothing at the port before the edge, the row there after exactly one), sustained one-read-per-cycle throughput alongside a full-rate write stream, the `rd_en`-low hold across writes to the very row held, and bank/row independence under one-hot enables and per-bank row ports. Same-row RDW is **deliberately not valued** -- only that the write landed |
| `tb/butterfly_net/` | `tb_butterfly_net.cpp` | the module's stage semantics restated as arithmetic over positions -- XOR permutation, forced duplication, and the merge winner as a set operation (the group of a destination, its highest-indexed VALID member). Both parameterizations are Verilated into the one binary (32 b duplicating, 42 b merging, `STAGES` = `smem_pkg::NET_STAGES` = 4), because the semantics differ by parameter, plus BOTH of them again at the register rows the scratchpad runs them at (write `INPUT_REG = 1` + `PIPE_MASK = 4'b0100`, read `INPUT_REG = 0` + `PIPE_MASK = 4'b0010`) -- two scenarios of pure equivalence: random vectors driven back to back under changing controls must each emerge, `INPUT_REG + $countones(PIPE_MASK)` cycles later, byte-identical to the combinational instance's answer for that same vector, which is the travel-with-payload claim. The write arm is where `INPUT_REG` is pinned: one input rank and ONE cut, total latency 2 -- a network that ignored the parameter would deliver a cycle early and one that spent two would deliver a cycle late, and the vector-by-vector compare pins that it changes nothing else; the read arm is the `INPUT_REG = 0` half of the same claim (an adjacent pair differing ONLY in controls is the vector that separates it from a network reading its control port at the far end; the read arm makes that pair a pair of all-FORCED broadcasts, the scratchpad's exact hazard of delivering a successor's elected bank to a predecessor's lanes). Both are checked because a claim about the merging form says nothing about the duplicating one. The load-bearing vector is the **two-forced-bit** case with valid sources at forced-bit patterns 01 and 10: hi-first steering under a high-bit-first stage order would deliver the 01 side, so that one vector separates the shipped convention from its mirror image |
| `tb/smem_route_detect/` | `tb_smem_route_detect.cpp` | two independent references. `gpu_sim::smem_fixed_mapping_fast_path()` is linked in and asked the same question about the same addresses -- they must agree bit for bit, because the sim charges the occupancy the RTL then takes -- and the named idiom vectors (identity, XOR swizzle, broadcast, segmented broadcast, rotation, per-phase row split, within-phase row straddle, force-bit multi-row, partial mask) state what the answer OUGHT to be from the pattern alone, so a shared mistake is still visible. Two scenarios are the LANE PHASES rule itself: phases naming DIFFERENT rows are still fast (the split falls exactly on the phase boundary, so each phase is row-uniform on its own), while rows differing WITHIN one phase are load-slow (that phase alone is non-uniform) -- the vector pair that separates the per-phase row rule from a whole-access one. Every fast verdict is additionally **replayed through the network rule**: a detector that answered "fast" with wrong controls would pass a verdict-only test and corrupt every access. Because the DUT emits FOLDS rather than a verdict, the TB's `detect()` restates the consumer's arm-cycle combine once (mirroring `smem_unit`'s `arm_*` equations) and every check downstream of it reads the verdict exactly as before |
| `tb/smem_serial_drain/` | `tb_smem_serial_drain.cpp` | the object under test is an **iteration** -- seed the residual, apply `residual &= ~serve`, count -- gated against `gpu_sim::smem_distinct_word_count()`. One election is TWO evaluations, the harness standing in for the consumer's `lw_word_q`: read `leader_word` out of the gather half, drive it back in on `lw_word`. Each election's own contract is checked at every step: serve a non-empty subset of the residual, the leader the lowest residual lane, serve exactly the residual lanes carrying the leader's word, and the routing fields that word's low bits. One scenario drives a leader word the gather half did NOT produce, which is what separates a genuinely registered boundary from a serve half that re-derives its own leader. The duplicate-word winner is not this cell's and is not checked here -- `tb/smem_unit/`'s slow-store scenario pins it where it is elected |
| `tb/smem_unit/` | `tb_smem_unit.cpp` | **SMOKE only** (the unit's exploration window): one vector per path -- a fast row load, a fast bijective two-row store, a force-bit multi-row slow store, a slow broadcast load, an x0 drop, a routed engine client write, and a **cross-phase duplicate store** (the higher lane phase's write overwrites the lower's, pinning the LANE PHASES ordering commitment against the network's own within-phase winner rule) -- each checked on values against a mirror applying the functional rule (ascending lane order, out-of-range lanes dropped, inactive lanes zero) AND on the schedule, `busy` across `t+1 .. t+n+1` with the result first readable at `t+n+2`, `n` stated by the scenario through the four service-count helpers rather than read from the DUT |
| `tb/tensor_smem_cluster/` | `tb_tensor_smem_cluster.cpp` | the **composition**, not either half -- every scenario is a claim that is false of one unit alone. The read-port grant excluding a SIMT load (each side asserted one direction of it at unit scope; only here are both wires present, and a standing per-cycle invariant requires a held grant and an in-flight load never to coexist); a busy port deferring the acquisition by **exactly** its own window; operands arriving out of real banks (a tile checked against `execute_tmma_tile` / `FunctionalTensorMemory` through the replay generator, a TMEMLD burst against `generated_tmemld_row`); and the two bank ports running concurrently -- a SHST drain and an engine row write each landing inside a held stream grant without disturbing the fill. The delay measurements are **differential**: the same op runs once against a free scratchpad and once behind a hand-placed busy window, and both the acquisition and the completion must move by the window's length -- so no absolute-cycle model is needed and a composition that ignored the busy predicate fails with a delta of zero. RDW is avoided **by construction** (every concurrent write targets a bank row the fill does not read) rather than valued |
| `tb/tensor_core_cluster/` | `tb_tensor_core_cluster_common.h`, `tb_....cpp`, `tb_..._mutant.cpp`, `tensor_core_cluster_probe.vlt`, `mutants/tensor_core_cluster_mut.sv` | the directed L1 tier over `tensor_core_cluster` itself, with a harness scratchpad model (a read on cycle t presents its row on t+1) so every operand byte and every freeze cycle is the scenario's. Timing is the spec §4.6.1 cycle table anchored on the fill's first read at the outer port (S = R + 8): takes, beats, the commit, array exits, presented writes and completions compared as exact sets on a logical clock that does not advance on frozen cycles; values by reading back all 512 TMEM rows against `execute_tmma_tile()` / `FunctionalTensorMemory`. Scenarios: reset, a cold TMMA in each half, six back-to-back tiles on alternating slots, a freeze matrix around row 0's beat and the commit, an idle-gap sweep 0..17 with tightest-lead starts, moves between tiles, the slot-hold bound, clamped rows, and a freeze storm. **Every tensor unit's bound checker and the cluster checker are in the build**, so each unit's driver assumptions are checked against its real neighbour. The `.vlt` makes the internal nets and the checker's `hit_*` counters readable in TB builds only; the testbench requires each targeted cover to have been reached. **Mutation gate**: 10 arms in a mutant copy of the cluster node (slot wired from the head or from the index leg, planes swapped or late, zero-extension at the array exit, the array or the drain out of the freeze or freezing a cycle late, a burst return counted as a beat, TMEMLD beats reversed), with a drift guard. One scenario is registered hidden (`[.]`): abutting accumulates at base-row distances 13 to 15, the open `tensor_mem` hazard recorded in `resources/project_status.md` |
| `tb/l1_data_array/` | `tb_l1_data_array.cpp` | **SMOKE only** (the unit's exploration window): a self-contained C++ reference model that carries **its own copy of the array** -- 256 lines of 32 words, all zero at power up per the wrapper's documented state -- so a store's effect is valued the only way it is observable, by reading the line back. Extraction rotates the addressed byte down to bit 0 and size/sign extends it; a store applies active lanes onto the STORED line in ASCENDING order -- **one legal outcome under §5.2, not the contract** -- and bytes no lane names are simply never assigned, which is the byte-enable contract stated as code. **§5.2's undefined bytes are tracked, not assumed away.** The model carries an `undef` byte-mask beside every line (and beside every beat, for the tap) marking each byte two or more ACTIVE lanes named with DIFFERING values; ascending order is exact everywhere else, so an ordinary sweep compares byte for byte with nothing masked. An undefined byte is skipped by the DATA comparisons and **by nothing else** -- its BYTE ENABLE is still compared exactly, because the enable side is an OR and the byte IS written, so a collision that stopped driving a byte, or took a neighbour with it, still fails. The per-line set is REPLACED (not accumulated) by every store that enables the byte, so a later agreeing store makes a formerly undefined byte defined again; and because the whole-warp effect is derived from the same per-beat record builder the tap check uses, a CROSS-BEAT collision shows at the line while each beat's own tap stays perfectly defined. **The sweeps never generate a collision** -- §5.2's rule is software's obligation, so the store generator gives every lane a distinct naturally-aligned slot of the line (`OpGen::disjoint_offsets`, a partial Fisher-Yates over `LINE_BYTES / size` slots, which always covers 32 lanes and degenerates to a word permutation at word size), ruling collisions out within a beat and across beats; sub-word sizes still put several lanes in one word on DIFFERENT bytes, which is not a collision and must all land. Loads are unconstrained -- two lanes reading one byte is not a conflict. A sweep asserts `undef_bytes == 0` at the end, so a generator that started producing disagreeing collisions is caught rather than silently masking its own comparisons. The TB is also **the fill skid's model**: it presents `fill_beat_data_q` and advances its own head on `fill_beat_taken`, so an install that popped the wrong number of beats underruns the harness rather than passing quietly. Coverage: randomized sweeps of all three ops over a small row pool so stores and reads collide on the same line (fills read back through a following GATHER, gathers off seeded rows, stores read back), plus directed cases for a single-byte store leaving all 127 other bytes intact, two lanes landing different bytes of one word (NOT a collision -- a merge resolved per word rather than per byte fails here), the **same-beat and cross-beat collision scenarios stating BOTH halves of §5.2**, two inactive-lane independence cases, and power-up zeros. Each collision scenario runs an AGREED arm and a DISAGREED arm over a row pre-installed all-zero (`install_zero_line`, so "the byte WAS written" is checkable against a sentinel every contender differs from, including a value the OR fabricated out of two lanes' data). The agreed arm masks NOTHING -- the carve-out makes the collision fully defined, so the value is pinned absolutely and the colliding word's neighbouring bytes say the collision does not smear sideways. The disagreed arm masks exactly the one colliding byte, asserts `check_undef_set` as an EQUALITY over all 128 bytes (so a scenario that marked the wrong byte, or marked none, fails), and still compares every adjacent byte, every other lane and the byte's ENABLE exactly -- the undefined byte must not become an untested line. The same-beat case adds a **compose-only** arm: the tap publishes the collision while the array must not move, gathered before and after. **Every schedule pin derives from the granted op's own §5.3 walk** (`tb/l1_common/l1_phased_walk.h`; N ∈ [4, 16] at the banked default, N = `BEATS` at the unbanked and one-beat shapes), so the randomized sweeps run variable-length operations and the constants below read N where the walk sets the length — fill constants stay fixed at `BEATS`. **The compose tap is checked inside the store scenarios rather than beside them**: `tap_valid_q` on exactly `grant + 4 .. grant + N + 3` and nowhere else, each beat's enables confined to its served quarter, `tap_data_q`/`tap_be_q` equal to that beat's merge products with every un-named byte's enable CLEAR, the last tap coinciding with `out_valid_q`, and an overlapping successor's first tap one cycle later. `tap_last_q` is checked in the same per-cycle helper as an EQUALITY against the whole timeline -- SET on exactly the final tap beat, clear on every non-final tap beat and on every cycle carrying no tap at all -- which is what lets the consumer delimit a record by the marker instead of tagging beats or counting them. The **compose-only** variant runs the same assertions and additionally gathers the row before and after to prove the array did not move, so a DUT that wrote anyway fails on the array rather than on the tap. The timing shape is checked on every scenario via `run_and_check` -- negative space through `grant + N + 2`, the result at `grant + N + 3`, the writer turnaround asserted as an EQUALITY (refusal on every cycle of the window, and the grant-side half pinned on the result cycle itself, where the window expires), and the backward wire interrogated per cycle for SEVERAL hypothetical commands at once (`stall_for(op, row)` drives a presentation that can never be granted), which is what makes the row-qualified verdict testable -- plus dedicated cases: the full `cmd_stall` shape including the one-cycle result pulse and both free regrant cycles; a store presented while busy that is refused AND leaves neither the eventual result nor the array corrupted; back-to-back reads and stores at exactly their own walk lengths' cadence (each result checked while its successor's successor is mid-occupancy); **writer-to-writer handoffs in BOTH directions (store->fill and fill->store) proven BUBBLE-FREE**, against a same-row reader refused behind either kind of writer and granted at writer grant + N + 3, and a different-row reader granted at the regrant point with no bubble; `fill_beat_taken` asserted on exactly the `BEATS` compose-write cycles `grant + 3 .. grant + BEATS + 2` with negative space on both sides; a retiring operation's final FABRIC-B beat and the metadata it publishes proven to come from the mid-rank and not from the beat-group rank the successor already owns by that cycle; two overlapped stores to different rows proving the write row rides all the way to the COMPOSE rank; and an unused regrant slot costing exactly one bubble. Six dedicated `[walk]` cases pin the banked walk directly (collapsing to N = `BEATS` at the unbanked shapes rather than skipping): the 7-beat one-phase-four-quarters gather with the walk-partition invariant (every lane served exactly once); the 16-beat ceiling store with per-beat enables, data, normative order and quarter confinement all exact; the single-lane 4-beat floor asserted EQUAL to a dense warp's cost; mixed-length back-to-back regrants (7→16 and 16→8); same-row turnaround behind an 8-beat writer; and the empty-phase beat (tap fires, all 128 enables clear, the masked phase's words untouched). `L1_CHECK` counts one Catch2 assertion per call, so a scenario body that checks nothing is visibly different from one that passes. 26 cases; 107,062 assertions at the banked default, 75,652 at the `-GBANKED=0` unbanked anchor build (`tb_rtl_l1_data_array_unbanked_x{0,unique}`, where every case — randomized sweeps included — must run at fixed N = 4), and 61,027 at the degenerate one-beat shape, identical in both `--x-assign` modes |
| `tb/l1_tag_array/` | `tb_l1_tag_array.cpp` | **SMOKE only** (the unit's exploration window): a self-contained C++ reference model carrying **its own tag and valid arrays** -- `LINES` tags zero at power up per the wrapper's documented state, `LINES` valid bits clear at reset -- and one rule written from the spec rather than the DUT: a lookup resolves against the state as of ITS OWN presentation cycle, and an install presented on cycle T is part of the state every lookup presented at T+1 or later sees and of no lookup presented at T or earlier. Coverage: a 600-cycle randomized lookup/install sweep over a small set pool (so hits, valid-set misses, invalid-set misses and replacements all collide), which asserts `cmd_stall` against the spec rule on EVERY cycle, asserts `lu_valid_q` as an EQUALITY every cycle (so an extra or missing verdict fails, not only a wrong one), and self-checks its own population (accepted lookups, refusals, installs) so a sweep that never made the refusal fire is a failure rather than a pass. Directed cases: post-reset misses including the wrapper's documented power-up zero tag; install/hit/conflicting-tag; replacement over a valid set; a six-deep back-to-back stream at one lookup per cycle with verdicts checked in order (which is what a unit unable to accept consecutive lookups fails); and the fill-priority refusal at **every cycle offset the pipeline has** -- offset -1 (the install is visible to the very next lookup, §5.3's "installs its tag for the next cycle" at its tightest point), offset 0 (refused, `stall_for` interrogated for a DIFFERENT set on the same cycle to pin that the refusal is per set and not a port-wide busy, then retried against committed post-fill tags for both a just-filled hit and a conflicting clean miss), and offsets +1/+2 in two arms each (a pre-installed set, where only a leaked TAG shows, and an invalid set, where a leaked install would turn a clean miss into a spurious hit). Plus a refused command producing no verdict on any of six following cycles (the unit does not replay internally), a different-set install and lookup accepted together (the wrapper's independent ports spent, not forbidden), and reset invalidating every line while the stored tags SURVIVE -- a lookup whose tag still matches the stored word must nonetheless miss, which is what a valid bit hidden in the RAM word could not do. `TAG_CHECK` counts one Catch2 assertion per call, so a scenario body that checks nothing is visibly different from one that passes |
| `tb/l1_mshr/` | `tb_l1_mshr.cpp` | **SMOKE only** (the unit's exploration window): a self-contained C++ reference model carrying **its own file and its own copy of every registered output**, advancing by one rule written from the header and the spec -- everything a cycle presents resolves against the state at the START of that cycle and commits at its end. There is no data plane to model on either side: the entry read returns metadata only, and the transport face is a beat presentation carrying an id and an index. Every observable is compared on EVERY cycle of every scenario, and the reference tracks which no-reset payload registers have been written so `--x-assign unique` compares qualified values rather than noise. Coverage: a long randomized command sweep over a small line pool (so merges fire constantly) that honors the unit's input contracts rather than probing them -- never allocating while full, never naming one line on an allocate and a release in the same cycle -- and self-checks its own population (allocations, merges, releases, receipts, full-occupancy cycles), so a sweep that never ran the file full is a failure rather than a pass. Directed cases: a primary allocation publishing its result and issuing its fetch at presentation + 1 with the line-aligned address and the index as the id, and NOTHING at the presentation cycle; a secondary issuing no fetch at all; a different line refusing to merge; same-line misses merging onto the chain TAIL in order; the entry read returning its record for exactly one cycle with the opaque `META_W` field bit-exact; the chain promoting one entry per cycle **one cycle behind the file** (the registered candidate lag, asserted as a constant lag rather than as a coincidence) with `drain_last_q` asserted only on the final entry; **the receipt as a LAST-beat property in full negative space** -- beats `0 .. LINE_BEATS-2` of an in-range id set nothing on any cycle, the last beat sets `fill_ready_q[id]` from N+1 and not at N, an out-of-range id's last beat sets nothing anywhere, the receipt lands unconditionally on a cycle the file is simultaneously allocating, releasing and being read, and it is sticky across many idle cycles until its entry's release -- which is this unit's half of §5.3.3's deadlock property and the check a whole-run-then-look test would pass against a DUT that set the receipt on beat 0; the registered-file rule at its tightest point (a release PRESENTED this cycle leaves `alloc_full` high this cycle and low the next, and the freed slot is the one the next allocation takes -- the ascending scan, not a round-robin); full occupancy with a merge landing into the last slot; two independent chains coexisting with the LOWEST-index chain head offered; and a re-allocated slot starting a FRESH chain (a stale successor field would report the new entry as chained and set a pin nothing clears). `MSHR_CHECK` counts one Catch2 assertion per call. 15 cases, 95,515 assertions, identical in both `--x-assign` modes |
| `tb/l1_pin_file/` | `tb_l1_pin_file.cpp` | **SMOKE only** (the unit's exploration window): a self-contained C++ reference model carrying its own pin vector and its own two two-stage query pipelines, including the qualifier on each stage's no-reset pin bit -- which is what makes the two `--x-assign` modes agree rather than diverge on unwritten state. The ledger has ONE pin reason, so every scenario is about the chain pin's lifetime and the query schedule. **The N+2 publication is asserted in negative space, not by arrival**: a query presented at N produces no valid pulse at N or N+1 and exactly one at N+2. **A query resolves against the ledger as of the START of its own cycle** -- a set or clear presented on the same cycle is invisible to it and visible from the next -- checked in both directions at the tightest offset, which is the same schedule a tag install has and the reason the two verdicts meet on one cycle. Other directed cases: a chain pinning its set from the install that sets it to the drain that clears it, with the verdict asserted on every cycle of the window (a one-cycle gap is exactly the eviction window the pin exists to prevent, and only a per-cycle equality can see it); back-to-back queries on consecutive cycles publishing one per cycle IN ORDER, which a port that served one query at a time would fail; the two ports answering DIFFERENT sets with different pin states on one cycle, which a shared pipeline could not do; a set and a clear for different sets on one cycle both committing; the documented set-wins arbitration on the unreachable same-set cycle; and reset clearing the whole vector in one cycle with queries in flight and no spurious valid pulses during or after it. Plus a randomized ledger sweep against the reference. `PIN_CHECK` counts one Catch2 assertion per call. 10 cases, 7,908 assertions, identical in both `--x-assign` modes |
| `tb/l1_fill_skid/` | `tb_l1_fill_skid.cpp` | **SMOKE only** (the L1 fill path's exploration window), and deliberately NARROW: the unit is one `fifo_ram` instance plus a range screen, and the queue's own contract -- push-to-head and pop-to-next-head latency, the occupancy-1 bypass corners, simultaneous push and pop, a full-depth fill and drain, the `full_q` / `size_q` / `pushes_q` accounting -- is proven against that module directly by `tb/fifo_ram/` through the shared `tb/fifo_common/` scenarios, so it is not restated here. The shared harness is also not mechanically reusable at this DUT: it drives `push` / `push_data` / `stall` and samples `full_q` / `size_q` / `pushes_q`, none of which this unit has, and its push is unconditional where this unit's is SCREENED. What is left is what the skid ADDS. The reference is a plain C++ deque with the §5.3.4 id screen applied at push, compared against the head on every cycle. **The screen is checked as a DROP, not a delay**: an out-of-range id (a copy-engine line buffer, §5.3.4) leaves `head_valid_q` low and the occupancy unmoved, and a later in-range beat becomes the head as if it never existed -- interleaved with in-range beats, so a DUT that merely deferred it would fail; the head is also required to carry the NARROWED MSHR index rather than the transport's full id, which is what the screen buys and what closes the depth argument. **The show-ahead latency is the one generic queue number this TB does restate**, because the fill path's accounting cites it: a push onto an empty queue is the head at N+1 and provably NOT at N (`fifo_ram`'s RAM bypass), which is what makes the earliest install grant B+4. Other directed cases: the id space's WHOLE population -- every id, every beat -- filling the structural ceiling `NUM_MSHRS * LINE_BEATS` and draining back to empty with the record checker running every cycle, which is the shape the ceiling argument (and hence `full_q`'s unreachability) is derived from; two lines' beats interleaved and drained in ARRIVAL order rather than grouped by id (the queue is FIFO and reorders nothing); a deferred head parked for many cycles while later beats queue behind it, holding its position and payload exactly -- §5.3.3's deferral case, and the head-of-line blocking the unit accepts by design; and reset, including beats presented under reset landing nowhere. Plus a randomized push/screen/pop sweep with coverage floors on the screen firing, the ceiling, the empty-queue bypass and same-cycle push+pop. 9 cases, 3,390 assertions, identical in both `--x-assign` modes |
| `tb/mem_bus_wrapper/` (directed) | `mbw_directed.h`, `tb_mem_bus_wrapper_directed.cpp`, `tb_mem_bus_wrapper_mutant.cpp`, `mutants/mem_bus_wrapper_mut.sv` | the settled unit's **directed L1 suite**, written from §5.6.1 and the module header. Every timing claim is checked RELATIVE to the bus event that caused it -- the acceptance cycle, each `readdatavalid` beat -- so the same expectations bind under a `waitrequest` storm and under inter-beat gaps, and a wrapper answering on a fixed latency instead of per beat fails. **The TB is the write producer**: the wrapper captures no payload, so the bench holds the burst and steps its beat pointer on `wr_beat_taken` and on nothing else, which is the head-hold contract `lsu_mem_if` implements above it. Three per-cycle invariants run in every scenario: `req_stall == (avl_read \|\| avl_write)`, read/write mutual exclusion, and `wr_beat_taken == (avl_write && !avl_waitrequest)` -- the last being the whole content of the backward wire, since a wire that were `avl_write` alone still produces four beats. Scenarios: reset (no output asserted, no bus activity, the backward wire low); the stall as the engine's own state, with a SECOND request held through a permanent `waitrequest` and taken only after the first is accepted, the command presented on every cycle in between with no hole, and both lines returned beat by beat in issue order; the write burst's four consecutive accepted beats each carrying **its own byte-enable mask, an all-zero one included**, with a second burst staged the cycle the first releases the engine (pinning the `LINE_BEATS + 1` command period), `wr_taken_cycles` asserted as a SET EQUALITY with the accepted-beat cycles, and the return channel proven silent because writes are posted; the same under a random `waitrequest`, where the equality is what proves no beat was taken on a refused cycle; the read return at three bus delays with each presentation one cycle after its OWN beat, ascending indices, one id across the line, and consecutive presentations under back-to-back beats; the same under inter-beat gaps (with a raggedness check so the claim is not the back-to-back case in disguise); `MAX_READ_IDS` reads outstanding at the pending queue's exact depth returning in issue order; and an interleaved run that SEARCHES the delay space for a cycle carrying a response presentation and a write-beat acceptance together, which a wrapper sharing one register between the directions could not produce. 8 cases, 4,686 assertions. 5 mutation arms (`STALL_WRITE_ONLY`, `RESP_LINE_ONLY`, `RESP_LEAD_ONE`, `ID_AT_ISSUE`, `ADDR_LIVE`) + baseline + drift guard |
| `tb/mem_bus_wrapper/` (smoke) | `tb_mem_bus_wrapper.cpp` | the bring-up smoke sweep, kept as the streams-level check beside the directed suite: the shared `tb/mem_common/` Avalon slave model driving three scenario families -- a single MASKED write burst (4 accepted beats, address held, `burstcount` 4, per-beat byteenable equal to that beat's own mask with the last beat fully masked, data slices exact, and the read-return channel silent because writes are posted), a single read (four presentations rather than one, ascending indices, one id, each quarter matching the slave pattern, under all four waitrequest x gap combinations), and a randomized mixed sweep (40 ops, reads left outstanding behind slave latency while later commands issue; every line's beats checked in issue order). The bench holds each burst and advances its beat on `wr_beat_taken`. A per-cycle monitor enforces read/write mutual exclusion and Avalon hold-while-stalled on every refused command beat. 3 cases, 5,527 assertions |
| `tb/lsu_mem_if/` (directed) | `lsu_directed.h`, `tb_lsu_mem_if_directed.cpp`, `tb_lsu_mem_if_mutant.cpp`, `mutants/lsu_mem_if_mut.sv`, `mutants/lsu_mem_cluster_mut.sv` | the settled transport's **directed L1 suite**, at composed `lsu_mem_cluster` scope. Per-cycle invariants: `rd_slot_staged` == the slot's claim, an unpopped metadata head is byte-stable, and the fill channel delivers each line's beats in ascending index order under one id and never repeats one. Scenarios: reset; `MAX_READ_IDS` reads staged on CONSECUTIVE cycles all reaching the bus (the read slot has no backward wire, so loss is the only failure mode and it is checked at the far face), returning as `LINE_BEATS` presentations per line; **`wr_req_stall` as the write queue's exact capacity at the head-hold pop point** -- `WRITE_Q_DEPTH` back-to-back acceptances and then a refusal, because the record sourcing the burst has NOT left the queue and nothing downstream holds a second copy, followed by exactly the `LINE_BEATS + 1` burst period, with every held write reaching the bus once in order carrying its own payload AND its own per-beat enables; arbitration with exactly TWO contenders staged in ONE cycle, in both forms -- to a DIFFERENT line the read wins and the write's burst starts after it, and **to the SAME line the read yields**, the write's whole burst reaching the port first while the read is still accepted unconditionally at the client face, which is where the §5.3.2 screen and §5.6.1's arrival ordering close §5.4 between them. **Both arms pin ABSOLUTE cycles**, which is what makes the screen's registered verdict visible at all: every other claim in this file is relative to a bus event and would ride a latency change unchanged. A read staged at C reaches the bus at C+4 -- queue push, the verdict's WARM-UP cycle, the arbiter's take, the wrapper's idle-cycle capture -- and twelve staged back to back still submit every 2 cycles, because head N+1's warm-up overlaps the cycle the wrapper holds head N's command. In the different-line arm the read goes at 4 and the write burst runs 6..9, which pins that the queued write did NOT take the port during the warm-up; in the same-line arm the verdict returns MATCH so the burst runs 4..7 and the read follows at 10, the extra +2 being the head re-earning its verdict one cycle after the comparator goes quiet; a read staged mid-burst that never preempts the burst and is bounded to at most the one already-handed-off write ahead of it (the registered handoff, the arbiter's rule being stated over queue HEADS); the metadata/data split with pops withheld for a long window (six lines' beats presented once each and assembled by id while the head does not move, the first head appearing on the same cycle as the first line's LAST beat, then draining in order one per cycle); and a mixed `waitrequest` + gap storm drawn from an EIGHT-LINE pool so the two directions collide constantly and the screen is exercised throughout, with the completion order and the bus-side write order both held. The mutant DUT is a TB-only composition node whose one `MUT_TRANSPORT` selector swaps in the mutant transport under the REAL bus wrapper. 7 cases, 9,996 assertions. 8 mutation arms (`WRITES_OVER_READS`, `VERDICT_SURVIVES_POP` -- the verdict not cleared by the pop that retires its own head, so the next head is authorized by a stale answer -- `PREEMPT_IN_FLIGHT`, `WR_PUSH_IGNORES_STALL`, `BEAT_STATIC`, `META_ADDR_LIVE`, `SLOT_STAGED_LOW`, `FILL_STICKY`) + baseline + two drift guards |
| `tb/lsu_mem_if/` (smoke) | `tb_lsu_mem_if.cpp` | the bring-up smoke sweep, kept beside the directed suite. The DUT is the COMPOSED `lsu_mem_cluster`, because every claim worth making here is a claim about what the Avalon face does in response to what the client face was told -- and a POSTED write is only observable there at all. The reference is the shared `tb/mem_common/` slave model plus a client-side model of the two consumption shapes: the client assembles single-presentation fill BEATS into per-id storage and, at every metadata pop, requires the assembled line for that id to equal the slave's pattern for the popped ADDRESS -- id, address and payload agreeing at once, and every beat proven to have arrived no later than its metadata became poppable. Five scenario families: a staged read through to paired metadata + beats (all four waitrequest x gap combinations, with no half-assembled line left behind); a staged MASKED record through to a burst whose beat b carries quarter b of both the data and the enables, and no completion of any kind; the write queue filling to `wr_req_stall` and the held request being taken exactly once (checked against the accepted-command sequence at the far face, not the DUT's own counters); READ-OVER-WRITE PRIORITY made observable -- with the queue full, one staged read to a line none of the writes names is accepted at the Avalon face with at least two writes still behind it; and an interleaved storm under waitrequest and gaps with the client popping metadata at random delays (the pop-at-leisure half of the split). A per-cycle invariant also pins `rd_slot_staged` to the slot's own claim. 5 cases, 9,861 assertions |
| `tb/lsu_l1/` | `tb_lsu_l1.cpp` | **SMOKE only** (exploration window): the controller STANDALONE, the TB standing in for all six sibling faces with stubs honouring each sibling's published schedule; every §5.3 flow's end-to-end timeline pinned as an equality with negative-space guards on named schedule constants (stimulus is packed identity offsets, so every constant sits at the walk's N = 4 floor; the array stub derives its tap-run length and `tap_last` timing from the op's own walk via `tb/l1_common/l1_phased_walk.h`, so it models the real array under any offsets), the two bounce outcomes vs the three wait-in-place stalls, §5.3.3's memoryless rule, the miss re-present asymmetry, and one deliberately 8-beat store pinning the `tap_last`-delimited record end to end (`mem_wr_req_valid_q` at tap_last + 1, with negative space covering the floor's schedule). 16 cases, 1,090 assertions, both X modes |
| `tb/l1_cluster/` | `tb_l1_cluster.cpp` | **SMOKE only**: the whole cache end to end against flat physical + architectural reference memories with `phys_ == ref_` at quiescence (the suite that caught the two composed-only corruption bugs, both since fixed). `ref_` is mutated in PROGRAM ORDER as each store retires, applying the store's lanes in ASCENDING order -- **one legal outcome under §5.2, not the contract** -- alongside an `undef_` byte map marking the bytes two or more active lanes named with DIFFERING values. Undefined bytes are skipped by the DATA comparisons only: the write burst's payload, a load's lane value (`value_undefined()` skips a lane whose access covers one), and the final `phys_`/`ref_` equality -- while their byte ENABLES stay exact, the enable side being an OR, and every other byte, including the other three of an undefined byte's word, is compared. A store REPLACES the undefined state of every byte it writes, so a later agreeing store re-defines it. The command builders never produce a differing-value collision except where a scenario asks for one, and `undef_bytes_` is asserted zero elsewhere so a builder that started colliding is caught rather than masking its own checks. The store-hit scenario carries the collision at its widest -- 64 of 128 bytes contended across beats, from `colliding_store()` -- in both arms: AGREED (`make_lanes_agree()`, the §5.2 carve-out, so the resident line, the §5.3.2 write-through record and the read-back are all compared exactly, and a merge that dropped a contender or mixed two into a byte neither wrote fails on the value) and DISAGREED on a line of its own (values unchecked, but `match_write` still compares the burst's enables byte for byte -- a contended byte that stopped being written, or an unnamed byte that started, fails -- one write burst, no external read, and the 64 bytes no lane named returned exactly by the read-back). A quarter-crossing smoke (word/byte/masked stores under a `(l%4)*8 + l/4` layout, N = 16) reads back through both the crossing and the packed layout against the flat-memory reference — end-to-end proof the narrowed compose/gather move the right bytes above the floor. The randomized **mixed sweep**'s command-stream seed is overridable through `L1_CLUSTER_SWEEP_SEED` (decimal or `0x`; an unparseable value is a hard failure, never a silent fall-back to the default), with the registered CTest gates running the shipped constant so `ctest` stays reproducible. A single stream samples one interleaving of the ordering, arbitration and eviction it can produce, so a MANY-SEED sweep over this one scenario is the cheapest generalization evidence available at this rung — it is what surfaced the §5.4 resident-secondary defect the shipped stream missed. 11 cases, 1,209 assertions, both X modes |
| `tb/lsu_agen/` | `tb_lsu_agen.cpp` | **SMOKE only** (exploration window): beat/lane packing vs a C++ reference, negative immediates, shared-vs-global routing, the gate-before-walk admission (walk defers, nothing lost), busy/cadence pins on the two-stage walk, reset. Plus the **ABUTTING-WALK cases**, which drive the tight BEATS cadence the assembled SM produces — a successor accepted on the previous walk's drain cycle, every op-scoped field differing between neighbours — and pin that the meta record's warp, the walk's immediate and the walk's push face all belong to the operation being ADDED rather than the one already on the pins. `Model`'s looser BEATS+1 spacing cannot reach that arrangement, which is why the mis-tag survived here until the full-SM harness found it. 15 cases, 10,240 assertions, both X modes. Yield: **three defects**, all one root cause — the add-rank read of raw `op_*` pins (warp mis-tag, immediate mis-tag, face misroute) |
| `tb/lsu_addr_fifo/` | `tb_lsu_addr_fifo.cpp` | **SMOKE only**: verilates the REAL `lsu_agen` as the producer (so the meta packing is checked against its author, not a copy); meta-last invariant, first-beat-push→meta-pop entry accounting at the exact boundary, head/pop discipline, pop-while-pushing races. 10 cases, 60,323 assertions, both X modes |
| `tb/lsu_coalescer/` | `tb_lsu_coalescer.cpp` | **SMOKE only**: FIFO-head driver + a scripted client-face stub (randomized stall windows, retry injection) + scripted `gb_busy_q`, vs a C++ grouping reference; the scoreboard is a FIFO-ordered two-slot queue — the cache face is checked against the SENIOR entry, the §5.2.1 claim against the FILLING entry, legal pulls against the start gate (≤2 in flight, same-warp block, gather-busy block). Election shapes from fully coalesced to fully scattered, divergent masks incl. all-inactive, retry re-presentation with nothing re-elected, gather-busy hold-in-FIFO, wide-pin warp-constancy, no-double-acceptance at the tightest window, plus the five overlap schedule cases (cadence 6 with a K4 non-vacuity check, same-warp serialization at 12, retry during junior overlap, junior-never-presents-early, claim/tag field split); the fields-held and valid-fall monitors are armed on every cycle of every case. The intra-entry schedule case pins the SHADOW-PROMOTED successor at OUTCOME+1 at `lsu_l1`'s own 4-cycle retire floor, while the sweeps' shorter windows keep the OUTCOME+3 fallback exercised. **The entry-retire pulse (`eret_*`) is now covered**: every pulse is recorded as a (cycle, warp) stream and scored PER WARP against the events the unit owed — a store's final retire and a seed-empty entry's unload — because a pulse naming the wrong warp balances in total while underflowing one §4.3 counter and leaking another. Four cases hold it: two warps' interleaved stores (pulses compared as a strict FIFO sequence, with a non-vacuity check that the entries really overlapped), a store retiring beside another warp's LOAD (which owes no pulse at all), a seed-empty entry interleaved with another warp's stores (the meta-HEAD-sourced edge), and the per-warp balance carried across the randomized sweep. Mutating the retire's slot select fails all four. 33 cases, 541 assertions per mode, both X modes |
| `tb/lsu_gather_file/` | `tb_lsu_gather_file.cpp` | **SMOKE only**: C++ reference modeling the RAM wrapper's two read-path registers explicitly (the hold-while-`ren`-low clause checked, not assumed); scrambled multi-fill accumulation, concurrent warps, x0 drop with pointer-order proof, round-robin fairness under delayed accepts, mixed-address RDW, reset. 14 cases, 94,801 assertions, both X modes |
| `tb/copy_engine/` | `tb_copy_engine.cpp` | **SMOKE only**: a transport model built from `lsu_mem_if`'s SM face (unconditional read acceptance, four id/index-tagged beats per line in issue order, **metadata head standing on the SAME cycle as a read's last beat**, which is what `lsu_mem_if` actually does and modelling it a cycle late is how a model hides a read-during-write bug in the unit it checks), a scratchpad write-port stub and the provisional dispatch/completion faces, against the DESCRIPTOR expanded by hand from spec §2.7.2/§4.6.2/§5.7 -- covering line reads per row with no reuse, `ceil(L/64)` groups per row, each word placed at the source slot equal to its destination bank with `row = (d >> 6) & 0x1FF`, out-of-range words dropped all-zero. 14 cases: a LINEAR descriptor whose rows straddle two covering lines (so every group straddles two buffer entries), a row spanning THREE covering lines whose entry walk crosses two slot boundaries, the row-start/front-row-landing OVERLAP cycle (a read-slot gate pins the walker so the window holds one entry when the last response pops, and the first group must be presented three cycles later -- the acquire path's P+3, one cycle of read-during-write margin plus the two priming reads -- the fix for a readiness predicate that read the newest row's unissued count there), a TILE descriptor whose group spans four swizzled tile rows, the clamp-tolerant OOB drop with a partially valid group, FIFO-order completion with warp tags across three descriptors from warps 1, 5 and 6, command-FIFO fill, the in-flight budget capping reads at `COPY_MAX_INFLIGHT`, cache priority on the shared read slot, never truncating a draining `SHST`, the top-of-unit freeze, §5.3.4's idle-engine inertness, a SINGLE-COVERING-LINE row starting in its line's UPPER half (the shape in which the formatter's first entry read names exactly the entry that line's last beat writes), and reset. **2,083 assertions per mode**, both X modes. (The count fell against the pre-composition 2,912 with no loss of coverage: the descriptor's spec expansion moved into `tb/copy_common/`, which reports a reference bank collision once rather than asserting bijectivity per kept word.) |
| `tb/copy_mem_smem_cluster/` | `tb_copy_mem_smem_cluster.cpp` | **SMOKE only, and the composed kind**: the copy engine, the whole LSU (and the L1 and transport inside it) and the scratchpad in one simulation against `tb/mem_common/`'s Avalon slave -- the first rung at which the §5.3.4 two-client read slot and the §5.7 engine write grant have real producers on BOTH sides. The reference is `tb/copy_common/copy_ref.h` plus a flat byte array, and the scratchpad is read back THROUGH ITS OWN SIMT LOAD PORT, so a copy word in the wrong bank, the wrong row or nowhere is a wrong lane value. **Four disjoint address regions** (copy source / SIMT load / SIMT store in memory, copy dest / SHST dest in the scratchpad) keep every comparison independent of an ordering §5.4 declines to guarantee. 5 scenarios: LINEAR + TILE end to end with a mid-line source offset, a three-covering-line row, the single-line upper-half row and an OOB-clamped tail; copy traffic concurrent with sixteen cold SIMT load misses plus four SAME-LINE chaining pairs on the shared slot (the chained allocate is what makes the yield term's merge factor live, so the drift guard is not vacuous on half of what it pins); copy writes concurrent with a queued SHST stream; a seed-swept randomized soak (`COPY_CLUSTER_SWEEP_SEED`, the `tb/l1_cluster/` precedent) mixing both modes with SIMT and SHST traffic under a STORMING bus; and reset mid-traffic. **Five handshake invariants run on every cycle of every scenario**: the cache's request flop equalling last cycle's yield term (the drift guard on `l1_cluster`'s re-derivation of `l1_mshr`'s staging expression), no double-claim on the read slot (a copy request stands only if the cache did not stage one the cycle before), id-range disjointness on the response pops, records only under the committed grant, and acquire only against an idle write port. The copy-region read addresses are checked as an ORDERED list at the Avalon face, so a request the slot mux dropped is a missing entry as well as a descriptor that never completes. **12,715 assertions per mode**, both X modes |
| `tb/lsu_cluster/` | `tb_lsu_cluster.cpp` | **SMOKE only**, the composed END-TO-END gate: the whole LSU from the dispatch face to the Avalon pins and back to the writeback request, against flat physical + architectural reference memories; eleven scenario families and the four end-to-end latency equalities (21/28/56/28, front-end share 13). It carries the same §5.2 apparatus as `tb/l1_cluster/`: an `undef_` byte map beside `ref_`, filled as each operation's lanes are applied in ascending order (one legal outcome, not the contract); undefined bytes skipped by the data comparisons and by nothing else, with byte enables and every neighbouring byte still exact; `make_lanes_agree()` for the carve-out arm; and `undef_bytes_` asserted zero wherever a scenario did not ask for a collision, so an operation builder that started colliding is caught rather than quietly masking its own checks. Its rotated coalesced builders already exercise N = 8 walks; the four pinned end-to-end latencies use rot = 0 exclusively (N = 4), a dependence the TB now records in place so a rotated stimulus cannot silently invalidate a pinned constant. 21 cases, 33,907 assertions, both X modes |
| `tb/lsu_dispatch/` | `tb_lsu_dispatch.cpp` | **SMOKE only** (exploration window): expectations hand-derived from `dispatch_pkg`'s LDST `op` field map and `lsu_cluster`'s presentation/hold contract — never the DUT, never the sim. Self-select over all seven foreign units (each carrying an `op` that would decode as a shared store), all five global LOAD forms and all three STORE forms, SHLD/SHST on the shared path, the inverted `op_signed_q` slice, the field hold standing through idle poison and other units' traffic, the §4.7 freeze consumed exactly once on the non-frozen cycle, back-to-back accepts, and a stall between two accepts. 9 cases, 305 assertions, both X modes |
| `tb/smem_front/` | `tb_smem_front.cpp` | **SMOKE only** (exploration window): expectations hand-derived from `lsu_agen`'s beat/meta packing, its meta-on-the-final-beat ordering invariant, and `smem_pkg::smem_fifo_entry_t`'s field order — never the DUT, never the sim. Four-beat SHST and SHLD assembled whole (all 32 lane addresses and store words, in lane order) with the `is_load`/`is_store` inversion, gapped beats, three back-to-back entries, `fifo_push` proven to be exactly the meta push, and three entry-gate arms pinning first-beat accounting: the gate open at DEPTH−2, closed on the cycle AFTER a first beat at DEPTH−1, and the meta cycle counting its own entry across the commit boundary. 9 cases, 459 assertions, both X modes |
| `tb/tensor_dispatch/` | `tb_tensor_dispatch.cpp` | **SMOKE only** (exploration window): expectations hand-derived from `dispatch_pkg`'s TENSOR `op` map, `tensor_pkg::tensor_cmd_t`'s field order and §2.2/§2.7's lane-0 rule — never the DUT, never the sim. Self-select over all seven foreign units (TMEMRD's ALU home is the edge case), TMMA.LO/HI with both bases, TMEMLD with `b_base` zeroed and TMEMZ with both zeroed, the 15-bit scratchpad truncation, the row sideband proven one rank late (with a decoy row driven on the dispatch cycle) and proven to be a pipe over consecutive slots, and a freeze holding the push AND the sideband so the command lands once with its row intact. 8 cases, 61 assertions, both X modes |
| `tb/copy_dispatch/` | `tb_copy_dispatch.cpp` | **SMOKE only** (exploration window): expectations hand-derived from spec §2.7's instruction table, §2.7.1's packed-shape layout and reset clause, and the lane-0 rule — never the DUT, never the sim. Reset leaving all eight warps' shapes zero, self-select over all seven foreign units, CPSHAPE→CPASYNC for LINEAR and TILE with the field extremes, the marker proven to name its own dispatch cycle (a decoy CPSHAPE-shaped bundle on the marker's own cycle), per-warp independence with interleaved writes, a later CPSHAPE not retro-applying, `lch_valid` clearing every entry and the file working again after, a held CPASYNC enqueuing exactly once, a held CPSHAPE writing once without shadowing the slot behind it, and **a marker issued behind a FROZEN dispatch not landing on it** — the case the delay's enable exists for. 10 cases, 268 assertions, both X modes |

Every reference model is written from the module header and the spec, **never from observed DUT
behavior**; the mutants' shared discipline is stated identically in every `*_mut.sv` header (one
clause broken per mutation, a module name that differs from the real unit's, never in a synthesis or
lint file list, and a body whose code is the unit's outside the mutation points, comments aside --
the claim `rtl_mutant_drift_<unit>` enforces). Mutation counts: `tensor_array` 21 (15 in the array's copy,
6 in the dot-product unit's, which sits beside it and is swapped in by `MUT_DPU`), `tensor_cmd_fe` 5,
`tensor_stage` 19, `tensor_seq` 19, `tensor_drain` 12, `tensor_core_cluster` 10, `mem_bus_wrapper` 7,
`lsu_mem_if` 7, `mem_port_splitter` 7. The external-memory path is
a place where a mutant copy is not the DUT itself: the transport's claims are only meaningful against
a real bus, so `mutants/lsu_mem_cluster_mut.sv` is a copy of the composition node whose single
`MUT_TRANSPORT` selector puts the mutant transport under the real wrapper -- it carries its own drift
guard (`rtl_mutant_drift_lsu_mem_cluster`) for exactly that reason. The scratchpad units carry no
mutation set at present -- their
smoke suites are the prototype-phase gate, and the mutation arms return with the ladder rebuild.

**A known L1 gap in the mutation set:** `tensor_seq`'s `start_gap` output has no L1 observer -- the
seq TB neither samples it nor models it -- and `tensor_stage`'s emulated sequencer asserts its
`start_gap` input for the single take cycle only, never for the multi-cycle commit lead with a TMEMLD
behind it. So the *dropped-qualifier* direction of the `start_gap` composition defect is not
mutation-covered; `MUT_REQ_START_GAP_INVERTED` pins the term's presence and its polarity, which is as
far as the present scenarios reach. The clause itself is exercised at L2/L3, by the cluster replay
and by the lockstep against the sim's own `TensorUnit`.

### `tb/replay/` -- workload trace replay (L2)

The sim runs real benchmarks with boundary capture on; these executables drive the captured stimulus
into the RTL and compare every output at every clock edge, reporting the **first divergence** with
cycle and signal. Eight replays consume the TENSOR stream; `replay_lsu_mem_if` consumes the MEMORY
one.

| File | Purpose |
|------|---------|
| `boundary_trace.h` / `.cpp` | Parsers for the captures -- `parse_boundary_trace()` for the TENSOR stream (§4.1-§4.5) and `parse_memory_boundary_trace()` for the MEMORY stream (§4.6). **Two parsers, no shared record space:** the streams are separate files with separate banners, separate `CONFIG` geometry and separate time bases (tensor = `TensorUnit` logical cycles plus a `STALL` map; memory = real timing-model cycles, no `STALL` analogue), so a new record kind in one cannot become a parse path in the other. The normative schema is `trace_and_perf_counters.md` §4; parsing is **strict** in both -- an unknown record type, wrong field count, unparseable field, missing header, or non-monotonic cycle is a hard `TraceParseError`, never a skipped line. The memory parser additionally enforces the two properties a replay depends on structurally: at most one read and one write request per cycle (one registered slot each), and a `MEM_RD_RESP` that matches the oldest unmatched request with its id. |
| `replay_support.h` / `.cpp` | The logical/real **time base** (a real cycle named by a STALL record is frozen and spends no logical cycle), the **seeded operand generator** (deterministic in the SMEM byte address alone, so DUT bytes and oracle bytes agree by construction rather than by a side channel), §2.2 tile reconstruction, first-divergence reporting, and the shared command line. Division of labour: **timing comes from the trace, values come from the oracle.** |
| `stall_pin.h` | The §4.7 freeze pin driven **whatever its width** -- shared by every TB in the tree that has one, directed suites included (this directory is the shared TB-support include root, and the tensor unit suites pull in this header alone from it). `StallReplicas<Dut>` is the ONE declaration per unit of that unit's replica count, mirroring the RTL's: `tensor_array` = `DIM` (one per dot-product unit), `tensor_stage` = `2*SLOTS + 1` (one per tile store plus control -- a FUNCTION of `SLOTS`, so a suite that builds several slot counts as separate Verilated classes names each width at its own specialization), `tensor_mem` = 2, the two cluster nodes = `DIM + 5 + TS_STALL_REPL`, and the default = 1, the single-wire form every fixed-latency unit carries. `drive_stall()` writes the level onto every replica; `stall_uniform()` reads back true only for all-low or all-high. **Why the count lives here rather than at each drive site:** driving bit 0 alone leaves the surplus replicas tied low, and the consumers behind them then advance through a cycle the rest of the unit froze -- not a loud failure but a unit computing plausible wrong answers. Both bounds of the declared count are `static_assert`ed against the Verilated pin's storage class (CData 1..8 bits, SData 9..16, IData 17..32), so a header that drifted from the RTL's port width fails the build rather than writing past the pin. |
| `replay_schedule.h` / `.cpp` | Turns a parsed capture into the per-op schedule. The pairing rule is the orchestrator's own contract -- the Nth `OP_ACCEPT` is the Nth `COMPLETION`. Every derivation is **cross-checked against the trace's own records**; a mismatch is raised, not papered over. |
| `tb_replay_selftest.cpp` | Directed checks of the harness itself, ahead of any workload replay: the swizzle against `isa::tensor_tile_row_addr()`, the schema against the committed golden dump and deliberately malformed variants, the time base against hand-worked stall patterns. |
| `replay_tensor_{array,mem,cmd_fe,stage,seq,drain}.cpp` | One replay per unit; each header states exactly which boundary signals are **driven** and which are **observed**, and where each number comes from. The array replay drives garbage on every weight plane on every cycle but a run's unfrozen commit cycle, where only the run's slot carries its tile. |
| `replay_tensor_cluster.cpp` | The same corpus driven at the cluster's **outer edges only** -- every internal handoff the six unit rounds supplied as stimulus is now the cluster's own. |
| `replay_tensor_smem_cluster.cpp` | The same corpus again at the **composed** node, where the streamer edge is closed inside the DUT. Three things change. (1) **The harness no longer synthesizes the scratchpad**: it preloads all 256 bank rows with the seeded pattern through the copy-engine write-network client edge (identity-routed records) and the read stream is then checked *through the data* -- a fill that read the wrong row, or a cycle early, reaches the array with different bytes and the final TMEM image stops matching the oracle. (2) **`smem_port_busy_q` is produced, not driven**: the capture's busy-delayed acquisitions are reproduced by real SIMT loads whose spec §5.7 occupancy is placed to cover the recorded delay exactly and end on the cycle before the recorded acquire. (3) **The freeze asymmetry becomes observable** -- the tensor half freezes on the capture's STALL stream while the injected accesses run on real cycles straight through, so every scratchpad-side expectation is stated in real cycles. Fixtures with no recorded delay get *probe* accesses placed in spans the capture records no read-port activity in, each straddling a frozen cycle, so the SIMT edge is never dead; the probe list is walked SHORTEST-span first, because a probe competes for the freeze-rich part of a capture rather than for its length alone, and a probe that finds no room is skipped rather than abandoning the list (the 32-word probe does not fit the matmul fixture, which carries the other two). |
| `tensor_smem_cluster_probe.vlt` | Verilator config making three handshake-only signals of the closed streamer edge (`smem_acquire`, `smem_owned_q`, `smem_port_busy_q`) readable **in the harness build alone** -- no edit to `rtl/core/`, nothing changed in the synthesized design. Needed because those three have no data-path shadow, so a replay that could not see them would stop checking the capture's ACQUIRE/RELEASE records at exactly the node where the handshake first becomes real. `smem_rd_en`/`smem_rd_addr` are deliberately **not** probed: the read stream *does* have a data-path shadow, and a whitebox probe there would replace an end-to-end check with a weaker one. Shared with the composed L1 suite. |
| `replay_lsu_mem_if.cpp` | The one replay driven from the **MEMORY** capture stream (§4.6) instead of the tensor one, at composed `lsu_mem_cluster` scope, with the Avalon slave in FIXED mode at the delay the capture's own `CONFIG` calibrates (`(L + 1) - 9`; a `dramsim3` capture has no such constant and is refused rather than replayed against an invented one). **The slave model is also the beat expander**: the capture's `MEM_RD_RESP` is line-granular because the timing model has no bus, so each accepted read command is returned as `LINE_BEATS` beats at the port's own §5.6.1 in-order cadence, and the client side assembles them back by id. **Two capture fields have no RTL counterpart and are handled explicitly rather than approximated.** `MEM_WR_ACK` stays sim-internal -- the transport synthesizes no write completion -- so the ack-order arm is absent and the write path's no-loss/no-duplication/in-order claim is made where a posted write IS observable: the sequence of accepted write BURSTS at the Avalon face, compared against the capture's own unperturbed `MEM_WR_REQ` order. `MEM_WR_REQ` carries no byte enables, so the driver presents a **synthetic constant full mask**; masked records belong to the directed suite and the wrapper SVA, where the slave model is the reference. The driver also **scales the capture's `line_addr` into a byte address** (`L1Cache::get_line_addr()` is `addr / line_size` and §4.6.4 records that quotient, while every address on the client face is a `LINE_BYTES`-aligned byte address -- a write's command address is reassembled from the line field with the offset bits zeroed, so an unaligned drive truncates silently). It splits its contract, because the fixed backend models a latency and no port: **hard** = the head at a recorded pop carrying the record's id/`line_addr`, the assembled line matching the slave's pattern for that address with its beats in ascending index order, no head earlier than the `req + L + 1` floor, bus-face write-burst order, the bus monitor, nothing outstanding at the end; **censused** = every consequence of the missing port model (responses later than recorded, `wr_req_stall` on a cycle the capture staged a write, reads held because the trace's id was still in flight here). A third contributor joins that column: the read-ordering screen lives in the transport here and in `L1Cache` in the sim, so a capture's read of a line the transport is still buffering a write for is submitted later than the sim submitted it. Read requests are throttled by **id liveness** (§5.3.4), not driven blind at the recorded cycles: the port retires lines slower than the sim did, and driving through that would push the transport past `MAX_READ_IDS` in flight -- an overflowed FIFO measures nothing. Two fixtures: the checked-in golden capture (uncontended -- every completion lands on the calibrated cycle, so a census entry is a regression) and a `matmul_shared_cc` workload capture (dense, where the D2/D3 numbers are the realignment evidence). |
| `expect_divergence.sh` | The mutation gate's wrapper: requires both a nonzero exit AND a `DIVERGENCE` line. |
| `CMakeLists.txt` | Builds `rtl_replay_support`, the nine replay executables, the capture fixtures and the replay + mutation tests. Two capture helpers, one per stream: `add_rtl_replay_capture()` sets `GPU_SIM_TENSOR_BOUNDARY_TRACE` (three fixtures: matmul, attention, gpt2) and `add_rtl_memory_replay_capture()` sets `GPU_SIM_MEM_BOUNDARY_TRACE` (one: matmul). The two captures are independent channels, so a bench may be registered for either or both. |

**Capture fixtures** (each pinned to a single launch, which is what keeps tier 1 in seconds):
`matmul` (`matmul_shared_cc_bench`, launch 0 -- the densest back-to-back TMMA cadence), `attention`
(`attention_decode_cc_bench`, launch 4 -- TMEMZ/TMMA interleaving the matmul kernel never emits), and
`gpt2` (`gpt2_prefill_cc_bench`, launch 12 -- multi-launch, multi-warp, with the writeback-stall
freezes the single-kernel captures barely produce). Each is a CTest `FIXTURES_SETUP` supplying
`GPU_SIM_TENSOR_BOUNDARY_TRACE` / `..._LAUNCH`.

**Mutation gates**: `operand-bit` and `beat-shift` on every replay, plus `write-swap` on the MEMORY
replay's workload fixture -- the two read arms cannot reach the ack-to-issue-order pairing, and the
golden capture (one write) cannot apply it, so the harness exits 2 rather than passing vacuously
where the swap is impossible. (The timing model now carries the
RTL-true move timing itself, so the replay harness holds no shim to mutate; move-timing defects are
the unit mutation gates' jurisdiction.)

**A known corpus gap, stated by the harnesses themselves:** the three captures contain no `TMEMLD` --
every `TMEM_OVW` in them is a `TMEMZ` -- so the cluster's overwrite-data mux on its TMEMLD leg is
covered by a directed lockstep scenario instead.

### `tb/lockstep/` -- random lockstep cosim (L3)

One process holds the Verilated DUT and a C++ reference side, drives both from the same per-cycle
stimulus, and compares every declared output every cycle.

| File | Purpose |
|------|---------|
| `lockstep_harness.h` | The generic wrapper (a template). Owns the clock, the synchronous active-low reset and the `stall` freeze -- the last through `stall_pin.h`'s `drive_stall()`, which covers every replica of a unit whose freeze pin is a vector -- so a unit contributes only four things: its input vector, its port wiring, its reference, and its legality model. States the **expectation convention** -- `reference()` is stepped once per logical cycle and must ASSIGN every declared signal; the COMBINATIONAL group is what is on the wires during the cycle, the REGISTERED group is what the flops hold after the edge. The harness deliberately hands the reference *last* cycle's buffer, so an unassigned signal surfaces as a loud divergence rather than a skipped check. Units whose combinational output folds the freeze declare it via `Config::frozen_combinational`. |
| `lockstep_support.h` / `.cpp` | The value/expectation vocabulary. The comparator compares **declared signals**, and a reference may decline a prediction (`SignalValue::dont_care()`) -- not a loophole, since a reference forced to predict everything would be a copy or a liar. Divergence reporting is the replay half's, unchanged. |
| `lockstep_storms.h` / `.cpp` | The constrained-random generators. **Each storm owns a piece of legality** and re-checks what it emitted before handing it over. Every storm is seeded and consumes only its own engine, so seed + iteration count names a run exactly. The stall storm's separate "schedule-event" density knob is what turns *schedule jitter x stall coincidence* from a hope into a guarantee. |
| `lockstep_tensor_{array,mem,cmd_fe,stage,seq,drain}.cpp` | One per unit. Each reuses the same contract model its L1 suite uses -- one statement of the contract, checked from two directions -- except `tensor_array` (a cycle-stepped state machine restating the boundary contract) and `tensor_mem` (`FunctionalTensorMemory` wrapped in a presented-write timing model). `tensor_drain` carries a **second** reference for the §4.3 status alone: a port of the sim's own `accumulate_read_parity()` predicate. `tensor_array` drives garbage on every weight plane on every cycle but a run's unfrozen commit. `tensor_stage` compares every weight-plane row on each cycle its reference knows the row's fill, holds all of them across a frozen cycle, and fails a commit cycle on which the reference does not know the whole plane; `tensor_seq` holds `a_row_slot_q` across a frozen cycle. |
| `lockstep_lsu_mem_if.cpp` | the reference is **the sim's `FixedLatencyMemory` object itself**, stepped one cycle at a time in `TimingModel::tick()`'s order with the response/write-ack `RegFifo`s the timing model owns held by the harness. The first of the two L3s that do NOT use `LockstepHarness`: this boundary has no `stall` wire on either side (the memory ordering unit is exempt from the writeback freeze, and `lsu_mem_cluster` has no such port), so it runs its own cycle loop and reuses the harness's vocabulary rather than inventing a freeze neither implementation has. **Compared surface** = the data-free one the sim has (`MemoryResponse` carries no payload): metadata head valid/id/`line_addr` and `wr_req_stall`; the line payload is assembled from the fill BEATS by id and checked against the slave model's pattern, its only reference; and the write path retires **at the bus**, each burst's first accepted beat naming the oldest write the client staged, which is no-loss, no-duplication and in-order in one check. **Three surfaces are EXCLUDED with a stated rationale rather than compared through a shim.** (1) The sim's write-completion channel: `ExternalMemoryInterface` still carries `current_has_write_ack()` / `stage_write_ack_pop()` and the fixed backend still completes a write after its full latency, but the RTL has no ack channel at all (§5.6.1 posts writes), so there is nothing to compare it against -- the harness DRAINS the reference's ack queue every cycle, because that is how the sim's own client steps it, and checks only that the drained stream is the sim's issue order, which is a self-check on the harness. (2) `wr_req_be_q`: `set_next_write_request(line_addr)` carries an address and nothing else, so the harness drives a constant full mask. (3) The read-ordering screen: both implementations carry the transport form (a queued read warms up one cycle while its registered any-match verdict against the write buffer is computed), but the sim's copy (`L1Cache`'s `read_queue_`/`read_screen_valid_`) sits UPSTREAM of this boundary object, so an overlapping read still never reaches `ExternalMemoryInterface`; the stimulus therefore draws reads and writes from DISJOINT line spaces, which is the input space the composed machine produces, and the screen is covered instead by the directed suite's same-line arbitration case and by `p_screened_read_yields`. **Two arm classes.** LEGALITY-BOUNDED arms cap the request schedule at `LINE_BEATS + 2` cycles apart -- past which neither the command engine nor the return channel ever queues -- and are an exact cycle-for-cycle green lockstep. UNCONSTRAINED arms remove the cap and measure D2 and D3 (the `core/lsu_mem_if.sv` entry's divergence list), asserting each one's shape rather than failing on it; D1 does not exist, having gone with the ack channel. **D4 was a fourth registered divergence of a different kind** -- not a bandwidth gap but the screen's WARM-UP cycle -- and it is ADOPTED: the timing model now registers its screen verdict too and charges the same +1 per read submission (§5.6.1), on the cache side of this boundary where the RTL's sits inside the transport. The calibration still absorbs that placement difference into the BFM delay so both sides' metadata heads coincide cycle for cycle, and the probe asserts the depth so a change in the warm-up fails the gate instead of being silently re-absorbed. Directed probes re-derive the constants a lockstep cannot pin, since both sides could be wrong the same way: the structural read depth (9 cycles, measured at the minimum BFM delay), the calibrated head latency against the sim's `L + 1`, the first `wr_req_stall` cycle under a continuous write client (`WRITE_Q_DEPTH` = 4, the head-hold pop point), the sustained write period (`LINE_BEATS + 1` = 5) and the sustained read return period (`LINE_BEATS` = 4). A posted write has no head to time, so there is no write-latency probe. |
| `lockstep_fetch_unit.cpp`, `fetch_unit_probe.vlt` | **PARKED; re-derivation against the realigned `FetchStage` is owed.** The reference is the sim's `FetchStage` object itself, stepped one cycle at a time through its test hooks (`set_decode_ready_override` / `set_decode_pending_warp_override` / `set_redirect_request_override` and the deactivation `Wire`) with the per-warp `WarpState` regs and instruction buffers held by the harness. The comparison is STRICT EQUALITY with no tolerance -- the fetch→decode register (valid, warp, PC, word), every warp's next-fetch address, every warp's residency bit, and the arrival rank's verdict against the model's prediction for the word that stood LAST cycle -- over a constrained-random drive: random buffer occupancy, backpressure storms, redirects (including onto the warp standing in the fetch register and onto the warp the scan is about to select), retirements, launches, and an image full of branches, JALs, JALRs and illegal words. **THE RUNG WAS PARKED WHEN THE TWO SIDES CLOSED THE FETCH LOOP DIFFERENTLY**: the model then read the image combinationally and updated a warp's PC in the same tick it fetched, while the RTL reads through a one-cycle image, guesses `pc + 4` for the next fetch of that warp, and corrects the guess a cycle after the word arrives, squashing the fetches issued off the stale value -- so no RTL value meant what the model's `pc_` meant in the guess-to-correction window, and the file was kept to COMPILE against the unit's current ports while **its ctest is DISABLED** (`set_tests_properties(... DISABLED TRUE)` in `tb/lockstep/CMakeLists.txt`). `FetchStage` now runs the same prefetch-with-squash schedule (its arrival rank and squash marks), so the comparison can be re-derived against it; **un-parking this rung is the owed step**. `fetch_unit_probe.vlt` makes `nxt_q` readable in this build only -- no RTL edit; the round-robin pointer is deliberately left opaque, since its contract is about which warp is selected. Structurally it is the second L3 that does NOT use `LockstepHarness` -- `fetch_unit` has no `stall` pin, and its absence is architectural (§4.2's front end is not frozen by the writeback stall) -- so it runs its own cycle loop, exactly as the memory arm does. Everything else this directory shares it shares: registration by `add_rtl_lockstep_exe` in `tb/lockstep/CMakeLists.txt`, the `--seed` / `--iterations` / `--mutate` command line, the `RTL_LOCKSTEP_SCALE` multiplier, the one-line first-divergence report, and the two comparator-side non-vacuity mutations (`rtl_lockstep_fetch_unit_mutate_{dut-input-drop,ref-value}`, run under `expect_divergence.sh`, so a comparator that had stopped comparing fails the build -- **while the rung is parked they pass VACUOUSLY**, since the un-mutated comparison already diverges, and they mean nothing again until it is un-parked); the two freeze-keyed mutations do not apply here and are REFUSED with a message rather than accepted as silent no-ops, the memory arm's precedent. The DUT-side mutation record the L1 row carries was taken against an earlier shape of this unit and is not a standing gate for either rung |
| `lockstep_tensor_cluster.cpp` | The reference is **the sim's `TensorUnit` object itself**, stepped one logical cycle at a time -- only possible at cluster scope, because no sub-unit boundary has a counterpart in it. **SMEM and TMEM bank counts are decoupled types**, not one shared constant: `SMEM_BANKS` = 16 (`tensor_pkg::SMEM_BANKS`) sizes the scratchpad-side `SmemRow` and the TMEMLD `BURST_BEATS` = `TMEM_COLS / SMEM_BANKS` = 2, while `TMEM_COLS` = `gpu_sim::TMEM_BANKS` = 32 (unchanged by the narrowing) sizes the TMEM-side `Row32` -- the fixture would silently alias the two if it read one width for both. Adds directed schedule probes that measure four absolute-cycle invariants from the spec's constants alone (a lockstep against the sim cannot pin them: both sides could be wrong the same way). |
| `CMakeLists.txt` | Builds `rtl_lockstep_support` and one executable per (unit, x-mode). Tier-1 iteration counts are per-unit (a 256-multiplier array and a 64-slice RAM differ by orders of magnitude in per-iteration cost) and all scale by the `RTL_LOCKSTEP_SCALE` cache variable, so a nightly sweep cranks the same binaries. |

The scratchpad has **no lockstep round at present**: its datapath is being rebuilt against a
fit-confirmed shape, and its L3 rung is rebuilt with it.

Bound SVA is deliberately **absent** from lockstep builds: the mutation gate drives the DUT
off-contract on purpose, and a bound assumption would abort instead of letting the comparator report.
Assumption policing stays L1's job.

**Standing cluster-level tests beyond the random sweep:**

| Test | What it is |
|------|-----------|
| `..._tmemld_payload` | the overwrite mux's TMEMLD leg -- the one architectural path the captured corpus cannot reach |
| `..._tmemld_after_blocked_move` | the minimal directed repro of the TMEMLD ownership-request shape, registered on its own so the case has a one-line identity rather than surfacing as a random arm's first divergence |
| `..._rd_stall_control` | a **positive** control (exit 0 on success) for the "gate-obeying TMEMRD traffic never sees `rd_stall`" invariant: `--invert-tmemrd-gate` presents only colliding candidates and the run fails unless `rd_stall` actually fires. Without it, a DUT tying the wire low would satisfy the invariant unconditionally |

Comparator self-checks (`ref-shift`, `ref-value`, `dut-input-drop`, `freeze-skew`) run for every unit
and for the cluster. The cluster's are scoped to one named scenario (`mixed/dense-stall`) because
`expect_divergence.sh` cannot tell one `DIVERGENCE` line from another -- a gate whose run also
contained an independently diverging arm would report a catch it did not earn.

---

## `rtl/harness/` -- host-side driver libraries

Never synthesized. Distinct from `rtl/tb/` by INTENT: a testbench is a program that judges a DUT,
while a harness is a **library** that drives one. `sm_top` has no host control plane -- §6.1's CSR
file and §6.7's DMA engine do not exist -- so the program image, the SFU image, the argument
preload, the launch pulse, §6.6's TMEM zero sweep and the Avalon-MM master leave the node as bare
ports. Something has to stand in for that plane, and both the harness smoke suite and (once it
exists) the runner RTL backend need the SAME stand-in, or the two would present different launch
surfaces to the same RTL. That shared piece lives here.

`harness/cl_core/` is the exception that proves the rule: `cl_core` carries the built §6.1.1
control plane, so its harness stands in for nothing and is simply **the host** -- CSR pokes and
load-window bursts over the two AXI faces. That is also why it is the only one of the three whose
contract is MULTI-LAUNCH: the hardware, not the harness, is what makes a relaunch correct.

Registered from the ROOT `CMakeLists.txt` ahead of `runner/` (so a backend can link it) and after
`sim/` (it links `gpu_sim_lib` for the program and §2.3.3 image parsers the `perf_sim` backend
already uses). Verilator is never a hard dependency: absent it, the directory warns and returns,
the `rtl/tb/replay/` pattern.

### `harness/common/`

| File | Purpose |
|------|---------|
| `backing_store.h` | The pluggable external-memory image behind a harness's Avalon slave(s), header-only: `BackingStore` (the interface — byte read/write plus the little-endian word read the beat model asks for) and `ByteStore` (the sparse 4 KiB-page map, unwritten bytes read zero). Lives outside any one harness because four consumers share it: `SmTopHarness`, `SocTopHarness` (whose per-SM ports all serve the ONE store — the shared global address space), `ClCoreHarness` (same, one store behind every channel port), and the launch runners' `FlatMemoryStore` adapter, which points a borrowed store straight at the simulator's `FlatMemory`. That adapter sits in `tests/common/flat_memory_store.h` — apart from either runner, because both the `sm_top` runner and the `cl_core` runner borrow a store the same way and neither should have to include the other harness's header to get it |

### `harness/sm_top/`

| File | Purpose |
|------|---------|
| `CMakeLists.txt` | Builds `sm_top_harness` and `sm_top_harness_xunique` -- one static library per X mode (contract rule 5), each a `verilate()` of `rtl/sm_top.f` at `-Wall --assert --x-assign <mode> --x-initial <mode>` plus `sm_top_harness.cpp`, linking `gpu_sim_lib` and exporting `tb/mem_common/` on its interface. Reads the file list through `rtl_read_filelist()` (`rtl/cmake/RtlFilelist.cmake`), the tree's one `.f` reader. Also registers the smoke suite (`rtl_harness_smoke_x0` / `_xunique`), because both library variants are in scope only here |
| `sm_top_probe.vlt` | The Verilator observation probe, **harness build only** -- nothing under `rtl/core/` or `rtl/prim/` changes and the synthesized design is untouched (the `tb/lockstep/fetch_unit_probe.vlt` precedent). Three groups of markings, all read-only: `prim_ram_sdp`'s `mem_q` (the register file's bank arrays, so a thread's committed architectural value is readable -- `gprf_file` publishes only the two operand read-data registers the collector asked for); `fetch_unit`'s `nxt_q` (the per-warp next-fetch address file -- the sequential prefetch address, corrected by taken arrivals and redirects -- for diagnosing a hang); and the ISSUE/WRITEBACK boundary-stream sources -- `issue_cluster`'s exported issue face `is_valid_q` / `is_bundle_q` (the scheduler's rank `opcol` reads; `sm_top` leaves those pins of `u_outer` open and exports only the dispatch rank) and `wb_arbiter`'s per-client presentation inputs (`fx_warp`/`fx_dest`/`fx_mask`, `dv_*_q`, `wbr_*_q`, `swb_*_q`), so a grant seen on the exported take signals is written out with its winner's fields on the grant cycle. **`public_flat_rd -module` applies to EVERY instance of the named module**, so the first marking also reaches the instruction image, the SFU table, the scratchpad banks, the L1 arrays and TMEM's slices -- 221 arrays in all. Verilator's configuration language has no per-instance selector, so that is the narrowest available marking |
| `sm_top_harness.h` / `.cpp` | `SmTopHarness`: clock and synchronous active-low reset; §6.6's TMEM zero sweep at bring-up; the four load faces (`load_program` from a `gpu_sim::ProgramImage`, `load_lookup_table`, `load_data`, `preload_args`); §6.2's launch pulse; `step()` / `run()`; readback (`read_mem`, `read_gpr`, `read_pc`); and the optional ISSUE/WRITEBACK boundary stream (`set_issue_boundary_trace(path)`, pre-launch), written through the simulator's own `IssueBoundaryTraceWriter` in the `--issue-boundary-trace` format so `tools/issue_stream_diff.py` can compare the RTL's issue/writeback schedule against the sim's record for record -- `trace_and_perf_counters.md` §4.8.7 specifies what each record reads. It checks the composition's standing invariants every cycle — among them that no warp issues on a frozen cycle, keyed on `wb_stall_q`, the arbiter's REGISTERED stall, which is high on the frozen cycle itself, the cycle the scheduler holds its issue. §6.5's completion predicate `machine_quiet()` reads the fixed units' **selected face** `fx_valid`: a live skid entry exists only on a frozen cycle, so the selected face is a complete occupancy view on any cycle the machine can be quiescent. External memory is `tb/mem_common/avalon_slave.h` -- FIXED mode by default, at the delay `sm_fixed_delay_for_sim_latency` derives from the sim's latency (the constructor takes the slave DELAY, not a sim latency), or DRAMSim3 through the `rtl_tb::RuntimeMode` constructor overload, which `tests/common/rtl_launch_runner.h` and the runner's RTL backend both select from `SimConfig::memory_backend` (DRAM state is per instance, so a chain's launches each start with cold rows and a cold refresh phase) -- with its `word_source` hook redirected into a backing store, and each accepted write beat applied into that store under its own byte enables -- exactly the "master that writes the memory it later reads" consumer the hook exists for. **The store is PLUGGABLE**: `BackingStore` is the interface (byte read/write plus the little-endian word read the beat model asks for), `ByteStore` the sparse 4 KiB-page map the instance owns by default (unwritten bytes read zero), and the constructor's optional second argument names a BORROWED store instead. The seam exists because one launch is one instance while a host-driven multi-launch chain needs external memory to survive the whole chain: `tests/common/rtl_launch_runner.h` passes a store backed by the simulator's `FlatMemory`, so the RTL and the host code between launches address one set of bytes with no copy step. The header also MIRRORS the DUT's elaborated geometry as constants (`kNumWarps`, `kLanes`, `kImemWords`, and §5.7's scratchpad as `kSmemWords` / `kSmemBanks`), and both launch paths refuse a `SimConfig` naming another scratchpad geometry up front: the scratchpad is a package constant, and a kernel staging map built for a larger one reaches above the DUT's top, where the narrow address fields ALIAS it onto the low region rather than fault (the failure the flagship chain's narrow-M matmul once shipped with) |

**ONE KERNEL LAUNCH PER INSTANCE**, and the class rejects a second. Block RAM contents survive
`rst_n` (`prim_ram_sdp` artifact 4: no reset port, power-up is the only defined initial state), so
§6.3's "x7-x31 are initialized to 0" holds STRUCTURALLY at power-up and by nothing else; a relaunch
would inherit the previous kernel's registers and both images. §6.6's `CTRL.RESET` is the operation
that would restore them and its control plane does not exist. A fresh instance is the reset.

**IT ALSO PLAYS THE GRID BARRIER'S PLATFORM (§4.9.1).** A standalone SM has no sync node, so
`step()` is the node — `gbar_sync_node` at `NUM_SMS = 1`, rank for rank: `gbar_ready_q` is captured
into the node's registered input rank (`gbar_rdy_q_`) on the cycle it stands, the fire is decided on
that rank the cycle after, and `gbar_release` is driven the cycle after that (the release register,
wired straight to the pin as `soc_top` wires it), so a `GBARRIER` picked at N with the SM drained is
consumed at N+5 — the composed node's count, and the count `TimingModel`'s single-SM join charges on
the simulator side. The arm/re-arm is the node's (one grant per ready, no second grant until the
rank has read ready low again), and it lives here rather than in a caller so every consumer of the
class gets the semantics with no RTL special case and no per-caller wiring. `gbar_releases()` reports the count —
one per `GBARRIER` the kernel executed. Note the completion predicate is untouched by any of this:
a PARKED warp is resident, so `all_inactive` is false at a barrier and `run()` cannot mistake a
grid barrier for the end of the kernel.

**Consumers.** Three, all outside this directory. `rtl/tb/sm_top_harness/` is the smoke suite;
`runner/src/backends/rtl_backend.cpp` is the single-launch `--backend=rtl` path; and
`tests/common/rtl_launch_runner.h` is the MULTI-LAUNCH one -- the `launch_sequencer.h` launch
runner that a GPT-2 flagship bench installs under `--rtl`, giving every launch in the chain a fresh
instance over one borrowed `FlatMemory`-backed store. That third consumer is why the store became
pluggable; it needs nothing else the other two do not already use, because a fresh instance per
launch covers what the simulator re-establishes per launch (fresh `TimingModel`, re-seeded register
file and divergence state, persistent external memory). It is stricter than a relaunch: TMEM and the
scratchpad persist across launches on hardware and in the simulator's chain (§6.6), while a fresh
instance starts both at power-up zero, so this runner cannot expose a kernel that leans on zeroed
on-chip state at launch -- the simulator chain and the CL core's relaunch can. The per-launch
`LAUNCH` line both runners emit under `GPU_SIM_LAUNCH_DUMP=1` -- the direct sim-vs-RTL correlation
-- is specified in `trace_and_perf_counters.md`.

**The §6.6 zero sweep runs at BRING-UP, not at launch.** §6.6 attaches "Tensor Memory (TMEM) is
zeroed" to `CTRL.RESET`; the two per-warp registers that clear on both events (the copy shape
register and the TMEM base register) say "both on reset and on every kernel launch" explicitly and
the TMEM bullet states that `CTRL.RESET` is the only event that zeroes TMEM. Construction plus reset is this harness's stand-in for `CTRL.RESET`, so
the sweep belongs there. It is redundant for correctness -- TMEM is block RAM and powers up zeroed
-- and kept anyway, so the harness does not silently rest on power-up state for a property the spec
assigns to reset.

**THE DRAIN PREDICATE IS A SETTLE WINDOW, not an instant** (`kSettleCycles` = 64), and that shape is
load-bearing. `all_inactive` is produced at the ECALL's DISPATCH (§6.5's RTL note), and two kinds of
work outlive it: a fixed-latency result still in an execute pipe has not reached the register file,
and a store the cache side has accepted has not necessarily reached the bus -- `lsu_cluster`'s
`st_idle` is explicitly a CACHE-SIDE condition, and the write buffer behind it is reported on its
own pin (`mem_transport_idle`, `lsu_mem_if`'s `transport_idle` by wires). **Measured on the
store-stride kernel, the last write command appears NINE cycles after `all_inactive` first rises.**
So completion requires every term -- the SM status folds (`lsu_idle` AND `mem_transport_idle`, the
two halves of §5.6.1, among them), the pipeline faces (`dp_valid_q`, `cmt_valid_q`, the four
writeback client valids, `dv_busy_q`, `hd_pop`) and the bus (no command, no read job outstanding in
the slave) -- to hold CONTINUOUSLY for the window; any one of them restarts it. The transport term
strengthens the predicate without moving it: the settle window already covered every drain the
corpus produces, and adding the term leaves all backend-diff and soc-diff cycle counts unchanged. Counting bus-quiet cycles INDEPENDENTLY of the SM's own quiescence is the wrong shape and passes
a kernel whose last store is still in the write buffer, because the SM can fall quiet inside a
stretch of bus silence that is merely the gap between two bursts. Both failure modes were observed
before the predicate took this shape.

**Cycle counts are not the simulator's, and the memory is CALIBRATED so that the gap is not the
memory's.** The BFM's FIXED delay is derived from `SimConfig::external_memory_latency_cycles` (17)
by the whole-SM rule in `avalon_slave.h` — `sm_fixed_delay_for_sim_latency(L) = L - 6`, so 11 at
the default — measured on the Verilated `sm_top` so that a global load's miss-over-hit round trip
is the same number of cycles on both machines (31 at L = 17; the RTL pays `delay + 20` against the
sim's `L + 14`: request path +3, four-beat return +3, the two transport divergences the verdict
register accepts). It is deliberately NOT the lockstep's `(L + 1) - kStructReadDepth`, which
calibrates `lsu_mem_cluster` against the sim's memory OBJECT alone at that cluster's client face;
the two rules differ by exactly the two structural cycles the sim's own cache-side model already
charges (the read screen's warm-up and the transport admission), which the composed comparison
includes and the object-alone one does not. What the calibration leaves is
not memory: a uniform +2 on every instruction's issue-to-writeback (the front end's registered
issue ranks — issue to dispatch is 3 cycles here, 1 in the sim), the posted write's burst
occupancy, and §6.5's completion being a settle WINDOW (`kSettleCycles` = 64) on top of the last
busy cycle where the sim's count ends on the first drained cycle. The runner's RTL backends print
`Kernel cycles (launch to quiet):` — the count from the launch pulse LESS the window — beside
`Total cycles:`, and the benches' `--rtl` launch runner reports the same pair as
`LaunchResult::cycles` / `kernel_cycles`. Use the harness for ARCHITECTURAL results; even the
adjusted count is context, not a contract.

**Throughput: ~95 K simulated cycles/s** (8 warps in a tight ALU loop, 500 K cycles, Release build),
~112 K on the shorter store-stride arm. The figure sizes the compliance-suite plan.

**Localizing WHERE the schedules differ** is the issue-stream differential: `--backend=rtl
--issue-boundary-trace=<path>` writes the §4.8 ISSUE / WB / WB_STALL stream from this harness
(record cycle 0 = the launch step), and `tools/issue_stream_diff.py` aligns it against the
simulator's file on the first `ISSUE` of the sim's first-issuing warp, then reports the first
identity / field / timing / order / count divergence with context, the per-unit issue→writeback latencies of both machines, and the
per-warp per-unit drift. `tests/rtl_e2e/run_issue_diff.sh` drives a manifest entry through both
backends and the comparator; its sim-vs-sim self-check is a CTest, the cross-backend form is the
realignment diagnostic.
### `harness/soc_top/`

| File | Purpose |
|------|---------|
| `CMakeLists.txt` | Builds one harness library per (SM count, X mode) elaboration over `rtl/soc_top.f`, the `harness/sm_top/` pattern with the SM count as an argument: `soc_top_harness` / `soc_top_harness_xunique` (2 SMs, `PREFIX Vsoc_top`) and `soc_top6_harness` (the six-SM deployment shape, `PREFIX Vsoc_top6`, `--x-assign 0` only — it serves the runner and the six-SM e2e diff, the X-mode pair is the smoke's). Each library's one `add_soc_top_harness_lib(name xmode num_sms prefix)` call feeds both its `verilate()` (`-GNUM_SMS`, `PREFIX`) and the instantiating TU's `SOC_TOP_MODEL` / `SOC_TOP_MODEL_HEADER` / `SOC_TOP_ELAB_NUM_SMS` definitions, so model, header and count cannot drift apart; distinct prefixes are what let one runner link all three Verilated models. The six-SM elaboration costs ~45 s of Verilator at configure (~0.9 GB peak) and ~3.7 min of C++ at `-j3` (~1.2 GB peak across the jobs). Registers the soc smoke suite (`rtl_soc_harness_smoke_x0` / `_xunique`, 2 SMs) |
| `soc_top_harness.h` | Declares the driver as `SocTopHarnessT<Vtop, NumSms>` over a FORWARD-DECLARED Verilated model (held by `unique_ptr`), with the aliases `SocTopHarness` (`Vsoc_top`, 2) and `SocTopHarness6` (`Vsoc_top6`, 6) and `extern template` declarations for both, so a consumer constructs either machine without including either model's header |
| `soc_top_harness_impl.h` | The member definitions, included only by the instantiating TU after the model header. Every multi-bit per-SM plane is read through `rtl_tb::plane_bits()` (`tb/mem_common/plane_bits.h`), which takes a field out of whatever C++ type Verilator gave the plane — a scalar up to 64 bits, a word array above (at six SMs `hd_pop` / `active_q` are 48-bit and `pn_pc` 192-bit) — and `soc_top_geometry_matches()` holds the image, SFU-image, channel-count and ≤ 32-port mirrors |
| `soc_top_harness.cpp` | The instantiating TU: includes `SOC_TOP_MODEL_HEADER` and the impl, and explicitly instantiates `SocTopHarnessT<SOC_TOP_MODEL, SOC_TOP_ELAB_NUM_SMS>` — compiled once per harness library |
| Driver semantics (`soc_top_harness.h` / `_impl.h`) | `SocTopHarnessT`, the multi-SM peer of `SmTopHarness` (spec §6.8): broadcast load faces driven once, one launch pulse starting ALL SMs, completion at the all-SMs-DONE join (every SM's drain terms AND every channel quiet AND every splitter's write counting settled, one shared settle window), first-panic-on-any-SM latched with its SM index, per-SM Avalon traffic censuses, and the standing composition invariants checked per SM per cycle. **N × C slave models, ONE store**: every (SM, channel) plane gets its own `avalon_slave.h` model (FIXED or DRAMSim3 — in DRAM mode that is one independent channel per port, the static-partition topology at its smallest), all serving the one shared `BackingStore` (`harness/common/`). Each model carries a **deterministic per-channel latency offset** above channel 0's calibrated delay (`sm_fixed_delay_for_sim_latency`, as `SmTopHarness`) so the channels of one port return at different delays: a uniform-latency harness would leave `mem_port_splitter`'s reorder path dead in every composed run, so the skew is a gate condition rather than a nicety, and it is deterministic so a composed run stays reproducible. Each model also **pulses `wr_complete` at final-beat commit** — the local stand-in for the AXI3 adapter's BRESP, and the input the splitter's outstanding-posted-write counter (and therefore the drain join above) is anchored on. The BFM binds scalar `avl_*` names, so each model speaks to an `AvlPortView` — a plain struct with those names — and `step()` copies (SM, channel) plane slices → views before the models observe and views → planes before the DUT evaluates. No GPR/fetch-PC probe (diagnostic-only in the single-SM harness; the multi-SM gates are memory compares). **No grid-barrier driving**, unlike `SmTopHarness`: §4.9.1's sync node is inside `soc_top`, so the harness only WATCHES — `gbar_ready_plane()` exposes the per-SM ready plane and `gbar_ready_cycles()` counts the cycles at least one SM presented ready, which is what distinguishes a machine hung AT a grid barrier from one hung anywhere else. The join predicate needs no change either: a parked warp is resident, so `all_inactive` stays false at a barrier. One launch per instance, as for `SmTopHarness` and for the same block-RAM reason |

### `tb/soc_top_harness/`

| File | Purpose |
|------|---------|
| `tb_soc_top_harness.cpp` | The multi-SM harness smoke (SMOKE tier — `soc_top` opens its own exploration window): the identity-witness kernel (every lane of every warp of every SM stores `(num_sms<<24)\|(sm_id<<16)\|(warp<<8)\|lane` at its SM-global thread slot — one broadcast image, the straps the only differentiator; both ports' write censuses and all 128 words checked), an ECALL-only kernel reaching the join with both buses silent, and EBREAK panicking the launch with the SM named. Every expectation hand-derived from §2.1/§6.3/§6.4/§6.5; both X modes |

### `harness/cl_core/`

| File | Purpose |
|------|---------|
| `CMakeLists.txt` | Builds three libraries from one instantiating `cl_core_harness.cpp` — `cl_core_harness` / `cl_core_harness_xunique` (the 1-SM elaboration, `PREFIX Vcl_core`, both X modes) and `cl_core_harness_sms2` (the 2-SM elaboration, `PREFIX Vcl_core_sms2`, x0) — the `harness/soc_top/` idiom over `rtl/cl_core.f`: each library's `CL_CORE_MODEL` / `CL_CORE_MODEL_HEADER` / `CL_CORE_ELAB_NUM_SMS` come from the same arguments as its verilate() call, so both instantiations link into one binary (the runner's `rtl_cl` backend links the two x0 libraries). Three parameter overrides each carry a reason in the file: **`-GNUM_SMS`** (`CTRL.START` launches EVERY SM with one shared PC and warp mask, so the launch-sequencer chains — single-SM kernels — run on the 1-SM config, the AWS ladder's first, and the multi-SM e2e kernels on the 2-SM one), **`-GCH_SEL_LSB=12`** (the soc-harness simulation-only override: the RTL default 29 would put every address an e2e kernel touches on channel 0 and leave the splitter's reorder core dead) and **`-GSLICE_REMAP=0`** (the AXI address IS the SM byte address, so the one shared store behind every port is the flat SM address space, and under the HBM fabric mode every access below 512 MB lands on pseudo-channel 0). Registers the CL smoke suite (`rtl_cl_harness_smoke_x0` / `_xunique`) |
| `cl_core_harness.h` / `cl_core_harness_impl.h` / `cl_core_harness.cpp` | `ClCoreHarnessT<Vtop, NumSms>` (aliases `ClCoreHarness` for the 1-SM elaboration, `ClCoreHarness2` for the 2-SM one, both `extern template`; the header forward-declares the Verilated classes and holds the model by pointer, so a consumer needs no Verilated header; the member definitions live in `cl_core_harness_impl.h`, and `cl_core_harness.cpp` is the instantiating translation unit that includes the elaboration's model header, asserts `cl_core_geometry_matches` and instantiates its one shape — `SocTopHarnessT`'s split), the third harness and the first that drives **no bare ports at all**. Its two siblings exist to stand in for the absent §6.1/§6.7 control plane; `cl_core` HAS that plane, so this class is simply the host: CSR pokes over the ocl AXI4-Lite face, images as dma_pcis write bursts, results out of the AXI3 slaves' one shared `BackingStore` (`harness/common/`). **Multi-launch is the contract**, the reverse of both siblings — `soc_csr`'s launch FSM sweeps x1–x31 per launched warp on every launch (§6.3) and `CTRL.RESET` restores the machine (§6.6), so an instance is a powered-up machine rather than one kernel. The sequencing rule that follows is enforced here rather than left to callers: a launch starts from IDLE or, as a **relaunch**, from DONE (§6.2), while image loads stay IDLE-only. `load_program` composes the whole NOP-filled `kImemWords` image locally with the sub-image segments overlaid (segments above the image top go straight to the store on every call — the host's data-window role) and compares it with the image the machine holds: an unchanged image is not reloaded and leaves the machine where it is; a changed one is written after a private `ensure_idle()` (which issues `CTRL.RESET` and waits out the sequence when the machine is not IDLE), in ≤256-beat bursts — all `kImemWords` words on the first load, then only up to the larger of the new and the previous program's extent, which keeps everything past any program a NOP. `launch` relaunches straight from a clean DONE (no panic, no sticky error) and otherwise goes through `ensure_idle()`; after a relaunch's START it waits for STATUS.DONE to fall, so `run()` cannot mistake the previous launch's DONE for the new one's. A chain that launches one program repeatedly therefore runs every launch after the first through the relaunch path; `launches()`, `relaunches()` and `image_loads()` count the three events. §6.6's persistence clause holds for the whole load surface (instruction image, SFU table copies, and the reset-less descriptor MLAB alike), so a caller reloads only what changed; `load_lookup_table` is one burst at the window's SFU sub-window; `launch(start_pc, num_warps)` takes a warp COUNT, because `soc_csr` derives the mask from it. `run()` polls STATUS over AXI-Lite — each poll a real read, so the machine advances at the host's own cadence — bounded in slow cycles from the launch write; `kernel_cycles()` reads CYCLE_LO/HI, the hardware's own launch→DONE count and the number a runner reports. **Geometry is verified, not assumed**: construction reads ID and GEOM0–GEOM2 the way host software must and latches an error if the machine is not the one the mirrors describe. **Two clocks, event-driven**: the 5:9 deployment ratio as 18/10 ticks with the `tb/cl_core/` observable sequence, but ticks on which neither level changes are skipped outright — a required performance property, since the flagship chains run through this loop. **The HBM data window is exposed as `window_write` / `window_read` / `window_read_word`** — dma_pcis bursts above bit 36 carrying raw physical HBM addresses, the path the deployment host has, where `load_data`/`read_mem` are the model-shared view of the same bytes. They are non-const (real bursts advance the machine), byte-granular (partial head and tail beats travel under WSTRB), chunked into ≤256-beat bursts, and legal while the machine is not running (IDLE, DONE or PANICKED — results are read back in DONE, before any reset); issued while BUSY the hardware answers SLVERR and the call latches an invariant error. One `axi3_slave.h` model per channel port (four per SM), their `byte_reader`/`byte_writer` pair rebound onto the shared store; **port 0 is constructed with `muxed_port`**, being the one the host window shares. **Two memory modes over those slaves.** FIXED (the default): each slave times itself, with **deterministic per-channel latency skew** (uniform latencies would leave the splitter's reorder core dead) and seeded jitter. **HBM FABRIC** (a `SimConfig` handed to the constructor): the simulator's own F2 fabric behind the bridges' AXI faces — a `gpu_sim::HbmAxiFaces` built from that config, the class the `hbm_f2` memory backend's `HbmAxiFabric` is driven through too, so the CL package's register slices, the HBM IP's ports and switch, the controller latencies and the DRAMSim3 pseudo-channels (or, under `hbm_fabric_model = "axi_fixed"`, that model's jitter-free fixed slave) have one implementation for sim and RTL. Once per AXI tick, between the plane pull and the slaves' `drive()`, `drive_hbm()` hands the fabric what each bridge presents (the masters' AXI outputs are registered and independent of the readies, so the answer is final before the edge) and copies its answer into each slave's `Axi3ExternalTiming`; the slaves keep the bytes and every monitor. The config must describe this elaboration — `num_sms` = `kNumSms`, four channels, 128 B lines of 32 B beats, `hbm_slice_map = "passthrough"` and `hbm_ch_sel_lsb` = `kChSelLsb` (12) — or construction throws: the bridges zero-extend the SM address, so every access below 512 MB lands on pseudo-channel 0 (SM s channel c is HBM port 4s + c, so at two SMs SM 1's ports sit one switch block away and pay the distance latency and the lateral links), and the simulator run that matches it names the same map. `hbm_fabric()` exposes the fabric's census. `ClPanicRecord` mirrors the §6.1.1 panic registers, with `has_pc` false whenever PANIC_PC reads 0 — the issue-side fault face exports no PC (the gap logged in `UNTESTED.md`), and a host cannot see which face raised the fault |

**Consumers.** Three, all outside this directory. `rtl/tb/cl_core_harness/` is the smoke suite, and
`tests/common/cl_launch_runner.h` is the launch-sequencer runner a GPT-2 flagship bench installs
under `--rtl-cl` -- the LOCAL TWIN OF THE DEPLOYMENT RUNNER, since it drives exactly the registers
and windows an on-device runner drives rather than the bare faces its `sm_top` sibling drives. It
constructs **one machine for the whole chain** (the sibling constructs one per launch), which is
what puts relaunch — the START-from-DONE path whenever consecutive launches share an ELF, the
reset path otherwise (`ClCoreHarness` picks) — the §6.3 GPR sweep and the §6.6 reset sequence
under the flagships' bit-exact stage goldens rather than under a smoke test alone; external memory is the simulator's `FlatMemory`
through `FlatMemoryStore`, so host code between launches reads exactly the bytes the RTL wrote. One
chain per process is its contract: the machine holds architectural state, so a second chain over a
different model is refused rather than silently served. `--rtl-cl --memory-backend=hbm_f2` (with
`--hbm-slice-map=passthrough --hbm-ch-sel-lsb=12`) runs the chain in HBM fabric mode;
`--memory-backend=dramsim3` (the DDR3 model, which has no AXI-face form) is refused, and the runner
mirrors the sibling's warp-count and scratchpad-geometry refusals. The third consumer is the
runner's `rtl_cl` backend (`runner/src/backends/rtl_cl_backend.cpp`), which runs one program on
either elaboration (`--num-sms` 1 or 2) in either memory mode and backs the `rtl_e2e_cl_*` gates.

**THE WHOLE §2.3.3 IMAGE SURVIVES `CTRL.RESET`**, as §6.6 states: the table copies are
`prim_ram_sdp` and the descriptor file is a reset-less `prim_ram_mlab`, so neither has anything
`rst_n` can clear, and `cl_launch_runner.h` loads the image ONCE per machine — which makes every
later SFU-using launch of a flagship chain a standing witness that the persistence is real. The
reset-lessness is load-bearing: a descriptor file cleared by the reset sequence would silently
evaluate every PWL family as a raw table read from the machine's second launch on, visible only
to bit-exact output checks (the fault class the flagship chains exist to catch).

### `tb/cl_core_harness/`

| File | Purpose |
|------|---------|
| `tb_cl_core_harness.cpp` | The CL-core harness smoke (SMOKE tier — `cl_core` and its members are in their exploration windows): **five launches on one powered-up instance**, driven entirely through the library's host surface. Construction's geometry check standing; the identity-witness kernel through `load_program`'s NOP-fill + overlay composition (64 words checked); the §6.3 relaunch-sweep witness with NO explicit reset call — the kernel stores x17, which launch 1 left holding a nonzero witness word in every launched lane, so 64 zero readbacks are the FSM's GPR sweep working AND the harness's automatic IDLE gate working; EBREAK reporting through the §6.1.1 panic registers (`has_pc` false, PC 0, cause 0 — the sweep's third witness); and the identity kernel again at a fresh base for full recovery; then launch 5 repeats launch 4's image, so `load_program` keeps the machine in DONE and `launch` takes the relaunch path (`relaunches() == 1`, `image_loads()` unchanged at 4) with the new ARG0 honoured. **Launch 1's results are read back over the HBM data window** (`window_read`) rather than out of the shared store, so the library gate covers the extraction path the deployment host has. Every expectation hand-derived from §2.1/§6.1.1/§6.3/§6.4/§6.5/§6.7; both X modes |

---

## `rtl/synth/` -- Quartus flow

Tier 2, remote worker (`/resources/quartus_synthesis_worker.md`). **Not CTests** -- the worker is a
laptop VM with no availability guarantee; a submitted-but-unharvested or unsubmittable job gets a
`SYNTH-PENDING` entry in `/UNTESTED.md`.

### `synth/probes/common/`

| File | Purpose |
|------|---------|
| `clocks.sdc` | the 150 MHz target: `create_clock -period 6.667` on `clk` |
| `parse_fit.py` | parses a fit/STA summary pair into JSON and checks it against an `expected.json` of `eq`/`le`/`ge` constraints; nonzero exit on any violation. An `expect` key is informational only (a mismatch warns, never fails), which is how the assertion files carry their diagnosis prose beside the constraint. `--fit` yields `alm` / `registers` / `dsp` / `m10k` / `pins` / `fitter_status` from the fit SUMMARY; `--sta` yields `worst_setup_slack_ns` (worst across all clocks and corners). **`--fit-rpt` yields the LUTRAM keys `mlab` / `alm_memory` / `mlab_bits`**, which have no fit-summary line at all -- an MLAB is a LAB spent as memory, so it is counted in the ALM/LAB ledger and NOT under "Total RAM Blocks" (which counts M10K only). Keys appear only when their line is found, so passing `--fit-rpt` for a design with no LUTRAM is a harmless no-op |
| `report_paths.tcl` | detailed setup-path reports for hot-spot analysis, emitted at BOTH slow 1100 mV corners: `<rev>.paths_full_<corner>.rpt` (top 100 paths, node-by-node) and `<rev>.paths_pairs_<corner>.rpt` (worst path per register pair, 5000 pairs), with `<corner>` = `m40c` or `100c`. Both, because neither is always the worst -- the script reported -40 C alone until the P22/P26 snipe rounds both bound at **100 C**, refuting the cold-corner premise. `<rev>.sta.summary` stays the authority on WHICH corner binds (it is multi-corner and is what `parse_fit.py` reads); these say WHERE, per corner, with the corner in the file name |
| `choose_parallel.sh` | the occupancy → fit/STA `--parallel=N` ladder (worker doc rule 1; a non-empty override argument is returned verbatim). Run on the worker by the launcher from inside the flow's own flock, so the caller's lock is excluded from the count |
| `harvest_remote.sh` | the harvest's worker-side half, run by `harvest.sh` as one command under the job's flow lock (non-blocking: a held lock is refusal exit 3 before anything happens). Requires the launcher's completion marker `.flow.done` with `status=0` (exit 74 none / 75 failed) and a complete, consistent report set (exit 76: missing report, STA summary older than the fit summary, or a report written after the marker), then streams the artifact set to stdout as a tar. Read-only on the worker; refreshed onto it at every harvest like `choose_parallel.sh` |

### Probes

Each probe directory holds a `setup.tcl` (Quartus project: Cyclone V `5CSEBA6U23I7`,
`NUM_PARALLEL_PROCESSORS 1` -- the pinned baseline, which map runs at and the launcher's `--parallel=N` overrides for fit/STA -- the file list, `clocks.sdc`, and
`VIRTUAL_PIN` on every non-clock port) and one or more `expected.json` assertion files. The two
TENSOR cluster probes (P10, P12) ship a **local** `clocks.sdc` instead of `common/`'s -- same
6.667 ns period, but the file carries the overconstrain-versus-gate rationale and lets the cluster
constraint move independently of the per-unit probes; the two memory-side cluster probes (P23,
P27) use `common/`'s, their gate posture living in `expected.json` prose instead. Probes whose
DUT is not a synthesizable top on its own also carry a `synth_probe_*.sv` wrapper; `tensor_array` and
`tensor_mem` are fit **directly as their own top** in this flow (the dot-product-unit array's
`tensor_array/synth_probe_tensor_array.sv` is a Vivado-only wrapper, probe V15's top, written to the
same idiom and not read by `setup.tcl`). Probe wrappers register everything on both sides
so nothing can be trimmed and STA sees real reg->reg paths -- serial shift registers in, an XOR fold
out, I/O kept to a handful of pins under `VIRTUAL_PIN`. A DUT whose freeze pin is a replica vector
takes it from a `(* dont_merge *)` storm bank in the wrapper, one flop per replica, every bit folded
into the capture rank: a wrapper presenting the freeze as one flop fanned out would build exactly the
circuit the replication exists to avoid, and an unfolded replica is a trimmable one. `tensor_array`
and `tensor_mem`, fit directly as their own tops, take the vector on wildcard `VIRTUAL_PIN`s instead.

**A new DUT output pin obliges its probe wrapper**, since an unfolded output is a trimmable one: the
pin joins the wrapper's narrow-signal fold and the harvested numbers below become stale by the
counter's own flops until a re-fit. The §4.3 scheduler observables added to `lsu_addr_fifo`
(`meta_pushes_q`), `lsu_cluster` (`st_fifo_pushes_q`) and `smem_unit` (`completions_q`) are folded in
P24, P27, P11/P14, P12 and P31 on exactly that rule, and the §4.2 fetch-scan exports added to
`decode_cluster` (`ib_occ_q`, and the pending-slot warp export -- binary `pend_warp_q` when the fold was
measured, one-hot `pend_oh_q` since the P46 round-3 reshape, joined by the rank's own `dq_oh_q` at the
round that closed the campaign) are folded in **P45** on the same one --
capture rank 1,769 -> 1,796 as measured (1,801 at the one-hot width), harness 1,944 -> 1,971 (1,976).
The P45 top carries the closed shape's faces; **the fit behind those numbers does not, and the re-fit
is owed.**

**That rule's recheck is the one case where re-fitting a fold moved timing, and it is worth reading
before assuming the next one is free.** P45's recheck measured **−1.002 against the parked −0.616**
where a neutral result was predicted, on a netlist whose only source change is two additive export
ports. The per-path evidence says the regression is **not** a harness capture path -- every one of
the 100 worst paths at both corners captures into DUT logic (`instr_buffer|entry_q[…]`), none into
the wrapper's capture rank, at unchanged logic depth -- so it is interconnect and placement, not
added logic. Which of the two placement mechanisms (added capture-rank load, or the exports' DUT-side
fan-out) carries it is **not determined**, and the parked shape's path reports were not preserved, so
no path-level diff is possible from the artifacts on hand. The transferable caution: an added export
pin costs the wrapper flops by rule, but it can also perturb placement, so "pure fan-out, therefore
neutral" is a prediction to be measured rather than assumed.

| Probe | Top / job | Status |
|-------|-----------|--------|
| P1-P3 | `synth_probe_mult_pack` N=3/48/256 -- `rtl-mult-pack-n{3,48,256}` | harvested; pins the three-per-block DSP packing ratio (1 / 16 / 86) |
| P4 | `tensor_array` -- `rtl-tensor-array` | harvested 2026-07-30: 112 DSP / 0 M10K, 8,576 ALM, 26,138 regs, **+0.338 ns** |
| P5 | `synth_probe_ram_sdp` (256x32, `OUTPUT_REG=1`) -- `rtl-ram-sdp` | harvested 2026-07-30: 1 M10K / 0 DSP, **+3.55 ns**. A second configuration (`setup.tcl smem` -> rev `ram_sdp_smem`, job `rtl-ram-sdp-smem`, asserted by `ram_sdp/expected_smem.json`: M10K == 2, DSP == 0, fitter Successful, setup slack >= 0) pins the narrowed scratchpad bank shape, 512x32 at `OUTPUT_REG=0` -- one M10K cannot serve 512 rows in its x32 SDP mode, so the pair must depth-cascade; submitted, unharvested -- `SYNTH-PENDING` |
| P6 | `tensor_mem` -- `rtl-tensor-mem` | harvested 2026-07-30: **52** M10K / 0 DSP, **+0.534 ns** |
| P7 | `synth_probe_fifo_ram` (128 x 48) -- `rtl-fifo-ram` | harvested 2026-07-31: 2 M10K / 0 DSP, 106 ALM / 191 regs, **+0.968 ns** |
| P8 | `synth_probe_tensor_cmd_fe` -- `rtl-tensor-cmd-fe` | harvested 2026-07-31: 2 M10K / 0 DSP, 293 ALM / 557 regs, **+0.734 ns**; packed struct on a port accepted |
| P9 (**RE-HARVESTED 2026-08-02 at the narrowed 16-bank geometry: all assertions pass -- 0 M10K / 0 DSP, 5,848 ALM / 10,378 regs, +0.339 ns**) | `synth_probe_tensor_stage` -- `rtl-tensor-stage` | harvested 2026-07-31 (third fit), **at the predecessor 32-bank geometry**: 0 M10K / 0 DSP, 4,598 ALM / 10,191 regs, **+0.067 ns -- thin**, re-check at cluster |
| P10 (**RE-FIT 2026-08-02 at the narrowed geometry: resources exact, 15,052 ALM; the 133 MHz gate fails on placement/fan-out families -- timing DEFERRED to integration-phase fit-effort work by user decision**) | `synth_probe_tensor_cluster` -- `rtl-tensor-cluster` | Resources pinned as equalities (54 M10K = 52 + 2, 112 DSP) because every part has been fit alone -- any other number means storage was inferred behind the design's back. **Timing is the question**: the sequencer -> stage combinational index leg, and P9's thin margin under cluster placement pressure. `SYNTH-PENDING` at the narrowed geometry |
| P11 | `synth_probe_smem` -- `rtl-smem` | **FAILED, and the datapath it measured is retired.** The full-width single-cycle scatter came back at 42,701 / 41,910 ALM (102%, unplaceable) and the relation-matrix redesign placed at 27.1 K ALM (65%) but was UNROUTABLE at placement effort 2. Storage was free in both (32 M10K, 0 DSP). Its successor was the 32-bank fixed-mapping datapath, gated by P13 |
| P13a / P13b (**RETIRED at round 5 -- the 32-bank scratchpad is superseded by the 16-bank phased geometry; P14 is the live campaign**) | `synth_probe_smem` -- one run per `ENG_WRITE_CLIENT` value | **Five rounds ran against the 32-bank fixed-mapping datapath.** Rounds 2-4 placed and routed cleanly with `m10k == 32` holding -- round 4 (P13b): 11,947 ALM / 17,768 regs / 0 DSP, slack **−1.634 ns**. **Round 5 (the campaign endpoint, 2026-08-02)** closed the round-4 residual (the detector's verdict cone into the FIFO record's verdict field) with a verdict sidecar, but the sidecar's unpacked `sc_ctrl_q[4]` array was itself inferred into a block RAM -- 33 M10K, failing `m10k == 32`, at 11,888 ALM / 17,755 regs / 0 DSP / **−1.114 ns**. That finding -- an unpacked array at a variable index is the memory-inference pattern -- is why the shipped scratchpad's sidecar is a flat packed vector with per-slot decoded-enable writes instead (`core/smem_unit.sv`). See the round-by-round record in `rtl/synth/probes/README.md` and the closing verdict in `project_status.md` § RTL Bring-Up |
| P14a / P14b | `synth_probe_smem` at the 16-bank phased `smem_unit` -- one run per `ENG_WRITE_CLIENT` value, same GO/NO-GO structure as P13 | `rtl-smem-n16{a,b}`. `smem/expected.json`: `m10k == 32` (16 banks x 2 depth-cascaded blocks), `mlab == 105` (the SIMT decoupling FIFO's ring, ⌈2089/20⌉ memory LABs -- the only LUTRAM in the design), DSP == 0, fitter Successful, setup slack >= 0. **GATE CLOSED 2026-08-02 at a user-set −1.2 ns slack floor under the 150 MHz overconstraint (~127 MHz): round 4 -- 8,936 ALM (−24.8% vs the 32-bank endpoint's 11,888) / 16,037 regs / 32 M10K exact / 0 DSP, slack −1.137, all assertions pass at the floor.** The round-1 questions all answered: the halved width did not close 150 MHz outright (four rounds cleared every targeted cone; the residual is placement noise, closure re-opens at full-SM integration), the flattened sidecar stayed in fabric flops, and the depth-cascaded bank pair held `m10k == 32`. **AREA ROUND 1 (2026-08-27, `rtl-smem-n16b-area1` vs a same-tree `rtl-smem-n16b` re-fit, both `--parallel=1`): the decoupling FIFO re-pointed `fifo_reg` → `fifo_mlab` -- 8,847 → 7,481 ALM (the entity 3,580 → 2,076), 16,016 → 10,042 regs, 103 MLAB / 1,030 memory ALMs (the geometric 105 less the 64 trimmed never-read sub-word bits), 32 M10K / 0 DSP exact, slack −1.933 → −1.315; the `entry_q` family retired, the E1 gather (`lw_word_q`) now binds below the −1.2 floor as it did before the lever at N=1 -- adopted on the area census, floor decision the user's.** Round-by-round record: `rtl/synth/probes/README.md` |
| P12 (**STALE -- RE-FIT OWED** at the 16-bank geometry, after P14 and the P9/P10 re-fits land) | `synth_probe_tensor_smem_cluster` -- `rtl-tensor-smem-cluster` | Resources pinned as equalities: M10K == **86** (54 tensor + 32 scratchpad, unchanged in total by the narrowing), DSP == 112. Gated at **133 MHz** under the 150 MHz overconstraint (slack floor -0.833 in `expected.json`, local `clocks.sdc`), the P10 mechanism carried over. **Timing question**: the §5.7 streamer edge, a real cross-module route for the first time -- the fill address out into the banks' row decode, the 512-bit registered bank output back into the staging buffer's write fan-out, and the acquire/busy round trip -- plus whether 86 M10K + 112 DSP + ~48 K registers of placement pressure moves either half's critical path. `SYNTH-PENDING` |
| P15 (**SUPERSEDED by P18** -- the datapath it measured is rebuilt as `l1_data_array`; its numbers stand as the compose-in-fabric baseline) | `synth_probe_line_port` (`line_port_net` at `BEAT_LANES = 8`) -- `rtl-line-port` | **ROUND 1 HARVESTED 2026-08-02: resources PASS, timing FAILS** -- 0 M10K / 0 DSP (rule 2 held), 9,553 ALM / 5,034 regs, slack **-6.18 ns** / TNS -14,958. The worst family launched entirely from the beat counter's two bits into `out_data_q`/`line_q` at ~11.8-12.2 ns: the `BEATS`:1 select over the wide operand record in series with the decode, the routing and the byte shaping. **ROUND 2 HARVESTED 2026-08-02:** the beat-group rank split (latency- and throughput-invariant) measured **9,739 ALM / 5,349 regs / 0 M10K / 0 DSP, slack -4.68 ns**; the rank cost exactly its register floor and the beat-counter family cleared, leaving the **gather read cone** as the worst (~10.6 ns as built). The campaign paused there pending the store-side architecture decision, which landed as compose-in-array (P16); the gather cone survives that rebuild unchanged and P18 is the resumed round 1 |
| P18 | `synth_probe_l1_data_array` (`l1_data_array` at `BEAT_LANES = 8`, 256 lines x 128 B as 32 byte-enabled banks, with the compose tap loaded) -- `rtl-l1-data-array` | `l1_data_array/expected.json`: **M10K == 32**, DSP == 0, fitter Successful. **ROUND 1 HARVESTED 2026-08-05 -- ALL ASSERTIONS PASS: 32 M10K / 0 DSP / 8,638 ALM / 4,196 regs, slack -5.764 ns.** Both authored questions answered. (a) The storage, as a rule-2 assertion AND the wrapper's open AMBIGUITY 2: 32 x `prim_ram_sdp_be` 256x32 cost exactly 1 M10K each **with the output register bypassed** -- `byteena_a` survives it, no per-byte decomposition (P16 round 1's failure would have been 128 blocks at this scale) and no cross-block packing. (b) The logic, as the resumed lane<->line campaign: 8,638 vs P15's 9,739 ALM, register delta -1,153 -- the line register and its feedback loop were only ~1.1 K, so the byte-priority select, which compose-in-array keeps at full width, is the store compose's dominant cost. Timing is the campaign's open half: every top pair launched from the banks' flow-through read path into `out_data_q[*]` at ~9.4-9.7 ns data delay plus ~2.5 ns adverse block->fabric skew. **ROUND 2 SHIPPED 2026-08-05, RE-PROBE PENDING** (user call between the two +1-cycle remedies): banks to `OUTPUT_REG = 1` -- P16's fit-confirmed shape -- with the beat schedule shifted a cycle, so the result lands at `BEATS + 2` and the regrant moves to the penultimate fabric beat, leaving sustained throughput at one operation per `BEATS` cycles. It takes the flow-through Tco and its skew off the path at the source, and costs ~ +1,090 fabric registers of beat-pipeline staging (a fill's line source, the scatter write row, the operation controls and the result metadata) plus two `ROW_W` comparators in the `cmd_stall` cone. **ROUND 2 HARVESTED 2026-08-05 -- ALL ASSERTIONS PASS: 32 M10K / 0 DSP / 8,876 ALM / 5,359 regs, slack -4.192 ns**; the flow-through family cleared and the worst became the pure fabric gather cone. **ROUND 3 SHIPPED 2026-08-05, RE-PROBE PENDING** (user decision: take P15's rotate/extend rank): the fabric splits into FABRIC-A (word decode + one-hot AND-OR extraction + the whole store compose) and FABRIC-B (byte rotate + size/sign extend) across a narrow 330-flop mid-rank, at a further +1 cycle -- result at `BEATS + 3` -- with the regrant point, the cadence, the array-read lifetimes and the store turnaround unchanged. **ROUND 3 HARVESTED 2026-08-05 -- ALL PASS: 8,707 ALM / 5,647 regs, slack -2.540 ns; the gather cone CLEARED**, the store compose left as the worst family. **ROUND 4 (compose rank, user decision) HARVESTED 2026-08-05 -- ALL PASS: 8,890 ALM / 6,438 regs, slack -1.314 ns; the compose family CLEARED**, the rank held in fabric flops, the same-row/fill turnaround grown 2 -> 3 cycles as accepted. **ROUND 5 (the `SEL_TERM_LIVE` elaboration gate) HARVESTED 2026-08-05 -- ALL PASS: 8,910 ALM / 6,414 regs, slack -1.711 ns -- the closure evidence** (a smaller design 0.4 ns worse, violators rotated across unrelated shallow families: the placement-noise band). **GATE CLOSED 2026-08-05 (user decision): slack floor -2.0, asserted by `expected.json`; ~119 MHz achieved at the worst fit; 150 MHz closure re-opens at full-SM integration** Superseded by three later rounds, all harvested: the write-around narrowing 2026-08-08 (9,108 ALM / -1.712), the collision-contract AND-OR merge 2026-08-09 (9,608 / -1.204, area REFUTED at +519 entity ALM) and the **banked quarter walk 2026-08-09 -- 32 M10K / 0 MLAB / 0 DSP exact, probe 3,689 ALM / 5,106 regs, ENTITY 3,273.7 ALM / 4,372 comb ALUT (-5,791, -64%), slack -0.01 with ~2 ns of cushion over the floor and no violating path in the -40C report** (unit-section Fit block above for the full reading) |
| P19 | `synth_probe_l1_tag_array` (`l1_tag_array` at 256 sets over a 32-bit address space with 128-byte lines, so an 8-bit set index and a **17-bit tag**) -- `rtl-l1-tag-array` | `l1_tag_array/expected.json`: **M10K == 1**, DSP == 0, fitter Successful, **setup slack >= 0 as a GATE**. Two questions. (a) THE STORAGE, as a rule-2 assertion: 256 x 17 = 4,352 bits is well inside one block's 10,240 and inside its x32 width at depth 256, so anything but exactly 1 is a finding -- MORE means a width/depth split or that the 256-bit VALID VECTOR was inferred into RAM behind the design's back (the P13 verdict-sidecar class; here the vector's whole-vector synchronous reset is what makes that impossible, and this assertion is what PROVES that argument rather than asserting it), FEWER means the wrapper's `ramstyle` pin did not hold at this width. (b) THE TIMING, as a gate at the shared 150 MHz constraint: this is the shallowest unit in the LSU tree -- one RAM read, one 17-bit equality, narrow control -- so a failure is a pathology to ESCALATE (a bad mapping, a placement pathology, or the 256:1 valid-vector read mux behaving unlike the LUT tree it looks like), not a campaign to open; there is no cheaper shape to retreat to. ALM (~150-350) and registers (~350, of which the valid vector is 256) are informational. **SUBMITTED? no -- SYNTH-PENDING** |
| P20 | `synth_probe_l1_mshr` (`l1_mshr` at 4 entries with 1,299-bit request metadata and NO data plane, BESIDE `l1_pin_file` at 256 sets, one chain-pin bit each) -- `rtl-l1-mshr` | `l1_mshr/expected.json`: **M10K == 0**, DSP == 0, fitter Successful, **setup slack >= 0 as a GATE**. The two DUTs share NO wire -- both talk only to the cache controller, which does not exist yet -- so this is not a cluster node and no `l1_*_cluster` module was created for it (contrast `lsu_mem_cluster`, whose halves DO have an internal boundary worth composing); they are probed together because they are one changeset, one budget row and one question. **That question is `m10k == 0`**, with two independent inference candidates the register composition tells apart: the PIN LEDGER's 256-bit chain-pin vector (whose whole-vector synchronous reset is the argument for why inference is impossible), and the MSHR FILE's 4 x 1,299-bit records plus 4 x 1,024-bit fill buffers, a shallow-and-wide 9,292-bit shape a fitter may try to pack into MLABs or a block. Timing is a GATE at 150 MHz and a failure is a **finding to ESCALATE, not a campaign**: **round 1 failed it at -6.096 ns** on the per-set counter RMW, and round 2 deleted that family by re-representing the write-ack pin as an in-order outstanding-set FIFO with match-on-ack (schedule-invariant: the pin still rises at the enqueue edge and falls at the ack edge, and both query pipelines are untouched). The remaining candidates are `l1_mshr`'s 1,299-/1,024-bit one-hot read paths and the two 256:1 x 1-bit query muxes. **ROUND 3 OWED, NOT SUBMITTED -- SYNTH-PENDING:** the write-around adoption deleted the pin file's entire write half (the `wpin_q` vector, the outstanding-set queue, the cap and the ack ports, ~554 registers), so the round-2 numbers (8,643 ALM / 16,495 regs / +0.058 ns) are superseded and the thin margin should relieve. ALM and registers are informational; `expected.json`'s composition needs re-baselining at harvest. **ROUND 4 (the MLAB metadata plane) HARVESTED 2026-08-09 -- ALL PASS INCLUDING `mlab == 130`: 130 MLABs / 1,300 memory ALMs / 0 M10K / 0 DSP / 2,538 ALM / 1,838 regs, +0.461 ns.** ALM -53% and the thin margin IMPROVED; the fitter absorbed both capture ranks into the banks' output registers, which is why registers fell 7,969 rather than 5,196 |
| P21 | `synth_probe_l1_fill_skid` (`l1_fill_skid` at the shipped shape: 16 x 260 b -- {beat data 256, beat index 2, MSHR index 2}, one `fifo_ram`/`prim_ram_sdp` plus the 2-bit id-range screen) -- `rtl-l1-fill-skid` | `l1_fill_skid/expected.json`: **M10K == 7**, DSP == 0, fitter Successful, **setup slack >= 0 as a GATE**. (a) THE STORAGE, as a rule-2 assertion: 260 b exceeds the M10K's widest x40 SDP mode, so the store must width-slice into exactly ceil(260/40) = 7 blocks at 6% depth utilization (the `fpga_resource_budget.md` skid row); the interesting risk runs the OTHER way from P5/P16 -- 16-deep x 260-wide is the shallow-and-wide shape MLABs exist for, and M10K == 0 would mean the wrapper's `ramstyle` pin failed to hold at this aspect ratio, its first shallow-shape datapoint. (b) THE TIMING, as a gate: `fifo_ram`'s show-ahead control is fit-proven at 128 x 48 (P8) but the 260-bit read path out of a 7-block width-sliced group is wider than any `fifo_ram` yet fit and carries the block->fabric skew class P18 round 1 measured; a failure names the width-sliced read path and the remedy (an output register stage vs. a floor) is a user call, not a campaign. ALM (~150-400) and registers (~600) are informational. **SUBMITTED? no -- SYNTH-PENDING** |
| P16 | `synth_probe_ram_sdp_be` (256x32, `OUTPUT_REG=1`) -- `rtl-ram-be` | `ram_be/expected.json`: M10K == 1, DSP == 0, fitter Successful, setup slack >= 0. **ROUND 1 HARVESTED 2026-08-05 -- FAILED at 4 M10K** -> **ROUND 2 (explicit `altsyncram` + `byteena_a`, with `rdcontrol_reg_b` "CLOCK0") HARVESTED 2026-08-05 -- ALL ASSERTIONS PASS: 1 M10K / 0 DSP / 17 ALM / 52 regs, slack +3.589 ns.** Byte enables cost nothing over P5's plain wrapper (17 ALM / 51 regs / +3.55 ns) -- the subtraction the probe existed to make. One flow-fix on the way: with `rden_b` connected, `rdcontrol_reg_b` defaults to CLOCK1 and demands a second clock (error 272006); pinned to CLOCK0 in both arms. (0 DSP / 18 ALM / +2.799 ns, fitter Successful): the map stage split the byte-enabled inference template into four independent 256x8 `DUAL_PORT` altsyncrams, one per byte lane (Info 276029 x4), instead of one 256x32 with `byteena_a` -- 128 blocks at the L1 array's 32 instances. **Remapped to an explicit `altsyncram` 2026-08-05 (user decision); round 2 harvested same day, all pass.** Deliberately P5's geometry, so the two results subtract and the delta IS the price of the feature; four blocks again would mean the selector macro never reached the wrapper. This is the per-instance unit the L1 data array's 32-block row multiplies |
| P28 | `synth_probe_ram_mlab` (one `prim_ram_mlab` at 640 x 4, the wide-shallow LUTRAM shape, read folded combinationally so the block's output stays unregistered) -- `rtl-ram-mlab` | `ram_mlab/expected.json`: **`mlab == 32`** (the headline -- `ceil(640/20)`), `alm_memory` ~320 (ten ALMs per MLAB), M10K == 0, DSP == 0, fitter Successful, setup slack >= 0. **HARVESTED 2026-08-09 (round 2) -- ALL PASS: 32 MLABs / 320 memory ALMs / 0 M10K / 0 DSP, 586 ALM / 815 regs, +0.451 ns.** P16's question asked of a new wrapper, and the answer is the opposite one: the `ramstyle = "MLAB, no_rw_check"` template maps ONE-TO-ONE (Quartus infers an `altdpram` at `RAM_BLOCK_TYPE` = LUTRAM / `OUTDATA_REG` = UNREGISTERED), so artifacts 1 and 2 stay one text and the explicit-`altdpram` fallback stays unspent. Round 1 measured the same 32 MLABs but with the probe's read register absorbed into the block, i.e. it priced a REGISTERED-output MLAB -- a different row of the handbook tables than the wrapper documents -- so it does not ship as the assertion. This probe is why `parse_fit.py` gained `--fit-rpt` and the `mlab` / `alm_memory` / `mlab_bits` keys |
| P17 | `synth_probe_mem_cluster` (`lsu_mem_cluster` -- the composed `lsu_mem_if` + `mem_bus_wrapper`) -- `rtl-mem-cluster` | `mem_cluster/expected.json`: M10K == 0, DSP == 0, fitter Successful, setup slack >= 0. **MLAB round harvested 2026-08-09 -- all pass including `mlab == 58`: 58 MLABs / 580 memory ALMs / 0 M10K / 0 DSP / 2,363 ALM / 3,899 regs, +0.532 ns.** Earlier: **HARVESTED 2026-08-05 -- ALL PASS: 0 M10K / 0 DSP / 4,634 ALM / 12,170 regs, slack +0.567 ns (150 MHz closed standalone); none of the three pre-registered cones carries a violation and `EN_REPL` stays 1.** The composition is the probe unit because neither half is worth a fit alone. M10K == 0 is a rule-2 assertion, not the question: every structure on this path is deliberately fabric flops (six `fifo_reg` queues, the widest 4 x 1,056 b, plus three ~1 K-bit datapath registers) and not one instantiates an `rtl/prim/` wrapper, so any block is storage inferred behind the design's back -- the P13 verdict-sidecar failure class, with the `fifo_reg` entry arrays as the shape at risk. The timing question is which of three pre-registered cones carries the period: the write queue's head-compacting shift (~4.2 K 2:1 muxes off ONE enable, at `EN_REPL` = 1 deliberately -- the remedy is that instance's `EN_REPL`, flop-neutral and schedule-invariant), the 1,056-bit command-register mux between the two queue heads (whose remedy, registering the arbitration, is a SCHEDULE change and so a divergence to register first), or the wrapper's 4:1 burst beat mux to the Avalon pin **REFIT OWED, NOT SUBMITTED -- SYNTH-PENDING:** the write-around adoption deleted the write-ack and issued-write-address queues and shrank both the command register and the wrapper's burst register to one beat (net ~-1,540 registers), while the write queue grew by its byte enables and gained the read-ordering screen's comparator bank |
| P22 | `synth_probe_lsu_l1` (the L1 cache controller standalone, every sibling face registered stimulus) -- `rtl-lsu-l1` | `lsu_l1/expected.json`: M10K == 0 (the controller owns NO storage -- a block is the rule-2 inference class, the array command rank and the write-through record the at-risk shapes), DSP == 0, fitter Successful, setup slack >= 0 (zero-floor: pure control). **Round 3 CLOSED 2026-08-08: 0 M10K / 0 DSP / 3,517 ALM / 5,105 regs, +0.161 ns** -- round 1 +0.479 standalone but -5.086 composed (the pass-through shape), round 2 -0.926 on the chain-grew verdict cone, round 3 the index-equality re-source. Full round history in the probes README |
| P23 | `synth_probe_l1_cluster` (the whole L1 data cache composed: controller + tag + MSHR + pins + data array/banks + fill skid + transport) -- `rtl-l1-cluster` | `l1_cluster/expected.json`: **M10K == 40 (the HARD GATE: 32 banks + 1 tag + 7 skid)**, DSP == 0, fitter Successful; slack INFORMATIONAL by user decision 2026-08-08 (the composed-cluster posture -- every violator across three rounds was the data array's settled families rotating under cluster-scale placement, -2.295/-2.988). **Resources CLOSED, exact in every round**; the P19/P20/P21 thin margins all held in composition. Later rounds, all resources-exact: MLAB 14,714 ALM / 12,139 regs / -1.973; collision-contract 14,532 / 12,161 / -1.581; **banked quarter walk harvested 2026-08-09: 10,146 ALM (-4,386, -30%) / 11,079 regs / informational -0.021, the sole violating family the walk's own rider `bg_qsel_q[1] -> md_word_q[28]` at -0.013 and no `lsu_l1`-originated family** |
| P24 | `synth_probe_lsu_agen_fifo` (`lsu_agen` wired to `lsu_addr_fifo` at the global push face: LANES 32 / BEAT_LANES 8 / ENTRIES 4, so a 512-bit beat record through a 16 x 512 `fifo_ram` and a 44-bit meta record through a 4-entry `fifo_reg`; the shared push face is stimulus-terminated) -- `rtl-lsu-agen-fifo` | `lsu_agen_fifo/expected.json`: **M10K == 13**, **DSP == 0**, fitter Successful, **setup slack >= 0 as a GATE**. The pair is fit TOGETHER because the entry gate and the entry accounting are the only cones either half has that the other does not terminate. Three questions: (a) THE STORAGE, as the budget row -- 512 b exceeds the x40 SDP mode 12.8-fold, so the store must width-slice into `ceil(512/40)` = 13 blocks at 6.25% occupancy, the rule P21 fit-confirmed at the identical depth 16; 16 would be an x32 slicing, 26 the x20 true-dual-port width, 0 an MLAB spill. (b) THE ADDER BANK MUST BE CARRY CHAINS -- a nonzero DSP count is a real finding on a device whose 112 blocks are the tensor array's. (c) THE TIMING, as a gate at the zero floor. **ROUND 1 HARVESTED 2026-08-09: resources and rule 2 PASS (13 M10K / 0 DSP exact, 1,674 ALM / 2,819 regs), TIMING FAILS at -0.292** on `beat_oh_q -> beat_data_q` -- the 4:1 beat select in series with the 32-bit carry chain, 6.22 ns; the entry gate and the `fifo_ram` output path never appeared. **ROUND 2 (the select rank: the beat's 256-bit base and store slices registered, the adders reading the registered pair) HARVESTED 2026-08-09 -- ALL ASSERTIONS PASS: 13 M10K / 0 DSP, 1,710 ALM / 3,130 regs, +1.144 ns -- 150 MHz CLOSED.** It cost +36 ALM, +311 regs and ONE cycle of AGU occupancy (divergence A2) |
| P25 | `synth_probe_lsu_coalescer` (`lsu_coalescer` standalone at LANES 32 / BEAT_LANES 8 / 128-byte lines / 8 warps / a 16-bit client tag, every sibling replaced by registered stimulus) -- `rtl-lsu-coalescer` | `lsu_coalescer/expected.json`: **M10K == 0**, DSP == 0, fitter Successful, **setup slack >= 0 as a GATE**. (a) THE STORAGE, as a rule-2 assertion: the unit instantiates nothing and the at-risk shape is the ~2 K-bit WORKING REGISTER, written under a VARIABLE INDEX -- the P13 verdict-sidecar class, and a block there would break the unit outright since the election reads all 32 lanes combinationally every cycle. (b) THE TIMING, with the cone pre-registered. **ROUND 1 HARVESTED 2026-08-09: resources PASS (0 M10K / 0 DSP, 1,428 ALM / 2,779 regs), TIMING FAILS HARD at -4.680** -- the one-cycle election, worst launch on the OUTCOME pin (`retry_q -> cmd_mask_q` at 10.638 ns). **ROUND 2 (the ELECT/MATCH split, plus moving the retire fold off the election entirely) HARVESTED 2026-08-09: -0.569**, both targets gone from the violator list, the surviving cone the ELECT half's AND-OR column select alone. **ROUND 3 (a second cut at the leader ONE-HOT, taken one edge EARLIER -- `leader_oh_q` encoded from `residual_d` at the edge that loads the residual, so the split is SCHEDULE-FREE) HARVESTED 2026-08-09 -- ALL ASSERTIONS PASS: 0 M10K / 0 DSP, 1,236 ALM / 2,834 regs, +1.272 ns -- 150 MHz CLOSED**, all 100 reported paths positive and ALM DOWN 143 against a flat-to-up prediction |
| P26 | `synth_probe_lsu_gather_file` (`lsu_gather_file` at the shipped shape: 32 buffers -- 8 warps x 4 entries -- of 32 lanes x 32 b, values in one `prim_ram_sdp_be` 32 x 1,024 at `OUTPUT_REG=1` with 128 byte enables, control in fabric flops) -- `rtl-lsu-gather-file` | `lsu_gather_file/expected.json`: **M10K == 32**, DSP == 0, fitter Successful, **setup slack >= 0 as a GATE**. (a) THE STORAGE, **and a correction to the geometry estimate that preceded it**: the planning number was `ceil(1024/40)` = 26, but x40 is unreachable through this wrapper by construction -- byte size is pinned at 8 and x40/x20 are not multiples of it, so the widest legal byte-enabled slice is x32 and the claim is `ceil(1024/32)` = 32. 26 would mean the fitter DID find a byte-enabled x40 mapping (a finding to bring back, not absorb); 128 the refuted per-byte-lane inference route. (b) THE VALUES MUST NOT BE IN FABRIC -- the register count tells: ~2,354 is control only (dest 160 + expected 1,024 + missing 1,024 + busy 32 + cand 32 + drop 32 + sequencer 8 + presentation latch 42), ~35 K means the 32,768 value bits landed in flops. (c) THE TIMING, as a gate. **ROUND 1 HARVESTED 2026-08-09: resources PASS (32 M10K exact / 0 DSP, 838 ALM / 1,753 regs), TIMING FAILS HARD at -5.022** -- the completion compares plus the selection network plus the winner's metadata mux, 11.062 ns. **ROUND 2 (completion decided once on the fill into `complete_q`; the pick made its own stage, the registered winner doubling as the RAM address) HARVESTED 2026-08-09: -0.919**, both targets gone, the surviving cone the interconnect-dominated rotate/isolate/rotate selection at 7.295 ns. **ROUND 3 (that idiom deleted for a FLAT MASKED-PRIORITY select, order verified bit-exact over all 8 pointers x 256 candidate vectors) HARVESTED 2026-08-09 -- ALL ASSERTIONS PASS: 32 M10K / 0 DSP exact, 913 ALM / 1,706 regs, +0.144 ns -- 150 MHz CLOSED, by 0.144 ns.** The selection network left the report entirely, leaving round 2's other remedy — the fill completion test — as that round's binding family. **Superseded by the entry-set widening and the snipe campaign's two rounds (2026-08-12/13): round 1 red at -1.404 on the pick cone, the schedule-free remediation (disposition split into `cand_q`/`drop_q`, banded select, `missing_q` complement) closing round 2 at +0.347 with 32 M10K exact at both rounds — depth x4 fit-confirmed free. Full record: `rtl/synth/probes/README.md` § Snipe-campaign rounds** |
| P27 | `synth_probe_lsu_cluster` (`lsu_cluster` = `lsu_agen` + `lsu_addr_fifo` + `lsu_coalescer` + `l1_cluster`(+ its seven members) + `lsu_gather_file` -- the WHOLE load/store unit at the shipped shape, driven from a registered dispatch face and terminating at the Avalon-MM pins and the writeback request) -- `rtl-lsu-cluster`, distinct from P23's `rtl-l1-cluster` and submitted by `submit_lsu_cluster_lsu.sh` | `lsu_cluster/expected.json`: **M10K == 85 (the HARD GATE)**, **DSP == 0**, fitter Successful; `worst_setup_slack_ns` **INFORMATIONAL, no slack gate** -- the composed-cluster posture of P10/P12/P23, resources the gate and timing a measurement. The 85 is the sum of separately fit-confirmed parts and nothing else: 40 (`l1_cluster`, P23) + 13 (`lsu_addr_fifo`'s beat queue, P24) + 32 (`lsu_gather_file`'s values RAM, P26) + 0 for the two all-fabric leaves and the node. Above 85 is a rule-2 inference, the coalescer's variable-index working register first suspect; below 85 is a cross-instance packing finding of the P6 / P12 kind. **RESOURCES CLOSED on the round-2 netlist, harvested 2026-08-09: 85 M10K exact / 0 DSP.** Timing is read against named families: the `l1_data_array` band is the known violator and is not news, while an `lsu_agen`-originated family, the coalescer's MATCH half, the gather file's metadata mux, or anything launching from an outcome pin is a REGRESSION -- each was specifically deleted in a round-2 remedy. Two observations stand against the refit's path report: a cross-unit `lsu_coalescer\|cmd_line_addr_q -> lsu_l1\|pin_clr_valid_q` cone at -1.658 (2 paths, invisible to both standalone probes) and one `lsu_l1\|ar_line_q` launch, against this row's own "`lsu_l1` contributes no violator" expectation. **THE ROUND-3 REFIT FAILED TO ROUTE at standard effort / default seed** -- congestion, not capacity (peak 62% interconnect in one region vs 31% average; 22,441 ALM = 54%, M10K 85 exact, DSP 0, so every hard gate above would still pass) -- dispositioned by USER DECISION 2026-08-09: this probe alone raises placement effort (multiplier 4.0) and enables aggressive routability optimization, recorded in `setup.tcl` and the probe prose, so its informational slack sits on a different effort basis than P17-P26 (artifacts of the failed default-config run in `results/rtl-lsu-cluster/round3-failed.*`). **THE ROUTABILITY REFIT HARVESTED 2026-08-09 -- ALL GATES PASS ON THE ROUND-3 NETLIST: 85 M10K exact / 0 DSP / 21,847 ALM / 30,642 regs, informational -2.023.** 91/100 launches inside `l1_data_array` (the settled band); both watch items CLEARED (zero `pin_clr_valid_q` captures, zero `lsu_l1` launches); the one new named family is 6 captures at the gather file's `complete_q`, P26's predicted zero-margin cone, remedy schedule-free and pre-named. **MLAB round harvested 2026-08-09 -- all hard gates pass including `mlab == 188`: 188 MLABs / 1,880 memory ALMs / 85 M10K exact / 0 DSP / 17,021 ALM / 18,410 regs, informational -2.064 on the same effort basis.** ALM -22% and registers -12,232; 97/100 launches still inside `l1_data_array`, all watch items clear, the `complete_q` family gone, and no cone from either conversion. Collision-contract round: 17,254 ALM / 18,349 regs / -2.154, resources exact, routed. **Banked quarter-walk round harvested 2026-08-09 -- all hard gates exact (85 M10K / 188 MLAB / 1,880 memory ALM / 0 DSP), routed on the unchanged raised-effort configuration: 12,499 ALM (-4,755, -28%, the whole LSU from ~41% to ~30% of the device) / 17,378 regs / informational -0.303.** The 97/100 data-array launch profile is GONE; the new lead is `lsu_coalescer|cmd_line_addr_q[18]~DUPLICATE -> lsu_l1|pin_clr_valid_q` at -0.271 -- untouched by that campaign, launching in the coalescer, so not the forbidden `lsu_l1`-originated family -- with `l1_cluster`-terminating paths below it at -0.186 |
| P30 | `synth_probe_copy_engine` (`copy_engine` standalone at the shipped shape -- `FIFO_DEPTH = 16`, `SINGLE_PORT = 0` -- driven from a 404-bit registered stimulus shift register whose two payload windows must hold distinct bits at once: the three 32-bit descriptor address words ARE the walker's and formatter's arithmetic, the 256-bit fill beat IS the line-buffer write payload) -- `rtl-copy-engine`, distinct from P31's `rtl-copy-cluster` and submitted by `submit_copy_engine.sh` | `copy_engine/expected.json`: **ROUND 1 HARVESTED 2026-08-12 -- RESOURCES PASS AS A BUDGET FINDING, TIMING FAILS.** **M10K == 18, RE-PINNED from the pre-fit 20**: the fitter WIDTH-PACKED the line-buffer file into 14 blocks rather than 16 -- lanes 0-7 into 7, lanes 8-14 into 6, lane 15 alone in 1 with its output register ABSORBED -- because all 16 lanes share one write address and one read address and differ only in their enables, the same same-control class as P6 (TMEM 64 -> 52) and P12 (the tensor command queue into one block); 14 + 4 (the 131-bit command `fifo_ram` at the x40 SDP ceiling) = 18, and `fpga_resource_budget.md`'s copy-engine row and P31's sum are re-pinned with it. A later regrouping to 19-20 from this member is a re-pin DECISION, not a rule-2 call; above 20 still is. **DSP == 0 PASSED** (a hard design rule here -- all 112 blocks belong to the tensor array and every address step is an incremental add or a shift), **0 Memory LABs**, 8,808 ALM / 2,309 registers. **`worst_setup_slack_ns >= 0` FAILED at -5.943** (-5.925 at 100C, TNS -4,757) against the 150 MHz leaf-unit hard gate (P24-P26 policy, not the composed-cluster informational posture). **THE VIOLATOR FAMILY WAS NEITHER PRE-REGISTERED CONE IN ITS SKETCHED SHAPE**: 97 of the 100 worst paths launch from `fmt_dstw_q[*]` and its DUPLICATEs (3 more from `fmt_words_q`) into the capture rank, 8 levels / ~11.9 ns, and the first ~2.0 ns is a SINGLE 30-BIT CARRY CHAIN (`Add30~*`) -- the per-record FULL-WIDTH destination add -- then ~2.9 ns of out-of-range compare, ~1.9 ns of record gating and ~2.2 ns of placement AND-OR. The binding cone was the DESTINATION ARITHMETIC done 16 times over in the presentation cycle; the row rotate never appeared, no path launching from the line-buffer read bus or `hold_q` being in the 100. **The pre-sketched output-rank remedy was REFUTED by that shape and NOT taken** -- the cone already TERMINATES at the record bus, so a rank there cuts after the last gate, and it would have bought the `WNET_LAT + 1` divergence for no timing gain. **ROUND 2 (landed, re-fit OWED) is schedule-invariant instead**: the per-record {bank, row, valid} depend only on the descriptor and the (row, group) indices and never on line data, so they move into a STAGING RANK one cycle ahead while the previous group presents, and the wide add is replaced by a once-per-group resolve into a 9-bit low field plus a 4-bit upper that each record steps by an elaboration constant. The presentation cycle keeps only the line data's path -- entry pair -> ONE 31:1 word select at the staged index -> record, row and valid straight off flops -- because the source rotate and the destination placement COMPOSE into one index. Cadence, grant protocol, WNET_LAT and completion timing all UNCHANGED (the standalone TB's port trace is bit-identical cycle by cycle), so there is NO new divergence entry; +241 staging flops, `prim_ram_sdp`/`fifo_ram` instantiations untouched so the 18 held. **ROUND 2 HARVESTED 2026-08-13 -- THE FIX WORKED ON ITS TARGET, THE GATE STILL FAILS: 18 M10K / 0 DSP / 0 MLAB exact, ALM 8,808 -> 6,657 (-24%), 2,739 regs, slack -5.943 -> -3.061.** The presentation cone is GONE from the violators -- no `cap_rec_q` endpoint and no line-buffer-launched path in the 100 worst. The whole residual is the STAGING CYCLE round 2 introduced: launches `fifo_ram|head_data_q[*]` 69, `fmt_dstw_q[*]` 27, `fmt_words_q` 4; endpoints `pl_src_q` 54, `pl_row_q` 37, `pl_valid_q` 9. Two structural causes -- the stage read the descriptor's mode LIVE off the show-ahead FIFO head (an equality of fanout 112, ~1.45 ns of cell+route before the arithmetic starts), and it did the whole job in ONE cycle (9-bit add, then a BANKS x BANKS bank-equality bank, then a 16:1 one-hot select; ~6 levels, two interconnects alone 1.78 and 1.81 ns). Note the 100-path list only bounds everything else at > -2.99, so round 2 did NOT prove the presentation cone closes -- only that it is no longer worst. **ROUND 3 SHIPPED 2026-08-13, RE-PROBE PENDING**: the descriptor's mode and row length are SNAPSHOTTED into the front-row walker at `fr_load` (nothing in the field pipeline reads the FIFO head), and the stage is SPLIT INTO A TWO-RANK PIPELINE -- rank 1 computes each record's row and its valid-ANDed destination-bank ONE-HOT, rank 2 places them; decoding in rank 1 makes rank 2's match a TRANSPOSE, deleting the equality bank rather than moving it. Mid-window `present` is asserted every cycle, so the split is a PIPELINE (latency 2, throughput 1 group/cycle) and NOT two cycles per group; the load cycle supplies the extra beat through a mux onto the front-row walker. +416 flops, wrappers still untouched. Schedule-invariant, proven by a port trace bit-identical to the ROUND-1 baseline (all three rounds present identically). **ROUND 3 HARVESTED 2026-08-13 -- STAGING DATAPATH CLEARED, BINDER ROTATED TO THE STAGING CONTROL CHAIN: 18 M10K / 0 DSP / 0 MLAB exact, ALM 6,657 -> 5,949, 3,229 regs, slack -2.978.** No `head_data_q`, `fmt_dstw_q` or rank-2 path in the 100 worst; the census is PERFECTLY uniform -- all 100 launch from `rw_head_q[*]` into `st_oh_q[*]` -- along a serial control-then-data chain: `row_ready~3/~4/~5` (three levels deriving the readiness predicate combinationally from committed row-window state, 3.197 ns) -> rank 1's source select, whose SELECT is `fmt_load` off that predicate -> `WideOr0~1`/`WideOr0` (the 17-input out-of-scratchpad reduction, 1.800 ns, running BEHIND the select it depends on) -> `rec_valid` -> `st_oh_d`. Eight levels, 8.942 ns. **ROUND 4 SHIPPED 2026-08-13, RE-PROBE PENDING -- a 5-FLOP fix**: `row_ready` is evaluated on the row window's NEXT state (`rw_out_d`/`rw_head_d`/`rw_cnt_d` factored out as wires the registers assign, so no second copy of the next-state expression exists) and flopped beside the window; and the out-of-scratchpad zero tests become registered PER-ARM verdicts, so the 17-input reduction leaves the steering cycle and only a 1-bit select survives. Both are LOOK-AHEADS OVER COMMITTED STATE, not pipeline stages -- identical values on identical cycles, equal by induction from reset. ~5.0 ns of serial chain removed. Schedule-invariant, port trace bit-identical to the ROUND-1 baseline (all four rounds present identically). **ROUND 4 HARVESTED 2026-08-13 -- THE LOOK-AHEAD WORKS (-2.978 -> -1.517, +1.461) AND ITS OWN D-INPUT CONE IS NOW THE BINDER: 18 M10K / 0 DSP / 0 MLAB exact, ALM 5,994, 3,278 regs.** Census 100/100 into `row_ready_q` (99) / `fr_hi_zero_q` (1), launching `head_data_q` 47, `iw_row_q` 43, `rw_cnt_q` 9: the recurrence had reached back through the walker -- the R_W-bit MAGNITUDE COMPARE `iw_row_q < hd_r` against the FIFO head (2.621 ns of 7.866) -> `sel_inc` -> the entry's next-count adder -> the LN_W-wide RWIN:1 mux -> `row_ready_d`. **The harvest also yields the campaign's most useful bound: the 100 worst span only -1.517..-1.102 and are ONE family, so every path outside it -- rank 1's adder branch and the presentation cone included -- has slack > -1.102.** **ROUND 5 SHIPPED 2026-08-13, RE-PROBE PENDING (+25 flops)**: every predicate in the recurrence becomes a FLAG CARRIED BESIDE ITS COUNTER (`iw_first_q`/`iw_more_q`, `rw_z0_q`/`rw_z1_q` per entry, `rw_cnt_ge1/2/3_q`, `iw_un_z0/z1_q`), so the compares survive only where they feed flops; the per-entry flags additionally factor `sel_inc`/`sel_dec` OUT of the RWIN:1 mux, leaving the only `line_issue`-carrying term as one AND at the END of the predicate. Schedule-invariant, port trace bit-identical to the ROUND-1 baseline (all five rounds present identically). **The FIFO head cannot be FULLY retired from the recurrence** -- `hd_gw`/`hd_words` remain via `row_nlines` on the fresh-row arm, irreducibly, because `fifo_ram`'s skid makes a new head valid at pop+1 and the walker legitimately issues that descriptor's first line there; a snapshot would be stale exactly then and snapshotting instead would delay the issue (a cadence change). That path estimates ~+2.0. **ROUND 5 HARVESTED 2026-08-13: -1.517 -> -0.550, 18 M10K / 0 DSP / 0 MLAB exact, ALM 5,952, 3,341 regs -- THE RECURRENCE IS DONE and what remains is FAN-OUT and LAUNCH, not depth.** The 100 worst span only -0.550..-0.374 in two families: 82 paths from `row_ready_q`/`fmt_active_q` into `st_oh_q` (the rank-1 source select at fan-out 160, ~2.8 ns of the 3.1 ns path pure interconnect, the fitter having folded its 2:1 into every record's adder LUT), and 17 paths from the line-buffer M10K's flow-through launch into the record bus -- **the presentation cone, visible and measured at last, P18's exact family on the same wrapper in the same bypassed configuration, and at the optimistic end of the -0.9..+0.1 estimated for it since round 2.** **ROUND 6 SHIPPED 2026-08-13 -- THE CAMPAIGN'S LAST, RE-PROBE PENDING**: (a) **LOAD_REPL = 4 fan-out banding** of the rank-1 select, `fifo_reg`'s EN_REPL applied to a datapath -- four bands of four records, each with its own `keep`-held copy of the select and the narrow per-group values it steers, ~160 loads to ~40, **zero flops** (the replicas are the derived select, not the state behind it) with band 0 serving the non-per-record consumers; the shared BANKS-wide word-mask decode goes with it, word k being in the row exactly when the remaining count exceeds k. (b) **Raised fitter effort to the P27 basis** (placement effort 4.0, aggressive routability ALWAYS), targeting the M10K family without touching `OUTPUT_REG`. **EFFORT DIVERGENCE RECORDED: from round 6 this probe's slack is on P27's/P31's basis and is NOT comparable to the default-effort leaf probes P17-P26 nor to its own rounds 1-5**; the resource equalities are unaffected and remain the hard gate. Schedule-invariant, port trace bit-identical to the ROUND-1 baseline (all six rounds present identically). **ROUND 6 HARVESTED 2026-08-13: -0.602; GATE CLOSED (user decision) at a SIGNED -0.65 ns FLOOR** (~140 MHz standalone; all assertions pass — final 18 M10K / 0 DSP / 0 MLAB / 5,979 ALM / 3,270 regs). The residual is 90/100 the `stall` freeze input's broadcast (the SM-level stall-distribution family deferred at the tensor cluster, measured here from a harness stimulus flop) plus ten unit-internal stragglers ≤ -0.53 riding the floor; 150 MHz re-opens at full-SM integration. Full round record: the P30 row in `rtl/synth/probes/README.md` |
| P32 | `synth_probe_gprf_opcol` (the GPRF + operand-collector pair, wired as in `opcol_wb_cluster`; write port harness-driven) -- `rtl-gprf-opcol`, submitted by `submit_gprf_opcol.sh` | `gprf_opcol/expected.json`: **M10K == 64 HARD** (2 replicas x 32 lanes x the P5 1-block shape; below 64 = same-control replica packing, a budget re-pin decision; above = rule-2 inference), mlab == 0, dsp == 0, slack >= 0 at 150 MHz (leaf policy). **ALL GATES PASS at round 4 (2026-08-13): 64/0/0 exact, 1,039 ALM / 3,231 regs, +1.138.** Round 1 caught the Quartus inline-`genvar` frontend gap (now a coding-standard rule); round 2 proved resources exact with the -0.952 red entirely the harness fold's ~272-bit XOR parts; round 3's operand capture rank (fold a register rank standing where a unit's accept register stands) closed at +1.343; round 4 is the composed x0-gate reshape's netlist |
| P33 | `synth_probe_wb_arbiter` (the §4.7 arbiter standalone; every client data face an independent slice of one 6,144-bit harness chain so the winner mux's sources cannot be collapsed) -- `rtl-wb-arbiter`, submitted by `submit_wb_arbiter.sh` | `wb_arbiter/expected.json`: m10k == 0, mlab == 0, dsp == 0, slack >= 0 at 150 MHz. **ALL GATES PASS at round 3 (2026-08-13): 0/0/0, 3,352 ALM / 7,326 regs, +1.738** -- the six-source x 1,024-b winner mux closed with margin; the two-level form (2026-08-28, same-tree `--parallel=1` pair: 3,358 / +1.631 → 3,063 / +1.371, −295 ALM for −0.260 ns, gate green) is the shipped shape, the pre-sketched banding remedy unused. Round 1's -0.962 was the fold-artifact class, cleared by the output capture rank (round 2, +1.526); round 3 is the per-client x0-nonzero netlist |
| P34 | `synth_probe_opcol_wb_cluster` (the composed spine: winner mux on the REAL GPRF write port, `wb_stall_q` at its REAL consumer) -- `rtl-opcol-wb-cluster`, submitted by `submit_opcol_wb_cluster.sh` | `opcol_wb_cluster/expected.json`: **M10K == 64** exact member sum, mlab == 0, dsp == 0, **slack >= 0 at 150 MHz HARD at STANDARD effort** (comparable to P17-P26; the composed-informational posture never claimed). Round 3 (-0.543) was the campaign's one REAL timing round: client dests through the winner mux into a shared `(gw_reg != 0)` compare fanning to all 64 bank write-enable pins; fixed schedule-free by folding the §7 x0 discard into per-client dest-nonzero terms beside the lattice. **Round-4 close and the round-5 uniform-capture-rank re-measure: see the README row for the final numbers** |
| P35 | `synth_probe_alu_unit` (`alu_unit` standalone at the shipped shape: the bundle on its own 128-b chain, the three 1,024-b data faces — rs1/rs2/tm_row — disjoint slices of one 3,072-b chain, every output into a direct capture rank) -- `rtl-alu-unit`, submitted by `submit_alu_unit.sh` | `alu_unit/expected.json`: **m10k == 0, mlab == 0, dsp == 0** (design rules — adders/compares are carry chains, shifters LUT networks, no multiply exists), fitter Successful, **slack >= 0 at 150 MHz HARD** (leaf-unit policy, standard effort, P17–P26 comparable). Pre-named cones: (a) operand regs → src2 mux → adder/shifter/fn select → result-class mux → fx capture; (b) the branch-resolve cone (expected lead); (c) the JALR base select. If red: schedule-free cuts first; the USER-AUTHORIZED fallback (2026-08-13) is a pipeline rank — §4.7 offset 3 → 4, full pipelining preserved — a registered divergence moving the offset table + scheduler bitmap, sim realignment owed at convergence. **ROUND 1 HARVESTED 2026-08-13 — RESOURCES PASS EXACTLY (0/0/0, 11,531 ALM / 5,357 regs), TIMING FAILS at −7.063**: all 100 worst paths capture at the `bs_clear` slice, 11 levels / 64% IC — cones (c) and (b) IN SERIES: `prio_lowest_oh` → 32:1 base select → the +imm adder → the muxed predicted-vs-actual 32-b equality → flush → clear decode. **ROUND 2 (schedule-free, smoke-proven: masked-OR JALR base over the active lanes — `prio_lowest_oh` deleted, sound by §4.8.3's agreement-or-panic — and the branch/JAL flush compares reduced to direction ^ prediction qualified by `imm != 4`, JALR's two equalities in parallel) HARVESTED 2026-08-13: −4.693** — the target cone cleared; the residual family is the irreducible operand-regs → 32 lane compares → mask reduce → flush → `bs_clear` chain (~10.6 ns, IC-dominated), with the arith-datapath cone bounded only at > −4.49 beneath it. **ROUND 3 (the USER-AUTHORIZED pipeline rank, ledger D1: the EX1/EX2 two-stage split, offset 4, full pipelining preserved) HARVESTED 2026-08-13: −3.52** — the resolve cones cleared; the new lead is the EX1 BROADCAST class (`op[4]`/imm/fn nets fanning to 32 lanes × 32 b of datapath into the `e1_res_q` capture — 6 levels, 66% IC, the P30 LOAD_REPL shape) beside the `e1_jflush_q` chain (masked-OR → adder → equality in series). **ROUND 4 (LANE_REPL=4 `keep`-banded comb copies + JALR equalities moved to EX2): −3.388, flat — the banding traded fan-out for a serial hop. ROUND 5 (input re-rank harness): −3.363 INVALIDATED — the fitter merged the rank back into the chain (shared D-inputs, the P25 `dont_merge` class). ROUND 6 (`dont_merge` on the re-rank): −3.751 with the launches genuinely the rank flops — the broadcast class is REAL, not harness. ROUND 7 (USER DECISION: the EX0 BROADCAST STAGE — a third rank landing the operands + four `dont_merge`-banded register copies of the controls; D1 grows to §4.7 offset 5, full pipelining kept, redirect at N+4, shadow +2): −1.832 — the residual is the EX1 wide-datapath placement class (band regs → b-mux/adder/fn-case → `e1_res_q`, 6 levels / 78% IC), the P18/P14 class. ROUND 8 (REPL=8 + the raised-effort basis) measured WORSE at −1.926 and was REVERTED. GATE CLOSED 2026-08-13 (user decision) at a SIGNED −1.9 ns FLOOR on the round-7 netlist (~117 MHz standalone, standard effort, P17–P26-comparable); the class defers to full-SM floorplanning where 150 MHz re-opens**. **ROUND 9 (post-close, schedule-free) HARVESTED at −1.503**: the EX0 operand-B precompute — `e0_opb_q` replaces `e0_rs2_q`, the `e0_s2i_x_q` band rank and EX1's B-mux deleted — retired the b-mux/shifter class (ALM −1,171). **ROUND 10 (post-close, schedule-free) HARVESTED at −1.093**: the band-partial JALR base ORs — four 8-lane partials registered as `e0_jbp_q` (not `dont_merge`, different values), EX1 a 4-way OR + the adder — retired the JALR family; no EX0 face→rank path entered the top 100 in either round. **ROUND 11 PENDING (gate re-opened by USER DECISION 2026-08-13): the DUT is now the FOUR-stage shape — ledger D2's EX2 select/reduce rank, §4.7 offset 5 → 6 — splitting the three round-10 residual families (the `e0_fn_x_q → e1_res_q` fn result-select chain behind the shifter, `e0_opb_q → e1_taken_q`, and the resolve cone) into compute / select+reduce / resolve. Tier 1 green (lint, both yosys smokes, both TB X-arms); the probe harness unchanged and schedule-agnostic. **HARVESTED at +0.113 — 150 MHz CLOSED STANDALONE, the unit's first closure** (0/0/0 exact, 11,879 ALM / 16,360 regs); all three families cleared, the signed −1.9 floor retired, `expected.json`'s slack gate restored to the leaf ≥ 0 policy. Ledger D2 ADOPTED at the same-day realignment — sim/spec/traces all carry offset 6; the ledger is EMPTY. **Area-campaign round B (2026-08-27, `rtl-alu-unit-shsh` vs a same-tree `--parallel=1` re-fit of the baseline at 12,309 / +0.102): ONE 33-bit arithmetic right shifter per lane in place of three (EX0 bit-reverses operand A under an ARITH-class SLL beside the `opb` select; EX1 shifts `{sra_fill, a}` and returns SLL through a 2:1 output reversal off two new `dont_merge` bands) — 10,876 ALM / 17,440 regs / 0/0/0 exact / +0.192: −1,433 ALM (−11.6 %), +0.090 ns, the shift-candidate family retired from +0.142 to +0.844; ADOPTED, cycle-identical.** |
| P36 | `synth_probe_multiply_unit` (`multiply_unit` standalone at the shipped shape: 4 `prim_mult33_s_p3` lanes, the group-drain front end, the §4.7 `FIXED_MUL` buffer; the bundle on its own 128-b chain, rs1/rs2 disjoint slices of one 2,048-b chain, the P35 `dont_merge` input re-rank, the fx face into a direct capture rank) -- `rtl-multiply-unit`, submitted by `submit_multiply_unit.sh` | `multiply_unit/expected.json`: **m10k == 0, mlab == 0** (design rules -- capture vectors, result rank and cursor/shadow state are flops), **dsp <= 16, expect 8** (the per-lane 33x33 cost, measured not bracketed: the expected Cyclone V mapping is the two-block chained 36-bit mode -- 2 blocks/lane; more means the decomposition took correction blocks, fewer with ALM inflation means fabric spill), fitter Successful, **slack >= 0 at 150 MHz HARD** (leaf-unit policy, standard effort). Watch classes: the DSP operand-register -> product-register path (the 33x33 partial-product compose must live between the DSP register banks), and the drain AND-OR off the 2,048-b capture rank into the operand registers. **ROUND 1 HARVESTED 2026-08-14 — RESOURCES PASS (0 M10K / 0 MLAB / 12 DSP: 3 blocks/lane, the `mult_ll` + sum-of-two `add_lh_hl` + `mult_hh` decomposition — the 2-block 36-bit-mode expectation REFUTED), TIMING RED at −1.361 (slow-m40C)**: the entire top-100 is ONE family — the DSP partial-product pipeline registers → the fabric 3-partial combine + high/low select → `fx_data_q` (~6.9 ns, ~−0.94 skew). Quartus retimed the wrapper's product register INTO the DSP as partial registers, so the 64-bit combine lands in the COLLECT cycle — the 8x8 MAC lesson recurring at 33-bit width. No schedule-free cut plausibly clears a registered-partials carry chain; the pre-named remedy is a THIRD wrapper stage (fabric combined-product register, the `tensor_pe` pattern): `multiply_pipeline_stages` 3 → 4, §4.7 offset 12 → 13 — a REGISTERED DIVERGENCE **awaiting user authorization**. The drain AND-OR class did not appear in the top 100. **ROUND 2 (USER-AUTHORIZED 2026-08-14, ledger D1: the wrapper's fabric combined-product stage — `prim_mult33_s_p3`, §4.7 offset 12 → 13, sim realignment deferred by the same decision) HARVESTED at +0.494 — 150 MHz CLOSED STANDALONE, ALL GATES PASS**: 0 M10K / 0 MLAB / 12 DSP exact (decomposition unchanged — the extra register did not move the mapping), 2,772 ALM / 8,965 regs (+86 / +445 vs round 1, the stage's price); the round-1 family is cleared and neither watch class (s_q → select → fx routing, the drain AND-OR) violates. Tier 1 green throughout (lint, both yosys smokes, both TB X-arms retimed to face+11). Round 2 is the shipped shape; **the unit's L4 timing rung is DONE, the P37 refit is harvested, and the D1 realignment is DONE (same day): sim default `multiply_pipeline_stages` = 4, spec §4.6/§4.7 at offset 13, reference trace A2 re-derived (13 → 14), full 703-test suite green — the ledger is EMPTY and the window is CLOSED at convergence with the ladder rebuild owed** |
| P37 | `synth_probe_mul_dsp_pressure` (the composed DSP-pressure pair: `tensor_array` + `multiply_unit` side by side, NO wire between them -- they share none in the real SM; shared stimulus chains with disjoint slices, both outputs into one capture rank) -- `rtl-mul-dsp-pressure`, submitted by `submit_mul_dsp_pressure.sh` | `mul_dsp_pressure/expected.json`: **dsp <= 112** -- THE LOAD-BEARING ASSERTION, the budget's standing DSP-headroom re-check recorded at the tensor packing verdict: the array alone fit at 112/112 (P4), the multiply unit demands ~8 more (P36), and the pe_pack bisection showed the fitter 3-packs 8x8s denser only under pressure. Passing = the re-pack is real in context and the SFU's +2 lanes have a measured precedent; a failed fit or fabric-multiply ALM inflation at dsp == 112 = the headroom is REFUTED and a geometry decision (fewer multiply lanes, fabric multiply, array changes) escalates to the user. m10k == 0, mlab == 0, fitter Successful; **timing INFORMATIONAL** (the composed-probe posture -- the packing answer, not Fmax under artificial dual-unit placement pressure, is the deliverable; the P10 PE-hop interconnect class is expected to dominate and worsen). **HARVESTED 2026-08-14 — ALL GATES PASS: dsp == 112 EXACT / 0 M10K / 0 MLAB, fitter Successful; 10,087 ALM / 31,287 regs — DEFLATION vs the 8,576 + 2,686 standalone-probe sum, so no fabric-spill signature; informational −1.281 with both worst families KNOWN classes (the array's `w_in_data_q` beat-bus fan-out — the P10 class — and the multiply unit's P36 combine family; nothing composed-new). THE HEADROOM QUESTION IS ANSWERED YES**: the fitter re-packed the array 112 → ~100 blocks under the multiply unit's measured 12-block demand (the array's proven floor is 86), proving the pe_pack under-pressure packing in context and pricing the SFU's +2 lanes. **REFIT on the shipped p3 netlist (same day): ALL GATES PASS AGAIN — 112 / 0 / 0 exact, 10,177 ALM / 31,741 regs (+90/+454 composed, the stage's price), informational slack POSITIVE at +0.086** — round 1's −1.281 was the multiply combine family the D1 stage cleared, so the composed pair closes 150 MHz at standard effort; the refit is the record of note |
| P39 | `synth_probe_divide_unit` (`divide_unit` standalone at the spec §4.5/§4.6 NARROW shape: 4 lanes × 8 sequential lane-groups with per-group early-out, the single completion slot + reserved-slot down-counter, the §4.6/§4.7 `dv_*` face; the P35-idiom harness — bundle chain, rs1/rs2 disjoint slices of one 2,048-b chain, `dont_merge` input re-rank, the dv/busy face into a direct capture rank, `dv_take` gated by `dv_valid_q` as the arbiter's `w_div` term is) -- `rtl-divide-unit`, submitted by `submit_divide_unit.sh` | `divide_unit/expected.json`: **m10k == 0, mlab == 0, dsp == 0** (the single-slot design instantiates NO storage wrapper — any block anywhere is behind-the-back inference; the retired wide shape's 54-MLAB `fifo_mlab` ring went with the completion overlap), fitter Successful, **slack >= 0 at 150 MHz HARD** (leaf-unit policy, standard effort). Pre-registered watch classes, severity order: (a) the INIT cone — registered group pointer → 8:1 operand select → sign/magnitude negate → per-bit msb reductions → `cursor_q`, the deepest single-cycle cone by construction (schedule-free remedies pre-named in expected.json); (b) the 4-lane ITERATE recurrence (`abit_q` → 34-b subtract → keep/restore); (c) the FIXUP 8-way demux into the 1,024-bit drain rank's enables. A red past the pre-named schedule-free cuts is a schedule question — user authorization required. The wide datapath's seven-round P38 campaign (−11.003 → −0.389, resources 0/54/0 exact throughout, closed when the rebuild deleted the residual `fifo_mlab` pop→head contract cone) is recorded in the probes README and the project-status verdict register. **P39 CAMPAIGN CLOSED 2026-08-15 — ALL GATES PASS at round 7: +0.435, 150 MHz CLOSED STANDALONE, 0/0/0 exact in all seven rounds, 3,385 ALM / 9,837 regs (−61% vs the wide shape); the round walk (−4.339 → +0.435, incl. the user-authorized SELECT stage at round 5) is in the probes README** |
| P41 | `synth_probe_mult18x2` (the `prim_mult18x2_s_p2` wrapper alone -- one signed sum-of-two-18x18 instance registered on both sides; the P35-idiom harness scaled to one wrapper: a 72-b operand chain in disjoint slices, a `dont_merge` input re-rank, `en` toggling off the ctrl chain so the DSP banks' clock enables are exercised, and the 37-b result into a direct capture rank + two-level fold) -- `rtl-mult18x2`, submitted by `submit_mult18x2.sh` | `mult18x2/expected.json`: **dsp == 1 -- THE LOAD-BEARING ASSERTION** (a Cyclone V variable-precision block owns the adder that sums its two 18x18 partial products, so the pair is claimed to cost ONE block per instance, N for an N-lane SFU; dsp == 2 would mean the sum decomposed into two multipliers plus a fabric adder, doubling every consumer's demand against the array's densification headroom), **m10k == 0, mlab == 0** (a multiplier wrapper holds no storage), fitter Successful, **slack >= 0 at 150 MHz HARD** (leaf-unit policy, standard effort); the second half of the question is REGISTER ABSORPTION (operand bank into the DSP input registers, product-sum bank into its output register bank), whose failure mode is the P36 round-1 behaviour recurring at this width. Pre-named remedy for either half: a third, fabric register bank (the `prim_mult33_s_p3` `s_q` pattern) -- a +1-latency wrapper change and therefore a SCHEDULE change for its parents. **HARVESTED 2026-08-15 -- ALL GATES PASS ROUND 1: 1 DSP / 0 M10K / 0 MLAB exact, +3.384 ns at 150 MHz, 54 ALM / 199 regs ≈ pure harness -- both banks absorbed, no fabric adder; the 1-block-per-lane count the SFU multiplies is FIT-CONFIRMED and the remedy was not needed** |
| P40 | `synth_probe_sfu_unit` (`sfu_unit` standalone at the shipped D1-D3 shape: 2 PWL lanes × 16 groups, the DSEL face, the 8-stage lane pipe, 2 private `prim_ram_sdp` 1024×32 table copies at `OUTPUT_REG 0`, 2 `prim_mult18x2_s_p2` interpolators, the §4.7 `FIXED_SFU` buffer; the P35-idiom harness — bundle chain, rs1/rs2/`tl_addr`/`tl_data` disjoint slices of one stimulus chain, `dont_merge` input re-rank, the fx face into a direct capture rank. **The `tl_*` load pins are chain-fed, not tied off**: a write-less table RAM is a contentless ROM and the fitter sweeps it, so the M10K gate would read zero for the wrong reason) -- `rtl-sfu-unit`, submitted by `submit_sfu_unit.sh` | `sfu_unit/expected.json`: **m10k == 8** (NUM_LANES × 4 — the block's TDP mode caps at 512×20 so the spec's shared true-dual-port table cannot map, and at depth 1024 the SDP width is ×8/×10 so each copy stitches 4 blocks), **mlab == 9** (the 16 × 169 descriptor file is a deliberate `prim_ram_mlab` — asynchronous read for the face, reset-less so the image survives `CTRL.RESET` per §6.6; 9 = ceil(169/20) by geometry, priced only by the owed refit), **dsp == 2** (one sum-of-two block per lane; more = the sum-of-two decomposed, cross-check P41), fitter Successful, **slack >= 0 at 150 MHz HARD** (leaf-unit policy, standard effort). Pre-registered watch classes W1-W8 and the ordered remedy list (schedule-free 1-4, then the pre-authorized insertions 5-7) are in `expected.json`; the two structurally new families in this tree are **W1** the S1 normalize cone (variable funnel → masks → half-index OR → table-base add → raw mux) and **W5** the unregistered M10K read path across a four-block width stitch, which `OUTPUT_REG = 0` deliberately exposes because the freeze discipline requires it. **ROUND 1 HARVESTED 2026-08-15 — RESOURCES PASS EXACTLY (8 M10K / 0 MLAB / 2 DSP, 3,068 ALM / 8,485 regs), TIMING RED at −1.349**: the dominant family is pre-registered **W7**, the DSEL descriptor cone (op/imm + `desc_q` → 16:1 mux → field decode → subtract/thermometer → `op_fmask_q`/`op_shb_q`, ~7.7 ns); second tiers ~−1.05 in W2 (`sel_q → p0_src_q`) and W4 (`p6_* → fx_data_q` scatter, skew-heavy). The round-2 schedule-free remedy: the derived constants are functions of the descriptor word alone, so they pre-decode at `tl`-write time into a widened descriptor record and DSEL collapses to a pure 16:1 mux. **ROUND 2 HARVESTED 2026-08-15 at −0.945** — the W7 family cleared outright; resources hold exact (3,568 ALM / 9,480 regs, the record's price); residuals all pre-named: the write-decode thermometers (`data_r_q → desc_q`, fix = per-bit constant compares), the S0 `xa` sideband capture, and the S7 select+adder cone (lever = one-hot arm pre-select into S6). **CAMPAIGN CLOSED 2026-08-15 — ALL GATES PASS at round 7: +0.105, 150 MHz CLOSED STANDALONE, 8 M10K / 0 MLAB / 2 DSP exact in all seven rounds, 4,032 ALM / 10,453 regs; the walk (−1.349 → +0.105, schedule-free on the instruction path throughout — neither the pre-authorized S0 split nor the wrapper third bank was needed; the round-5 load-face register is the one non-architectural +1) is in the probes README and expected.json** |
| P42 | `synth_probe_dsp_pressure3` (the three-consumer DSP-pressure composition: `tensor_array` + `multiply_unit` + `sfu_unit` side by side, NO wire between them; P37's shape extended by a third DUT — disjoint bundle/operand slices per dispatch face so no operand flop is shared across two DSP-owning datapaths, `dont_merge` input re-rank, one 2,456-b capture rank + 16-part fold; the SFU `tl_*` pins chain-fed per the P40 lesson) -- `rtl-dsp-pressure3`, submitted by `submit_dsp_pressure3.sh` | `dsp_pressure3/expected.json`: **dsp <= 112 — THE LOAD-BEARING ASSERTION** (nominal demand 126 = 112 array + 12 multiply + 2 SFU, every term fit-measured; pass = the array re-packs toward its proven 86-block floor to absorb both scalar consumers, the P37 mechanism at three consumers; a failed placement OR dsp == 112 with ALM inflated past the members' 15,380 standalone sum = fabric spill, a geometry decision escalates), **m10k == 8** (the SFU's table copies are the file set's only blocks; below 8 = same-shape cross-copy packing, a finding not a defect — read the RAM summary), **mlab == 0**, fitter Successful, timing INFORMATIONAL (composed posture; known families pre-named so a composed-new one is reportable). Secondary question: all three wrapper families' register banks staying DSP-absorbed after the re-pack. **HARVESTED 2026-08-15 -- ALL GATES PASS ROUND 1: dsp == 112 EXACT / 8 M10K / 0 MLAB, 14,162 ALM (DEFLATION vs the 15,380 standalone sum -- no spill), 42,231 regs, and the informational slack POSITIVE at +0.078 (the trio closes 150 MHz at standard effort); the three-consumer headroom question is answered YES and the wrapper banks stay absorbed** |
| P45 | `synth_probe_decode_cluster` (`decode_cluster` = `decode_unit` + `instr_buffer` at the §4.2 default `IB_DEPTH = 3`, i.e. the front end's decode half, every face driven from harness registers). The ONLY node in the tree whose input face is 66 bits and whose output face is 1,796 -- one instruction word in, sixteen entry slots out -- so the probe is deliberately capture-heavy: what is being priced lives on the output side. Harness = a 14-bit control chain + 2 parallel single-bit launches + a 64-bit wide chain + a 78-bit `dont_merge` re-rank + a 1,796-bit capture rank + a 16-way fold, 1,971 flops, which must be subtracted BY ENTITY before the decode half's price is quoted anywhere -- `rtl-decode-cluster`, submitted by `submit_decode_cluster.sh` | `decode_cluster/expected.json`: **M10K == 0 / MLAB == 0 / DSP == 0 HARD, as RULES rather than measurements** -- the cluster instantiates no `rtl/prim/` wrapper and cannot, since the two-deep head face is sixteen simultaneous addressless reads, exactly what a block RAM cannot serve; a block appearing means the fitter inferred a memory behind the design's back whose read semantics nothing here satisfies, a rule-2 violation. **`worst_setup_slack_ns >= 0` HARD** at 150 MHz, leaf policy, standard effort. `alm` and `registers` are MEASURED with no bracket but carry recorded predictions so the harvest can falsify them -- the DUT's flop count is DERIVABLE at 2,753 exactly (2,616 entry + 24 valid + the 113-bit pending slot; neither member holds another state element), and `decode_unit`'s own entity figure is the load-bearing one, since the standing verdict that a control-store ROM cannot pay for itself rests on it. Five watch families are pre-registered with a schedule-free remedy each: W1 the decode map in series with the push mux and the buffer write mux, W2 the `full_q[tgt_warp]` backpressure select, W3 the redirect fan-out (**under-priced here by construction** -- it launches from a harness flop where in the machine it is COMBINATIONAL-backward off the ALU's EX3 and arrives late), W4 the 109-bit push broadcast into 24 slot write muxes, W5 the shift-then-write chain (under-priced for W3's reason, `hd_pop` being combinational-backward in the machine). The slack gate is the one assertion this probe does NOT currently satisfy: the campaign is parked RED at the round-2 shape with the exploration window open, and the walk, the levers spent, the two ruled out by analysis and the three left unspent are recorded in `resources/project_status.md` and `UNTESTED.md`. **THE RECHECK IS HARVESTED, AND ITS PREDICTION IS FALSIFIED:** the §4.2 fetch-scan exports (`ib_occ_q`, `pend_warp_q`) grew the harness by 27 flops on the folding rule above, and the re-fit (standard effort, fitter Successful) measures **−1.002 (100 °C) / −0.811 (m40c) against the parked −0.616 / −0.559 -- a 0.386 ns regression on the binding corner, which also FLIPPED from m40c to 100 °C**, where NEUTRAL was predicted on the grounds that the exports are pure fan-out of flops both members already held. Storage rules hold EXACTLY (**0 / 0 / 0**); whole probe **2,192 ALM (+5) / 4,894 regs (+10, against +27 capture bits)**; by entity `decode_unit` **148.8 / 113**, `instr_buffer` **1,395.2 / 2,873**, DUT **1,544.0 / 2,986** -- an attribution shift rather than growth, the netlist carrying 278 `entry_q~DUPLICATE` cells. 0.386 ns sits well outside this probe's own ±0.086 ns corner-noise band. **THE CAUSE IS NOT DETERMINED.** Per-path reports were emitted and read: **all 100 worst paths at BOTH corners capture into `instr_buffer|entry_q[…]` -- DUT logic -- and NONE into the harness capture rank**, on the pre-registered **W1** family at unchanged depth (4 logic levels; 6.992 ns data delay of which **70% is interconnect**, including a single 1.987 ns hop from `decode_unit`'s LAB to `instr_buffer`'s). That refutes the harness-capture-endpoint explanation and rules out added logic, but leaves two placement mechanisms -- added capture-rank load, and the exports' DUT-side fan-out -- unseparated, since the parked shape's path reports were not preserved for a diff. **It changes no decision:** the campaign is parked RED by user decision, so the move alters no gate and triggers no remedy. **NETLIST CHANGED SINCE THIS HARVEST:** the buffer now keeps three §8 pending bits beside every entry and maintains them from the scoreboard's set and clear ports, so the DUT grew 72 flops plus their maintenance AND-OR, the probe drives three new source faces (the committed plane on the wide chain, the clear and delayed-set ports on the control chain) and captures two new 24-bit output faces. Every figure in this row predates that; `expected.json` is deliberately unedited, so the derived flop-count prediction in it is now the pre-retiming one. **AND THE DECODE HALF HAS SINCE BEEN RESHAPED WHOLE by the front-end campaign that closed 2026-08-27 (P46 below): the `dq` rank between the form terms and the buffer, the one-hot push face with the redirect as a per-warp mask, the kept `legal` partials, the §8 pre-read moved a rank earlier, and the port changes that go with them (`fd_live` / `fd_oh_q` / `rdr_oh_q` in, `dq_oh_q` / `pend_oh_q` out). The probe top was updated to the new faces but NOT re-fitted, so `rtl-decode-cluster` owes a re-fit on the shape that closed inside P46 -- `SYNTH-PENDING`, and every standalone figure above is a measurement of a netlist that no longer exists.** |
| P46 | `synth_probe_frontend_cluster` (`frontend_cluster` = `fetch_unit` + `instr_mem` + `decode_cluster` at the default geometry `NUM_WARPS = 8` / `IB_DEPTH = 3` / `IMEM_WORDS = 8192` — every round harvested below ran at the previous 2048-word default, so the probe is SYNTH-PENDING at the 32 KB image, its M10K gate re-pinned to the 32-block estimate — i.e. the WHOLE front end, every face driven from harness registers and every output pin into the capture rank so nothing is trimmable). Its file set carries a prim and NO common member (`prim_ram_sdp` for the image; `prio_lowest_oh` left the front end with the encoder-based scan and was trimmed from both `.f` lists), so its storage gate is an exact positive number rather than a zero rule. Harness = a 33-bit control chain + 4 parallel single-bit launches + a 96-bit wide chain + a 129-bit `dont_merge` re-rank + a 1,889-bit capture rank + a 16-way fold, subtracted BY ENTITY before either half is quoted -- `rtl-frontend-cluster`, submitted by `submit_frontend_cluster.sh` | **CLOSED 2026-08-27 AT ROUND 6 — ALL GATES PASS: 7 M10K / 0 MLAB / 0 DSP exact, fitter Successful, worst setup slack +0.067 ns (100 °C) / +0.130 (m40c) at 150 MHz with ZERO negative pairs of 5,000 at either corner, standard effort, `--parallel=1`; 3,808 ALM / 6,696 regs whole probe, DUT ≈ 3,050 (`instr_buffer` ≈ 2,100, `fetch_unit` ≈ 750, `decode_unit` ≈ 215, `instr_mem` 0.0).** The same-tree baseline fitted the same day measures **−3.668 / −3.482 at 3,313 ALM / 6,200 regs**, so closure cost ≈ +500 ALM. `expected.json` is REWRITTEN at the closed shape and now carries the gate as a measurement-backed rule: `m10k == 7` (the width-slice rule, not the depth cascade the pre-registered `m10k == 8` assumed — that falsification is a standing verdict), `mlab == 0`, `dsp == 0`, `worst_setup_slack_ns >= 0`. **THE SHAPE THAT CLOSED:** exact registered eligibility maintained from committed state, the pick's blocked-by-others partials registered beside it so the winner is ONE lookup and the image's address is reached in THREE levels, all-flop address candidates, sequential prefetch with squash in place of the physically dead next-PC bypass, the arriving word captured raw at the M10K's edge with only its taken bit pre-decoded there, the transients registered once at the cluster boundary, one decode rank after the 31 form terms with the one-hot push face and kept `legal` partials, and the §8 pre-read moved one rank earlier. **CENSUS AT THE CLOSED SHAPE:** the worst pairs are the registered transients into decode's staging one-hots (+0.07) and into `nxt_q` / the pick partials (+0.13 … +0.25); all are flop-launched and **no M10K-launched family survives**. **THE ROUND LEDGER** (all standard effort, N=1, 100 °C / m40c; job names `rtl-frontend-cluster-r5base`, `-r5`, `-r5eff`, `-r6a`/`-r6c`/`-r6e`/`-r6b`/`-r6d`/`-r6f` and their combinations, `-r6abcf`, `-r6g`): v3 as one structural change −0.504 / −0.431; raised effort on it −0.659 / −0.750 (a NEGATIVE datapoint — physical synthesis reshapes the netlist, so the residual was never placement); the four adopted single levers (taken bit at the image's edge, the `nxt_q` write with early arms pre-merged, the one-hot push face, kept `legal` partials) −0.607 / −0.775 / −0.235 / −0.530 apiece and −0.092 / −0.067 together; two REFUTED WITH LAYOUT (`sel_oh` replicas + a narrow address net −0.866 / −0.790, negative on its own target; push-bit replicas ×4 −0.809 / −0.811 at +300 ALM); then the registered pick partials to closure. **GEOMETRY VARIANT:** the same shape at `IB_DEPTH = 4` fits at −0.253 / −0.388 (4,443 ALM / 7,646 regs), recurrence-bound, with the `elig_d` dead/no-dead split pre-named as its lever — the workload pricing says depth 4 is a wash on its own and restores a single warp's streaming fetch from 0.75 to 1.00 words/cycle under the decode rank, so the depth is the owner's decision and the default stays 3. **The exploration window stays OPEN until the sim realignment** (ledger D1…D7); the reshaped faces leave P45 and P48 `SYNTH-PENDING`. Full round record and the divergence prices: `rtl/synth/probes/README.md`, `resources/project_status.md`, `project-plans/gamely-gating-gannet.md` |
| P47 | `synth_probe_reconv_stack` (`reconv_stack` at the default `NUM_WARPS = 8` / `DEPTH = 32`, i.e. the whole §2.6 divergence state block, every face driven from harness registers and every output pin into the capture rank so nothing is trimmable). Harness = a 14-bit control chain + 9 parallel single-bit launches (the ninth is the redirect-channel claim `rdr_busy`) + a 288-bit wide chain + a 302-bit `dont_merge` re-rank + a 388-bit capture rank + a 9-flop fold, 1,010 flops (the capture rank was previously misquoted at 380 bits — `CAP_W` computes to 388 from the port widths) -- a larger fraction of the whole than a narrow unit's, because `mask_q` alone is 256 output bits, so the harness must be subtracted BY ENTITY before the unit's price is quoted -- `rtl-reconv-stack`, submitted by `submit_reconv_stack.sh` | **ROUND 1 HARVESTED 2026-08-19 -- RESOURCES ALL PASS (mlab == 56 EXACT: eight independent 7-block files, the consolidation risk refuted; 0 M10K / 0 DSP; DUT 4,084.6 ALM / 4,206 regs = 3,186 derivable state + 1,020 fitter duplicates; whole probe 4,573 / 5,130), TIMING RED at -6.286 (100c) / -6.016 (m40c). The violating family is watch classes (b)+(c) COMPOUNDED -- all 100 worst pairs land in `nxt_q`, launching from the resolve terms through the per-warp step decode, the artifact-4 address deflection and the asynchronous MLAB read -- while the pre-registered leader (a), the JOIN answer, appears nowhere in the top 100. The pre-named per-warp predicate precompute is the campaign's first, unspent move. The submission also caught the inline-genvar pinned-subset violation at A&E (Test-Yield Log 2026-08-19).** `reconv_stack/expected.json`: **MLAB == 56 / M10K == 0 / DSP == 0**, all HARD. The MLAB count is the ONE prediction here rather than a rule -- `prim_ram_mlab`'s ceil(134/20) x ceil(32/32) = 7 blocks per warp x 8 warps -- and it has a specific way of being wrong that only a fit can catch: eight separate 32-deep instances is exactly the shape a fitter might CONSOLIDATE, and a count materially below 56 (packed across warps) or any M10K (consolidated into block RAM) destroys the per-warp independence the unit's whole contention argument rests on, which makes either a rule-2 finding rather than a cost surprise. **`worst_setup_slack_ns >= 0` HARD** at 150 MHz, leaf policy, standard effort. `alm` is measured with **no prediction recorded, deliberately** -- nothing in this tree has priced a per-warp-replicated LUTRAM file under a flop cache with a combinational cross-warp answer path, and the standing lesson is that only a fit prices width. `registers` is measured against a DUT count derivable at **3,186 exactly** (cache 2,144 + masks 256 + armed slots 264 + pointers 48 + run counters 48 + walk state 312 + the three ALU shadow ranks 114). Three watch classes are pre-registered in order: **(a) THE ANSWER PATH**, expected to lead -- the JOIN outcome is combinational on `alu_unit`'s EX3 cycle and opens with an 8:1 select on the resolving warp over 2,144 bits of cache before any of the work, and the warp select is the part with no schedule-free answer if it binds (remedy, to be spent first: per-warp precomputation of the match/live/take predicates, leaving only a narrow 8:1 select); **(b) the per-warp step decode** into the MLAB write ports and its address arithmetic, eight copies wide; **(c) THE REFILL PATH**, the one cone the MLAB's asynchronous read puts inside a cycle rather than behind a register (`sp_q` -> refill address -> combinational LUTRAM read -> `nxt_q`) -- if it binds, the alternative is a registered-read M10K plus a bypass network, a strictly worse trade and a shape change rather than a timing fix |
| P31 | `synth_probe_copy_mem_smem_cluster` (`copy_mem_smem_cluster` = `copy_engine` + `lsu_cluster`(+ its nine members) + `smem_unit` at `ENG_WRITE_CLIENT = 1` -- the whole copy path at the shipped shape, driven from a 4,369-bit registered stimulus shift register because three payload windows must hold distinct bits at once) -- `rtl-copy-cluster`, submitted by `submit_copy_mem_smem_cluster.sh` | `copy_mem_smem_cluster/expected.json`: **M10K == 135 (the HARD GATE)**, **DSP == 0**, fitter Successful; `worst_setup_slack_ns` **INFORMATIONAL** under the composed-cluster posture of P10/P12/P23/P27. The 135 is the sum of separately priced parts: **18** (`copy_engine`, fit-measured at P30 round 1 2026-08-12 -- the line-buffer file width-packs to 14 blocks, not 16) + 85 (`lsu_cluster`, P27) + 32 (`smem_unit`, P14). **THE P30 PREREQUISITE IS DISCHARGED**: all three terms are now fit-measured, so a miss CAN be attributed to a member. DSP == 0 is a gate for three independent reasons here (the AGU's adder bank, the engine's hard 0-DSP rule, the scratchpad's comparators), so a non-zero count names which one leaked. The two cones this probe exists for: **the formatter's record bus into the write network's input rank** (P30 measures it up to the engine's pin; this is the first fit in which it crosses a real module boundary) -- read it against P30's ROUND-2 shape, where the destination arithmetic has moved a cycle earlier into a staging rank and the presentation cone is one 31:1 word select at a registered index; the output-rank remedy this row used to name was refuted by round 1's path shape and is not the fallback and **the record-bus enable cone** (remedy = `fifo_reg`-style `EN_REPL` banding). Inherits P27's raised-effort routability configuration because its design is a strict superset, so its slack is comparable to P27's and not to P17-P26's. **HARVESTED 2026-08-13 (job `rtl-copy-cluster`), ACCEPTED: 135 M10K exact / 0 DSP / 164 MLAB / 29,386 ALM / 36,199 regs, fitter Successful; timing informational −3.687 with the worst family recorded as the pre-registered cone (c) — the two-client read slot's yield fan-out, the §5.3.4 contract itself — an integration-phase item; neither cone (a)/(b) nor any member-internal family appears above it** |

`pe_pack/` (`synth_probe_pe_pack.sv`) is a **bisection** probe rather than an assertion: it reproduces
the PE operand structure flat with `MUX_B`/`ADD_OUT` knobs, and is what identified product->add fusion
as the element that disqualifies cells from the three-9x9 mode. `probes/README.md` records that
finding and the MAC-pipeline timing recovery in full; it is the normative account of both.

`avalon_attach/` (P29, job `rtl-avalon-attach`) prices the previously unmodeled external-memory
attach: `synth_probe_avalon_attach.sv` (the stimulus top around the real `mem_bus_wrapper`),
`avalon_attach_master_hw.tcl` (the Platform Designer component exposing the wrapper's Avalon face —
burstcount declared at 3 bits, the 4-beat capability actually issued, against the TRM's 11 physical
pins), `build_system.tcl` (qsys-script authoring of the system: the master connected to the Cyclone V
HPS component's `f2h_sdram0_data` at 256 bits INSIDE the system, so the `mm_interconnect` generates),
and `flow.sh` — the first per-job flow body (qsys-script → qsys-generate → the standard chain),
launched through `probe_launch_cmd`. The top has its own L0 gate (`rtl/synth_probe_avalon_attach.f`).

### Flow

`./submit_<probe>.sh` runs one job on the worker (pty-holding SSH plus a remote timeout under a
per-job flock, per the worker doc's rule 2 -- never nohup-and-poll; make it asynchronous *locally*
by backgrounding the script). The shared launch mechanics live in `submit_common.sh`
(`probe_check_worker` / `probe_refuse_if_locked` / `probe_launch`, plus `probe_launch_cmd` —
the same launch discipline with a caller-supplied flow body, which `probe_launch` now wraps with
the fixed map/fit/sta chain; the emitted command is byte-identical for every fixed-chain probe):
a submission against a job dir
whose flow is still running is refused (exit 3) before any file transfer, and a dead local holder
reaps the remote flow via the pty hangup instead of orphaning it. Each flow's `--parallel=N` for
`quartus_fit` and the gating `quartus_sta` is chosen inside its lock by `common/choose_parallel.sh`
from how many other flows hold a lock (the ladder is the worker doc's rule 1; map and the
`report_paths` pass stay at the baseline, map's Rosetta helper start-up outweighing the gain),
exported as `QUARTUS_PARALLEL`, and recorded as `run.log`'s first line; `QUARTUS_PARALLEL=<n>` on the submit pins it (fit results
vary with N). Distinct job dirs run concurrently. `./worker_status.sh` lists every lock-held job
with its current stage and `parallel=N`, read-only. Poll with it or
`ssh quartus-vm 'tail -2 builds/<job>/run.log'`. `./harvest.sh <job> <rev> <expected.json>`
pulls the four summary/full reports, `run.log`, the completion marker **and the per-corner
`paths_*` reports** into `results/<job>/` (gitignored) and runs `parse_fit.py` with `--fit`,
`--sta` **and `--fit-rpt`** against the expected
file -- the full fit report is what carries the LUTRAM figures any probe with an `mlab` assertion
needs, and it is a no-op for designs with none. Harvested numbers replace the
geometry estimates in `fpga_resource_budget.md` in the same change that records them. Every probe
except the `--no-paths` ones runs `report_paths.tcl`, and its reports are part of the harvested set
rather than an extra manual rsync -- they are the entire diagnostic value of a RED gate. A probe
launched `--no-paths` simply has none, which is not an error. **The harvest keeps exactly one prior
round:** a re-fit writes the same file names, so any result set already in `results/<job>/` is moved
to `results/<job>/prev-<stamp>/` (stamped with that round's own fit-summary time) and any older
`prev-*` is deleted -- the round being compared against is precisely the one an in-place harvest
would destroy. **The harvest cannot run early and deletes nothing on the worker:** its remote half
(`common/harvest_remote.sh`) runs under the job's flow lock non-blocking (held lock = refused,
exit 3) and requires the completion marker the launcher writes as the flow's last act
(`.flow.done`, `status=0`; none = 74, failed = 75, inconsistent report set = 76), while the launcher
clears `db/`, the prior round's reports and the marker inside its own lock at the next submission.
A harvest issued on a `fit.summary` sighting -- the fitter is done, the STA has not started -- used
to delete `db/` under the running `quartus_sta` and destroy the round; the lock makes that a
refusal. `./worker_gc.sh [days] [--dry-run]` reclaims `db/` from idle jobs older than the window.

Submit scripts exist for `mult_pack` (which also takes an optional DSP-balancing cap), `ram_sdp`,
`ram_be`, `ram_mlab`,
`fifo_ram`, `tensor_array`, `tensor_mem`, `tensor_cmd_fe`, `tensor_stage`, `tensor_cluster`, `smem`,
`tensor_smem_cluster`, `l1_data_array`, `l1_tag_array`, `l1_mshr`, `l1_fill_skid`, `lsu_l1`,
`l1_cluster`, `mem_cluster`, and the four LSU front-end
probes -- `submit_lsu_agen_fifo.sh`, `submit_lsu_coalescer.sh`, `submit_lsu_gather_file.sh` and
`submit_lsu_cluster_lsu.sh`, whose job name (`rtl-lsu-cluster`) is deliberately distinct from
`submit_l1_cluster.sh`'s (`rtl-l1-cluster`): separate job dirs, separate result dirs, never to be
conflated. `submit_copy_mem_smem_cluster.sh` (P31, job `rtl-copy-cluster`) joins them. Each
checks worker reachability first and exits 2 with a "log SYNTH-PENDING and move on" message if the VM
is unavailable. Source sets are hand-synced to the matching `.f` file until a generator lands --
except P31's, which reads its `.f` directly and so cannot drift from it; the `setup.tcl` hand-sync
obligation is unchanged everywhere.

---


## `rtl/synth/vivado/` -- Vivado flow (Xilinx target)

Tier 2 on the SAME worker VM as the Quartus flow, over the same ssh alias, with the same launch
discipline: the RTL tree's per-change physical gate on the worker's xcku5p (`rtl/CLAUDE.md` rule 7). The
machine, the tool and rules V1/V2 are in
[/resources/vivado_synthesis_worker.md](/resources/vivado_synthesis_worker.md); the operator
procedure is the `vivado-fit` skill; the probe registry and the standing findings are
`rtl/synth/vivado/README.md`.

**Resource counts do not convert** (an ALM is a fractured 8-input adaptive cell, a CLB LUT a 6-input
one) and **vendor attributes do not carry**: `(* dont_merge *)` is Quartus-only and Vivado ignores it
silently, which collapsed ~3.9 K flops of banding on the ALU probe's first run.

| File | Purpose |
|------|---------|
| `submit.sh` | THE launcher: `submit.sh <probe> [timeout-secs]` looks the probe up in `probes.tsv`, expands its sources (a `.f` entry through the list), stages them and launches the flow. The job dir is `vv-<probe>` with `_` as `-`, or `$VV_JOB`. Blocks for the whole flow; launch detached |
| `probes.tsv` | one row per probe: the probe/rev name, the top, the default timeout, `VIVADO_THREADS` (`-` for the admission default), the `VV_XDC` default (`-` for `common/clocks.xdc`), and the sources in compile order. Each probe's purpose, assertions and record are its row in `rtl/synth/vivado/README.md` (the probe registry, V1-V15) |
| `submit_common.sh` | the helper library `submit.sh` sources -- pty-holding `ssh`, per-job `flock`, flat staging with `sources.f` written from the given compile order and a `provenance.txt` beside it (the sources' commit, a `dirty` flag, the sources' and constraint file's digests, the staging time), the `vv-*` job-name rule (both tools share one `builds/` tree). The Quartus launch discipline unchanged; its header records the two deltas -- the flow body is a staged script rather than an interpolated command string, and parallelism is admission control rather than a ladder |
| `harvest.sh` | pulls the artifact set under the job's lock with the completion marker checked, rotates exactly one prior round into `prev-<stamp>/`, runs the assertion, writes `summary.json` (results, verdict, provenance) into `results/<job>/` and upserts the job's row in `results_index.tsv` (refused for a missing or dirty provenance unless `VV_INDEX_ALLOW_DIRTY=1`). Read-only on the worker; refusal codes 3/74/75/76 as the Quartus harvest |
| `common/build.tcl` | THE FLOW: Quartus's `setup.tcl` + map + fit + sta + `report_paths.tcl` collapsed into one Tcl script, because Vivado has no per-stage executables. Out-of-context synthesis is the `VIRTUAL_PIN` analogue; slack is taken from `get_property SLACK`, never scraped from a report; `<rev>.metrics.txt` is the last statement, so its presence proves every stage ran. No corner sweep -- Vivado analyses slow and fast process corners together |
| `common/flow.sh` | the worker-side body, run inside the job's lock: tool marker, admission, clear the prior round, `timeout -k 30`, `.flow.done` |
| `common/admit.sh` | rule V1 -- **admission control**, not a thread ladder. At most 2 Vivado flows (counted by `.flow.tool`) and a `MemAvailable` floor, because one invocation costs ~5 GB on a 15 GB VM shared with Quartus fits; only then a thread count from occupancy across both tools |
| `common/harvest_remote.sh` | the harvest's worker-side half: verifies the marker and the report set, streams a tar to stdout, with the job's `provenance.txt` when it is not newer than the round's `run.log` |
| `common/parse_vivado.py` | reports -> JSON -> assertions against an `expected.json` of the form `{"checks": {key: {op: value}}, "note": ...}` (`eq`/`le`/`ge`; `{}` for a key the reports must carry), with `--summary` / `--index` / `--allow-dirty` for the harvest's summary and index row, over Xilinx keys: `lut` / `lut_logic` / `lut_mem` / `ff` / `carry8` / `bram_tile` / `bram36` / `bram18` / `uram` / `dsp` / `io`, plus `worst_setup_slack_ns`, `worst_hold_slack_ns` and `impl_status` (the `fitter_status` analogue: Successful only at zero unrouted nets and zero routing errors) |
| `common/clocks.xdc` | the same 150 MHz `create_clock` the Quartus flow's `clocks.sdc` carries, so both tools answer the same question. With no XDC, Vivado reports WNS 1e+30 and disables timing in the placer -- a red flag, never a pass |
| `common/clocks_f2.xdc` | the F2 DEPLOYMENT two-clock set for the units that span the SM/HBM seam: `clk` 4.000 ns (250 MHz, the shell's clk_main_a0) + `axi_clk` 2.222 ns (450 MHz, the HBM AXI3 ports) + `set_clock_groups -asynchronous` between them. The group is load-bearing -- the domains meet only through `fifo_async` Gray pointers and `sync_2ff`, and timing those as synchronous floods WNS with paths false by construction. Assumes ports literally named `clk`/`axi_clk`; a create_clock matching no port leaves that domain silently unclocked |
| `common/clocks_shell.xdc` | the single-clock companion: `clk` at 4.000 ns alone, for the soc-scope units entirely in the shell domain (`soc_csr`, `load_bridge`, `load_router`). 250 MHz and not 150: these units exist only in the F2 build, so rule 7's Quartus/A6 authority does not reach them and a Cyclone V period would measure nothing |
| `worker_status.sh` | symlink to `probes/worker_status.sh`, which shows both tools' in-flight flows, every completion marker, and free memory (the Vivado admission gate) |
| `results_index.tsv` | tracked: one row per job, the latest harvest's verdict, provenance (commit, dirty, constraint file, clock period) and headline numbers (slack, `impl_status`, `lut`/`ff`/`lut_mem`/`bram_tile`/`uram`/`dsp`) |
| `<probe>/expected.json` (15) | each probe's pre-registered gates as `{checks, note}`, the note at most 200 characters; the reasons behind each number and the round record are the probe's row in `rtl/synth/vivado/README.md` |
| `soc_top/fmax.xdc`, `ram_sdp_dc/clocks.xdc`, `hbm_port_mux/clocks.xdc` | probe-specific constraint files: `soc_top`'s campaign 3.2 ns over-constraint; the dual-clock RAM wrapper's `wr_clk`/`rd_clk` both at the fast 2.222 ns (the wrapper sits in both crossing directions); `hbm_port_mux`'s `axi_clk` at 450 MHz alone (the two idle inputs are asynchronous by design) |

---

## `rtl/cl/` -- AWS F2 custom-logic packages (the vendor flow)

One subdirectory per CL, each shaped **exactly as an AWS HDK `CL_DIR`** (`design/`,
`build/scripts`, `build/constraints`, `verif/`) so the stock flow consumes it unmodified: the tree is
rsynced to the build host and `CL_DIR` points at the copy. This is the one place in the repository
where vendor IP is instantiated -- `rtl/CLAUDE.md` rule 2's primitive-wrapper discipline stops at
this directory's edge, which is the whole reason the wrapper lives here and not in `rtl/core/`, and
what keeps the Verilator build and the Vivado build sharing one portable core.

The platform is `resources/aws_f2_target.md`; the per-package operating instructions are the CL's own
`README.md`.

### `cl/cl_gpu_soc/`

The deployment CL: `cl_core` (spec §6.1 control plane, §6.7 image window, §6.8 host data window,
§5.6.2 memory path) inside the F2 small_shell boundary and the HBM IP.

| File | Purpose |
|------|---------|
| `README.md` | the package's operating instructions: the local lint gate, source-list regeneration, the build-host build and simulation invocations, the floorplan swap, and what is deliberately absent |
| `design/cl_gpu_soc.sv` | THE SHELL BOUNDARY, wiring only. `` `include "cl_ports.vh" ``; per-consumer `xpm_cdc_async_rst` + `lib_pipe` reset ladders off `rst_main_n`; the FLR register-and-ack; the `cl_sh_id0/1` straps; tie-offs for pcim, sda, irq, dma-full, status, the PCIe EP/RP test transceivers and virtual JTAG; `sh_ddr` at `DDR_PRESENT = 0` with the shell's DDR stat bus answered; `cl_gpu_hbm_wrapper` at `NUM_OF_AXI_PORTS = NUM_SMS x 4`, `AXI4_INTERFACE = 0`, fed `clk_hbm_ref` and exporting the shell's HBM monitor APB; `cl_core` at `NUM_SMS` = `` `CL_NUM_SMS ``, `LD_ID_W = 16`, on `clk_main_a0` with the wrapper's 450 MHz domain for the AXI planes;  dma_pcis -> two `axi_register_slice` stages -> the `ld` face; ocl -> two `axi_register_slice_light` stages -> the CSR face on the low 12 address bits (the same one-slice-per-side-of-the-boundary descent: the shell's masters are SLR1 logic, the control plane SLR0; every pinned slice has its own `xpm_cdc_async_rst` + `lib_pipe` reset ladder, so no slice reset crosses either); each plane (s, c) -> one `cl_axi3_256b_reg_slice` -> HBM IP port 4s+c; `vled[0]` = HBM ready |
| `design/cl_gpu_hbm_wrapper.sv` | THE HBM IP's wrapper, and this CL's own rather than the HDK's, because neither HDK file is correct against the shipped IP. The shared `cl_hbm_mmcm.xci` is a ONE-OUTPUT MMCM taking 100 MHz in (`PRIM_IN_FREQ = 100`, `NUM_OUT_CLKS = 1`, `CLKOUT2_USED = false`), while the generic `hdk/common/lib/hbm_wrapper.sv` drives it from the 250 MHz shell clock and reads a second output off it -- neither pin exists on the generated netlist. This file takes the generic wrapper's 32-port body and its 1:1 `AXI_ii` index mapping (NOT the examples' 1-port `15 - g` reversal) together with the `cl_dram_hbm_dma` example's clocking, reset ladder and monitor-APB export: `clk_hbm_ref` is the IP's reference AND APB clock, the MMCM's single output is the 450 MHz AXI clock, and the reset chain is rooted in the reference domain and cascades into the AXI domain. Provenance of each part is in its header |
| `design/cl_gpu_soc_defines.vh` | `` `CL_NAME ``, `` `DISABLE_VJTAG_DEBUG ``, and the `` `CL_NUM_SMS `` strap (ifndef-default 8; simulation overrides it to 1) |
| `design/cl_id_defines.vh` | `` `CL_SH_ID0 `` / `` `CL_SH_ID1 ``. The build script regexes this file into the AFI manifest, so the literal `32'hXXXX_YYYY` form is load-bearing |
| `build/scripts/aws_build_dcp_from_cl.py`, `build_all.tcl` | the HDK's own scripts, copied byte-identical (each CL_DIR carries its own copy by convention) |
| `build/scripts/build_level_1_cl.tcl` | the HDK's link/implement script with ONE adaptation: the 2025.1 HBM `DONT_TOUCH` workaround's `get_cells` path follows this CL's hierarchy (`WRAPPER/CL/HBM_WRAPPER_I/HBM_CORE_I/inst`), not the example's. The guard is an `llength` test, so a stale path would no-op silently rather than fail |
| `build/scripts/synth_cl_gpu_soc.tcl` | out-of-context CL synthesis: the flow's common header, a glob of the post-encryption sources, and only the `.xci` set this CL uses (`cl_hbm`, `cl_hbm_mmcm`, `cl_ddr4`, `axi_register_slice`, `cl_axi3_256b_reg_slice`). No SmartConnect BDs, no DDR interconnect, no clock converters, no ILA/VIO. Also the SM-count hook: with `CL_NUM_SMS` set in the environment it validates the value against 1..8 and passes `-verilog_define CL_NUM_SMS=<n>`, which wins over the ifndef-guarded default -- so the smaller plumbing-proof rounds need no source edit |
| `build/scripts/gen_encrypt_tcl.py` | GENERATOR: rewrites `encrypt.tcl` and `verif/scripts/top.xsim.f` from `rtl/cl_core.f` plus `design/`, so the `.f` file stays the single canonical source list. `--check` fails if either output is stale. Also enforces that the flattened post-encryption directory has no basename collision |
| `build/scripts/encrypt.tcl` | GENERATED. The build's source-copy list, entirely ours, named relative to `$CL_DIR` (`$CL_DIR/../..` is `rtl/`). No AWS library file is copied: everything the CL needs from the HDK is in the flow's synthesis header's fixed list, and the HBM wrapper is a design/ file |
| `build/constraints/cl_timing_user.xdc` | the generated 450 MHz clock on the HBM wrapper's MMCM -- **master `clk_hbm_ref`**, on the MMCME4_ADV primitive's **`CLKOUT0`** pin (the clocking wizard's `clk_out1`, the IP's only output; constraining `CLKOUT1` would match nothing and leave the fast domain unclocked) -- plus the MMCM clock-enable and FIFO/LUTRAM false paths and the three-way asynchronous clock group over `clk_main_a0` / `clk_hbm_ref` / `clk_hbm_axi`. This is the HDK example's proven constraint with our hierarchy paths. Every lookup is `-quiet` and `llength`-guarded so the file resolves at both OOC synthesis and implementation instead of erroring at whichever it was not written for |
| `build/constraints/cl_synth_user.xdc` | empty -- the wrapper is wiring and needs no synthesis property |
| `build/constraints/small_shell_cl_pnr_user.xdc` | THE FILE THE FLOW READS, and empty on purpose: the plumbing-proof build runs with no user floorplan so its numbers measure the tool's own placement |
| `build/constraints/small_shell_cl_pnr_user_2sm_slr2.xdc`, `_compact.xdc` | THE 2-SM EXPERIMENT PAIR, for `CL_NUM_SMS=2`: both SMs forced into SLR2 (the die farthest from the control plane and the HBM, so every SM exercises both crossings and the free ranks must spread one per boundary), SLR0 holding the control plane, both splitters, the link and control-pipe far ends, the eight bridges and the shell-side slice pair exactly as the 6-SM file does; the die-level file constrains the SMs to the die and nothing more, the `_compact` file adds one half-die rectangle per SM (`pblock_SM0` X0Y8:X3Y11, `pblock_SM1` X4Y8:X7Y11, ~55–65 % fill) nested under the SLR2 pblock to measure the SM's own route length against its placement freedom |
| `build/constraints/small_shell_cl_pnr_user_6sm.xdc` | THE DEPLOYMENT FLOORPLAN, swapped in by copying it over the file above with `CL_NUM_SMS=6`. Nested `pblock_CL_SLR0/1/2` under the shell's `pblock_CL`: SLR0 takes SMs 0-1, the control plane (CSR, windows, router, the grid-barrier node), the HBM wrapper AND every SM's `mem_port_splitter`, `mem_port_link` far end (`u_link/u_far`), control-pipe far ends (`u_ctl_in_far` / `u_ctl_out_far`) and four `avl_axi3_bridge` instances — the narrow-crossing scheme, so a remote SM crosses the die boundary only through its links' ranks, flop-to-flop in both directions, and the 450 MHz domain is SLR0-local; SLR1 SMs 2-3; SLR2 SMs 4-5. The links' and control pipes' ranks and the AXI3 register slices are left free on purpose (the placer spreads them one per boundary); the two host descents are pinned one slice per side of the SLR1/SLR0 boundary (`AXI4_REG_SLC_PCIS_0` and `AXIL_REG_SLC_OCL_0` in SLR1 with the shell's masters, `_1` of each in SLR0 with the window blocks and the CSR) so neither direction's ready is a LUT on a crossing wire. Six because eight is capacity-bound on this device (the verdict register) |
| `build/constraints/small_shell_cl_pnr_user_8sm.xdc` | the 8-SM floorplan (2 / 3 / 3; splitters and bridges in SLR0, the barrier node in SLR2, no link or control-pipe far ends -- it predates both links), kept as the record of the shape that does not route: the free placer already produced its topology in round 1b and failed on per-die slice capacity, not on the crossing |
| `verif/lint.sh` | the package's tier-1 gate: `verilator --lint-only -Wall` over both design files, the real `rtl/cl_core.f` sources, the real HDK library sources (`interfaces.sv`, `lib_pipe.sv`), and the IP stubs. Takes the HDK clone from `AWS_FPGA_REPO_DIR`; CTest-registered (`rtl_lint_cl_gpu_soc_sms8`/`_sms1` + the filelist freshness check) only where a clone exists. Run it at both `CL_NUM_SMS` shapes |
| `verif/stubs/*.sv` | blackbox stubs for the Xilinx IP and the two encrypted HDK sources (`cl_hbm`, `cl_hbm_mmcm`, `axi_register_slice`, `axi_register_slice_light`, `cl_axi3_256b_reg_slice`, `xpm_cdc_async_rst`, `sh_ddr`, `sync`). Lint scaffolding only -- never synthesized, and never used on the build host, where XSIM resolves the real IP. Each port list MIRRORS SHIPPED REALITY: `cl_hbm` is transcribed from our wrapper's instantiation (monitor pins included) and `cl_hbm_mmcm` is the one-output shape of the generated `.xci`, so a wrapper that asks the IP for a pin it does not have fails here rather than on the build host |
| `verif/stubs/hdk_waivers.vlt` | the lint waivers: BY PATH for the HDK sources and the stubs, and BY NAMED RULE (UNUSEDPARAM / UNOPTFLAT / ALWCOMBORDER / PROCASSINIT) for `design/cl_gpu_hbm_wrapper.sv`, whose body is transcribed HDK code. Naming the rules rather than the file keeps a warning class the HDK sources do not already produce failing the gate, and keeps a faithful transcription cheap. `-Wall` stays in full force for `cl_gpu_soc.sv` and the whole core |
| `verif/scripts/Makefile`, `Makefile.tests`, `waves.tcl` | the HDK simulation makefiles. The Makefile exports `DONT_GENERATE_FILE_LIST=1`: the HDK's own list generator globs only `$CL_DIR/design` and would drop the core |
| `verif/scripts/top.xsim.f` | GENERATED. The simulation compile list, at `CL_NUM_SMS = 1` |
| `verif/tests/test_gpu_smoke.sv` | the shell-wiring smoke test on the `sh_bfm`: power up at clock recipe A1, poll `STATUS.HBM_READY`, read the identity and geometry straps over ocl, land an image-load-window burst and check the sticky `LOAD_ERR` stayed clear, then write and read back one beat through the HBM data window (`+no_hbm_data` drops that last step). It checks WIRING -- every behaviour behind the two faces already has its own gate in `rtl/tb/` |

## Build and test entry points

```
cmake -B build && cmake --build build -j8      # builds the RTL gates with everything else
cmake --build build --target check             # the parallel test sweep (ctest -j), RTL gates included
ctest --test-dir build -R '^rtl_'              # RTL tier 1 only
ctest --test-dir build -R '^rtl_lint_'         # L0 lint sweep
ctest --test-dir build -R '^rtl_harness_'      # the full-SM behavioural smoke, both X modes
```

Tier 2 is submit-and-poll on the worker and never blocks a session; a change that passed tier 1 but
has not seen tier 2 is logged in `/UNTESTED.md` with a `SYNTH-PENDING` tag.
