# AWS F2 Target — the VU47P, its HBM fabric, and the committed multi-SM mapping

The project's target is an AWS EC2 F2 instance. This doc records what that silicon is, how its HBM reaches fabric
logic, the multi-SM topology committed against it, and what porting work it
implies — so the design decisions taken in the RTL tree (one external memory
port per SM, global reach with a default per-segment placement policy, no
soft interconnect) can be read against the platform that motivated them. The per-change fit gate
for the RTL tree is the Vivado worker's xcku5p, a stand-in for this part (see
`rtl/synth/vivado/README.md` and `rtl/CLAUDE.md` rule 7). An HDK build on
the VU47P itself is the final word on the deployed shape; it runs on request,
and no change waits on one.

## The silicon

- Every F2 size carries the **AMD Virtex UltraScale+ HBM VU47P**; instance
  sizes (f2.6xlarge / f2.12xlarge / f2.48xlarge) differ only in how many
  FPGAs you get (1 / 2 / 8). There is no monolithic-die option: the VU47P is
  an SSI package — **3 fabric SLRs** (~435K LUTs, ~672 BRAM36, ~3,008 DSPs
  each; 1,303,680 LUT / 2,016 BRAM36 / 960 URAM / 9,024 DSP total) plus
  **2× 8 GB HBM2 stacks** on the interposer (eight-high; the HDK's HBM IP
  configuration runs them at 900 MHz / 1800 MT/s).
- The parts AWS ships are **-2 speed grade** (F1/VU9P precedent; unconfirmed
  -3 stock exists). Our xcku5p-2 is the same 16 nm UltraScale+ fabric at the
  same grade, so the closed ~3.25 ns worst path (~308 MHz) is a statement
  about the fabric generation: expect **~275–295 MHz** after the shell's
  floorplan slice and SSI clocking cost, i.e. the shell's 250 MHz clock
  recipe closes with margin and a ~300 MHz recipe is seed-dependent.
- The single SM (~85K LUTs) is ~20% of one SLR — it never crosses an SLR. A
  multi-SM build is SLR-aware whether we like it or not: by LUT count ~4 SMs
  fit an SLR, but packing density caps the deployment shape at **2 SMs per
  SLR** (see *The committed multi-SM mapping*), with pipelined register
  ranks on the memory paths down to SLR0 (latency the warp-switching SM hides
  architecturally).

## The HBM fabric interface

There is no soft memory controller: the HBM controllers and PHY are hardened
at the bottom edge of SLR0. Fabric logic sees:

- **32 pseudo-channels (PCs)**: each stack has 8 × 128-bit channels, each
  split into two independent 64-bit PCs. Each PC owns a contiguous **512 MB**
  slice of the 16 GB space and is worth **~14.4 GB/s** → **~460 GB/s**
  aggregate.
- **One AXI3 slave port per PC** into the fabric: 256-bit data, up to
  450 MHz, 16-beat max bursts, limited ID reordering. AXI4 masters need a
  protocol conversion (the HDK's `cl_hbm_axi4.sv` example: AXI4→AXI3 plus
  the CDC from the shell's 250 MHz `clk_main_a0` into the 450 MHz
  `axi_clk`).
- **A hardened segmented crossbar** between the 32 ports and the 32 PCs:
  eight 4×4 switch blocks (four per stack) joined by lateral links. Any port
  can address all 16 GB (global addressing, enabled in the HDK's IP
  configuration), but full bandwidth is only reachable when each port stays
  (mostly) within its own segment's PCs. Each block has two lateral links
  per neighbour, one shared by masters M0/M1 and one by M2/M3, and a shared
  link carries at most half the port rate; a non-local access also pays a
  latency that grows with block distance and jumps at the stack boundary
  (*Calibration basis* below has the measured figures). With global
  addressing a master must wait for BRESP before issuing an access that
  depends on a write (AMD PG276) — the property spec §5.4's grid-barrier
  drain relies on.
- **On F2 the HBM IP lives in the custom-logic partition, not the shell**:
  the CL instantiates the HBM IP and the 450 MHz MMCM, and routes the shell's
  `dma_pcis` AXI into an HBM port itself for host access.
- **The HDK's generic HBM wrapper is bit-rotted against the IP it ships
  beside — do not use it.** `hdk/common/lib/hbm_wrapper.sv` drives
  `cl_hbm_mmcm` from the 250 MHz `clk_main_a0` and reads a *second* output
  off it for the APB domain, but the shared `cl_hbm_mmcm.xci` the HDK
  generates is a **one-output MMCM taking 100 MHz in and producing 450 MHz**
  (`PRIM_IN_FREQ = 100`, `NUM_OUT_CLKS = 1`, `CLKOUT2_USED = false`), so
  neither pin exists on the generated netlist. The clocking that matches is
  the per-example *private* wrappers': the shell's own 100 MHz `clk_hbm_ref`
  is the IP's reference **and** APB clock, and the MMCM's single output is
  the 450 MHz AXI clock. Those wrappers are 1-port, so
  `rtl/cl/cl_gpu_soc/design/cl_gpu_hbm_wrapper.sv` combines the two: the
  generic body's 32 ports and its **1:1 `AXI_ii` index mapping** (the
  examples' 1-port wrapper reverses the index — check this before trusting
  any plane-to-pseudo-channel affinity), the example's clocking and reset
  ladder, and the example's monitor-APB export so the shell keeps HBM
  thermal and health visibility. The 450 MHz generated clock's master is
  therefore `clk_hbm_ref`, on the MMCM primitive's `CLKOUT0` pin.

## The committed multi-SM mapping

The RTL tree's multi-SM topology (spec § Multi-SM; `rtl/core/soc_top.sv`) is
shaped by this fabric:

- **One port per SM, global reach** (the 32-port map below has room for 8
  SMs; the deployment shape is 6, see *Porting work* below): every SM's §5.6.1 Avalon-MM master
  addresses the **full 16 GB**. The hardened segmented crossbar is what
  provides that — global addressing is a property of the platform's own
  fabric, so **no soft memory interconnect exists** on our side; arbitration
  between SMs never happens in our logic, and every per-SM ordering property
  §5.6.1 states carries over unchanged as a per-port property.
- **Placement is the performance policy, not the correctness model.** The
  default mapping still puts SM *s* on the segment holding PCs 4s..4s+3 — a
  contiguous 2 GB, ~57.5 GB/s channel group — because a port that stays
  inside its own segment reaches full bandwidth while cross-segment traffic
  contends for the lateral links. Bandwidth locality is therefore achieved by
  host **data placement**, and replicating read-shared data (weights) per PC
  group with per-launch argument pointers selecting the local copy (GPT-2
  124M ×8 ≈ 1 GB of the 16 GB) is an **optional** optimization. A non-local
  access is well-defined and merely slower. The one placement the runtime ABI
  fixes: **slice 0 of every SM's window (channel 0's lower 512 MB) is mapped
  to the same pseudo-channel on every SM**, because the broadcast program
  image's data segment and the default bench footprint live there and are
  loaded once (spec §6.8); the six-SM shape puts it on PC 24, the first
  pseudo-channel no SM's segment owns; private placement applies to the
  other three lower-half slices (1.5 GB local per SM), and the upper half is
  shared on the pseudo-channels after it.
- **One shared global address space**, owned writes **per epoch** by
  convention (spec §5.4, §6.8). Cross-SM synchronization has two points: the
  launch boundary (§6.5 all-SMs-DONE join) and the **`GBARRIER` grid
  barrier** (spec §4.9.1) — a drain-and-invalidate epoch boundary, mid-launch,
  needing no memory hardware on this fabric beyond the sync node inside
  `soc_top`.
- **Port widening is an external per-SM splitter, and it is built**: an SM
  drives ONE port unless the composition widens it (one pseudo-channel's
  ~14.4 GB/s already exceeds the SM's own 32 B/cycle face, 8 GB/s at
  250 MHz, so widening buys locality and concurrency, not per-SM bandwidth;
  see *Roofline*), and the widening
  lives entirely outside the SM. `rtl/core/mem_port_splitter.sv` sits at
  `soc_top`'s per-SM port seam as a **1:C splitter**: it routes whole bursts
  by a pure address bit-field (`CH_SEL_LSB`, at the 512 MB PC-slice
  granularity on this target, so same-line traffic always shares a channel
  and a burst never straddles) and restores per-SM read-issue order at the SM
  face — chosen over reworking `lsu_mem_if`'s issue-order-dependent
  response-address recovery (`u_rd_issued`) inside a settled unit. The
  reorder mechanism is a **ticket queue of channel indices** pushed in
  read-acceptance order plus **per-channel line buffering sized to the SM's
  outstanding-read ceiling** (`MAX_READ_IDS`, 20 reads: 4 MSHRs + 16 copy
  line buffers); per-channel returns are already in order, so
  no random-access reorder buffer exists. **The reorder mechanism is required
  whenever a port carries traffic to more than one PC**, not only when the
  port is widened: whether the fan-out comes from widening to 4 PCs or from a
  single port issuing to a non-local PC alongside its local ones, the
  responses can return out of issue order and the same mechanism at the same
  seam is what restores it. Global reach does not change the seam or the fix;
  it changes when the fix becomes necessary.
- **Cross-channel write visibility is completion counting, not a flush
  read**: spec §5.6.1's single-port flush read has no analogue once a port
  fans out, so the splitter carries an outstanding-posted-write counter fed
  by a per-channel `wr_complete` pulse, and its idle joins each SM's drain
  predicate for both the §6.5 all-SMs-DONE join and the §4.9.1 `GBARRIER`
  release. **BRESP on the AXI3 port is the eventual pulse source** — the
  per-channel adapter's one job on the completion path; locally the harness
  slave models pulse at final-beat commit.
- **The Avalon→AXI3 adapter and CDC are now built in the local tree**
  (`rtl/core/avl_axi3_bridge.sv`, spec §5.6.2): the per-channel protocol
  bridge with the SM↔AXI clock crossing, the BRESP-driven `wr_complete`, the
  same-address read-after-write hold that AXI3 does not provide, and RREADY
  held high behind a guaranteed-accept response crossing.
- **The host's path to HBM is built too** (spec §6.7's F2 revision): the
  `dma_pcis` face is decoded into two windows by `rtl/core/load_router.sv`
  (address bit 36), the image-load window below it and a 16 GB **HBM data
  window** above it (`rtl/core/host_data_bridge.sv`) that the host stages
  inputs and reads results through. It shares SM 0 channel 0's pseudo-channel
  port rather than claiming one of the 32 — the crossbar's global addressing
  is what makes one port enough, and the host side of that path is far slower
  than one port's ~14.4 GB/s either way (see **The host path** below) — with
  `rtl/core/hbm_port_mux.sv` handing the port over only at idle. Window
  addresses are RAW 34-bit physical HBM bytes: the host translates through the
  slice map it programmed, rather than the hardware translating twice.
- **The vendor CL package is built too**: `rtl/cl/cl_gpu_soc/` wraps
  `cl_core` in the small_shell boundary and the HBM IP, shaped as a stock HDK
  `CL_DIR` (see `resources/rtl_arch.md` § `rtl/cl/`). Shell integration is
  therefore no longer out of scope. The 2-SM plumbing proof routed on the
  VU47P (2026-09-01); **the 8-SM shape does not** — capacity, not crossing:
  eight SMs occupy 96 % of the CL's usable slices at 55–62 % nominal LUT
  utilization (the SM netlist packs at 5.1–6.4 LUTs per used slice), any
  8-SM assignment needs a 3-SM die, and the router fails inside one SM's
  copy/SMEM/tensor hub (the checkpoint analysis of 2026-09-03; verdict
  register in `resources/project_status.md`). **The deployment shape is
  therefore six SMs, 2 / 2 / 2 per SLR**, with every SM's splitter, the far
  end of its `mem_port_link` and its four bridges in SLR0 beside the HBM
  (`small_shell_cl_pnr_user_6sm.xdc`); the link makes every SM-to-splitter
  wire flop-to-flop in both directions at a latency that is the same for
  every SM. The per-SM control-plane pipes do the same for every
  other wire between an SM and the control plane (the CSR, the load faces,
  the barrier node), the SM's reset included, and no reset net crosses a
  die boundary (each pipe carries its own reset down an in-band ladder; the
  memory link's near ranks reset from the SM's pipelined copy). The two host
  descents from the shell's die (dma_pcis, ocl) each cross through two
  register slices pinned one per side. The 32-port static map below still describes the port plane; six
  SMs consume 24 of the 32 pseudo-channel ports. The 6-SM DCP routed on
  2026-09-05 (worst −1.343 ns at 250 MHz, hold clean, one of the 400 worst
  paths leaving an SM; `resources/project_status.md`'s verdict register). What
  remains is closing the last 1.3 ns (intra-SM and the SLR0 seam hand-off),
  the XSIM shell-wiring smoke, and the AFI. The bring-up plan is
  `project-plans/warmly-wading-whimbrel.md`.

## The host path (no DMA engine on this shell)

**small_shell has no DMA engine behind `dma_pcis`.** BAR4 is a **128 GiB
host-mapped window** onto the CL, not a descriptor-driven DMA target; there is
no multi-GB/s streamed PCIe path in either direction. In practice:

- **Staging into HBM is write-combined mapped CPU stores** through the BAR4
  window (`fpga_pci` / a WC mapping). That is fast enough for a weight image
  (a one-time load, seconds for GPT-2's ~124–186 MB, up to a minute for a
  multi-GB model) and for per-launch inputs, and it is what the HBM data
  window is sized against.
- **Reading results back is mapped reads, one PCIe round trip per word, of
  order 40 MB/s** (an estimate until ladder step 2 of
  `project-plans/warmly-wading-whimbrel.md` measures it). That is slow enough
  to shape the decode loop: a host-side argmax over a 151,936-entry int32
  logit vector (~608 KB) would cost ~14–15 ms per stream per token, a third
  of a whole Qwen3-0.6B batch-1 token at the roofline below. **Everything the
  host reads per token must shrink to the token ids** — the argmax and every
  other per-token reduction run on the device. Bulk extraction (prefill
  logits, a memory verification sweep) is a host-software problem.
- **The data window is closed while the machine runs.** `host_data_bridge`
  refuses every command (SLVERR, nothing reaches HBM) unless the control
  plane's `host_allow` level is high, which it is only while the launch FSM is
  idle, done or panicked (spec §6.7's admission gate). No host staging or
  readback overlaps a launch: each token's id readback and the next launch's
  inputs sit serially between launches.
- The fabric side of the data window has its own ceiling: the slow-side
  splitter takes a 512-bit beat every third
  cycle, ~5.3 GB/s at 250 MHz. Staging is host-paced and burst-length-bound,
  so this has not been the binding constraint; a skid on the splitter is the
  named lever if it ever is.

## Simulating it (the C++ perf sim's `hbm_f2` backend)

The memory path above is modeled in the performance simulator as
`--memory-backend=hbm_f2` (spec §5.6's *F2 HBM path in the simulator*;
`sim/src/timing/hbm_f2.cpp`): the per-SM splitter over one Avalon→AXI3
bridge model per channel — the RTL's crossing depths, RAW ring and slice map —
on one fabric every SM's channels share, with the CL package's register
slices, the HBM IP's ports and the 32 pseudo-channels as one DRAMSim3 engine
(`sim/configs/dram/HBM2_F2_x64_pc.ini`, one 512 MB 64-bit BL-4 channel per
PC) at 450 / 900 MHz behind a 250 MHz SM clock. The default slice map is the
committed placement above (SM *s*'s private slices on PCs 4s+1..4s+3, slice
0 and the upper half shared on PC 24 and up), so
`gpu_sim ... --num-sms=6 --memory-backend=hbm_f2` measures the deployment
shape's memory behaviour, per-PC traffic included, ahead of any F2 hour. The
controller's read latency (`hbm_ip_read_latency_axi` = 43 AXI cycles), the
switch's distance latency and its lateral-link throughput are calibrated
against published measurements of the same hardened controller and switch,
and the bandwidth-setting DRAM timings are corroborated by them; the write
response latency is an assumption (*Calibration basis*). The controller
latency matters more than any bandwidth figure: it sets the round trip the
SM's outstanding-read budget is divided by, and with it whether decode is
bound by the array feed or by memory-level parallelism (see *Roofline*).

### Calibration basis

No F2 instance has measured this memory path yet. The model's values rest on
four sources:

| Ref | Source | What it measures or states |
|---|---|---|
| S1 | Wang et al., *Shuhai: Benchmarking High Bandwidth Memory on FPGAs*, FCCM 2020 (arXiv 2005.04324) | Alveo U280, the same hardened HBM controller and AXI switch as the VU47P. Lone-read latency in 450 MHz AXI cycles, one read in flight, idle controller, by page state and by switch distance; sequential per-PC throughput |
| S2 | Choi et al., *When HLS Meets FPGA HBM*, 2020 (arXiv 2010.06075) | Per-PC sequential throughput on the same controller |
| S3 | AMD PG276 (AXI HBM controller), *System-Level Considerations* and *Lateral AXI Switch Access Throughput Loss* | The switch's lateral-link structure and throughput loss; the 12-entry command queue and 64-entry AXI reorder queue; the BRESP-before-dependent-access rule under global addressing |
| S4 | The AWS HDK's own IP configurations, `cl_hbm.xci` and `cl_axi3_256b_reg_slice.xci` (aws-fpga-resources, `Vivado_2025.2-hdk/common/ip`) | Switch enabled (`USER_SWITCH_ENABLE_00/01`); 900 MHz / 1800 MT/s; `REF_CMD_PERIOD` 0x0DB6 = 3,510 tCK; data mask on, ECC correction off; eight-high stacks; reorder queue and look-ahead precharge/activate on, `CLOSE_PAGE_REORDER` false (open page); every register-slice channel registered (`REG_AR/AW/W/R/B` = 1) |

| Model value | Setting | Basis | Status |
|---|---|---|---|
| Controller read latency (`hbm_ip_read_latency_axi`) | 43 AXI cycles | S1, switch enabled, local channel: page hit / closed / miss 55 / 62 / 69. The model's lone read at 43 lands on 52.7 / 64.2 / 71.3 (each the axi_fixed-equivalent AR-to-data latency, averaged over the five SM:AXI phases) | Calibrated, residuals −2.3 / +2.2 / +2.3. The model's hit-to-closed step is ~11.5 cycles against S1's 7 (DRAMSim3 charges command overhead on an activation beyond tRCD), so no single value fits all three; S1's own engine registers (1–3 cycles) sit inside its numbers, so the model is pessimistic by about that much |
| Switch distance latency | `2d − 1` AXI cycles at block distance d ≥ 1, +9 when the path crosses between stacks (blocks 0–3 / 4–7); paid by the AR, the AW and the write data alike | S1's distance table, page hit: +1 / +3 / +5 at one to three blocks, +16 / +18 / +20 / +22 at four to seven — every published point reproduced exactly; the model measures +0.7 / +2.4 / +4.4 / +15.8 / +18.0 / +20.1 / +22.1 | Measured in one direction only (port groups toward HBM channel 0, so the stack crossing always coincides with d ≥ 4): symmetry is assumed, and the crossing term for paths that cross at d = 1–3 (block 3 ↔ 4 = 10, 2 → 4 = 12, 1 → 4 = 14) is extrapolation — "+9 when d ≥ 4" fits the published data equally well. Write data paying the distance is physical reasoning (it crosses the same hops), not a measurement: S1 measured reads only |
| Lateral-link throughput | An R beat to a non-local requester holds its master pair's read link 2 ticks; a non-local write holds the pair's write link 2 per W beat plus 2 per burst; the pair's masters alternate | S3: two links per neighbour, M0/M1 and M2/M3 sharing one each, 50 % of full bandwidth; write efficiency 24.9 / 33.3 / 39.9 / 44.4 / 47 % at 32 / 64 / 128 / 256 / 512 B bursts, which `beats / (2·beats + 2)` reproduces exactly. The model: two ports of one pair streaming non-local reads sustain 7.20 GB/s together (50.0 % of the 14.4 GB/s port face), the same pair writing 128 B lines 5.76 GB/s (40.0 %) | Reads: only the 50 % statement is published (no per-burst overhead modeled). The hardware has a pair of links toward each neighbour; the model keeps one per master pair and direction whichever way the path leaves, so a block whose non-local traffic leaves both ways is charged pessimistically. Only the requesting port's own block is modeled: contention on intermediate hops and several blocks converging into one destination block are not — that block's two links (~2 × 7.2 GB/s) roughly coincide with the target pseudo-channel's own ceiling, which the DRAM model binds |
| Per-PC bandwidth (the ini's tCCD_S with BL 4) | One sequential read stream into one PC: 13.16 GB/s on the model | S1 13.27 GB/s, S2 12.9–13.1 GB/s | Corroborated |
| Clock, refresh interval, page policy | tCK 1.111 ns, tREFI 3,510, open page | S4 | From the deployed IP's configuration |
| Register slices (`hbm_reg_slice_axi`) | 1 per direction | S4 (`REG_* = 1`); `rtl/cl/cl_gpu_soc/design/cl_gpu_soc.sv` instantiates it | From the deployed IP's configuration |
| Write response latency (`hbm_ip_write_resp_latency_axi`) | 43 AXI cycles after the burst's last accepted chunk | None published; set equal to the read-path controller overhead | **Assumption** — the weakest value in the model, pessimistic-leaning |
| Remaining DRAM timings (CL, CWL, tRCD, tRP, tRAS, tRFC, tRRD, tWTR, tFAW, tWR, tRTP) | JESD235 nominals | Validated only indirectly, through the read-latency calibration and the bandwidth match | tRCD / tRP kept at 13 although S1's 7-cycle steps imply ~14 tCK (the activation residual above) |
| Queue depths; the IP's write-data buffering | DRAMSim3 per-bank queues (8 commands, 32 transactions); two bursts of W data per port ahead of the DRAM queue | S3 gives the IP's 12-entry command queue and 64-entry reorder queue, a different structure | Unmeasured |
| The eight-high stack's two stack IDs per PC | One rank of 16 banks | S4 (`USER_STACK_8HI`) | Two ranks (rows halved) measured and not adopted: under the `chrorabgbaco` mapping the rank bit is address bit 28, so a footprint under 256 MB per PC uses one rank and pays only the second rank's refresh; the sequential stream fell to 12.91 GB/s and four row-conflicting streams to 9.90 from 11.64 GB/s; where the controller places the stack ID is not published |
| SM / AXI clock phase at reset | Edges aligned at time 0 | The CL harness's convention | Unmeasured; moves a crossing by 0..1 cycle |

**Still unmeasured:** the write response latency; contention on multi-hop
lateral paths and at a destination block several blocks converge on; how much
of S1's latency is its own engine; the controller's queue structure. **The
first instance-hour task** is therefore to run the HDK's `cl_mem_perf`
example (`hdk/cl/examples/cl_mem_perf`), whose kernel registers
`RD_LATENCY_REG` / `WR_LATENCY_REG` measure the read and the write-response
latency on the instance, at a local and a far port, and the two spec §5.4
litmus tests (byte-disjoint cross-SM writes to one line under ECC-off DM
masking; a write's BRESP meaning visibility from every other port).

## Simulation caveat: XSIM and the HBM model

The HDK pins its own HBM example test to VCS, on the grounds that XSIM does
not support HBM — a note dating from Vivado 2022.1. The 2.3.4 RC's simulation
makefiles **do** copy XSIM-specific HBM model configuration
(`verif/include/xsim_hbm/xpm_internal_config*`) into the simulation directory,
so the pin looks stale on this release, but XSIM-with-HBM on Vivado 2025.2 is
**unverified until a run says otherwise**. The shell-wiring smoke test is
written to degrade rather than depend on it: `+no_hbm_data` drops the one step
that needs a working memory model and keeps the control-plane and image-window
checks, which cover every piece of shell wiring except the HBM IP's own pin
hookup.

**The F2 setup in Verilator, without XSIM.** The vendor HBM model is not
needed to run our own RTL against HBM timing. The Verilated CL-core harness
(`rtl/harness/cl_core/`) runs `cl_core` — `soc_csr`, the load windows,
`soc_top` and the per-channel Avalon→AXI3 bridges with their real clock
crossings, at the 250 : 450 MHz ratio — at one or two SMs, and in its HBM
fabric mode puts the simulator's own fabric behind the bridges' AXI faces: the
CL package's register slice, the HBM IP's ports and switch (distance latency
and lateral links), the controller latencies and the DRAMSim3 pseudo-channels
of *Calibration basis*, one implementation shared with `hbm_f2`. That is
multi-SM + the real bridge/CDC + HBM timing in one harness, reached as
`gpu_sim --backend=rtl_cl --num-sms=<1|2> --memory-backend=hbm_f2
--hbm-slice-map=passthrough --hbm-ch-sel-lsb=12` or a flagship bench's
`--rtl-cl --memory-backend=hbm_f2 …`. What it is not: the deployment address
map — the harness elaboration is `SLICE_REMAP = 0`, `CH_SEL_LSB = 12`, so
every access below 512 MB lands on pseudo-channel 0 from every port and the
committed placement above is not exercised (at two SMs, SM 1's ports sit one
switch block from that channel and pay the switch's distance and lateral
links); the shell, the vendor IP's own logic and the two SLR crossings of the
6-SM floorplan are not in it; and the fabric is the calibrated model, not the
hardened controller.

## Roofline (SM count versus area, the port, and the decode bounds)

From the harvested per-SM numbers (84,827 LUT / 131 BRAM / 282 DSP; 256 INT8
MACs/cycle; one 256-bit memory port at one beat per cycle) at the shell's
250 MHz (a closed ~300 MHz recipe would scale every rate by 1.2):

| SMs | VU47P LUT % | Peak INT8 GOPS | Port ceiling (N × 32 B/cycle) | Batch-1 weight feed (N × 16 B/cycle) | Feed share of the 460 GB/s roof |
|---|---|---|---|---|---|
| 6 | 39 | 768 | 48 GB/s | 24 GB/s | 5 % |
| 8 | 52 | 1,024 | 64 GB/s | 32 GB/s | 7 % |
| 10 | 65 | 1,280 | 80 GB/s | 40 GB/s | 9 % |
| 12 | 78 | 1,536 | 96 GB/s | 48 GB/s | 10 % |

- **Area.** LUTs and BRAM co-bind at ~15.4× raw, and a geometry estimate
  (shell allowance, ~75 % routable ceiling) suggested 8–10 SMs. The routed
  answer is **6**: 8 SMs are capacity-bound at 96 % slice occupancy (see *The
  committed multi-SM mapping*), so the rows past 6 describe area the part
  does not deliver at this SM's packing density. The 960 unused URAMs —
  moving L1/TMEM storage onto URAM — are the cheapest relief on the BRAM axis.
- **The SM's memory face is one port at 32 B/cycle, 8 GB/s at 250 MHz**
  (spec §5.6, one beat per cycle; `rtl/core/lsu_pkg.sv` `AVL_DATA_W` = 256).
  That holds however many pseudo-channels the splitter fans the port out to:
  one pseudo-channel (~14.4 GB/s) already exceeds it, and the four of the
  SM's segment (~57.5 GB/s) buy locality and concurrency, never more than
  32 B/cycle into the SM. Aggregate HBM bandwidth is not a term in any bound
  below; the port, the array feed and the outstanding-read budget are.
- **Batch-1 decode (GEMV) is bound by `min(array feed, memory-level-parallelism
  supply)` per SM** (the argument is spec §9.3).
  - *Array feed:* 16 B of weights per cycle per SM, whatever the number of
    useful rows. Decode moves ~18.4 B/cycle through the port to sustain it —
    16 B of weights, ~2 B of activation re-staging, ~0.4 B of results — ~60 %
    of the face.
  - *Supply:* weights reach the scratchpad only through the copy engine, so
    the supply is at most `outstanding × 128 B / loaded round trip` (Little's
    law), with `outstanding` the engine's line buffers. The engine walks one
    descriptor at a time, so the measured supply sits below that bound and
    rises with descriptor length as well as buffer count. Measured on
    `hbm_f2` against the controller-latency knob (copy engine alone, B/cycle):

    | `hbm_ip_read_latency_axi` (450 MHz cycles) | 0 | **43 (default)** | 90 | 180 |
    |---|---|---|---|---|
    | loaded round trip (SM cycles), 8 / 16-row | 36 | 62 | 89 | 143 |
    | supply, 8 line buffers, 16-row descriptors | 17.7 | 12.5 | 9.4 | 6.3 |
    | supply, 16 line buffers, 64-row descriptors | 22.9 | 20.8 | 16.7 | 12.1 |
    | array feed reachable (≈ supply / 18.4, capped at 100 %), 8 / 16-row | 96 % | 68 % | 51 % | 34 % |
    | array feed reachable, 16 / 64-row | 100 % | 100 % | 91 % | 66 % |

    (`copy_bw_cc`'s kernel through `gpu_sim --memory-backend=hbm_f2`, one SM,
    8 warps, 1 MB in 128 B rows at a 128 B stride, 8,192 line reads.) The
    default 43 is the controller latency calibrated against published lone-read
    latencies of the same controller (*Calibration basis*); the column is
    still a calibration against another board, not an F2 measurement. At it
    the 8-buffer, 16-row-descriptor shape is supply-bound at about two thirds
    of the array feed, and the 16-buffer, 64-row shape is array-feed-bound
    with the default and within 10 % of it at 90.
  - The ceiling for a model reading W weight bytes per token is
    N · 16 B · f · min(1, supply / 18.4) / W tokens/s before kernel
    efficiency: at 6 SMs and 250 MHz with the feed covered, ~190 tok/s for
    GPT-2 124M and ~3.2 tok/s for Qwen3-8B (7.57 GB read per token).
    Single-stream decode scales linearly with SM count.
- **Batched decode is bound by the weight pass plus the KV feed, not by
  compute.** Batching reuses each weight tile across up to 16 streamed rows,
  so the weight pass costs the same at B = 16 as at B = 1. Attention does not
  amortize that way:
  - Distinct streams have distinct KV caches, so attention is block-diagonal
    per (KV head, stream). In the shipped tensor decode-attention arm the
    Kᵀ-mirror and V tiles are the `TMMA`'s weight operand
    (`kernel_cc/examples/attention_decode_kernel.c`, the score and context
    `TMMA`s), consumed at the same 16 B/cycle (spec §4.6.1, *Array feed
    cadence*). Only G of each tile's 16 rows are useful, G being the query
    heads per KV head: 1 for GPT-2, 2 at Qwen3-0.6B, 4 at 4B/8B.
  - A query-stationary orientation moves K to the activation stream at the
    same 16 B/cycle. The reserved reuse-resident-weights flag (spec §10) does
    not help either, because no two consecutive attention `TMMA`s share a
    weight tile.
  - The attention bound is therefore the KV bytes an SM holds over 16 B/cycle.
    It reproduces the recorded GPT-2 tensor-attention floor of 1,769,472
    cycles/step at B = 16, T = 96 exactly.
  - The KV stream is a copy-engine stream too, so the supply term above caps
    it the same way.
- **Per-token roofline for the Qwen3 ladder at the deployment shape** (6 SMs,
  250 MHz, 16 B/cycle/SM, the supply assumed to cover the feed). Per SM,
  `cycles ≈ [1.03 · W / 6 + crit · B · T · KV_tok] / 16 / η`.
  - 1.03 is the weight tiles' deal imbalance across 6 SMs.
  - `KV_tok` is the KV bytes per token per stream, L · 8 KV heads · 128 · 2:
    57,344 B at 0.6B and 73,728 B at 4B/8B.
  - `crit` is the critical SM's share of the attention units: 2 of 8 heads at
    B = 1, and 22 of 128 (KV head, stream) blocks at B = 16.
  - η = 0.65 (the measured GPT-2 decode kernel runs at ~0.69) applies to both
    terms.

  | Model | B | KV GB/step, T = 512 / 1K / 4K | weight Mcyc/SM (η = 1) | attention Mcyc on the critical SM (η = 1), T = 512 / 1K / 4K | tok/s, weights only | tok/s with attention, T = 512 / 1K / 4K |
  |---|---|---|---|---|---|---|
  | 0.6B | 1 | .029 / .059 / .235 | 6.4 | 0.46 / 0.92 / 3.67 | 25.4 | 23.7 / 22.2 / 16.1 |
  | 0.6B | 16 | .47 / .94 / 3.76 | 6.4 | 5.05 / 10.1 / 40.4 | 407 | 227 / 158 / 56 |
  | 4B | 1 | .038 / .075 / .302 | 43.2 | 0.59 / 1.18 / 4.72 | 3.8 | 3.7 / 3.7 / 3.4 |
  | 4B | 16 | .60 / 1.21 / 4.83 | 43.2 | 6.5 / 13.0 / 51.9 | 60.2 | 52 / 46 / 27 |
  | 8B | 1 | as 4B | 81.2 | 0.59 / 1.18 / 4.72 | 2.0 | 2.0 / 2.0 / 1.9 |
  | 8B | 16 | as 4B | 81.2 | 6.5 / 13.0 / 51.9 | 32.0 | 30 / 28 / 20 (T = 4K does not fit, below) |

  - **Crossover.** Attention equals the weight pass at B = 1 beyond
    T ≈ 7.1K / 37K / 70K (0.6B / 4B / 8B), and at B = 16 beyond
    T ≈ 650 / 3.4K / 6.4K. Batch-1 attention at 4B/8B stays ≤ 11 % of the
    step at 4K.
  - **B = 16 throughput falls with context.** That is the decode-throughput
    game on this machine: batching still multiplies throughput, but by
    ~10–15× over batch-1 at T = 512 in the table and only ~3.5–8× at 4K
    (0.6B and 4B).
  - **Capacity.** At 8B, B = 16, T = 4K the cache needs ~2.5 GB per SM with
    the Kᵀ mirror (~2.1 GB without) and 15.4 GB in total, which does not fit
    the 16 GB. The highest B = 16 context at 8B is ≈ 2.4K positions with the
    mirror and ~3.6K without. 4B at B = 16, T = 4K fits.
- **The wider-array lever is a variable-length `TMMA` activation run, shorter
  than 16 rows, plus a wider port, not DSPs alone.** A 32×32 array draws ~37 B/cycle of
  operands at decode, past the 32 B/cycle face, so more MACs per SM without a
  wider port buy nothing at batch 1. At batch 1 the array's time is its
  tile cadence — one weight tile per 16 cycles, set by the fixed 16-row
  activation stream even for one useful row (spec §10, *Variable tile
  height*); the weight tile itself commits into the array in one cycle
  (spec §4.6.1). The batch-1 lever therefore has three parts:
  - a `TMMA` whose activation stream is as short as its useful rows;
  - a staging fill that delivers the weight tile within that shorter
    period;
  - a port and an outstanding-read budget that can feed it.
  DSP count prices only the MAC side. The same lever raises the KV feed that
  bounds batched decode, because KV rides the same weight path.
- **These are peak ceilings.** The machine measures issue-bound at 0.66 IPC
  on prefill, so achieved numbers sit a utilization factor below them. The
  450 MHz CDC lets each pseudo-channel port run at its own rate, so the
  channels behind one SM never bind below the SM's face; it does not raise
  the face.
- **Non-local placement costs a further derate, and it is a number to
  measure on hardware.** Any access a port makes outside its own segment
  crosses the crossbar's lateral links and contends there; that applies to
  whatever fraction of a kernel's traffic host placement leaves non-local,
  and to `GBARRIER`-partitioned phases in which the owned region moves
  between epochs. The derate is not derivable from the data sheet — the
  lateral links' contention behaviour under our access pattern has to be
  measured on an F2 instance — so treat every number in this section as a
  local-placement ceiling until it is. A non-local access also lengthens the
  round trip, which lowers the supply term above.

Sources: AWS EC2 F2 instance page; AWS Shell Interface Specification (F2)
and the F2 HDK (`cl_dram_hbm_dma` example) on github.com/aws/aws-fpga;
AMD VU47P data sheet. Per-SM numbers: `resources/project_status.md` (Vivado
whole-SM fit + Fmax campaign).
