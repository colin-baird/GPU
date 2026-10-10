# AWS F2 Target — the VU47P, its HBM fabric, and the committed multi-SM mapping

The primary bring-up and deployment target for the multi-SM machine is an
AWS EC2 F2 instance (the DE-10 Nano is no longer a deployment target). This doc records what that silicon is, how its HBM reaches fabric
logic, the multi-SM topology committed against it, and what porting work it
implies — so the design decisions taken in the RTL tree (one external memory
port per SM, global reach with a default per-segment placement policy, no
soft interconnect) can be read against the platform that motivated them. Nothing here is a gate: the local fit
target for the multi-SM tree is the Vivado worker's xcku5p (see
`rtl/synth/vivado/README.md`), and Quartus on the Cyclone V A6 remains the
project's physical authority for the single-SM tree (`rtl/CLAUDE.md` rule 7).

## The silicon

- Every F2 size carries the **AMD Virtex UltraScale+ HBM VU47P**; instance
  sizes (f2.6xlarge / f2.12xlarge / f2.48xlarge) differ only in how many
  FPGAs you get (1 / 2 / 8). There is no monolithic-die option: the VU47P is
  an SSI package — **3 fabric SLRs** (~435K LUTs, ~672 BRAM36, ~3,008 DSPs
  each; 1,303,680 LUT / 2,016 BRAM36 / 960 URAM / 9,024 DSP total) plus
  **2× 8 GB HBM2e stacks** on the interposer.
- The parts AWS ships are **-2 speed grade** (F1/VU9P precedent; unconfirmed
  -3 stock exists). Our xcku5p-2 is the same 16 nm UltraScale+ fabric at the
  same grade, so the closed ~3.25 ns worst path (~308 MHz) is a statement
  about the fabric generation: expect **~275–295 MHz** after the shell's
  floorplan slice and SSI clocking cost, i.e. the shell's 250 MHz clock
  recipe closes with margin and a ~300 MHz recipe is seed-dependent.
- The single SM (~85K LUTs) is ~20% of one SLR — it never crosses an SLR. A
  multi-SM build is SLR-aware whether we like it or not: **~4 SMs per SLR**
  with a pblock apiece and pipelined AXI register slices on the memory paths
  down to SLR0 (latency the warp-switching SM hides architecturally).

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
  eight 4×4 switch blocks joined by lateral links. Any port can address all
  16 GB (global addressing), but full bandwidth is only reachable when each
  port stays (mostly) within its own segment's PCs — cross-segment traffic
  contends for the lateral links.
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
  drives ONE port unless the composition widens it (~14.4 GB/s ceiling — well
  above the DDR3-modeled demand the SM is tuned against), and the widening
  lives entirely outside the SM. `rtl/core/mem_port_splitter.sv` sits at
  `soc_top`'s per-SM port seam as a **1:C splitter**: it routes whole bursts
  by a pure address bit-field (`CH_SEL_LSB`, at the 512 MB PC-slice
  granularity on this target, so same-line traffic always shares a channel
  and a burst never straddles) and restores per-SM read-issue order at the SM
  face — chosen over reworking `lsu_mem_if`'s issue-order-dependent
  response-address recovery (`u_rd_issued`) inside a settled unit. The
  reorder mechanism is a **ticket queue of channel indices** pushed in
  read-acceptance order plus **per-channel line buffering sized to the SM's
  12-read outstanding ceiling**; per-channel returns are already in order, so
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
host-mapped window** onto the CL, not a descriptor-driven DMA target, and the
earlier "PCIe ~7 GB/s" framing in this document was wrong about what the host
side of the path is. In practice:

- **Staging into HBM is write-combined mapped CPU stores** through the BAR4
  window (`fpga_pci` / a WC mapping). That is fast enough for the ~124–186 MB
  weight image and for per-launch inputs, and it is what the HBM data window
  is sized against.
- **Reading results back is mapped reads, and mapped reads are slow per
  word** — each is a round-trip PCIe read, not a streamed burst. Per-token
  decode readback is small enough not to care; bulk extraction (prefill
  logits, a memory verification sweep) is the case where this bites, and the
  answer is a host-software one.
- The fabric-side ceiling of the data window is separately below either
  figure: the slow-side splitter takes a 512-bit beat every third cycle,
  ~5.3 GB/s at 250 MHz. Staging is host-paced and burst-length-bound, so this
  has not been the binding constraint; a skid on the splitter is the named
  lever if it ever is.

## Simulating it (the C++ perf sim's `hbm_f2` backend)

The memory path above is modeled in the performance simulator as
`--memory-backend=hbm_f2` (spec §5.6's *F2 HBM path in the simulator*;
`sim/src/timing/hbm_f2.cpp`): the per-SM splitter over one Avalon→AXI3
bridge model per channel — the RTL's crossing depths, RAW ring and slice map —
on one fabric every SM's channels share, with the CL package's register
slices, the HBM IP's ports and the 32 pseudo-channels as one DRAMSim3 engine
(`sim/configs/dram/HBM2E_F2_x64_pc.ini`, one 512 MB 64-bit BL-4 channel per
PC) at 450 / 900 MHz behind a 250 MHz SM clock. The default slice map is the
committed placement above (SM *s*'s private slices on PCs 4s+1..4s+3, slice
0 and the upper half shared on PC 24 and up), so
`gpu_sim ... --num-sms=6 --memory-backend=hbm_f2` measures the deployment
shape's memory behaviour, per-PC traffic included, ahead of any F2 hour. The two
numbers only an instance can supply — the controller's own read latency
beyond the DRAM model's and the crossbar's lateral-link cost — are knobs
that default to zero (`hbm_ip_read_latency_axi`,
`hbm_xbar_nonlocal_penalty_axi`; `UNTESTED.md` lists what to calibrate).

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

## Roofline (SM count versus area, and the weight feed)

From the harvested per-SM numbers (84,827 LUT / 131 BRAM / 282 DSP; 256 INT8
MACs/cycle) at 250/300 MHz:

| SMs | VU47P LUT % | Peak INT8 GOPS @300 | Batch-1 decode weight feed @300 | Share of the 460 GB/s roof |
|---|---|---|---|---|
| 6 | 39 | 922 | 28.8 GB/s (~58 GOPS) | 6 % |
| 8 | 52 | 1,229 | 38.4 GB/s (~77 GOPS) | 8 % |
| 10 | 65 | 1,536 | 48.0 GB/s (~96 GOPS) | 10 % |
| 12 | 78 | 1,843 | 57.6 GB/s (~115 GOPS) | 13 % |

- LUTs and BRAM co-bind at ~15.4× raw; after a shell allowance and a ~75%
  routable ceiling the minimum-effort answer is **8–10 SMs** (12 with
  floorplanning; the 960 unused URAMs — moving L1/TMEM storage onto URAM —
  are the cheapest relief on the BRAM axis).
- **Batch-1 decode (GEMV) is bound by the tensor array's weight feed, not by
  HBM, at every fittable SM count**: 16 B of weights per cycle per SM, 4.8 GB/s
  at 300 MHz against the ~57.5 GB/s its four pseudo-channels supply (the
  argument is spec §9.3). Single-stream decode scales linearly with SM count
  and never reaches the HBM roof. Its ceiling for a model of W weight bytes is
  N · 16 B · f / W tokens/s before kernel efficiency: at the deployment shape's
  6 SMs and 300 MHz, ~230 tok/s for GPT-2 124M and ~3.6 tok/s for an INT8 8B
  model.
- **Batched ×16 decode and prefill are compute-bound at every fittable
  count.** Batching reuses each weight tile across up to 16 streamed rows,
  which is 16× the work at the same weight traffic, so B=16 aggregate
  throughput approaches 16× batch-1. Batching remains the whole
  decode-throughput game, as the block-diagonal attention work established on
  the sim.
- **HBM bandwidth beyond the weight feed is headroom.** It serves KV-cache
  and activation traffic and the non-local derate below. It is also what a
  wider array (32×32: 4× the MACs, 2× the weight bytes per cycle) or a second
  array per SM would draw on. That is the hardware lever for batch-1 decode on
  this platform, and DSP count prices it.
- These are peak ceilings; the machine measures issue-bound at 0.66 IPC on
  prefill, so achieved numbers sit a utilization factor below them, and a
  simple single-port-per-SM design sustains a fraction of a PC group's
  bandwidth (the ~0.55× no-CDC derate is what the port-widening step and the
  450 MHz CDC exist to recover).
- **Non-local placement costs a further derate, and it is a number to
  measure on hardware.** Any access a port makes outside its own segment
  crosses the crossbar's lateral links and contends there; that applies to
  whatever fraction of a kernel's traffic host placement leaves non-local,
  and to `GBARRIER`-partitioned phases in which the owned region moves
  between epochs. The derate is not derivable from the data sheet — the
  lateral links' contention behaviour under our access pattern has to be
  measured on an F2 instance — so treat every number in this table as a
  local-placement ceiling until it is.

Sources: AWS EC2 F2 instance page; AWS Shell Interface Specification (F2)
and the F2 HDK (`cl_dram_hbm_dma` example) on github.com/aws/aws-fpga;
AMD VU47P data sheet. Per-SM numbers: `resources/project_status.md` (Vivado
whole-SM fit + Fmax campaign).
