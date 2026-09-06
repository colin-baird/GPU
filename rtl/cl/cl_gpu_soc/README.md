# `cl_gpu_soc` — the AWS F2 custom-logic package

This directory is shaped exactly as an AWS HDK **CL_DIR** (`design/`,
`build/scripts`, `build/constraints`, `verif/`) so the stock flow consumes it
unmodified. It wraps `rtl/core/cl_core.sv` in the F2 shell interfaces and the
HBM IP, and it is the one place where the vendor **shell/HBM IP wiring**
lives (device primitives elsewhere in the tree go through `rtl/prim/`
wrappers per `rtl/CLAUDE.md` rule 2; that rule's discipline stops at this
directory's edge, which is why the wrapper is here and not in `rtl/core/`).

Platform background: [`resources/aws_f2_target.md`](../../../resources/aws_f2_target.md).
Per-file map: [`resources/rtl_arch.md`](../../../resources/rtl_arch.md).

## Layout

```
design/       cl_gpu_soc.sv (the shell boundary), cl_gpu_hbm_wrapper.sv
              (the HBM IP), the defines, and the PCIe ID straps
build/scripts/    the stock AWS build scripts + our synthesis and source-list scripts
build/constraints/ timing and floorplan XDC
verif/scripts/    XSIM makefiles and the generated compile list
verif/tests/      the shell-wiring smoke test
verif/stubs/      blackbox stubs for the Xilinx IP, and the local lint gate
```

## Why the HBM wrapper is ours

The HDK ships a generic 32-port `hdk/common/lib/hbm_wrapper.sv`, and it does
not match the IP it ships beside. The shared `cl_hbm_mmcm.xci` the HDK
generates is a **one-output MMCM taking 100 MHz in and producing 450 MHz**
(`PRIM_IN_FREQ = 100`, `NUM_OUT_CLKS = 1`, `CLKOUT2_USED = false`); the
generic wrapper drives that IP from the 250 MHz shell clock and reads a
second output off it for the APB domain. Neither pin exists on the generated
netlist. The HDK's per-example private wrappers use the clocking that *does*
match — the shell's own 100 MHz `clk_hbm_ref` as reference and APB clock,
the MMCM's single output as the 450 MHz AXI clock — but they are 1-port.

`design/cl_gpu_hbm_wrapper.sv` is the combination: the generic wrapper's
32-port body and 1:1 index mapping, the example's clocking and reset ladder,
and the example's monitor-APB export so the shell keeps HBM thermal and
health visibility. Its header records the provenance of each part.

Two consequences reach the rest of the package: `clk_hbm_ref` is wired in
(it is not unused), and the generated 450 MHz clock's **master is
`clk_hbm_ref`**, on the MMCM primitive's `CLKOUT0` pin — the clocking
wizard's `clk_out1`. Constraining `CLKOUT1` would match nothing and leave the
fast domain unclocked.

## The local gate

`verif/lint.sh` is the tier-1 check for this package: Verilator `--lint-only
-Wall` over both design files, the real `rtl/cl_core.f` sources, the real HDK
library sources they instantiate, and blackbox stubs for the Xilinx IP that
only Vivado has. `-Wall` applies to our files; HDK and stub paths are waived
by path in `verif/stubs/hdk_waivers.vlt`, and `cl_gpu_hbm_wrapper.sv` — whose
body is transcribed HDK code — is waived there by **named rule** rather than
by file, so a warning class the HDK sources do not already produce still
fails the gate.

```sh
verif/lint.sh                  # the 8-SM deployment elaboration
verif/lint.sh -DCL_NUM_SMS=1   # the 1-SM simulation elaboration
```

It reads the HDK clone from `AWS_FPGA_REPO_DIR` (default `/home/dev/aws-fpga`),
which must be at the same release as the build host's. `rtl/CMakeLists.txt`
registers it as CTests (`rtl_lint_cl_gpu_soc_sms8`/`_sms1`, plus the
`gen_encrypt_tcl.py --check` freshness test) **only where such a clone
exists** — on a machine without one, this script run by hand is the gate.

The stubs are lint scaffolding, never synthesized and never simulated on the
build host — XSIM resolves the real IP from the generated `cl_ip` project. A
stub's port list is transcribed from the HDK's own instantiation of that IP,
so an HDK bump that changes an IP configuration shows up here as a port
mismatch rather than as a surprise during a build.

## Regenerating the source lists

`rtl/cl_core.f` is the single canonical list of the core's sources. Both
places the vendor flow needs one — `build/scripts/encrypt.tcl` (the build's
source-copy list) and `verif/scripts/top.xsim.f` (the simulation compile
list) — are **generated** from it:

```sh
build/scripts/gen_encrypt_tcl.py            # rewrite both
build/scripts/gen_encrypt_tcl.py --check    # fail if either is stale
```

Re-run and commit the output after any change to `rtl/cl_core.f` or to this
CL's `design/` directory. The HDK's own file-list generator only globs
`$CL_DIR/design`, which would drop the whole core, so `verif/scripts/Makefile`
exports `DONT_GENERATE_FILE_LIST=1`.

## Building on the build host

The tree is rsynced to the build host, where the repository's `rtl/` sits at
`~/gpu/rtl`; `encrypt.tcl` names our sources relative to `$CL_DIR`
(`$CL_DIR/../..` is `rtl/`), so no path in this package assumes a checkout
location beyond that shape.

```sh
source ~/aws-fpga/hdk_setup.sh
export CL_DIR=~/gpu/rtl/cl/cl_gpu_soc
cd $CL_DIR/build/scripts
./aws_build_dcp_from_cl.py --cl cl_gpu_soc --mode small_shell --flow BuildAll
```

`small_shell` is the only supported mode. The CL directory's basename, the
`--cl` argument and `` `CL_NAME `` must all agree.

### Floorplan

`build/constraints/small_shell_cl_pnr_user.xdc` is the file the flow reads at
implementation and it carries **no floorplan** — only the CDC clock groups,
which must live here rather than in the synthesis-stage timing file (see its
header: at out-of-context synthesis the MMCM is a black box, the guarded
lookups no-op, and a routed checkpoint without the groups times every
async-FIFO crossing synchronously and lets ~120K impossible cross-domain
paths distort place-and-route). The floorplans are
`small_shell_cl_pnr_user_6sm.xdc` (2 / 2 / 2 SMs per SLR, the shape the
device supports — see below) and `small_shell_cl_pnr_user_8sm.xdc` (2 / 3 / 3,
kept as the record of the shape that does not route); both carry the same
clock-group block. Copy the one you want over the no-floorplan file for that
build and restore it afterwards. The 6-SM file pins every SM's `mem_port_splitter`, the far end of its
`mem_port_link` (`u_link/u_far`), the far ends of its control-plane pipes
(`u_ctl_in_far` / `u_ctl_out_far`), its four bridges and the grid-barrier
node into SLR0 beside the HBM and the CSR, and leaves every pipe's free ranks
unconstrained, so every wire that crosses a die boundary is flop-to-flop and
the placer can spread the ranks one per boundary. The two host descents from
the shell (dma_pcis through two `axi_register_slice` stages, ocl through two
`axi_register_slice_light` stages) are pinned one slice per side of the
SLR1/SLR0 boundary, the shell's masters being SLR1 logic. Two further files
serve the 2-SM placement experiment (`CL_NUM_SMS=2`): `small_shell_cl_pnr_user_2sm_slr2.xdc`
forces both SMs into SLR2 with the whole seam and control plane in SLR0 and
constrains nothing inside the die; `small_shell_cl_pnr_user_2sm_slr2_compact.xdc`
adds a half-die rectangle per SM under the SLR2 pblock.

**Why six.** The 8-SM shape is capacity-bound on the VU47P, not
crossing-bound: the checkpoint analysis of 2026-09-03 (the verdict register
in `resources/project_status.md`) found the CL's usable fabric 96 % slice-
occupied at 55–62 % nominal LUT utilization — the SM netlist packs at
5.1–6.4 LUTs per used slice — with the router failing inside one SM's
copy/SMEM/tensor hub at 100 % local occupancy. Any 8-SM assignment needs a
3-SM die; two SMs per die is what the fabric supports.

### SM count

`design/cl_gpu_soc_defines.vh` defaults `CL_NUM_SMS` to 8 (all 32 HBM
pseudo-channel ports consumed, four per SM). To build a smaller elaboration,
set the environment variable — **no source edit**:

```sh
export CL_NUM_SMS=2        # the plumbing-proof shape
./aws_build_dcp_from_cl.py --cl cl_gpu_soc --mode small_shell --flow BuildAll
```

`synth_cl_gpu_soc.tcl` reads it, validates it against 1..8 (32 HBM ports over
four channels per SM) and passes `-verilog_define CL_NUM_SMS=<n>`, which wins
over the ifndef-guarded default. Unset it for the 8-SM build. Simulation runs
at 1, set in the generated `verif/scripts/top.xsim.f`.

Note each floorplan names its SMs' cells explicitly, so the 6-SM file
belongs with `CL_NUM_SMS=6` and the 8-SM file with it unset; any other
elaboration wants the empty pnr file.

## Simulation

```sh
source ~/aws-fpga/hdk_setup.sh
export CL_DIR=~/gpu/rtl/cl/cl_gpu_soc
cd $CL_DIR/verif/scripts
make test_gpu_smoke
```

The first run pays a one-time `compile_simlib`. Pass `+no_hbm_data` to the
simulator to drop the step that needs a working HBM model and keep the CSR and
image-window checks; the HDK does ship XSIM HBM model configuration with this
release, so the full test is the thing to try first.

## What is deliberately absent

- **No SmartConnect, no width or clock converters, no DDR interconnect.**
  Every face this wrapper joins already matches in width and domain.
- **No debug bridge, ILA or VIO.** `` `DISABLE_VJTAG_DEBUG `` is set and the
  shell's JTAG pins are tied off.
- **No use of the HDK's generic `hbm_wrapper.sv`.** See *Why the HBM wrapper
  is ours* above; the monitor APB it drops is exported here instead.
- **No HBM APB master.** The monitor bus is a read-only tap the IP drives
  out to the shell; nothing in this CL issues an APB transaction, and the
  wrapper keeps the IP's APB *slave* ports quiescent. The two monitor pins
  the IP has no tap for (`pprot`, `pstrb`) are driven to their inactive
  values in the wrapper rather than left dark.
- **No pcim, sda, irq or PCIe EP/RP use.** All tied off per the HDK's
  `CL_TEMPLATE`; the control plane is polled, not interrupt-driven.
