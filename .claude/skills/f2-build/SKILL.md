---
name: f2-build
description: Run the AWS F2 custom-logic package (rtl/cl/cl_gpu_soc, the multi-SM VU47P build) through the AWS HDK flow on the paid EC2 F2 build host — start the host, stage the tree, pick the SM count and SLR floorplan, launch the multi-hour BuildAll detached, monitor, harvest timing/SLR reports into results/<round>, record the verdict, and stop the host. Invoke when the user asks for an F2 / VU47P / HDK / cl_gpu_soc build, a multi-SM SLR fit round, or a routed-checkpoint analysis on the build host. Not for the local Vivado worker (xcku5p) — that is the vivado-fit skill.
---

# F2 HDK build on the AWS build host

The VU47P peer of the `vivado-fit` skill. The package is `rtl/cl/cl_gpu_soc/`
(an HDK `CL_DIR`); its README is the authority for the build recipe, the
floorplan files and the SM-count switch. Platform background is
[`resources/aws_f2_target.md`](../../../resources/aws_f2_target.md).

## Know this before you start

- **The final word on the deployed shape, but no change waits on it.** The
  per-change physical gate is the Vivado worker's xcku5p (`rtl/CLAUDE.md`
  rule 7; the `vivado-fit` skill). An F2 round answers what the stand-in part
  cannot: placement, SLR crossings, slice occupancy and Fmax for the
  deployment shape on the VU47P. It runs when the user asks.
- **The host costs money while it runs** (m6i.4xlarge, about $0.77/h). Start
  it only when the user's task needs a build or a checkpoint analysis, and
  **stop it before the session ends** — after the harvest, after a failure,
  and before handing back to the user. A forgotten host is the expensive
  failure mode of this skill.
- **A round is 2–8 hours** (2-SM about 2 h; 6-SM routed in 7 h 35 min alone,
  about 5–6 h each with two sharing the host). Never block a session on one.
- **The deployment shape is 6 SMs, two per SLR.** 8 SMs are capacity-bound on
  the part (the 8-SM floorplan is kept only as the record of the shape that
  does not route — do not re-run it as-is).

## 0. Local gate first

Before staging anything, the package's tier-1 check must be green:

```sh
rtl/cl/cl_gpu_soc/verif/lint.sh                  # 8-SM elaboration
rtl/cl/cl_gpu_soc/verif/lint.sh -DCL_NUM_SMS=6   # the shape you are building
rtl/cl/cl_gpu_soc/build/scripts/gen_encrypt_tcl.py --check   # source lists fresh
```

The lint reads the HDK clone at `AWS_FPGA_REPO_DIR` (default
`/home/dev/aws-fpga`, same release as the host's — 2.3.4). Commit (or at
least record the SHA of) the tree you are about to build; every round is
named by the commit it measured.

## 1. Credentials, start, connect

- **The build host is archived, not stopped.** Instance `i-07b3022840404e7c2`
  was terminated on 2026-11-01 while the project is paused; its two disks live
  on as EBS snapshots in the archive tier (tag `Archive=f2-build-vm-2026-11-01`):
  `snap-08e8f791762a1b071` (the 200 GB root: Vivado 2025.2, `~/aws-fpga` HDK
  2.3.4, `~/gpu`, every round's build output) and `snap-062714faec8442129` (the
  AMI's 10 GB `/dev/sdb`). Rebuild the host before anything below, with the
  user's go-ahead — a restore is billed and takes 24–72 h:
  1. `aws ec2 restore-snapshot-tier --snapshot-id <id> --permanent-restore` for
     each, then wait until `describe-snapshots` reports `StorageTier=standard`.
  2. Launch an m6i.4xlarge from the FPGA Developer AMI `ami-0ade775ce1137d8d3`
     (key `f2-build`, security group `sg-0b621175e142527b7`), stop it, create
     gp3 volumes from the two snapshots in its availability zone, swap them in
     at `/dev/sda1` and `/dev/sdb`, start it, and delete the AMI's stock
     volumes. Booting an instance launched from the AMI keeps the AMI's
     product code, which the preinstalled Vivado licence relies on.
  3. Put the new instance id in the `f2-build-vm` alias in `~/.ssh/config`
     and in this section; delete the archived snapshots once the host is
     confirmed good.
  *This restore sequence has not been run yet — confirm it and fold the exact
  commands in here.*
- Region `us-east-1`, user `rocky`.
- AWS auth is SSO with ~8 h credentials. If any `aws` call fails on auth, the
  user must run `! aws sso login --use-device-code --no-browser` — you cannot
  complete the device flow yourself.
- Start: `aws ec2 start-instances --instance-ids <id>`, then
  `aws ec2 wait instance-running --instance-ids <id>`.
- Connect: `ssh f2-build-vm`. This network blocks outbound port 22, so the
  alias in `~/.ssh/config` tunnels through an EC2 Instance Connect Endpoint
  (`ProxyCommand aws ec2-instance-connect open-tunnel --instance-id …`). It is
  keyed by instance id, so it survives stop/start; it also needs live SSO
  credentials.

## 2. Stage the tree

The host mirrors the repository's `rtl/` at `~/gpu/rtl`
(`CL_DIR=~/gpu/rtl/cl/cl_gpu_soc`). Rsync the local `rtl/` over it (through
the `f2-build-vm` alias). For a second variant in parallel, a disposable copy
at `~/gpu/rtl-b` has been the convention. *The exact rsync flags were ad hoc
in prior rounds and are not checked in — exclude `results/` and build output.*

## 3. Choose the variant

- **SM count:** the `CL_NUM_SMS` environment variable (1..8; unset = 8). No
  source edit.
- **Floorplan:** the flow reads `build/constraints/small_shell_cl_pnr_user.xdc`
  at implementation; it carries only the CDC clock groups. Copy a floorplan
  over it **on the host copy** for the build, and restore the empty file after:
  `_6sm.xdc` (with `CL_NUM_SMS=6`), `_2sm_slr2.xdc` / `_2sm_slr2_compact.xdc`
  (with `CL_NUM_SMS=2`). Each floorplan names its SMs' cells, so it belongs
  with exactly one SM count.
- **XDC rules learned the hard way:** `read_xdc` rejects an `if` block with a
  critical warning and skips it, so every constraint must be straight-line;
  clock groups live in the pnr file, not the synthesis timing file; never nest
  a clock-region pblock under another (re-snapping drops the SLICE type →
  DRC HDPR-18) — parent each rectangle directly to `pblock_CL`.
- **Directives:** `aws_build_dcp_from_cl.py` takes `--place`, `--phy_opt`,
  `--route` (not `--place_direct`). The HDK defaults
  (SSI_SpreadLogic_high / AggressiveExplore / AggressiveExplore) are the
  baseline; `--place ExtraTimingOpt` is a measured negative. A setup
  over-constraint (`set_clock_uncertainty -setup 0.400 [get_clocks
  clk_main_a0]` appended to the variant's pnr file) is a measured positive —
  read its WNS like-for-like (reported WNS + the added uncertainty).
- Change one thing per variant, so each round isolates a lever.

## 4. Launch detached

The recipe (README § Building on the build host), on the host:

```sh
source <Vivado 2025.2 settings64.sh under /opt/Xilinx/2025.2>   # not on the default PATH; exact path unverified
cd ~/aws-fpga && source hdk_setup.sh           # must run from the HDK root
export CL_DIR=~/gpu/rtl/cl/cl_gpu_soc CL_NUM_SMS=6
cd $CL_DIR/build/scripts
./aws_build_dcp_from_cl.py --cl cl_gpu_soc --mode small_shell --flow BuildAll
```

Wrap it in a host-side script and launch with
`setsid -f nohup <script> > ~/gpu/<round>.log 2>&1 < /dev/null` — a plain
`nohup … &` inside an ssh that exits is killed with the session. *The host
carries such a wrapper (`~/gpu/run_cl_build_6sm.sh`) that is not checked in;
read it on the host before reusing it.*
Before returning, grep the log for `Build starts` and note the build tag
(`YYYY_MM_DD-HHMMSS`). Two variants can share the host (round 3 peaked about
25 GB each of 61 GB); stagger their `hdk_setup.sh` runs.

## 5. Monitor

`ssh f2-build-vm 'tail -3 ~/gpu/<round>.log'`; the Vivado log is
`$CL_DIR/build/scripts/<tag>.vivado.log` and the per-stage timing reports land
in `$CL_DIR/build/reports/cl_gpu_soc.<tag>.post_{opt,place,phy_opt,route}_timing.rpt`
as each stage finishes. The post-place report is an early read; the route is
the verdict. Use a Monitor or a long fallback wakeup, not short polling.

## 6. Harvest

Copy into `rtl/cl/cl_gpu_soc/results/<round>/` (gitignored): the four
`post_*_timing.rpt`, the Vivado log, the round log, and the pnr file the
variant ran with. Archive the same set plus the checkpoints on the host
(`~/gpu/<round>-artifacts`). For a census beyond the stage reports, open the
routed checkpoint in Vivado Tcl on the host and write `report_timing_summary`,
`report_utilization -slr` and a worst-400 path report (prior rounds kept these
under `results/<round>/census/`; *the census Tcl was ad hoc and is not checked
in*). A mis-constrained round can be re-read from its checkpoint, but its
route cannot be salvaged — re-run it.

## 7. Read and record

- Headline: WNS / TNS / hold and failing-endpoint count at the 250 MHz shell
  clock (`clk_main_a0`) and the 450 MHz HBM clock (`clk_out1_cl_hbm_mmcm`).
- Census, not headline: which families own the worst 400 (SM-internal vs.
  seam vs. control plane), route share, SLL count and direct SLR2↔SLR0 nets.
  For a router failure, the overlap count and where the overlap nodes sit.
- Grep the placed netlist for `_srl` cells on any reset-less crossing rank —
  an SRL collapses a one-rank-per-boundary crossing into one cell.
- Record: a verdict-register row in `resources/project_status.md` (measured
  positive / negative, with the tag and commit), and the fit-status line of
  the F2 package entry in `UNTESTED.md`. Commit message says what was measured,
  not a round codename.

## 8. Stop the host

Restore the host copy's `small_shell_cl_pnr_user.xdc`, confirm no Vivado is
still running (`ssh f2-build-vm 'pgrep -af vivado'`), then
`aws ec2 stop-instances --instance-ids <id>`. If a build is
still running and the session must end, tell the user the host is running and
what it is costing; do not leave that implicit.

## Do not

- Run the 8-SM floorplan as-is, or upgrade the HDK release without the user.
- Submit an AFI (`create-fpga-image`) unless asked — the account's permission
  classifier blocks it, so the user runs it via `!`; the host has no IAM role.
- Kill a build with `pkill -f <name>` — match by pid.
- Escalate rather than loop: two failed launches, or an ambiguous failure,
  goes to the user with the log.
