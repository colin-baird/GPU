# Fit-assertion probes (tier 2, remote Quartus worker)

Standalone Quartus fit/STA jobs pinning the physical cost of RTL units on
the target device (Cyclone V SE `5CSEBA6U23I7`, 150 MHz SDC), run on the
remote worker per
[/resources/quartus_synthesis_worker.md](/resources/quartus_synthesis_worker.md).
These are NOT CTests — the worker is a laptop VM with no availability
guarantee. A submitted-but-unharvested (or unsubmittable) job gets a
`SYNTH-PENDING` entry in `/UNTESTED.md`.

## Probes

| Probe | Top | Job dir | Assertion | Question |
|-------|-----|---------|-----------|----------|
| P1 | `synth_probe_mult_pack` N=3 | `rtl-mult-pack-n3` | `expected_n3.json`: DSP == 1 | does the fitter pack 3 independent signed 8x8 mults per variable-precision DSP block (the fpga_resource_budget.md assumption)? DSP==2 means 18x18-half packing only; DSP==3 means none. |
| P2 | N=48 | `rtl-mult-pack-n48` | `expected_n48.json`: DSP == 16 | packing holds at scale, no fabric spill |
| P3 | N=256 | `rtl-mult-pack-n256` | `expected_n256.json`: DSP == 86 | the full array's multiplier population |
| P4 | `tensor_array` | `rtl-tensor-array` | `tensor_array/expected.json`: DSP <= 112 (expect 86), M10K == 0, setup slack >= 0 | in-context DSP count, the ALM truth for the 256 fabric adders + ~20K FF, Fmax at 150 MHz |

## Flow

```
./submit_mult_pack.sh 3        # or 48 / 256; async, returns immediately
./submit_tensor_array.sh
ssh quartus-vm 'tail -2 builds/rtl-mult-pack-n3/run.log'   # poll
./harvest.sh rtl-mult-pack-n3 mult_pack_n3 mult_pack/expected_n3.json
```

`harvest.sh` copies the reports into `results/<job>/` (gitignored), deletes
the remote `db/`, and runs `common/parse_fit.py` against the expected file
(exit nonzero = assertion violated). Harvested numbers replace the
geometry estimates in `/resources/fpga_resource_budget.md`
(estimate -> fit-confirmed) in the same change that records them.

Escalation: a P1/P2 result of 2-per-block means the 256-MAC array needs
128 DSP blocks on a 112-block device — a user decision (explicit 3-pack
IP wrapper, or fabric spill), not something to absorb silently.
