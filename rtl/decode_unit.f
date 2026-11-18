# decode_unit (the spec 4.2 decode stage: the instruction-word decode map, the
# pending-entry slot and the fetch backpressure bit) - canonical file list
# (packages first, then prim -> common -> core). No prim and no common member:
# the unit is combinational decode plus one pending register, so it carries
# 0 M10K / 0 MLAB / 0 DSP. dispatch_pkg holds the unit-local `op` encodings the
# map produces and issue_pkg the ib_entry_t it fills, so both ride along - the
# instr_buffer.f precedent.
# rv_pkg holds the opcodes and immediates this unit shares with fetch_unit.
core/dispatch_pkg.sv
core/issue_pkg.sv
core/rv_pkg.sv
core/decode_unit.sv
