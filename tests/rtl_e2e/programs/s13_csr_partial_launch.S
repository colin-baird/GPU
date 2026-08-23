    .option norvc

    # s13_csr_partial_launch: the three sec 6.4 identity CSRs read under a
    # PARTIAL launch -- two warps on an eight-warp SM.
    #
    # num_warps (0xC02) is the LAUNCHED count, not the elaborated geometry, so
    # a machine that answered with its own warp-count parameter writes 8 where
    # this program's dumped region must hold 2. warp_id and lane_id ride along
    # so one region covers the whole identity set, and every lane of every
    # launched warp writes all three -- an implementation that broadcast one
    # lane's or one warp's answer is visible in the dump.
    #
    # ARG0 (x1) = output base. Per warp w, a 0x180-byte block at base +
    # w*0x180 holding three 32-lane planes:
    #   +0x000  num_warps per lane
    #   +0x080  warp_id   per lane
    #   +0x100  lane_id   per lane
    # At the two warps this entry launches the region is base .. base+0x300.

    .section .text
    .globl _start

_start:
    csrr x10, 0xC00             # warp_id
    csrr x11, 0xC01             # lane_id
    csrr x12, 0xC02             # num_warps (the launched count)

    slli x20, x10, 8            # warp * 0x100
    slli x21, x10, 7            # warp * 0x080
    add  x20, x20, x21          # warp * 0x180
    add  x20, x1, x20           # this warp's block

    slli x22, x11, 2            # lane * 4
    add  x20, x20, x22          # this lane's slot in the block

    sw   x12, 0(x20)            # num_warps plane
    sw   x10, 128(x20)          # warp_id plane
    sw   x11, 256(x20)          # lane_id plane

    ecall
