    .option norvc

    # s15_csr_sm_identity: all five sec 6.4 identity CSRs, including the two
    # SM-identity straps (0xC03 sm_id, 0xC04 num_sms), on a single SM.
    #
    # On a single-SM machine sm_id reads 0 and num_sms reads 1 -- the strap
    # tie-off values -- so both planes are stored with a nonzero bias: a
    # machine that never wrote the plane (or decoded 0xC03/0xC04 as illegal
    # and panicked) cannot match a backend that did. The three original
    # identity CSRs ride along so one region covers the whole set.
    #
    # ARG0 (x1) = output base. Per warp w, a 0x280-byte block at base +
    # w*0x280 holding five 32-lane planes:
    #   +0x000  num_warps per lane
    #   +0x080  warp_id   per lane
    #   +0x100  lane_id   per lane
    #   +0x180  sm_id   + 0x51D00000 per lane
    #   +0x200  num_sms + 0x51E00000 per lane
    # At the two warps this entry launches the region is base .. base+0x500.

    .section .text
    .globl _start

_start:
    csrr x10, 0xC00             # warp_id
    csrr x11, 0xC01             # lane_id
    csrr x12, 0xC02             # num_warps (the launched count)
    csrr x13, 0xC03             # sm_id (strap)
    csrr x14, 0xC04             # num_sms (strap)

    slli x20, x10, 9            # warp * 0x200
    slli x21, x10, 7            # warp * 0x080
    add  x20, x20, x21          # warp * 0x280
    add  x20, x1, x20           # this warp's block

    slli x22, x11, 2            # lane * 4
    add  x20, x20, x22          # this lane's slot in the block

    sw   x12, 0(x20)            # num_warps plane
    sw   x10, 128(x20)          # warp_id plane
    sw   x11, 256(x20)          # lane_id plane

    li   x24, 0x51D00000        # sm_id bias (plane nonzero at sm_id 0)
    add  x25, x13, x24
    sw   x25, 384(x20)          # sm_id plane

    li   x24, 0x51E00000        # num_sms bias
    add  x25, x14, x24
    sw   x25, 512(x20)          # num_sms plane

    ecall
