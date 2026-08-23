    .option norvc

    # s3_load_store: a store/load round trip through external memory with a
    # lane rotation between the two. Every lane seeds its own slot, then reads
    # its RIGHT neighbour's slot -- so the load's coalescing pattern is a
    # rotated (not identity) permutation of the store's, and the fold catches a
    # load that returned its own lane's value or a stale line.
    #
    # ARG0 (x1) = seed region base (128 B: 32 lanes x 4 B)
    # ARG1 (x2) = output base      (128 B)
    #
    #   seed[lane] = 0x12340000 + lane
    #   out[lane]  = seed[lane] + seed[(lane + 1) & 31]
    #
    # Both regions are dumped: the seed region proves the store landed, the
    # output region proves the load read the neighbour it was asked for.

    .section .text
    .globl _start

_start:
    csrr x10, 0xC01             # lane_id
    slli x11, x10, 2            # lane*4

    add  x12, x1, x11           # &seed[lane]
    lui  x13, 0x12340
    add  x13, x13, x10          # 0x12340000 + lane
    sw   x13, 0(x12)

    addi x14, x10, 1
    andi x14, x14, 31           # (lane + 1) & 31
    slli x14, x14, 2
    add  x14, x1, x14           # &seed[(lane+1)&31]
    lw   x15, 0(x14)

    add  x16, x13, x15          # fold both halves of the round trip
    add  x17, x2, x11
    sw   x16, 0(x17)

    ecall
