// lsu_pkg — global-memory-path constants: cache-line geometry, the transport's read-id space,
// the write-queue depth, the resident-warp count, the AGEN meta record and the Avalon attach shape.
//
// Spec: §5.3, §5.3.2, §5.3.4, §5.2.1, §5.6, §5.6.1.
// No sim counterpart as a file. Each constant that restates a SimConfig field names it below;
// a change to either side is a change to both.
//
// References are package-qualified (lsu_pkg::LINE_BYTES): no import statement survives the
// yosys default frontend (rtl_coding_standard.md § Imports).
//
// UNUSEDPARAM waiver: the package serves several tops, and each top's lint flags the constants
// that top does not use.
/* verilator lint_off UNUSEDPARAM */
package lsu_pkg;

    // Cache-line geometry (§5.3). Architecturally fixed: SimConfig's validate() rejects any
    // cache_line_size_bytes other than 128, and every transport payload is one whole line.
    localparam int unsigned LINE_BYTES = 128;
    localparam int unsigned LINE_W     = LINE_BYTES * 8;   // 1024

    // Byte address width on the external-memory port (§5.6). A line transaction's address is
    // 128-byte aligned; its low $clog2(LINE_BYTES) bits are zero by contract.
    localparam int unsigned ADDR_W = 32;

    // ---- Transport read-id space (§5.3.4) ----
    // [0, NUM_MSHRS) names an L1 MSHR; [NUM_MSHRS, MAX_READ_IDS) a copy-engine line buffer.
    // Restate SimConfig::num_mshrs and copy_engine_max_inflight. MAX_READ_IDS is the ceiling on
    // outstanding reads that every pending-read structure is sized to; MEM_ID_W is derived from
    // it so no id can wrap onto another requester's range (copy_engine re-checks the bound).
    // SimConfig::kMemReadIdBits restates MEM_ID_W; its validate() refuses a read-id budget past it.
    localparam int unsigned NUM_MSHRS         = 4;
    localparam int unsigned COPY_MAX_INFLIGHT = 16;
    localparam int unsigned MAX_READ_IDS      = NUM_MSHRS + COPY_MAX_INFLIGHT;  // 20
    localparam int unsigned MEM_ID_W          = $clog2(MAX_READ_IDS);           // 5

    // ---- Write-queue depth (§5.3.2) ----
    // Masked store records (line address, line data, byte enables) the transport buffers ahead
    // of the external-memory port. Restates SimConfig::write_buffer_depth.
    localparam int unsigned WRITE_Q_DEPTH = 4;

    // ---- Resident warps (§5.2.1: one load gather buffer set per warp) ----
    // Restates SimConfig::num_warps at the flagship configuration (spec range 4–8).
    localparam int unsigned NUM_WARPS = 8;
    localparam int unsigned WARP_W    = 3;             // $clog2(NUM_WARPS)

    // ---- AGEN meta record (§5.1): {warp, agen_meta_t}; the warp width is a unit parameter
    localparam int unsigned LANES  = 32;   // WARP_SIZE
    localparam int unsigned DEST_W = 5;    // RV32 rd
    typedef struct packed {
        logic [DEST_W-1:0] dest;
        logic              is_store;
        logic [1:0]        size;
        logic              is_signed;
        logic [LANES-1:0]  mask;
    } agen_meta_t;
    localparam agen_meta_t AGEN_META_ZERO = '0;
    localparam int unsigned AGEN_META_W   = $bits(AGEN_META_ZERO);   // 41

    // ---- Avalon attach shape (§5.6.1) ----
    // One 256-bit bidirectional Avalon-MM port; a line moves as one LINE_BEATS-beat burst.
    // BURSTCOUNT_W is the attach contract's fixed burstcount pin width, not a function of
    // LINE_BEATS.
    localparam int unsigned AVL_DATA_W   = 256;
    localparam int unsigned AVL_BE_W     = AVL_DATA_W / 8;  // 32
    localparam int unsigned LINE_BEATS   = LINE_W / AVL_DATA_W;  // 4
    localparam int unsigned BURSTCOUNT_W = 11;
    // One Avalon command beat {write, address, burstcount, writedata, byteenable}: the port
    // link's rank and FIFO entry (332 bits).
    localparam int unsigned AVL_CMD_ENTRY_W = 1 + ADDR_W + BURSTCOUNT_W + AVL_DATA_W + AVL_BE_W;

endpackage
/* verilator lint_on UNUSEDPARAM */
