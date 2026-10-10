// lsu_pkg — global-memory-path constants (spec §5.3, §5.3.4, §5.6, §5.6.1).
// The peer of tensor_pkg / smem_pkg for the LSU cluster: the cache-line
// geometry, the external-memory transport's id space, and the Avalon attach
// shape every unit on the L1↔external-memory path shares.
//
// Names are short because every reference is package-qualified: a reader sees
// lsu_pkg::LINE_BYTES, never a bare LINE_BYTES (rtl_coding_standard.md
// § Imports — no import statement survives the yosys default frontend).
//
// ---------------------------------------------------------------------
// Cache-line geometry (spec §5.3)
//
// The line size is architecturally fixed: the sim's validate() rejects any
// cache_line_size_bytes other than 128, and every transport payload below is
// one whole line.
//
// UNUSEDPARAM waiver (the tensor_pkg / smem_pkg idiom): this package serves
// several tops — lsu_mem_if needs none of the Avalon attach shape, and
// mem_bus_wrapper needs none of the write-path depth — so Verilator's per-top
// unused-parameter check fires on whatever constants the top under lint happens
// not to need. That is a property of the file list, not a defect in the package.
/* verilator lint_off UNUSEDPARAM */
package lsu_pkg;

    localparam int unsigned LINE_BYTES = 128;
    localparam int unsigned LINE_W     = LINE_BYTES * 8;   // 1024

    // Byte address width on the external-memory port (spec §5.6 signal
    // table). Line-granularity transactions carry a 128-byte-aligned byte
    // address; the low $clog2(LINE_BYTES) = 7 bits are zero by contract.
    localparam int unsigned ADDR_W = 32;

    // ---------------------------------------------------------------------
    // Transport id space (spec §5.3.4)
    //
    // Read requests carry an id the transport treats as opaque; responses
    // echo it. [0, NUM_MSHRS) names an L1 MSHR; [NUM_MSHRS, NUM_MSHRS +
    // COPY_MAX_INFLIGHT) names a copy-engine line buffer. Both bounds mirror
    // sim config knobs by name (num_mshrs, copy_engine_max_inflight); a
    // change to either is a change to both, and MAX_READ_IDS is the
    // architectural ceiling on simultaneously outstanding reads — the depth
    // every pending-read structure in the transport is sized to.
    //
    // MEM_ID_W is DERIVED from that ceiling, so no budget can outgrow the id
    // field: an id wider than the field would wrap onto another requester's
    // range and misroute its line. The sim restates the shipped width as
    // SimConfig::kMemReadIdBits and its validate() refuses any budget past
    // it; copy_engine re-checks the bound at elaboration, beside the id
    // arithmetic it protects.
    localparam int unsigned NUM_MSHRS         = 4;
    localparam int unsigned COPY_MAX_INFLIGHT = 16;
    localparam int unsigned MAX_READ_IDS      = NUM_MSHRS + COPY_MAX_INFLIGHT;  // 20
    localparam int unsigned MEM_ID_W          = $clog2(MAX_READ_IDS);           // 5

    // ---------------------------------------------------------------------
    // Write-path queue depth (spec §5.3.2)
    //
    // The number of masked store records (line address + line data + per-byte
    // enables, spec §5.3.2) the SM-side transport buffers ahead of the
    // external-memory port. It RESTATES the sim's
    // `write_buffer_depth` (default 4) — the same architectural knob the
    // DRAMSim3 backend's write-region sizing multiplies (§5.6) — because the
    // two live in different homes: there it is a `SimConfig` field, here a
    // package constant. A change to one is a change to both, and the merge
    // point is spec §5.3.2's write-buffer depth row, which is the shared
    // source of truth for both.
    localparam int unsigned WRITE_Q_DEPTH = 4;

    // ---------------------------------------------------------------------
    // Resident-warp count (spec §5.2.1 — one load gather buffer per warp)
    //
    // RESTATES the sim's `num_warps` at the flagship GPT-2 configuration
    // (spec allows 4–8, parameterizable; SimConfig's bare default is 4). The
    // LSU consumers are the gather file's row count, the coalescer's client
    // tag encoding, and the AGEN meta record's warp field. If an SM-level
    // package lands at integration, ownership moves there; until then this is
    // the one RTL home, and a change to one side is a change to both.
    localparam int unsigned NUM_WARPS = 8;
    localparam int unsigned WARP_W    = 3;             // $clog2(NUM_WARPS)

    // ---------------------------------------------------------------------
    // Avalon attach shape (spec §5.6.1 — the Cyclone V f2h_sdram contract)
    //
    // One 256-bit bidirectional Avalon-MM port; a line moves as one
    // LINE_BEATS-beat burst. BURSTCOUNT_W is the f2h port's fixed 11-bit
    // burstcount width (TRM cv_5v4 2014.12.15, table 11-15 "Avalon-MM
    // Bidirectional Port Signals" — chapter/table numbering varies by
    // edition), not a function of
    // LINE_BEATS: the port pin is that wide regardless of the value driven.
    localparam int unsigned AVL_DATA_W   = 256;
    localparam int unsigned AVL_BE_W     = AVL_DATA_W / 8;  // 32
    localparam int unsigned LINE_BEATS   = LINE_W / AVL_DATA_W;  // 4
    localparam int unsigned BURSTCOUNT_W = 11;
    // One Avalon command beat as a packed vector -- {write, address,
    // burstcount, writedata, byteenable} -- the entry the port link carries
    // through its ranks and stores in its FIFO.
    localparam int unsigned AVL_CMD_ENTRY_W = 1 + ADDR_W + BURSTCOUNT_W + AVL_DATA_W + AVL_BE_W;  // 332

endpackage
/* verilator lint_on UNUSEDPARAM */
