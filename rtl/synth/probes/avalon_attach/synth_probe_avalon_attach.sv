// synth_probe_avalon_attach — the Platform Designer component that carries the
// REAL `mem_bus_wrapper` (spec §5.6.1) up to a declared Avalon-MM master
// interface, so a qsys system can wire it to the Cyclone V HPS component's
// `f2h_sdram0` port and the generated `mm_interconnect` can be fitted.
//
// WHY THIS TOP EXISTS. Every fit in this tree so far terminates at the Avalon
// pins as VIRTUAL PINS: `mem_bus_wrapper`'s command outputs go to a capture
// flop and stop. Nothing downstream of them has ever been elaborated — not the
// Platform Designer interconnect that would sit between this master and the
// hard port, and not the HPS boundary itself. The soft cost of the attach is
// therefore currently UNMODELLED, not zero, and this component is the thing
// that lets a fit price it.
//
// WHAT IS MEASURED. The probe total minus this component's own cost (the
// stimulus register, `mem_bus_wrapper`, the output fold) is the interconnect.
// The bare wrapper's own composed contribution is the P17 reference point
// (~108–173 ALM in the `lsu_mem_cluster` context); the subtraction is spelled
// out in expected.json, and the standalone `mem_cluster` probe is the number
// this one is read against.
//
// ---------------------------------------------------------------------
// THE MASTER'S DECLARED PROPERTIES — where the RTL contract does and does not
// map 1:1 onto Platform Designer's interface model. The declaration lives in
// `avalon_attach_master_hw.tcl`; this header states the RTL side of each pin
// so the two can be diffed by eye.
//
//   - DATA 256 b, BYTEENABLE 32 b (`lsu_pkg::AVL_DATA_W` / `AVL_BE_W`), byte
//     address 32 b (`lsu_pkg::ADDR_W`). Exact matches for the hard port's
//     declared slave (256-bit data; a 27-bit WORD address, which Platform
//     Designer derives from this master's byte address for free).
//   - BURSTCOUNT IS THE ONE PLACE THE PIN AND THE CONTRACT DIVERGE.
//     `lsu_pkg::BURSTCOUNT_W` is **11**, which is the PHYSICAL PIN WIDTH of the
//     f2h port in the Cyclone V HPS TRM — it is not a statement about how long
//     a burst this master can issue. The wrapper drives the constant
//     `LINE_BEATS` (4) on it and nothing else. Platform Designer, however,
//     derives a master's MAXIMUM BURST SIZE from the declared burstcount width
//     (2^(W-1)), so declaring 11 would advertise a 1,024-beat capability
//     against a slave that declares 8 bits (128 beats) and would generate a
//     burst adapter — pure measurement error, since no such burst exists. The
//     component therefore exposes the low BC_DECL_W = $clog2(LINE_BEATS)+1 = 3
//     bits, advertising exactly the 4-beat maximum the design issues. The high
//     bits are constant zero by construction; they are OR-reduced into the
//     output fold below so the slice is observable rather than silent.
//   - POSTED WRITES. Avalon-MM has no write response and the wrapper
//     synthesizes none, so there is nothing to declare — the absence of a
//     response channel IS the posted-write contract.
//   - PIPELINED READS. `readdatavalid` is present and `readLatency` is
//     declared 0, i.e. variable latency; returns are in order by the port's own
//     guarantee (§5.6.1) and the wrapper counts beats against a pending-id
//     queue rather than matching tags.
//   - CONSTANT BURST BEHAVIOUR / BURST BOUNDARIES. `avl_address` and
//     `avl_burstcount` are held for the whole burst (both are functions of
//     registered state that only advances on `!avl_waitrequest`), and every
//     request address is `LINE_BYTES`-aligned, so a 4-beat burst of 32-byte
//     words always starts on a burst boundary. Both are declared true: they
//     are properties of this RTL, and declaring them keeps the interconnect
//     from generating alignment logic the design does not need.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE — the standing probe-harness discipline (P9/P10/P15/P17).
//
//   - THE STIMULUS DECODE IS REGISTERED. Every wrapper input is a bare slice of
//     one shift register, with ZERO logic between the flop and the DUT pin, so
//     no harness cone can appear in the violator list ahead of a real one.
//   - THE STIMULUS BITS ARE DISTINCT. The register is sized to the whole input
//     face — address, id, control, one 256-bit beat and its 32 byte enables —
//     so nothing collapses: a replicated payload would fold the write datapath
//     and, downstream, the interconnect's own write plumbing, which is exactly
//     what this probe exists to price.
//   - THE COMBINATIONAL OUTPUTS GET ZERO-LOGIC CAPTURE FLOPS. `req_stall` and
//     `wr_beat_taken` terminate in registers with nothing in between.
//   - THE OUTPUT FOLD IS PIPELINED, in 128-bit partials. A single 256-input XOR
//     is a harness artifact that has cost this family fits before.
//   - THE AVALON FACE IS NOT FOLDED. It leaves the component as a real
//     interface; folding it would both hide it from the interconnect and
//     invent logic on the pins being measured.
//
// LEGALITY NOT MODELLED (data properties, not circuit properties — they change
// no gate here, exactly as at P17): the wrapper's write producer is required to
// HOLD `req_valid_q` / `req_addr_q` / the presented beat until the burst's last
// beat is accepted, and reads are required to carry unique ids with at most
// `MAX_READ_IDS` outstanding. A free-running shift register honours neither.
// Both would corrupt a simulation and neither changes a placed netlist.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts).
module synth_probe_avalon_attach (
    input  logic clk,
    input  logic rst_n,

    // Stimulus conduit (virtual pins in the fit).
    input  logic din,
    output logic dout,

    // Avalon-MM master face, declared in avalon_attach_master_hw.tcl and
    // connected inside the qsys system to altera_hps.f2h_sdram0_data.
    output logic                            avl_read,
    output logic                            avl_write,
    output logic [lsu_pkg::ADDR_W-1:0]      avl_address,
    output logic [2:0]                      avl_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]  avl_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]    avl_byteenable,
    input  logic                            avl_waitrequest,
    input  logic                            avl_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]  avl_readdata
);

    localparam int unsigned ADDR_W = lsu_pkg::ADDR_W;      // 32
    localparam int unsigned ID_W   = lsu_pkg::MEM_ID_W;    // 4
    localparam int unsigned AVL_W  = lsu_pkg::AVL_DATA_W;  // 256
    localparam int unsigned BE_W   = lsu_pkg::AVL_BE_W;    // 32
    localparam int unsigned BC_W   = lsu_pkg::BURSTCOUNT_W;  // 11 (the pin)
    localparam int unsigned BEAT_W = $clog2(lsu_pkg::LINE_BEATS);  // 2

    // The DECLARED burst capability: enough bits to name LINE_BEATS, which is
    // what the master actually issues. Kept as arithmetic on LINE_BEATS so a
    // line-geometry change moves the declaration with it -- but note that the
    // width also appears as a literal in avalon_attach_master_hw.tcl, and
    // Platform Designer will fail generation if the two disagree.
    localparam int unsigned BC_DECL_W = BEAT_W + 1;  // 3

    // Field placement inside the stimulus register. Every wrapper input face
    // gets its own window; the payload beat is the top window.
    localparam int unsigned ADDR_LSB = 0;
    localparam int unsigned ID_LSB   = ADDR_LSB + ADDR_W;  // 32
    localparam int unsigned CTL_LSB  = ID_LSB + ID_W;      // 36
    localparam int unsigned CTL_W    = 2;                  // {valid, write}
    localparam int unsigned BE_LSB   = CTL_LSB + CTL_W;    // 38
    localparam int unsigned WD_LSB   = BE_LSB + BE_W;      // 70
    localparam int unsigned STIM_W   = WD_LSB + AVL_W;     // 326

    // Partial folds of 128 bits each over the 256-bit read-return beat.
    localparam int unsigned PART_W     = 128;
    localparam int unsigned RESP_PARTS = AVL_W / PART_W;   // 2

    // ---- stimulus ---------------------------------------------------------
    logic [STIM_W-1:0] stim_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            stim_q <= '0;
        end else begin
            stim_q <= {stim_q[STIM_W-2:0], din};
        end
    end

    // ---- DUT --------------------------------------------------------------
    logic              req_stall;
    logic              wr_beat_taken;
    logic              resp_beat_valid_q;
    logic [ID_W-1:0]   resp_id_q;
    logic [BEAT_W-1:0] resp_beat_idx_q;
    logic [AVL_W-1:0]  resp_data_q;

    logic [BC_W-1:0]   wrap_burstcount;

    mem_bus_wrapper u_wrapper (
        .clk               (clk),
        .rst_n             (rst_n),
        .req_valid_q       (stim_q[CTL_LSB]),
        .req_write_q       (stim_q[CTL_LSB+1]),
        .req_addr_q        (stim_q[ADDR_LSB +: ADDR_W]),
        .req_id_q          (stim_q[ID_LSB +: ID_W]),
        .req_wdata_q       (stim_q[WD_LSB +: AVL_W]),
        .req_wbe_q         (stim_q[BE_LSB +: BE_W]),
        .req_stall         (req_stall),
        .wr_beat_taken     (wr_beat_taken),
        .resp_beat_valid_q (resp_beat_valid_q),
        .resp_id_q         (resp_id_q),
        .resp_beat_idx_q   (resp_beat_idx_q),
        .resp_data_q       (resp_data_q),
        .avl_read          (avl_read),
        .avl_write         (avl_write),
        .avl_address       (avl_address),
        .avl_burstcount    (wrap_burstcount),
        .avl_writedata     (avl_writedata),
        .avl_byteenable    (avl_byteenable),
        .avl_waitrequest   (avl_waitrequest),
        .avl_readdatavalid (avl_readdatavalid),
        .avl_readdata      (avl_readdata)
    );

    // The declared burst capability is the low BC_DECL_W bits of the port pin
    // (header, BURSTCOUNT). The high bits are constant zero by construction --
    // OR-reduced into the fold so the slice is observable, and constant-folded
    // away by the fitter so it costs nothing.
    assign avl_burstcount = wrap_burstcount[BC_DECL_W-1:0];

    logic burstcount_hi;
    assign burstcount_hi = |wrap_burstcount[BC_W-1:BC_DECL_W];

    // ---- output capture + fold --------------------------------------------
    // Stage 1a: zero-logic capture of the combinational backward wires.
    logic [2:0] cap_bwd_q;

    // Stage 1b: partial folds over the registered read-return face.
    logic [RESP_PARTS-1:0] fold_resp_q;
    logic                  fold_meta_q;

    // Stage 2: one combine flop.
    logic fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cap_bwd_q   <= '0;
            fold_resp_q <= '0;
            fold_meta_q <= 1'b0;
            fold_q      <= 1'b0;
        end else begin
            cap_bwd_q <= {burstcount_hi, req_stall, wr_beat_taken};
            for (int unsigned k = 0; k < RESP_PARTS; k++) begin
                fold_resp_q[k] <= ^resp_data_q[k*PART_W +: PART_W];
            end
            fold_meta_q <= ^{resp_beat_valid_q, resp_id_q, resp_beat_idx_q};
            fold_q      <= (^fold_resp_q) ^ fold_meta_q ^ (^cap_bwd_q);
        end
    end

    assign dout = fold_q;

endmodule
