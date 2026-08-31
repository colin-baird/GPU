// prim_ram_sdp_dc — DUAL-CLOCK simple-dual-port RAM primitive wrapper:
// one synchronous write port on `wr_clk`, one synchronous read port on
// `rd_clk` (registered read address, 1-cycle read latency in the read
// domain), mapped to distributed LUTRAM (Vivado) / MLAB (Quartus).
//
// Why the tree needs it: the F2-target memory path crosses the SM's clock
// domain into the HBM ports' AXI domain (spec §5.6.2), and every crossing
// goes through `common/fifo_async` — whose storage must be written in one
// domain and read in the other. Neither single-clock wrapper can express
// that: `prim_ram_sdp` clocks both ports together and `prim_ram_mlab` reads
// combinationally in the write clock's domain. Contract rule 2: no inferred
// RAM outside rtl/prim/, so the async FIFO instantiates this wrapper rather
// than declaring a dual-clocked array of its own.
//
// This wrapper's fit home is the Vivado xcku5p flow (the F2/multi-SM tree —
// `rtl/CLAUDE.md` rule 7's second toolchain): no consumer enters the
// single-SM Cyclone V build, so the A6 M10K/DSP ledger is untouched by
// construction. The Quartus mapping below is still written and linted — the
// tree stays one-source for both frontends — but its fit assertion is a
// Vivado probe, not a Quartus one.
//
// Wrapper artifacts (rtl/CLAUDE.md rule 2):
//   1. Behavioral model: the array + wr_clk write process + rd_clk read
//      process below. One text for both tools (the prim_ram_mlab posture:
//      artifacts 1 and 2 cannot diverge).
//   2. Mapping: Vivado — `ram_style = "distributed"` pins LUTRAM (CLB
//      distributed RAM writes on one clock and reads asynchronously; the
//      rd_clk read register below is a fabric flop, which is exactly the
//      standard dual-clock distributed-RAM FIFO shape Xilinx's own async
//      FIFO macros use). Quartus — `ramstyle = "MLAB, no_rw_check"`: the
//      MLAB writes on `wr_clk` and reads combinationally, the rd_clk
//      register is fabric, and `no_rw_check` waives read-during-write
//      preservation exactly as prim_ram_mlab's header derives (an
//      unregistered-output MLAB cannot produce old data; the collision
//      value is undefined here anyway — see artifact 4).
//   3. Fit assertion: a Vivado probe pinning LUTRAM mapping (zero block
//      RAM) and both-domain timing for one 64 x 256 instance — the
//      fifo_async response-path shape. SYNTH-PENDING until harvested
//      (UNTESTED.md); registered in rtl/synth/vivado/README.md when the
//      probe lands.
//   4. Semantics: documented below.
//
// ---------------------------------------------------------------------
// Artifact 4 — documented semantics
//
// THE CROSS-DOMAIN ACCESS CONTRACT (the load-bearing clause). The two ports
// run on unrelated clocks, so "read-during-write, same address" is not a
// cycle — it is a metastability window. The contract is therefore stated as
// an input legality, not an output mode:
//
//   A read of entry E is DEFINED only if the write of E was ordered before
//   the read by an external synchronization mechanism — i.e. the written
//   value's visibility crossed into the read domain through at least two
//   read-clock register stages (the gray-pointer FIFO discipline of
//   `common/fifo_async`, which never presents an entry's index to the read
//   side until the write-domain pointer that covers it has crossed a
//   2-flop synchronizer). A read of an entry within an unsynchronized
//   window of its write returns an UNDEFINED value; the stored value is
//   unaffected either way (the write always lands).
//
// A consumer that cannot state that ordering must not use this wrapper.
// This is the dual-clock generalization of prim_ram_sdp's same-cycle
// collision clause, and it is why `no_rw_check` is a contract clause here
// exactly as in prim_ram_mlab: no tool is asked to preserve a collision
// value no consumer may read.
//
// POWER-UP STATE = ALL ZEROS, by the same mechanism as the sibling
// wrappers: the `initial` block below IS the documented power-up value
// (rule 5: power-up init lives in the wrappers), and it is what makes
// --x-assign 0 and --x-assign unique agree. Vivado initializes
// uninitialized LUTRAM to zero in the bitstream; Quartus initializes MLAB
// contents to zero absent a .mif (prim_ram_mlab's [H]/[A] sourcing carries
// over — same storage class, same default).
//
// READ TIMING. A read is accepted at a `rd_clk` rising edge where `ren` is
// high; `rdata_q` presents that location's data one rd_clk cycle later and
// then HOLDS — a cycle with `ren` low accepts nothing and causes no update,
// across writes, across `raddr` changes, across everything (the
// prim_ram_sdp rd_s1_q discipline, which `common/fifo_async` leans on to
// park an uncaptured datum).
//
// WRITE TIMING. A write accepted at a `wr_clk` rising edge is visible to
// every read whose acceptance is ordered after it per the cross-domain
// contract above. Within the write domain itself, back-to-back writes to
// one entry land in order (one clocked process).
module prim_ram_sdp_dc #(
    parameter int WIDTH = 256,
    parameter int DEPTH = 64
) (
    // Write port (write-clock domain)
    input  logic                     wr_clk,
    input  logic                     wen,
    input  logic [$clog2(DEPTH)-1:0] waddr,
    input  logic [WIDTH-1:0]         wdata,
    // Read port (read-clock domain)
    input  logic                     rd_clk,
    input  logic                     ren,
    input  logic [$clog2(DEPTH)-1:0] raddr,
    output logic [WIDTH-1:0]         rdata_q
);

    // Storage. Distributed LUTRAM under Vivado, MLAB under Quartus; each
    // tool ignores the other's attribute. `no_rw_check` per the header.
    (* ramstyle = "MLAB, no_rw_check", ram_style = "distributed" *)
    logic [WIDTH-1:0] mem_q [DEPTH];

    // Power-up state, artifact 4: contents and output all-zero. `initial`
    // is permitted ONLY inside rtl/prim/ (rtl/CLAUDE.md rule 5).
    initial begin
        for (int i = 0; i < DEPTH; i++) begin
            mem_q[i] = '0;
        end
        rdata_q = '0;
    end

    // MULTIDRIVEN waiver: the initial-block-plus-always_ff pairing is the
    // mandated power-up-value idiom (rule 5), not two competing drivers —
    // the prim_ram_sdp precedent, extended to the two clocked processes a
    // dual-clock wrapper necessarily has.
    /* verilator lint_off MULTIDRIVEN */
    always_ff @(posedge wr_clk) begin
        if (wen) begin
            mem_q[waddr] <= wdata;
        end
    end

    always_ff @(posedge rd_clk) begin
        if (ren) begin
            rdata_q <= mem_q[raddr];
        end
    end
    /* verilator lint_on MULTIDRIVEN */

endmodule
