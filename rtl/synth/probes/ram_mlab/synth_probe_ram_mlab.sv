// synth_probe_ram_mlab — standalone fit-assertion top for prim_ram_mlab at a
// consumer-like wide-shallow configuration:
//
//   WIDTH  DEPTH  claim                          consumers
//   -----  -----  -----------------------------  --------------------------
//   640    4      32 MLABs, 0 M10K, 0 DSP        the L1 MSHR metadata banks
//                 (ceil(640/20) = 32, one        (4 x ~1,300 b) and the
//                 20-bit slice per MLAB)         memory-interface write
//                                                queue ring (4 x ~1,185 b)
//
// THE QUESTION. The wrapper asks the fitter for MLABs with a `ramstyle`
// attribute, and an inference attribute is a request. Probe P16 is the
// precedent for the request being refused in a way that is functionally
// invisible and physically 4x, so this probe is a GATE on the wrapper rather
// than a nice-to-have. The 640x4 shape is chosen so every refusal has a
// distinct, unmistakable signature:
//
//   * 32 memory LABs / 320 memory ALMs / 0 M10K  -> the mapping landed 1:1,
//     the wrapper ships as one text and the conversions can proceed.
//   * 0 memory LABs, ALM count several hundred higher, 2,560 more registers
//     -> the array stayed in FABRIC FLOPS: Quartus declined to infer memory
//     for a 4-deep array and the `ramstyle` attribute did not override it.
//   * nonzero M10K (16 blocks at ceil(640/40)) -> the fitter took a BLOCK
//     rather than the LUTRAM it was told to take.
//   * 40 memory LABs -> a x16 slicing rather than the 32x20 simple-dual-port
//     mode the handbook documents: fragmentation, in the P16 sense.
//
// Any DSP would be nonsense.
//
// THE HARNESS. One wrapper instance, driven from registers so nothing about
// the RAM can be trimmed and STA sees a real path through it. The write data
// comes from a serial shift register fed by din (so no data bit is constant
// and no column can be optimized away), the write address from a free-running
// counter, and the read address TRAILS the write address by one so that
// `raddr == waddr` never coincides with a write — the wrapper's input contract
// holds in the probe as it must in a consumer.
//
// THE READ SIDE IS DELIBERATELY NOT REGISTERED AT THE RAM'S OUTPUT, and that
// is a correction round 1 forced. With the 640-bit read captured directly into
// a register rank, Quartus ABSORBED that rank into the MLAB's own output
// register (`Info (276038)`: `OUTDATA_REG set to OUTCLOCK`), which is a free
// and behavior-preserving optimization for that consumer shape but means the
// fit measured a REGISTERED-output MLAB — not the unregistered one the wrapper
// documents, whose read-during-write and power-up clauses are different
// device rows entirely ([H] Tables 2-3 and 2-4 both split by that register).
// The read is therefore folded COMBINATIONALLY, 32 bits at a time, into a
// registered rank of partials: two LUT levels of consumer cone behind the
// array, enough to keep `OUTDATA_REG` UNREGISTERED and to make the measured
// path the one the conversions will have — a registered index in, an
// asynchronous lookup, a shallow combinational consumer, a flop. The second
// fold stage is registered separately so the probe's own reduction tree never
// becomes the worst path (P9's lesson).
//
// A KNOWN HARNESS ARTIFACT, recorded so it is not rediscovered as a finding:
// the 640-stage write-data shift register is adjacent flops with no logic
// between them, which is the worst hold structure there is, and the fit's
// residual hold violation (-0.016 ns at the slow-100C corner) belongs to it —
// the fitter's hold-fix table is a list of `wdata_q[i] -> wdata_q[i+1]` pairs
// and contains no MLAB path at all. Setup, which is the tree's gate, is what
// this probe is read for.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_ram_mlab #(
    // The configuration under test; setup.tcl sets both. WIDTH must be a
    // multiple of the fold slice below.
    parameter int WIDTH = 640,
    parameter int DEPTH = 4
) (
    input  logic clk,
    input  logic din,
    output logic dout
);

    localparam int W = WIDTH;
    localparam int A = $clog2(DEPTH);

    // Fold geometry: WIDTH bits reduced to WIDTH/32 partials in one registered
    // rank, then to one bit in the next.
    localparam int FOLD_SLICE = 32;
    localparam int FOLDS      = W / FOLD_SLICE;

    localparam logic [A-1:0] WSTEP = {{(A-1){1'b0}}, 1'b1};

    // no-reset: probe-only scaffolding; contents are never architecturally
    // consumed (dout is a pin-count sink, not a functional output).
    logic [W-1:0] wdata_q;
    logic [A-1:0] waddr_q;
    logic [A-1:0] raddr_q;
    logic         wen_q;
    always_ff @(posedge clk) begin
        wdata_q <= {wdata_q[W-2:0], din};
        waddr_q <= waddr_q + WSTEP;
        // One behind the write pointer, so raddr_q != waddr_q in every cycle
        // and the wrapper's same-address prohibition is never approached.
        raddr_q <= waddr_q;
        wen_q   <= wdata_q[W-1];
    end

    logic [W-1:0] rdata;
    prim_ram_mlab #(
        .WIDTH(W),
        .DEPTH(DEPTH)
    ) u_ram (
        .clk(clk),
        .wen(wen_q),
        .waddr(waddr_q),
        .wdata(wdata_q),
        .raddr(raddr_q),
        .rdata(rdata)
    );

    // The measured path ends here: raddr_q -> MLAB (asynchronous) -> a 32-bit
    // XOR (two LUT levels) -> fold_q. The second stage reduces the partials
    // one cycle later so the reduction tree is not in series with the array.
    // no-reset: probe-only scaffolding (see above).
    logic [FOLDS-1:0] fold_q;
    logic             dout_q;
    always_ff @(posedge clk) begin
        for (int unsigned s = 0; s < FOLDS; s++) begin
            fold_q[s] <= ^rdata[s*FOLD_SLICE +: FOLD_SLICE];
        end
        dout_q <= ^fold_q;
    end
    assign dout = dout_q;

endmodule
