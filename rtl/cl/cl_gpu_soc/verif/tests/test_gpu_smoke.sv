// Shell-wiring smoke test for cl_gpu_soc.
//
// This test checks WIRING, not behaviour. Every contract behind the two host
// faces already has its own gates in the rtl/ tree (the cl_core testbench,
// the Verilated CL-core harness, the flagship launch chains); what has never
// been exercised is the vendor boundary — the shell's ocl and dma_pcis
// interfaces reaching soc_csr and the window router, and the HBM IP coming up
// behind the memory path. So it asks four questions in order:
//
//   1. Does HBM initialization complete, and is it visible to the host?
//      (STATUS.HBM_READY, the one bit that gates CTRL.START.)
//   2. Does the ocl face read? (The identity and geometry straps, whose
//      values are elaboration constants — a wrong one means the wrong core
//      is behind the face, not a wrong answer from it.)
//   3. Does a dma_pcis write burst land in the image-load window without
//      setting the sticky load error?
//   4. Does a dma_pcis write to the HBM data window reach memory and read
//      back?
//
// Step 4 is the only one that needs a working HBM simulation model. Run with
// +no_hbm_data to drop it and keep the rest.
//
// The CL elaborates at CL_NUM_SMS = 1 here (set in verif/scripts/top.xsim.f):
// the shell boundary is SM-count-independent, and a 1-SM elaboration is the
// cheapest shape that still has a whole machine behind the faces.

`include "common_base_test.svh"

module test_gpu_smoke();
   import tb_type_defines_pkg::*;

   // ---------------------------------------------------------------------
   // The soc_csr register map (spec §6.1.1), on AppPF BAR0. Only the low 12
   // address bits reach the block, so these offsets alias every 4 KB.
   // ---------------------------------------------------------------------
   localparam logic [63:0] CSR_STATUS = 64'h004;
   localparam logic [63:0] CSR_ID     = 64'h070;
   localparam logic [63:0] CSR_GEOM0  = 64'h074;
   localparam logic [63:0] CSR_GEOM1  = 64'h078;
   localparam logic [63:0] CSR_GEOM2  = 64'h07C;

   localparam int STATUS_BUSY      = 0;
   localparam int STATUS_CFG_ERR   = 5;
   localparam int STATUS_LOAD_ERR  = 6;
   localparam int STATUS_AXI_ERR   = 7;
   localparam int STATUS_HBM_READY = 8;

   // The identity strap and the geometry this elaboration must report.
   localparam logic [31:0] EXP_ID    = 32'h4632_4743;   // "F2GC"
   // GEOM0 = {LANES, NUM_CHANNELS, NUM_WARPS, NUM_SMS}, one byte each.
   localparam logic [31:0] EXP_GEOM0 = {8'd32, 8'd4, 8'd8, 8'd1};
   localparam logic [31:0] EXP_GEOM1 = 32'd2048;        // IMEM words
   localparam logic [31:0] EXP_GEOM2 = 32'd8192;        // SMEM words

   // ---------------------------------------------------------------------
   // The two dma_pcis windows, split on address bit 36 (cl_core's
   // LD_WIN_BIT). Below it: the image-load window, whose local map puts the
   // instruction image at offset 0 and the SFU image at 0x100000. Above it:
   // raw 34-bit physical HBM addresses.
   // ---------------------------------------------------------------------
   localparam logic [63:0] IMAGE_WIN = 64'h0000_0000_0000;
   localparam logic [63:0] DATA_WIN  = `_64_GB;

   localparam int HBM_READY_TIMEOUT = 2000;   // polls, 1 us apart

   logic [63:0]  csr_rd;
   logic [511:0] beat;
   logic [511:0] rd_beat;
   int           poll;
   bit           do_hbm_data;

   task automatic check_csr(input logic [63:0] addr,
                            input logic [31:0] expected,
                            input string       name);
      logic [63:0] got;
      tb.peek_ocl(.addr(addr), .data(got));
      if (got[31:0] !== expected) begin
         $error("[%t] ***ERROR*** : %0s = %0h, expected %0h",
                $realtime, name, got[31:0], expected);
         error_count++;
      end else begin
         $display("[%t] : %0s = %0h", $realtime, name, got[31:0]);
      end
   endtask

   initial begin
      do_hbm_data = !$test$plusargs("no_hbm_data");

      tb.power_up(.clk_recipe_a(ClockRecipe::A1));

      // -----------------------------------------------------------------
      // 1. HBM initialization, seen through the control plane.
      // -----------------------------------------------------------------
      csr_rd = 64'h0;
      for (poll = 0; poll < HBM_READY_TIMEOUT; poll++) begin
         tb.peek_ocl(.addr(CSR_STATUS), .data(csr_rd));
         if (csr_rd[STATUS_HBM_READY]) break;
         #1us;
      end

      if (!csr_rd[STATUS_HBM_READY]) begin
         $error("[%t] ***ERROR*** : STATUS.HBM_READY never rose (STATUS = %0h)",
                $realtime, csr_rd[31:0]);
         error_count++;
      end else begin
         $display("[%t] : HBM ready after %0d polls (STATUS = %0h)",
                  $realtime, poll, csr_rd[31:0]);
      end

      // Nothing has been asked of the machine yet, so it must be idle and
      // every sticky error bit clear.
      if (csr_rd[STATUS_BUSY] || csr_rd[STATUS_CFG_ERR] ||
          csr_rd[STATUS_LOAD_ERR] || csr_rd[STATUS_AXI_ERR]) begin
         $error("[%t] ***ERROR*** : machine not clean at power-up, STATUS = %0h",
                $realtime, csr_rd[31:0]);
         error_count++;
      end

      // -----------------------------------------------------------------
      // 2. The ocl face: identity and geometry straps.
      // -----------------------------------------------------------------
      check_csr(CSR_ID,    EXP_ID,    "ID");
      check_csr(CSR_GEOM0, EXP_GEOM0, "GEOM0");
      check_csr(CSR_GEOM1, EXP_GEOM1, "GEOM1");
      check_csr(CSR_GEOM2, EXP_GEOM2, "GEOM2");

      // -----------------------------------------------------------------
      // 3. The image-load window: two 64-byte beats of instruction image,
      //    which the bridge unpacks into 32 single-word face writes. The
      //    check is the sticky LOAD_ERR bit: it is set by a word that misses
      //    the image, by a malformed burst, and by any write while the
      //    machine is not idle, so a clean bit after the burst says the
      //    window decoded, accepted and unpacked it.
      // -----------------------------------------------------------------
      for (int b = 0; b < 2; b++) begin
         for (int w = 0; w < 16; w++) begin
            beat[w*32 +: 32] = 32'h1000_0000 + ((b * 16) + w);
         end
         tb.poke(.addr(IMAGE_WIN + (b * 64)),
                 .data(beat),
                 .size(DataSize::UINT512),
                 .intf(AxiPort::PORT_DMA_PCIS));
      end

      tb.peek_ocl(.addr(CSR_STATUS), .data(csr_rd));
      if (csr_rd[STATUS_LOAD_ERR]) begin
         $error("[%t] ***ERROR*** : image-load window set LOAD_ERR (STATUS = %0h)",
                $realtime, csr_rd[31:0]);
         error_count++;
      end else begin
         $display("[%t] : image-load window clean (STATUS = %0h)",
                  $realtime, csr_rd[31:0]);
      end

      // -----------------------------------------------------------------
      // 4. The HBM data window: one 64-byte beat out and back. This is the
      //    only step that exercises the memory path end to end -- the host
      //    bridge's chopper, the shared-port mux, an AXI3 plane, the HBM IP.
      // -----------------------------------------------------------------
      if (do_hbm_data) begin
         for (int w = 0; w < 16; w++) begin
            beat[w*32 +: 32] = 32'hC0DE_0000 + w;
         end

         tb.poke(.addr(DATA_WIN + 64'h0000_1000),
                 .data(beat),
                 .size(DataSize::UINT512),
                 .intf(AxiPort::PORT_DMA_PCIS));

         tb.peek(.addr(DATA_WIN + 64'h0000_1000),
                 .data(rd_beat),
                 .size(DataSize::UINT512),
                 .intf(AxiPort::PORT_DMA_PCIS));

         compare_data(rd_beat, beat, DATA_WIN + 64'h0000_1000);
      end else begin
         $display("[%t] : +no_hbm_data given, HBM data window step skipped",
                  $realtime);
      end

      // A window transaction that reached HBM and came back must not have
      // left an AXI error behind it.
      tb.peek_ocl(.addr(CSR_STATUS), .data(csr_rd));
      if (csr_rd[STATUS_AXI_ERR]) begin
         $error("[%t] ***ERROR*** : STATUS.AXI_ERR set (STATUS = %0h)",
                $realtime, csr_rd[31:0]);
         error_count++;
      end

      #500ns;
      tb.power_down();

      report_pass_fail_status();

      $finish;
   end

endmodule
