// bus_pkg — the AXI3 port bundles of the F2 memory path (spec §5.6.2): axi3_req_t carries
// every signal a master drives, axi3_rsp_t every signal the slave drives.
// No sim counterpart.
//
// Invariants:
//   1. AXI3_DATA_W / AXI3_STRB_W equal lsu_pkg's AVL_DATA_W / AVL_BE_W (packages cannot
//      reference each other; rtl_coding_standard.md § Packages). Checked: cl_core BAD_BUS.
//   2. AXI3_ADDR_W / AXI3_ID_W equal cl_core's AXI_ADDR_W / AXI_ID_W. Checked: cl_core BAD_BUS.
package bus_pkg;

    localparam int unsigned AXI3_ADDR_W = 34;   // 16 GB of HBM
    localparam int unsigned AXI3_ID_W   = 6;
    localparam int unsigned AXI3_DATA_W = 256;  // one pseudo-channel port
    localparam int unsigned AXI3_STRB_W = AXI3_DATA_W / 8;

    // An AR or AW command.
    typedef struct packed {
        logic [AXI3_ADDR_W-1:0] addr;
        logic [3:0]             len;
        logic [2:0]             size;
        logic [1:0]             burst;
        logic [AXI3_ID_W-1:0]   id;
    } axi3_ax_t;

    typedef struct packed {
        logic [AXI3_DATA_W-1:0] data;
        logic [AXI3_STRB_W-1:0] strb;
        logic                   last;
        logic [AXI3_ID_W-1:0]   id;
    } axi3_w_t;

    typedef struct packed {
        logic [AXI3_DATA_W-1:0] data;
        logic [1:0]             resp;
        logic                   last;
        logic [AXI3_ID_W-1:0]   id;
    } axi3_r_t;

    typedef struct packed {
        logic [1:0]           resp;
        logic [AXI3_ID_W-1:0] id;
    } axi3_b_t;

    typedef struct packed {
        logic     ar_valid;
        axi3_ax_t ar;
        logic     aw_valid;
        axi3_ax_t aw;
        logic     w_valid;
        axi3_w_t  w;
        logic     r_ready;
        logic     b_ready;
    } axi3_req_t;

    typedef struct packed {
        logic    ar_ready;
        logic    aw_ready;
        logic    w_ready;
        logic    r_valid;
        axi3_r_t r;
        logic    b_valid;
        axi3_b_t b;
    } axi3_rsp_t;

endpackage
