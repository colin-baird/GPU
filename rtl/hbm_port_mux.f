# hbm_port_mux (the 2:1 AXI3 owner mux on the HBM port SM 0 channel 0 shares
# with the host data window; ownership moves only at idle - spec 5.6.2,
# 6.7 at soc scope) - canonical file list.
core/lsu_pkg.sv
common/sync_2ff.sv
core/hbm_port_mux.sv
