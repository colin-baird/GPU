# User place-and-route constraints for cl_gpu_soc on small_shell.
#
# EMPTY ON PURPOSE. This is the file the flow reads, and the plumbing-proof
# build (a 2-SM elaboration at roughly a sixth of the device) is run with no
# user floorplan at all, so that the first build measures the tool's own
# placement rather than ours.
#
# The 8-SM floorplan lives beside this file as
# small_shell_cl_pnr_user_8sm.xdc and is swapped in -- copied over this
# file -- for the 8-SM build. That file's own header states what it assumes;
# the package README's Floorplan section has the swap procedure.
