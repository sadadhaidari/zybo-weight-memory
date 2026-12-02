# Build from any working directory. The generated project files stay in hardware/build.
set src [file normalize [file dirname [info script]]]
set out [file join $src build]
file mkdir $out
cd $out
set part xc7z020clg400-1
set_param general.maxThreads 8
read_verilog -sv [list [file join $src bf16_codec.sv]]
read_verilog [list [file join $src top.v]]
read_xdc [list [file join $src zybo.xdc]]
read_xdc [list [file join $src timing.xdc]]
synth_design -part $part -top top -flatten_hierarchy rebuilt
write_checkpoint -force synthesized.dcp
report_utilization -hierarchical -file synthesized_hierarchy.rpt
opt_design
place_design
phys_opt_design
route_design
write_checkpoint -force routed.dcp
report_route_status -file route.rpt
report_utilization -file utilization.rpt
report_utilization -hierarchical -file hierarchy.rpt
report_timing_summary -report_unconstrained -file timing.rpt
report_clocks -file clocks.rpt
report_drc -file drc.rpt
write_bitstream -force top.bit
puts "VIVADO_BOARD_BUILD_OK"
exit
