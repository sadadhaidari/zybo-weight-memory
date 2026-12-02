# Run from the folder that contains the source files.
# Use GUI mode because show_schematic renders in the Vivado IDE.
set scripts [file normalize [file dirname [info script]]]
set src [file dirname $scripts]
set out [file join $src build schematics]
file mkdir $out
cd $out
create_project -in_memory -part xc7z020clg400-1
read_verilog -sv [list [file join $src bf16_codec.sv]]
read_verilog [list [file join $src top.v]]
synth_design -rtl -name rtl -top top -part xc7z020clg400-1
proc export_cells {name names} {
    set objects {}
    foreach name_in_netlist $names {
        set c [get_cells -quiet -filter "NAME == \"$name_in_netlist\""]
        if {[llength $c] != 1} {error "Expected one cell named $name_in_netlist"}
        lappend objects $c
    }
    show_schematic -name $name $objects
    foreach format {svg pdf} {
        write_schematic -force -name $name -format $format -scope all -orientation landscape $name.$format
    }
}
export_cells codec_encode [list {staging_reg[0]} enc]
export_cells codec_ram [list {transfer_reg[0]} payload_reg {ram_out_reg[0]}]
export_cells codec_decode [list {transfer_reg[0]} dec]
export_cells write_path [list {staging_reg[0]} enc transfer0_i transfer_i {transfer_reg[0]} payload_reg]
export_cells read_path [list payload_reg {ram_out_reg[0]} transfer0_i__1 transfer0_i__2 transfer_i {transfer_reg[0]} dec restored_i {restored_reg[0]}]
source [file join $scripts lane_export.tcl]
exit
