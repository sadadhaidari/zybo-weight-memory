set scripts [file normalize [file dirname [info script]]]
set src [file dirname $scripts]
set out [file join $src build schematics]
file mkdir $out
cd $out
create_project -in_memory -part xc7z020clg400-1
read_verilog -sv [list [file join $src bf16_codec.sv]]
read_verilog [list [file join $src top.v]]
synth_design -rtl -top top -part xc7z020clg400-1 -name rtl
set cells [get_cells -hierarchical *]
puts "FULL_HIERARCHY_CELLS [llength $cells]"
show_schematic -name entire_design [concat $cells [get_ports *]]
write_schematic -name entire_design -scope all -force -format svg -orientation landscape entire_design.svg
puts "EXPORTED_FULL_HIERARCHY"
exit
