set scripts [file normalize [file dirname [info script]]]
set src [file dirname $scripts]
set out [file join $src build schematics]
file mkdir $out
cd $out
create_project -in_memory -part xc7z020clg400-1
read_verilog -sv [list [file join $src bf16_codec.sv]]
read_verilog [list [file join $src top.v]]
synth_design -rtl -top top -part xc7z020clg400-1 -name rtl
set report [open scope.txt w]
foreach {page module} {top_level {} encoder enc decoder dec} {
    current_instance
    if {$module ne ""} {current_instance $module}
    set allcells [get_cells *]
    puts $report "$page: [llength $allcells] cells; [llength [get_nets *]] nets"
    flush $report
    set objs $allcells
    if {$module eq ""} {set objs [concat $objs [get_ports *]]}
    show_schematic -name $page $objs
    write_schematic -force -name $page -scope all -orientation landscape -format svg $page.svg
    puts "WRITTEN $page"
}
close $report
exit
