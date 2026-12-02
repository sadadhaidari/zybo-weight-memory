# Open an editable Vivado project around the exact submitted source files.
# vivado -mode gui -source open_project.tcl
set folder [file normalize [file dirname [info script]]]
set proj_dir [file join $folder vivado_project]
set project_file [file join $proj_dir zybo_compressed_memory.xpr]
if {[file exists $project_file]} {
    open_project $project_file
} else {
    create_project zybo_compressed_memory $proj_dir -part xc7z020clg400-1
    add_files -norecurse [list [file join $folder bf16_codec.sv] [file join $folder top.v]]
    set_property top top [current_fileset]
    add_files -fileset constrs_1 -norecurse [list [file join $folder zybo.xdc] [file join $folder timing.xdc]]
    update_compile_order -fileset sources_1
}
