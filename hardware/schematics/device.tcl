set out [file normalize [file join [file dirname [info script]] .. build]]
cd $out
open_checkpoint routed.dcp
set enc_cells [get_cells -hier -filter {NAME =~ enc/* && IS_PRIMITIVE}]
set dec_cells [get_cells -hier -filter {NAME =~ dec/* && IS_PRIMITIVE}]
set rams [get_cells -hier -filter {REF_NAME =~ RAMB*}]
highlight_objects -rgb {42 166 233} $enc_cells
highlight_objects -rgb {245 139 56} $dec_cells
highlight_objects -color magenta $rams
puts "DEVICE_CAPTURE_READY"
set out [open routed_ram.txt w]
foreach c $rams {puts $out "$c [get_property REF_NAME $c] [get_property LOC $c]"}
close $out
