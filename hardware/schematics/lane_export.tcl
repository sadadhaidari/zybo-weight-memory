set fd [open lane_trace.txt w]
set chosen ""
set subs [get_cells -hier -filter {REF_NAME =~ RTL_SUB* && NAME =~ enc/*}]
foreach sub $subs {
    set ipins [get_pins -of_objects $sub -filter {DIRECTION == IN}]
    foreach ip $ipins {
        set ns [get_nets -segments -of_objects $ip]
        foreach n $ns {
            if {[string equal [get_property NAME $n] {enc/in_data[7]}] || [string equal [get_property NAME $n] {staging[7]}]} {set chosen $sub; break}
        }
        if {$chosen ne ""} break
    }
    if {$chosen ne ""} break
}
if {$chosen eq ""} {puts $fd "Could not isolate lane 0"; set chosen [lindex $subs 0]}
puts $fd "Subtraction cell $chosen"
set frontier [list $chosen]
set result $frontier
for {set level 0} {$level < 3} {incr level} {
    set next {}
    foreach c $frontier {
        set outs [get_pins -quiet -of_objects $c -filter {DIRECTION == OUT}]
        foreach op $outs {
            set n [get_nets -quiet -of_objects $op]
            foreach sink [get_pins -quiet -of_objects $n -filter {DIRECTION == IN}] {
                set child [get_cells -quiet -of_objects $sink]
                if {$child eq "" || [lsearch -exact $result $child] >= 0} continue
                set ref [get_property REF_NAME $child]
                if {![regexp {^RTL_(GEQ|LT|AND|MUX7$)} $ref]} continue
                lappend result $child
                lappend next $child
                puts $fd "$op -> $sink ($ref)"
            }
        }
    }
    set frontier $next
}
puts $fd "cells $result"
close $fd
if {[llength $result]>=4} {
    show_schematic -name exponent_rule $result
    write_schematic -force -name exponent_rule -format svg -scope all -orientation landscape exponent_rule.svg
    write_schematic -force -name exponent_rule -format pdf -scope all -orientation landscape exponent_rule.pdf
}
