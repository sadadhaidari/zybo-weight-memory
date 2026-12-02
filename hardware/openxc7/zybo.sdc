create_clock -period 8 [get_ports sysclk]
create_clock -period 64 [get_nets clk]
create_clock -period 333.333 [get_nets drck]
create_clock -period 333.333 [get_nets update]
