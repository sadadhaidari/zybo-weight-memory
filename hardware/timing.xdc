# 125 MHz board input, div-by-eight core driven from the same clock.
create_clock -name osc125 -period 8.000 [get_ports sysclk]
create_generated_clock -name core -source [get_ports sysclk] -divide_by 8 [get_pins core_clock/O]
# The USER1 bridge issues sequential commands and holds each mailbox until serviced.
# The three-register request synchronizer is marked ASYNC_REG in the source.
create_clock -name drck -period 333.333 [get_pins tap/DRCK]
create_clock -name update -period 333.333 [get_pins tap/UPDATE]
set_clock_groups -asynchronous -group [get_clocks {osc125 core}] -group [get_clocks {drck update}]
