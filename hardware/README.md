# Zybo Z7-20 memory circuit

`bf16_codec.sv` packs and restores 32 weights at a time. `top.v` connects that circuit to 4,096 bytes of weight RAM and 85 four-byte lookup entries. The PC can request any stored group by its slot number. The board returns all 64 original bytes. The language model runs on the PC.

Run these commands from the root of this repository.

## Test the circuit without a board

Install Python and Icarus Verilog with `iverilog` and `vvp` on PATH.

```sh
python hardware/sim/run.py
```

The first test runs the original 68,056 vectors, including all possible 16-bit weight patterns. It checks the packed bits and restored weights, stalls, reset and invalid frames. The second simulates a real board trace through the full RAM controller. It checks the 12 written words, 12 read words and all 64 restored bytes. The testbench supplies the host commands in place of the physical JTAG cable.

The complete test vectors are in `sim/vectors.txt.gz`. The physical board tests read the 1,496 model groups in `model_vectors.txt`. The [original generator](../software/make_rtl_vectors.py) regenerates the full set from the Qwen GGUF and its archive manifest. The [model license](sim/Qwen-license.txt) covers the sampled weights. For the earlier logic-only synthesis in Yosys, run `yosys -s synth.ys` from `hardware/sim`.

`early/` holds the first proposal's fixed-precision multiply-and-accumulate circuit, the packed arithmetic experiment and the later Rice codec for Q8 weights. These were separate experiments before we chose the BF16 design for the Zybo. Run their testbenches with `python hardware/sim/run.py --early`. Their test vectors are included.

## Build the board circuit

We used Vivado 2026.2 with Zynq-7000 device support. In a Vivado command prompt:

```sh
vivado -mode batch -source hardware/build.tcl
```

Vivado writes `hardware/build/top.bit` and timing, routing, resource and design-rule reports. For the editable source project, run `vivado -mode gui -source hardware/open_project.tcl`. For all connections in the controller, encoder and decoder, run `vivado -mode gui -source hardware/schematics/full_modules.tcl`. For the write and read paths, use `hardware/schematics/schematics.tcl`. The diagrams land in `hardware/build/schematics`.

The rebuilt design routed all 16,593 nets and met timing. Its configuration bytes matched the image used for the board experiments. Vivado also writes the build time in the file header. To compare just the part the programmer sends, start at the sync word:

```sh
python -c "from pathlib import Path; import hashlib; d=Path('hardware/build/top.bit').read_bytes(); print(hashlib.sha256(d[d.index(bytes.fromhex('aa995566')):]).hexdigest())"
```

Our configuration SHA-256 was `b7a400f646f480bb4cf78cf8f73cecf7ac5b8fffd54092c7724ae2ab5555cbe2`.

## Run the physical tests

Connect the Zybo's PROG/UART USB port to a Windows PC with the FTDI D2XX driver. Set `$channel` to the FTDI serial for channel A of your board.

```powershell
$channel = Read-Host 'FTDI channel A serial'
python hardware/program.py $channel hardware/build/top.bit
python hardware/verify_board.py $channel hardware/build/results
python hardware/trace.py $channel hardware/build/results
python hardware/control.py $channel hardware/build/results
python hardware/time_reads.py $channel hardware/build/results/host_timing.json
```

Programming loads the new design into volatile FPGA memory. The tests reuse that design's RAM. `verify_board.py` compares each payload word, lookup entry and returned weight to a Python reference, fills the bank in both formats, and checks invalid addresses. `trace.py` appends one group and records its address. `control.py` stores the same group raw and compares both readbacks. A fresh bank assigns slot 0. The report's original trace used slot 64 because 64 groups were already in the bank. `time_reads.py` times five pairs of 64 reads over USB.

The [experiment records](../experiments/records/) contain the original measurements.

The [earlier prototypes](early/), [openXC7 build](openxc7/) and [unrouted SKY130 placement study](sky130/) are also here. The final Zybo build uses the Vivado flow above.
