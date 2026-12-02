# Unrouted chip placement study

We used Yosys to map the same controller to SKY130 cells. KLayout placed those cells beside a reference SRAM with 1,024 words of 32 bits. This experiment shows the area and position of the parts. Chip wiring, power, timing closure and fabrication were outside the study. The final board results come from Vivado.

From this directory, put Yosys on your PATH. On Windows, use the OSS CAD Suite shell so ABC and the Yosys libraries are available. Then run:

```shell
python -m pip install klayout matplotlib pillow
python fetch_cells.py
python map_core.py
python place.py
python gate.py
```

`build/core.oas` contains the placement. `build/placement.json` gives the cell counts and positions. `gate.py` draws the teaching view of one NAND cell. After [the openXC7 build](../openxc7), `annotate.py` labels the placement and draws the corresponding FPGA tile view from its FASM file. That last illustration uses Arial Bold on Windows.

The [SKY130 cell library](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/2ad285f9e2d80d1ead74e5ac90c0c4c018e2924f/flow/platforms/sky130hd) and [SRAM22 geometry](https://github.com/ucb-substrate/sram22_sky130_macros/tree/de0a9a7cdabf941c807a5ab35864f80d97fccfea/sram22_1024x32m8w8) are separate downloads. The download script checks their hashes.
