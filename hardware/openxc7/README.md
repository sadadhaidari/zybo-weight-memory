# Earlier openXC7 build

Before moving the project to Vivado, we built the same controller with Yosys and openXC7. The script uses the RTL and pin constraints from the parent directory. The clock constraints for this flow are in `zybo.sdc`.

On Windows, install [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build) and extract the [openXC7 Windows toolchain](https://github.com/cavearr/toolchain-openxc7-releases/releases). We used Yosys 0.70+221 and the November 19, 2026 openXC7 build. From this folder, run:

```powershell
./build.ps1 -Oss 'C:/tools/oss-cad-suite' -OpenXC7 'C:/tools/openxc7'
```

The output bitstream and routing report are in `build/`. The exact tool revisions are in [toolchain.json](toolchain.json). Use the [Vivado build](../) to reproduce the final presentation's circuit.
