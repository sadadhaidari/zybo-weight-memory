"""Run the codec and RAM controller tests with Icarus Verilog."""
import argparse
import gzip
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ivl-dir", help="Optional Icarus compiler back-end directory")
    parser.add_argument("--early", action="store_true", help="Run the earlier precision and Rice prototypes instead")
    args = parser.parse_args()
    sim = Path(__file__).resolve().parent
    hardware = sim.parent
    compiler = ["iverilog", "-g2012"]
    if args.ivl_dir:
        compiler += ["-B", str(Path(args.ivl_dir).absolute())]

    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        if args.early:
            source_dir = hardware / "early"
            vector_dir = folder / "results"
            vector_dir.mkdir()
            rice = ["q8_lossless_encoder.sv", "q8_lossless_decoder.sv", "bitstream_packer.sv", "lossless_memory_codec.sv"]
            cases = [
                ("tb_fixed_precision_mac", ["fixed_precision_mac.sv"], "PASS: result=-1760"),
                ("tb_packed_block_mac", ["packed_block_mac.sv"], "PASS cases=4568 "),
                ("tb_q8_lossless_encoder", rice, "PASS lossless_cases=5680 "),
                ("tb_compressed_ram", rice, "PASS compressed_RAM_blocks=5680 "),
            ]
        else:
            source_dir = sim
            vector_dir = folder
            cases = [
                ("tb_bf16_codec", [hardware / "bf16_codec.sv"], "PASS cases=68056 "),
                ("tb", [hardware / "top.v", hardware / "bf16_codec.sv"], "PASS 12 writes; 12 reads;"),
            ]
        for archive in source_dir.glob("*.txt.gz"):
            with gzip.open(archive, "rb") as source:
                with (vector_dir / archive.stem).open("wb") as output:
                    shutil.copyfileobj(source, output)
        for top, rtl, expected in cases:
            image = top + ".vvp"
            bench = "trace_tb.sv" if top == "tb" else top + ".sv"
            subprocess.run(compiler + ["-s", top, "-o", image, source_dir / bench]
                           + [source_dir / name for name in rtl], cwd=folder, check=True)
            run = subprocess.run(["vvp", image], cwd=folder, text=True,
                                 stdout=subprocess.PIPE)
            if run.returncode or expected not in run.stdout:
                raise RuntimeError(run.stdout)
            print(next(line for line in run.stdout.splitlines() if line.startswith("PASS")))


if __name__ == "__main__":
    main()
