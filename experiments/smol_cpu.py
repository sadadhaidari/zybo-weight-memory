"""Run the original RAM, generation and bit-by-bit checks on SmolLM2."""
from pathlib import Path
import argparse
import json
import subprocess
import sys

from paths import HERE, RUNS, SOFTWARE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="SmolLM2-135M converted to BF16 GGUF")
    parser.add_argument("--out", type=Path, default=RUNS/"smol-cpu")
    parser.add_argument("--cap", type=int, default=1_130_000_000,
                        help="Private committed bytes per Windows process; this was the cap on the original PC.")
    args = parser.parse_args()
    model = args.model.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    options = ["--model",str(model),"--out",str(out)]
    subprocess.run([sys.executable,str(SOFTWARE/"prepare_exponent_archive.py"),*options],check=True)
    with (out/"native-byte-validation.log").open("wb") as log:
        subprocess.run([str(SOFTWARE/"build/bin/validate_native.exe"),str(model),str(out/"weights.rqr")],
                       stdout=log,check=True)
    tests = [
        ("raw","raw",8,[]),("compressed","packed",8,[]),
        ("raw","months-raw",4,["--prompt","January, February, March, April,"]),
        ("compressed","months-compressed",4,["--prompt","January, February, March, April,"]),
        ("raw","cap-raw",8,["--memory-limit",str(args.cap)]),
        ("compressed","cap-compressed",8,["--memory-limit",str(args.cap)]),
    ]
    cap_result = {"calibrated_limit_bytes":args.cap}
    for mode, tag, steps, extra in tests:
        with (out/f"{tag}.log").open("wb") as log:
            run = subprocess.run([sys.executable,str(SOFTWARE/"bench_runtime.py"),*options,
                                  "--mode",mode,"--tag",tag,"--steps",str(steps),"--threads","2",*extra],
                                 stdout=log,stderr=subprocess.STDOUT)
        if tag.startswith("cap-"):
            cap_result[tag] = run.returncode
        else:
            run.check_returncode()
    (out/"cap-exit.json").write_text(json.dumps(cap_result,indent=2)+"\n",encoding="utf-8")
    if cap_result["cap-raw"]==0 or cap_result["cap-compressed"]!=0:
        raise SystemExit(f"The measured cap outcome on this machine differs. See {out/'cap-exit.json'}.")
    subprocess.run([sys.executable,str(HERE/"compare_cpu_runs.py"),str(out)],check=True)


if __name__=="__main__":
    main()
