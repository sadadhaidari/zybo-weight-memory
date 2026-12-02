"""Shared locations for the experiment scripts."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
HARDWARE = HERE.parent / "hardware"
SOFTWARE = HERE.parent / "software"
RECORDS = HERE / "records"
RUNS = HERE / "runs"
sys.path[:0] = [str(HARDWARE), str(SOFTWARE)]
