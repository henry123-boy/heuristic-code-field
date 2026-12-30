"""Query a bundled Chair field using NumPy only."""
import argparse
import importlib.util
from pathlib import Path

root = Path(__file__).resolve().parent / "models"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", choices=sorted(p.parent.name for p in root.glob("*/world.py")))
parser.add_argument("point", type=float, nargs=5, metavar="X_Y_Z_AZ_POL")
args = parser.parse_args()
src = root / args.model / "world.py"
spec = importlib.util.spec_from_file_location("world",src)
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
print("bytes",src.stat().st_size,"[surface, red, green, blue]",w.P(*args.point))
