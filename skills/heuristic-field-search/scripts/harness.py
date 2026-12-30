#!/usr/bin/env python3
"""Instantiate a standalone Surface Nets / Cycles experiment in a new directory."""
from pathlib import Path
import argparse, hashlib, json, re, shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--scene",required=True)
    p.add_argument("--caps",type=int,nargs="+",required=True)
    p.add_argument("--counts",type=int,nargs=3,metavar=("TRAIN","VAL","TEST"),default=[100,100,200])
    p.add_argument("--history",choices=["fresh","replay"],required=True)
    a=p.parse_args()
    if not re.fullmatch("[a-z0-9][a-z0-9_-]*",a.scene):
        p.error("Use a lowercase scene identifier")
    if min(a.caps+a.counts)<1 or sorted(set(a.caps))!=a.caps:
        p.error("Use positive counts and strictly increasing caps")
    here=Path(__file__).resolve().parent
    src=here.parent/"assets"/"surface800"
    counts=dict(zip(("train","val","test"),a.counts))
    a.root.mkdir(parents=True,exist_ok=False)
    for f in sorted(src.glob("*.py")):
        code=f.read_text()
        if f.name=="evaluate.py":
            code=code.replace("__SCENE__",a.scene).replace('COUNT = {"train": 100, "val": 100, "test": 200}',"COUNT = "+repr(counts))
        (a.root/f.name).write_text(code)
    shutil.copytree(src.parent/"search",a.root/"search",ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(here/"ladder.py",a.root/"ladder.py")
    contract=dict(scene=a.scene,history=a.history,counts=counts,caps=a.caps,format="surface800-v1",
                  scope="NumPy world.py including decoder and embedded parameters. External renderer, cameras and offline fitting excluded.",
                  test_policy="all declared controls, frontier selected on validation",
                  renderer_sha256=hashlib.sha256((a.root/'renderer.py').read_bytes()).hexdigest())
    (a.root/"experiment.json").write_text(json.dumps(contract,indent=2)+"\n")
    (a.root/"models").mkdir()
    print(a.root.resolve())
    print("Stage train only. Put reviewed fields under models/NAME/world.py. Run python run.py --help.")


if __name__=="__main__":
    main()
