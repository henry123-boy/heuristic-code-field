"""Render any frozen field at indices of a NeRF Synthetic transforms JSON.
No reference pixels required. Example:
python replay.py models/B10/world.py transforms_test.json 13 26 --out render
"""
import argparse, importlib.util, json, math, sys
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("field",type=Path)
    p.add_argument("poses",type=Path)
    p.add_argument("frames",type=int,nargs="+")
    p.add_argument("--out",type=Path,default=Path("render"))
    args = p.parse_args()
    spec=importlib.util.spec_from_file_location("world",args.field)
    w=sys.modules["world"]=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    import renderer
    src=json.loads(args.poses.read_text())
    args.out.mkdir(parents=True,exist_ok=True)
    ids=[(i,src['frames'][i]['transform_matrix'][:3]) for i in args.frames]
    renderer.render(ids,400/math.tan(src['camera_angle_x']/2),str(args.out.resolve())+"/")
if __name__=='__main__': main()
