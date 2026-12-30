"""Cold-fit an exported C or D field from the 100 Chair training views."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=[a+k for a in "CD" for k in ("5","10","30")])
    p.add_argument("--data", type=Path, required=True, help="Chair folder containing transforms_train.json and train/")
    p.add_argument("--out", type=Path, help="new directory, defaults to runs/MODEL")
    a = p.parse_args()
    src = a.data.resolve()
    out = (a.out or Path("runs") / a.model).resolve()
    poses = src / "transforms_train.json"
    if not poses.is_file():
        p.error(f"missing {poses}")
    frames = json.loads(poses.read_text())["frames"]
    if len(frames) != 100:
        p.error("Expected 100 Chair training frames")
    pictures = []
    for i, f in enumerate(frames):
        file = (src / f["file_path"]).with_suffix(".png").resolve()
        if file != src / "train" / f"r_{i}.png" or not file.is_file():
            p.error(f"expected train/r_{i}.png at frame {i}")
        pictures.append(file)
    if out.exists():
        p.error("choose a new --out directory to preserve earlier results")
    import torch
    if not torch.cuda.is_available():
        p.error("refitting requires CUDA. Use render.py for CPU replay")
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="1")
    nvidia = Path(torch.__file__).resolve().parent.parent / "nvidia"
    if (nvidia / "cuda_runtime/include").is_dir() and not env.get("CUDA_PATH"):
        env["CUDA_PATH"] = str(nvidia / "cuda_runtime")
    libs = [str(x) for x in nvidia.glob("*/lib") if x.is_dir()]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    root = out / "data/train"
    (root / "train").mkdir(parents=True)
    shutil.copyfile(poses, root / poses.name)
    for img in pictures:
        shutil.copyfile(img,root / "train" / img.name)
    for f in (HERE / "fit").iterdir():
        if f.suffix in {".py",".cu"}:
            shutil.copyfile(f,out / f.name)
    shutil.copyfile(HERE.parent / "renderer.py",out / "renderer.py")

    def run(*args):
        subprocess.run([sys.executable,"-Bu",*args],cwd=out,env=env,check=True)

    run("fit.py","chair","train","192,1000","320,2200","448,3200")
    run("tsdf.py","chair_448","surface","train",".5","2.5",".05",".1")
    run("threshold.py" if a.model[0]=="C" else "full.py",a.model[1:],a.model)
    field = out / "models" / a.model / "world.py"
    print(field,field.stat().st_size,"bytes")


if __name__ == "__main__":
    main()
