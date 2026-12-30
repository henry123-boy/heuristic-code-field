"""Render a bundled Lego or Chair field, or score it on a local dataset."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np

FIELDS = Path(__file__).resolve().parent / "fields"
BUDGETS = ("500B", "5kB", "6kB", "7kB", "8kB", "9kB", "10kB", "20kB", "30kB")

CHAIR = FIELDS.parent / "chair"
CHAIR_MODELS = tuple(a+k for a in "ABCD" for k in ("5", "10", "30"))

# NeRF Synthetic Lego, validation view 13. Camera inputs are shared across models.
ANGLE_X = 0.6911112070083618
POSE = [
    [-0.6019922494888306, -0.40441083908081055, 0.6885181069374084, 2.775505304336548],
    [0.7985019087791443, -0.3048861622810364, 0.5190752148628235, 2.092459201812744],
    [0.0, 0.8622623085975647, 0.5064619779586792, 2.0416135787963867],
]


def score(frames, root, out):
    from PIL import Image

    rows = []
    for i, frame in enumerate(frames):
        rgba = np.asarray(Image.open(root / (frame["file_path"] + ".png")).convert("RGBA")) / 255.
        target = 1 + (rgba[..., :3] - 1) * rgba[..., 3:]
        pred = np.asarray(Image.open(out / f"{i}.png").convert("RGB")) / 255.
        error = ((target - pred) ** 2).mean(axis=2)
        rows.append([error.mean(), error[rgba[..., 3] > .5].mean()])
    full, fg = (-10 * np.log10(rows)).mean(axis=0)
    print(f"Mean PSNR: {full:.4f} dB   Foreground: {fg:.4f} dB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("budget", choices=BUDGETS + CHAIR_MODELS)
    parser.add_argument("--field", type=Path, help="use this trusted world.py with the chosen scene camera")
    data = parser.add_mutually_exclusive_group()
    for name in ("val", "test"):
        data.add_argument("--"+name, type=Path, metavar="SCENE_DIR",
                          help="render and score this split from the scene directory")
    args = parser.parse_args()

    chair = args.budget in CHAIR_MODELS
    directory = (CHAIR / "models" if chair else FIELDS) / args.budget
    if args.field is not None:
        if args.field.name != "world.py" or not args.field.is_file():
            parser.error("--field needs a path to an existing world.py")
        directory = args.field.resolve().parent
    split = "val" if args.val else "test"
    root = args.val or args.test
    if root:
        meta = json.loads((root / f"transforms_{split}.json").read_text())
        frames = meta["frames"]
        if len(frames) != (100 if args.val else 200):
            parser.error(f"Unexpected number of {split} frames")
        angle = meta["camera_angle_x"]
        poses = [(i, frame["transform_matrix"][:3]) for i, frame in enumerate(frames)]
    elif chair:
        camera = json.loads((CHAIR / "camera.json").read_text())
        angle, poses = camera["camera_angle_x"], [(13, camera["pose"])]
    else:
        angle, poses = ANGLE_X, [(13, POSE)]

    # The original renderer imports the selected field as 'world'.
    import importlib.util
    spec = importlib.util.spec_from_file_location("world", directory / "world.py")
    field = importlib.util.module_from_spec(spec)
    sys.modules["world"] = field
    spec.loader.exec_module(field)
    import renderer

    out = Path("out").resolve() / (args.budget if not args.field else args.budget+"-custom")
    out.mkdir(parents=True, exist_ok=True)
    cameras = ((i, np.asarray(pose, dtype=np.float32)) for i, pose in poses)
    renderer.render(cameras, 400 / math.tan(angle / 2), str(out) + "/")
    if root:
        score(frames, root, out)
    else:
        print(out / "13.png")


if __name__ == "__main__":
    main()
