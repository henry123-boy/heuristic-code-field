"""Decode one field and render the preview, or score all 100 Lego validation views."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

FIELDS = Path(__file__).resolve().parent / "fields"
BUDGETS = ("500B", "5kB", "6kB", "7kB", "8kB", "9kB", "10kB", "20kB", "30kB")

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
    parser.add_argument("budget", choices=BUDGETS)
    parser.add_argument("--val", type=Path, metavar="LEGO_DIR",
                        help="render and score the full validation split")
    args = parser.parse_args()

    if args.val:
        meta = json.loads((args.val / "transforms_val.json").read_text())
        frames = meta["frames"]
        if len(frames) != 100:
            parser.error("Expected the 100 Lego validation frames.")
        angle = meta["camera_angle_x"]
        poses = [(i, frame["transform_matrix"][:3]) for i, frame in enumerate(frames)]
    else:
        angle, poses = ANGLE_X, [(13, POSE)]

    # The original renderer imports the selected field as 'world'.
    sys.path.insert(0, str(FIELDS / args.budget))
    import renderer

    out = Path("out").resolve() / args.budget
    out.mkdir(parents=True, exist_ok=True)
    cameras = ((i, np.asarray(pose, dtype=np.float32)) for i, pose in poses)
    renderer.render(cameras, 400 / math.tan(angle / 2), str(out) + "/")
    if args.val:
        score(frames, args.val, out)
    else:
        print(out / "13.png")


if __name__ == "__main__":
    main()
