"""Read posed training images only. Coordinates follow the NeRF Synthetic convention."""
import json, math
from pathlib import Path
import numpy as np
from PIL import Image


def read(mode, images=True):
    if mode != 'train':
        raise ValueError("Fitting can access train only")
    root = Path('data/train')
    info = json.loads((root/'transforms_train.json').read_text())
    frames = info['frames']
    poses = np.array([frame['transform_matrix'] for frame in frames], np.float64)
    if poses.shape != (len(frames),4,4) or not np.isfinite(poses).all():
        raise ValueError('Invalid training poses')
    focal = 400/math.tan(info['camera_angle_x']/2)
    pixels = None
    if images:
        pixels = np.stack([np.asarray(Image.open(root/'train'/f'r_{i}.png')) for i in range(len(frames))])
        if pixels.shape != (len(frames),800,800,4):
            raise ValueError('Use native 800x800 RGBA')
    return list(range(len(frames))), pixels, poses, focal
