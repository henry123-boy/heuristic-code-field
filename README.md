# Heuristic Code Field

How much of a 3D scene fits in a Python file? On NeRF Synthetic **Lego**, a **29,879-byte** field reaches **30.035 dB** on 100 validation views at 800 × 800.

| 496 B | 9,926 B | 29,879 B |
|:---:|:---:|:---:|
| ![Coarse silhouette](previews/500B.png) | ![Tracks and bucket](previews/10kB.png) | ![Studs and individual track links](previews/30kB.png) |

All three renders use validation camera 13. The 496 B field keeps the silhouette. Look at the track links and the holes in the lifting arms as the budget grows.

## Render

Use Python 3.11 in a fresh environment. The preview needs no dataset or checkpoint.

```sh
python -m pip install -r requirements.txt
python render.py 10kB
```

Open `out/10kB/13.png`. Replace `10kB` with any folder name under [fields](fields). To score all 100 views, point the script at the [NeRF Synthetic](https://www.matthewtancik.com/nerf) Lego directory containing `transforms_val.json` and `val/`.

```sh
python render.py 30kB --val /path/to/nerf_synthetic/lego
```

## Rate–distortion ladder

| Budget | Bytes | CP terms | PSNR (dB) | Foreground (dB) |
|---|---:|---:|---:|---:|
| [500 B](fields/500B/world.py) | 496 | 19 | 18.404 | 14.135 |
| [5 kB](fields/5kB/world.py) | 4,959 | 96 | 23.523 | 19.033 |
| [6 kB](fields/6kB/world.py) | 5,988 | 96 | 23.883 | 19.449 |
| [7 kB](fields/7kB/world.py) | 6,920 | 96 | 25.041 | 20.500 |
| [8 kB](fields/8kB/world.py) | 7,697 | 96 | 25.501 | 20.931 |
| [9 kB](fields/9kB/world.py) | 8,950 | 96 | 25.651 | 21.119 |
| [10 kB](fields/10kB/world.py) | 9,926 | 128 | 26.669 | 22.038 |
| [20 kB](fields/20kB/world.py) | 19,952 | 160 | 28.627 | 23.906 |
| [30 kB](fields/30kB/world.py) | 29,879 | 160 | 30.035 | 25.268 |

Each link opens the exact `world.py` used for that row. Bytes include the decoder and all scene parameters. Camera poses, libraries and the shared [renderer](renderer.py) are excluded. One kB is 1,000 bytes.

## How it works

We searched over curve representations, quantization and decoding rules, then fitted the coefficients to posed images. Each term in the CP tensor decomposition multiplies three one-dimensional functions, one per spatial axis. Geometry and color share these products. The smallest field uses 19 mirrored, separable logistic windows and static RGB. Larger fields decode quantized curves and use a small nonlinear network to predict vertex color and directional coefficients.

With NumPy installed, run this inside any field directory.

```python
from world import P
s, r, g, b = P(0., 0., .2, .6, .2)
```

The last two arguments are azimuth and polar angle in radians. The 496 B field ignores both. The surface is at `s = 0`, with positive values inside. The renderer extracts it with Surface Nets and uses Blender Cycles at 8 samples per pixel.

## Evaluation

We used the same 100 training views throughout. We selected the best measured candidate per budget using the 100 validation views. Scores are the mean of [per-view RGB PSNR](psnr.csv) on white, with foreground restricted to reference alpha above 0.5. The 200 test images were excluded from this comparison.

Going from 10 to 30 kB improved mean PSNR by 3.366 dB. These are single-scene results across several model variants.

## Editable Blender meshes

[Download the three models and code](https://github.com/henry123-boy/heuristic-code-field/releases/download/blender-v1/lego-blender.zip) or [compare the meshes and standalone Python programs](blender/). Each `.blend` opens with an editable triangle mesh, vertex colors and camera 13. The mesh programs include their own renderer and camera poses, so their byte counts are separate from the field ladder.
