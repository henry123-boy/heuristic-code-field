# Heuristic Code Field

Each `world.py` stores a 3D scene as a short NumPy program. It returns a surface value and RGB at a point. The same Blender renderer makes images from every field.

## Fit a new scene

The [search kit](skills/) takes posed NeRF Synthetic images, fits compact fields, runs a second round from training errors and exports a byte versus PSNR ladder. The [agent skill](skills/heuristic-field-search/SKILL.md) includes a blind proposal protocol and a way to add new algorithms. Training needs CUDA. Replaying a published field only needs a CPU.

## Run a preview

Use Python 3.11 on Linux. Both previews use a bundled camera and need no dataset, training or checkpoint.

```sh
git clone https://github.com/henry123-boy/heuristic-code-field.git
cd heuristic-code-field
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python render.py D5
```

Open `out/D5/13.png`. For Lego run `python render.py 10kB`. For a point query with just NumPy run `python chair/query.py D5 0 0 0 0 1.57`.

On a minimal Debian or Ubuntu image, Blender may need system libraries. If `import bpy` reports a missing shared library, install the runtimes and retry.

```sh
sudo apt-get install libgl1 libx11-6 libxrender1 libxxf86vm1 libxfixes3 libxi6 libxkbcommon0 libgomp1 libxext6 libsm6 libice6
```

## Chair · can we replace CP?

[Four representations, three budgets](chair/) · [Per-view scores](chair/per-view.csv) · [Agent skill and evaluation harness](skills/)

| CP · 4,965 B | Oriented kernels · 4,734 B | Hinge · 9,610 B | Hinge · 24,121 B |
|:---:|:---:|:---:|:---:|
| ![B5](previews/chair-B5.png) | ![D5](previews/chair-D5.png) | ![C10](previews/chair-C10.png) | ![C30](previews/chair-C30.png) |

All previews use validation camera 13. At 5 kB, oriented kernels saved 231 bytes and improved mean **test** PSNR by 0.035 dB over the adapted CP baseline. CP led at 10 and 30 kB. The [Chair study](chair/) includes the exact 12 programs, new C/D fitting recipes, limitations and commands to check 3,600 measurements.

## Lego · how much fits in a Python file?

On NeRF Synthetic **Lego**, a **29,879-byte** field reaches **30.035 dB** on 100 validation views at 800 × 800.

| 496 B | 9,926 B | 29,879 B |
|:---:|:---:|:---:|
| ![Coarse silhouette](previews/500B.png) | ![Tracks and bucket](previews/10kB.png) | ![Studs and individual track links](previews/30kB.png) |

All three renders use validation camera 13. The 496 B field keeps the silhouette. Look at the track links and the holes in the lifting arms as the budget grows.

Run `python render.py 10kB` and open `out/10kB/13.png`. Replace `10kB` with any folder name under [fields](fields). To score all 100 views, point the script at the [NeRF Synthetic](https://www.matthewtancik.com/nerf) Lego directory containing `transforms_val.json` and `val/`.

```sh
python render.py 30kB --val /path/to/nerf_synthetic/lego
```

### Lego validation ladder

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

### How the Lego fields work

We searched over curve representations, quantization and decoding rules, then fitted the coefficients to posed images. Each term in the CP tensor decomposition multiplies three one-dimensional functions, one per spatial axis. Geometry and color share these products. The smallest field uses 19 mirrored, separable logistic windows and static RGB. Larger fields decode quantized curves and use a small nonlinear network to predict vertex color and directional coefficients.

With NumPy installed, run this inside any field directory.

```python
from world import P
s, r, g, b = P(0., 0., .2, .6, .2)
```

The last two arguments are azimuth and polar angle in radians. The 496 B field ignores both. The surface is at `s = 0`, with positive values inside. The renderer extracts it with Surface Nets and uses Blender Cycles at 8 samples per pixel.

### Lego evaluation

We used the same 100 training views throughout. We selected the best measured candidate per budget using the 100 validation views. Scores are the mean of [per-view RGB PSNR](psnr.csv) on white, with foreground restricted to reference alpha above 0.5. The 200 test images were excluded from this comparison.

Going from 10 to 30 kB improved mean PSNR by 3.366 dB. These are single-scene results across several model variants.

## Editable Blender meshes

[Download the three models and code](https://github.com/henry123-boy/heuristic-code-field/releases/download/blender-v1/lego-blender.zip) or [compare the meshes and standalone Python programs](blender/). Each `.blend` opens with an editable triangle mesh, vertex colors and camera 13. The mesh programs include their own renderer and camera poses, so their byte counts are separate from the field ladder.
## Drums · blind proposals and a measured ladder

[Run the fields](drums/) · [What the agents proposed](drums/search/) · [All 36 trials](drums/search/training.csv) · [Per-view results](drums/per-view.csv)

Four agents received an unnamed reconstruction task with no suggested representation. They converged on planes multiplied by axis profiles. Coding agents implemented and compared alternatives. The training reviewer chose a different family at small budgets. Each row below was selected on 100 validation views, then scored on 200 test views at 800 × 800.

| Cap | Selected field | Bytes | Validation dB | Test dB | Foreground test dB |
|---:|---|---:|---:|---:|---:|
| 1 kB | [R1000](drums/models/R1000/world.py) | 1,000 | 15.491 | 14.995 | 11.795 |
| 5 kB | [R5000](drums/models/R5000/world.py) | 4,977 | 19.461 | 19.017 | 13.738 |
| 10 kB | [R10000](drums/models/R10000/world.py) | 9,986 | 20.492 | 20.079 | 14.734 |
| 20 kB | [R20000](drums/models/R20000/world.py) | 19,990 | 21.279 | 20.920 | 15.039 |
| 30 kB | [R30000](drums/models/R30000/world.py) | 29,989 | 21.772 | 21.439 | 15.933 |

| 1 kB | 10 kB | 30 kB |
|:---:|:---:|:---:|
| ![R1000](drums/previews/R1000.png) | ![R10000](drums/previews/R10000.png) | ![R30000](drums/previews/R30000.png) |

Foreground PSNR uses pixels with reference alpha above 0.5. The images show validation view 13. The [Drums asset by bryanajones](https://www.blendswap.com/blend/13383) is credited under CC BY in the [dataset notes](drums/dataset/).

## Chair · can we replace CP?

[Four representations, three budgets](chair/) · [Per-view scores](chair/per-view.csv) · [Agent skill and evaluation harness](skills/)

| CP · 4,965 B | Oriented kernels · 4,734 B | Hinge · 9,610 B | Hinge · 24,121 B |
|:---:|:---:|:---:|:---:|
| ![B5](previews/chair-B5.png) | ![D5](previews/chair-D5.png) | ![C10](previews/chair-C10.png) | ![C30](previews/chair-C30.png) |

All previews use validation camera 13. At 5 kB, oriented kernels saved 231 bytes and improved mean **test** PSNR by 0.035 dB over the adapted CP baseline. CP led at 10 and 30 kB. The [Chair study](chair/) includes the exact 12 programs, new C/D fitting recipes, limitations and commands to check 3,600 measurements.

## Lego · how much fits in a Python file?

On NeRF Synthetic **Lego**, a **29,879-byte** field reaches **30.035 dB** on 100 validation views at 800 × 800.

| 496 B | 9,926 B | 29,879 B |
|:---:|:---:|:---:|
| ![Coarse silhouette](previews/500B.png) | ![Tracks and bucket](previews/10kB.png) | ![Studs and individual track links](previews/30kB.png) |

All three renders use validation camera 13. The 496 B field keeps the silhouette. Look at the track links and the holes in the lifting arms as the budget grows.

Run `python render.py 10kB` and open `out/10kB/13.png`. Replace `10kB` with any folder name under [fields](fields). To score all 100 views, point the script at the [NeRF Synthetic](https://www.matthewtancik.com/nerf) Lego directory containing `transforms_val.json` and `val/`.

```sh
python render.py 30kB --val /path/to/nerf_synthetic/lego
```

### Lego validation ladder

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

### How the Lego fields work

We searched over curve representations, quantization and decoding rules, then fitted the coefficients to posed images. Each term in the CP tensor decomposition multiplies three one-dimensional functions, one per spatial axis. Geometry and color share these products. The smallest field uses 19 mirrored, separable logistic windows and static RGB. Larger fields decode quantized curves and use a small nonlinear network to predict vertex color and directional coefficients.

With NumPy installed, run this inside any field directory.

```python
from world import P
s, r, g, b = P(0., 0., .2, .6, .2)
```

The last two arguments are azimuth and polar angle in radians. The 496 B field ignores both. The surface is at `s = 0`, with positive values inside. The renderer extracts it with Surface Nets and uses Blender Cycles at 8 samples per pixel.

### Lego evaluation

We used the same 100 training views throughout. We selected the best measured candidate per budget using the 100 validation views. Scores are the mean of [per-view RGB PSNR](psnr.csv) on white, with foreground restricted to reference alpha above 0.5. The 200 test images were excluded from this comparison.

Going from 10 to 30 kB improved mean PSNR by 3.366 dB. These are single-scene results across several model variants.

## Editable Blender meshes

[Download the three models and code](https://github.com/henry123-boy/heuristic-code-field/releases/download/blender-v1/lego-blender.zip) or [compare the meshes and standalone Python programs](blender/). Each `.blend` opens with an editable triangle mesh, vertex colors and camera 13. The mesh programs include their own renderer and camera poses, so their byte counts are separate from the field ladder.
