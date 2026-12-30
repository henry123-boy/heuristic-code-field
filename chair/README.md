# Chair · which spatial representation earns its bytes?

At 5 kB, **144 oriented kernels** saved 231 bytes relative to the adapted CP model. The advantage shrank from **+0.186 dB** on validation to **+0.035 dB** on test. At 10 and 30 kB both alternatives lost to CP on every test view. These are results for one scene and a finite search.

## Reproduce the comparison

Run from the repository root. [Install the preview dependencies](../README.md#run-a-preview) for rendering. The first two commands work with the Python standard library alone.

```sh
python chair/verify.py
python chair/check_harness.py
python chair/query.py D5 0 0 0 0 1.57
python render.py D5
```

The checker recomputes the summary from recorded errors, verifies model sizes and hashes, and pairs views by reference image hash. It does not rerender images. The preview writes `out/D5/13.png`. The query returns the zero-surface scalar and three color channels. Coordinates are in world space. Angles are azimuth and polar angle in radians.

| Ceiling | A · CP transferred | B · CP adapted | C · additive hinge | D · oriented kernels |
|---|---:|---:|---:|---:|
| 5,000 B | [4,860 B](models/A5/world.py) · 25.208 | [4,965 B](models/B5/world.py) · 25.231 | [4,786 B](models/C5/world.py) · 25.238 | [4,734 B](models/D5/world.py) · **25.267** |
| 10,000 B | [9,698 B](models/A10/world.py) · 27.023 | [9,957 B](models/B10/world.py) · **27.056** | [9,610 B](models/C10/world.py) · 26.696 | [9,636 B](models/D10/world.py) · 26.396 |
| 30,000 B | [28,762 B](models/A30/world.py) · 28.426 | [29,954 B](models/B30/world.py) · **28.461** | [24,121 B](models/C30/world.py) · 27.474 | [29,171 B](models/D30/world.py) · 27.021 |

Each cell shows actual file size and mean **test** PSNR in dB. Bold marks the validation winner at each ceiling. [results.csv](results.csv) includes validation, foreground, lower decile and per-view wins against B. [per-view.csv](per-view.csv) has all 3,600 observations. D5 won 144 of 200 test views against B5. Its median improvement was 0.128 dB. Several losses reduced the mean. Views of one object are correlated.

## What changed

- **A** reuses the Lego CP operators, fitting new parameters to Chair. Geometry and appearance share products of three axis curves. **B** keeps the same geometry and adapts the appearance functions.
- **C** stores quantized curves. Each activation is `max(0, a(|x|) + b(y) + c(z) - 2)`. Some channels flip sign across the mirror plane. A linear readout predicts the surface and appearance features together. One activation can describe a moving boundary across slices. See [threshold.py](fit/threshold.py) and [language.py](fit/language.py).
- **D** folds points across a fitted near-symmetry plane. An atom evaluates `exp(-0.5 * (q-c)ᵀ M (q-c))`, with a rotated positive definite matrix M. Signed weights can carve holes. Geometry, color and directional features reuse the same local responses. See [power.py](fit/power.py) and [full.py](fit/full.py).

Both new families start from a training-only opacity volume and fused depth estimates. They use a previously estimated training box and approximate mirror axis. No CP prediction or checkpoint initializes them. A small quantized vertex head combines position, local derivatives and appearance features. The shared [renderer](../renderer.py) extracts the zero level with Surface Nets and updates vertex colors for each camera.

Agents proposed several ways to share information. A folded trajectory, curved atoms, coordinate shears and color feedback were also tried on training probes. For example, using 375 curved atoms scored 25.640 dB on eight training images. Spending a similar budget on 400 straight atoms scored 25.695 dB. At 10 kB, D had less error near silhouettes and C had less inside the foreground. See [training diagnostics](train_probes.json) and the [search protocol](../skills/).

## Score original views

Download the Blender data from [NeRF Synthetic](https://www.matthewtancik.com/nerf). Set `DATA` to the Chair directory with `transforms_train.json`, `transforms_val.json`, `transforms_test.json` and their corresponding image folders.

```sh
DATA=/path/to/nerf_synthetic/chair
python render.py D5 --val "$DATA"
python render.py D5 --test "$DATA"
```

The quick commands reuse the same output directory. Use the [full harness](../skills/) for split-specific outputs, model locks and a validation-selected frontier. Large grids take longer to extract. On headless Linux, install the system OpenGL runtime if importing bpy reports a missing library.

We used 100 posed RGBA training images, 100 validation images and 200 test images. Score each 800 × 800 view separately on white in RGB with peak 1, then average the dB values. Foreground uses reference alpha above 0.5. Rendering uses Blender 4.3.0, Cycles, eight samples per pixel and Raw PNG output. PNG metadata may differ across runs. Compare decoded pixels.

All bytes of each NumPy `world.py` count, including decoding, coordinates, learned parameters and query logic. The 1,810-byte renderer, cameras, libraries and offline training code are shared or external. A and B are historical controls. C and D were frozen before validation. Their test membership was locked before staging test images. This benchmark had been seen in previous work. Training schedules and compute differed. C30 left 5,879 bytes unused. The results do not establish a scaling law or a representation limit.

## Fit C or D from the training views

Use a Linux NVIDIA machine. We used an RTX 3060, Python 3.11, PyTorch 2.5.1 with CUDA 12.4, CuPy 13.4.1, NumPy 1.26.4 and Pillow 10.2.0. Install a compatible NVIDIA driver and CUDA 12 runtime with NVRTC. The CPU preview above skips this step.

```sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r chair/fit-requirements.txt
python chair/refit.py D5 --data "$DATA"
python render.py D5 --field runs/D5/models/D5/world.py
```

Choose `C5`, `C10`, `C30`, `D5`, `D10` or `D30`. Each fit uses a new directory under `runs/`. Use `--out runs/another` for a repeat. The [entry point](refit.py) copies only train poses and images into that directory, builds the training volume, fits the field and exports its integer stream and vertex head. The custom preview goes to `out/D5-custom/13.png`. GPU reductions may change the fitted bytes and score. Use the released files to replay the reported models. A and B are provided for replay only.
