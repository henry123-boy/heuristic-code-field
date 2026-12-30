# Drums · changing the rendering equation

Can the same 30,000-byte budget buy more by redistributing spatial samples or by changing how a surface becomes an image? We tested both on [Drums](../). The original CP control was fitted earlier. We rerendered it in each backend.

The validation choice on Cycles, **AD**, scored **23.155 dB** in 29,855 B on the 200 test images. It adds a fitted response to the rendered image. The strongest pure surface field on that renderer, **AX**, scored **22.919 dB**. The separate three-hit rasterizer selected **MIX**, which reached **23.168 dB** in 29,675 B. Neither result reached 28 dB. The gap between the two image pipelines is smaller than the observed change between repeated CP30 runs.

## Results

The table reports mean per-image PSNR on white, 800 × 800 RGB. Each row uses a complete ASCII NumPy field. The byte count includes its decoder, scene parameters and any new image operator. Cameras, the shared renderer and training code are excluded. The two backends use different sampling patterns. Compare each change to its own parent in the **same** backend. Wins count strictly better test views out of 200.

| Backend | Program | Bytes | Val | Test | Test FG | Parent | Δ test | Wins / 200 |
|---|---|---:|---:|---:|---:|---|---:|---:|
| cycles | [CP30](models/CP30/world.py) | 29,112 | 23.306 | 22.837 | 16.748 | CP30 | — | — |
| cycles | [AX](models/AX/world.py) | 29,268 | 23.419 | 22.919 | 16.787 | CP30 | +0.082 | 160 |
| cycles | [DIFF](models/DIFF/world.py) | 29,704 | 23.559 | 23.076 | 16.914 | CP30 | +0.239 | 200 |
| cycles | [AD](models/AD/world.py) | 29,855 | 23.661 | 23.155 | 16.924 | AX | +0.236 | 200 |
| layers | [CP30](models/CP30/world.py) | 29,112 | 23.335 | 22.864 | 16.765 | CP30 | — | — |
| layers | [AX](models/AX/world.py) | 29,268 | 23.449 | 22.959 | 16.817 | CP30 | +0.095 | 167 |
| layers | [CHORD](models/CHORD/world.py) | 29,420 | 23.499 | 23.025 | 16.777 | AX | +0.066 | 194 |
| layers | [MIX](models/MIX/world.py) | 29,675 | 23.659 | 23.168 | 16.913 | AX | +0.208 | 200 |
| layers | [ANG](models/ANG/world.py) | 29,664 | 23.356 | 22.862 | 16.750 | CONT | +0.003 | 93 |
| layers | [FANO](models/FANO/world.py) | 29,247 | 23.282 | 22.803 | 16.705 | CONT | -0.056 | 48 |
| layers | [BAND](models/BAND/world.py) | 29,955 | 23.530 | 23.033 | 16.843 | ANG | +0.171 | 200 |
| layers | [CONT](models/CONT/world.py) | 29,144 | 23.336 | 22.859 | 16.748 | CP30 | -0.005 | 73 |

The point-query surface comparison under the original renderer is CP30 versus AX. DIFF and AD additionally process the RGB image. A call to `P` alone cannot reproduce their improvement. The layer comparison has its own baseline and validation selection. See [score table](results.csv), [measurements](measures/), [previews](previews/) and [locks](locks/).

## Replay

Run from the repository root in a Python 3.11 environment. Use trusted field files. The preview imports executable Python and needs no reference pixels. Index zero of the bundled camera file is validation camera 13.

```sh
python -BS drums/transport/check.py
python -m pip install -r drums/requirements.txt Pillow==10.2.0
python drums/transport/preview.py AD --out render/ad
```

Open `render/ad/0.png`. For another camera, pass `--photos /path/to/transforms_val.json --indices 13`. Use CP30 or AX for the original surface pipeline, and DIFF or AD for its image-space extensions.

The layer backend needs a CUDA 12 GPU with NVRTC and CuPy. Use the CUDA environment from the [installation guide](../../skills/). Install the CUDA dependencies there and run the commands below. The implementation reuses the repository's triangle projection helpers in [the CP training directory](../followup/fit/cp/). The [additional raster code](code/layers.py) is shared by the entire layer comparison and excluded from field bytes. This is a field budget, not total deployment storage.

```sh
python -m pip install cupy-cuda12x==13.4.1 fastrlock==0.8.3
python drums/transport/preview.py AX --backend layers --out render/opaque
python drums/transport/preview.py CHORD --out render/chord
python drums/transport/preview.py MIX --out render/mix
```

In a standalone replay of validation camera 13 on the same host, MIX matched the saved pixels exactly. AD differed at 6,603 of 640,000 pixels, with mean absolute channel difference 0.02688 on the 0–255 scale. Its PSNR was 24.1062 dB compared with 24.1138 dB in the batch. Use the saved measurements for paired comparisons.

## Three changes to the image model

### 1. Physical spacing and a local camera response

The 160-term CP program expands an X half-axis by symmetry. CP30 stores 80, 288 and 200 samples per term. AX stores 148, 226 and 194. Each uses 90,880 curve samples. The physical distances between adjacent knots change from (0.01560, 0.00662, 0.00819) to approximately (0.00841, 0.00844, 0.00845) in scene units before midpoint subdivision. AX also converts the interpolated gradient estimate into world units by multiplying by grid intervals divided by axis extent. This intervention changes both spacing and gradient units. It is a new fit with a different code length, not an isolated estimate for either operation.

DIFF and AD add a compact camera response to CP30 and AX respectively. Starting from the saved Cycles RGB image in [0, 1], the operator uses the deficit from white, `y=1-I`. At four separations it compares a pixel to its four axial neighbors. With `d=mean(y_j)−y` and `v=mean((y_j−y)²)`, the functions include `d/(1+25v)`, `d|d|`, `vy`, local chroma and the difference from the midrange. All windows wrap at the boundary. One shared set of weights predicts a correction for the three channels. The learned linear combination is clipped to [0, 1] and rounded to 8-bit RGB. AD adds 587 bytes to AX. [Training and operator search](code/optics/scatter.py)

### 2. Chord-dependent visibility

The second renderer sorts three triangle fragments at each of eight fixed subpixel positions. It interpolates vertex color with perspective correction. The hard control returns the average of the first colors. CHORD mixes the first and third colors according to a proxy for the optical thickness of the intervening material.

```text
t = focal_px × (z₂ − z₁) / z₁
T = 0.3796 exp(−t / 0.45) + 0.4477 exp(−t / 2)
I = mean_over_samples((1 − T) C₁ + T C₃)
```

A missing second hit makes T effectively zero. A missing third color is white. The first two intersections can lie on different objects or on overlapping triangles. They are not guaranteed entry and exit points. No material transparency ground truth is assumed. These two scales survived a nonnegative fit over three scales. [CHORD](models/CHORD/world.py) adds 152 bytes to AX.

MIX combines the three exponential responses with local contrast across three spatial scales. It permits signed coefficients and is not constrained to conserve energy. CHORD and MIX use the same geometry and colors as AX. A matched control tests the optical law alone. A further comparison of MIX and CHORD changes several terms together. [Fitting code](code/learn.py)

### 3. Angular resonance

CONT refits the original directional readout with frozen geometry. ANG adds a moving signed Cauchy band `A/(1+(32t)²)` to the old angular function. FANO replaces the eight directional outputs with a vector `k`, offset `b`, asymmetry `q` and RGB amplitude `A`. Its angle-dependent correction is

```text
e = 8 (dot(k, v) − b)
ΔC = A (q² − 1 + 2qe) / ((1 + q²)(1 + e²))
```

This is a mathematical analogy to an asymmetric resonance. It is not a physical claim about the scene. For both alternatives the camera direction input denotes the center ray on an orbit. Each vertex uses its position to reconstruct a local observation direction from a radius of 4.031129 inferred from the training poses. Accuracy away from that orbit is unknown. CONT and ANG each use 3,000 recovery steps. FANO uses 4,500 and changes degrees of freedom. BAND applies a compact neighborhood response fitted to ANG's rounded Cycles frames to ANG's rounded layer frames. The angular pilots used Cycles. Full angular comparisons here all use the layer rasterizer. [ANG and CONT](code/ang.py) · [FANO](code/fano.py) · [BAND](code/optics/flux.py)

## What did higher PSNR preserve?

We rechecked 100 validation predictions per program against the stored pixel hashes. We summed the squared horizontal and vertical one-pixel differences in RGB, then divided by the same quantity for the reference images. This descriptive statistic includes noise as well as genuine detail.

| Program | Gradient energy / reference | Gradient error energy / reference |
|---|---:|---:|
| CP30 | 53.4% | 84.9% |
| AX | 53.7% | 82.4% |
| AD | 31.3% | 70.8% |

AD reduces gradient error and removes contrast. The [gradient records](measures/validation-gradients.csv) are consistent with a smoother solution. Higher PSNR alone does not show that thin structures or moving highlights were reconstructed.

A [separate validation breakdown](measures/validation-mask.csv) weights each view's foreground MSE by its foreground area to measure its contribution to the whole-image squared error. The mask uses reference alpha above 0.5. Compared with AX in the layer renderer, CHORD reduced the sum of squared errors outside the mask by 19.0% but increased it inside by 1.18%. On Cycles, AD reduced squared errors relative to AX both inside (3.12%) and outside (21.86%). These pooled errors and mean per-view dB use different aggregation.

## Experimental history

This is a replay of a previously investigated benchmark. The fitting host initially received only the 100 training images and cameras. All ten source hashes and the evaluation logic were frozen before uploading the 100 validation images. The 200 test images were transferred only after the validation selections had been locked. Both backends report every frozen entry. We rerendered CP30 rather than copying the previous score. The original CP30 mean test PSNR was 22.818800 dB. Rerunning the same bytes on the same reference hashes gave 22.836633 dB here. The two results coincide to 1e−8 dB on 131 of 200 test frames. Test frame 55 differed sharply, with 18.5366 dB in the earlier study versus 21.7115 dB here. An independent three-frame replay gave 21.6881 dB on that view. The reason for the original outlier remains unresolved. We retain both sets of results and use the new paired run throughout this comparison. No score was replaced with the diagnostic replay. Differences between recipes also include retraining and quantization. No comparison here estimates seed variance or establishes transfer to another object.

Four text agents were asked for independent mathematical proposals. Three returned usable responses and one timed out. A separate reviewer saw only training diagnostics. A coding agent implemented the axis refit. Another implemented the Cauchy law and the Fano alternative proposed by a text agent. The layer experiment simplifies a proposal about depth, thickness and normals to three sorted fragments and two exponential scales. It omits the proposed normal-dispersion and reflected-light terms. The image-space implementation fits a local combination of differences and moments. It does not reproduce the full proposed upwind transport scheme. The experiment design, implementation choices and recovery were supervised. We make no claim of historical novelty.

The image-response fits used training cameras 0, 13, 26, 39, 52, 65, 78 and 91. Candidate formulas and regularization were screened on training cameras 5, 18, 31, 44, 57, 70, 83 and 96. The surface used all training views. These are diagnostic scores. The [training records](training/) include the alternatives. A failed angular training worker was restarted after separating mesh sampling and optimization. During test rendering, the angular worker failed and resumed from per-frame records with the same frozen programs. The recorded control and ANG refits both used the same cached training rays.

## Verify or refit

The standard-library checker validates the published model digests, frame counts, reference identity, validation choices, sample PNGs and recorded PSNR calculations. It does not render new images. For the layer backend, the included CUDA rasterizer accepts the same images, poses and field files. It samples eight subpixel offsets with perspective-correct depth and barycentric interpolation. It does not use Blender for visibility.

For an optional full refit, follow the [training installation](../../skills/) and [Drums preparation](../dataset/) instructions, then run the following on a CUDA 12 machine with a fresh output path. A working CUDA toolkit is required. The second command trains the new geometry and appearance variants and replays both sets of comparisons. It starts from the [published CP30 field](../followup/models/CP30/world.py). To refit that historical control separately, follow [its instructions](../followup/). Stochastic fitting may produce different bytes. A 30,000 B overflow stops the script. Set cloud cost and time limits independently of it.

```sh
python -m pip install scipy==1.14.1 Pillow==10.2.0
bash drums/transport/refit.sh /path/to/drums /new/workdir
```

The live study used staged transfers and separate processes. The consolidated serial refit script has been syntax checked, with its component fits tested in the live run. It has not been run from start to finish as a single command. Images are reconstructions of [Drums by bryanajones](https://www.blendswap.com/blend/13383), CC BY, fitted and rendered from the NeRF Synthetic benchmark. See [attribution](../dataset/).
