# Did the search overlook CP?

**Yes.** The first four proposals all led to variants of the same plane × axis representation. Increasing the number of scalar hyperparameter trials could never turn those programs into a product of three independent 1D curves. The original controller also lacked an implementation of CP in its automatic candidate set.

This follow-up began after validation results from the original study had been seen. The follow-up uses the same 100 training, 100 validation and 200 test views. It is a **replay**. The [first ladder](../) remains frozen. A blind prompt describes the information given to an inventor. It does not make a reused benchmark fresh.

## Repeating the proposal stage

The first judge already identified one shared design. We launched a second batch, varying the reasoning task without naming a representation. An independent grouping call classified the original four proposals together, then assigned the full set of eight to [five groups](proposals/coverage.json). The requests overlapped in this live study. The released controller makes that decision before launching replacements. Clustering reflects an agent judgment, not a proof of mathematical distinctness.

| Proposal | Primary idea | What ran |
|---|---|---|
| [1–4](../search/proposals/) | Plane × axis profiles | Original pilots, variants and controls |
| [5](proposals/5-reply.txt) | Shifted products of spectral planes | Deferred |
| [6](proposals/6-reply.txt) | Sparse 3D wavelet tree | Tree deferred. Implemented its separate **1 kB CP fallback** |
| [7](proposals/7-reply.txt) | Intersect orthogonal depth intervals | Implemented a 10 kB three-axis variant |
| [8](proposals/8-reply.txt) | Iterative growth of feature planes | Deferred |

The [exact prompt for 6](proposals/6-prompt.txt) contains no CP example. It asks for a compact program at different budgets. A coding agent adapted the small fallback to fit the actual NumPy-only byte contract. We independently chose two proposals for implementation. Count them separately from the number of distinct ideas. The older CP controls below were explicitly retrieved and were never attributed to blind discovery.

## Measured comparisons

All deltas use the original same-cap R program on the identical reference images. Wins count paired test views out of 200. Every score is the mean of per-image PSNR in dB. Foreground restricts to reference alpha above 0.5.

| Field | Bytes | Val | Test | Test FG | Δ test | Wins |
|---|---:|---:|---:|---:|---:|---:|
| [recovered](models/recovered/world.py) | 993 | 15.777 | 15.298 | 12.800 | +0.302 | 172 |
| [slab](models/slab/world.py) | 9,907 | 19.664 | 19.208 | 14.529 | -0.870 | 1 |
| [Free10](models/Free10/world.py) | 9,826 | 21.236 | 20.800 | 15.106 | +0.721 | 199 |
| [CP5](models/CP5/world.py) | 4,913 | 19.160 | 18.798 | 13.419 | -0.219 | 44 |
| [CP10](models/CP10/world.py) | 9,841 | 21.393 | 20.990 | 15.239 | +0.912 | 200 |
| [CP30](models/CP30/world.py) | 29,112 | 23.304 | 22.819 | 16.728 | +1.380 | 199 |

The [993 B field](models/recovered/world.py) fits 10 products of three linearly interpolated 24-knot curves. Each curve coefficient occupies three bits. Two fit in a printable character, so 720 coefficients cost 360 source bytes. A 10 × 4 readout uses 40 more. The remaining 593 bytes include the bounds, decoder and interface. It predicts a scalar and diffuse RGB. Removing direction dependence saves code and limits highlights. The proposed variable-length compressor was replaced with fixed-width coding.

The [slab field](models/slab/world.py) stores three 32 × 32 midpoint and signed half-thickness maps. At each query it intersects the intervals and mixes the colors of six end faces. We used 24 × 24 luminance and 9 × 9 chroma maps. It lost to R10000 on 199 of 200 test views. Concave or disconnected surfaces along one axis are plausible failure cases for a single interval. These scores do not establish the cause.

## Historical controls

We refit the earlier quantized CP recipe, including its parity split, smoothness regularization, rate-constrained path selection, recovery and a vertex color head. Only training images provided the bounds, geometry and appearance. The [templates](fit/cp/templates/) are decoder skeletons with empty payloads. Use the exported fields to render. At 10 kB we also tested [Free10](models/Free10/world.py), which spreads the same 42 X samples over the full domain. The mirrored version expands those samples to 84. This intervention trades symmetry for independent coverage and changes spatial resolution. The training visual hull's X-mirror IoU was 0.286 at resolution 112. It is a silhouette diagnostic, not ground-truth geometry.

The controls differ in optimization schedule, decoder and quantization from the blind fields. They compare complete recipes at byte ceilings. Differences cannot be attributed to tensor factorization alone. Recovery after worker crashes reused fitted geometry. The controller reran report generation for two completed studies without changing their fields.

### What changed at 30 kB?

R30000 allocates 15 planes of 60 × 60 samples. With two samples per ASCII character, those planes alone occupy 27,000 of 29,989 bytes. CP30 stores 160 triples with 80, 288 and 200 knots. Its adaptive stream codes the 90,880 curve entries jointly with the readout. This trades the flexibility of a plane for many more multiplicative terms and a finer sampling grid on each axis. The number of channels is not directly comparable across these architectures.

The 10 kB mirrored control minus its full-domain variant measured +0.191 dB on test. The low hull IoU alone did not predict the size or sign of this difference. The mirrored program also carries odd channels, so it can represent some asymmetry.

## Verify and reproduce

After [installing the dependencies](../../skills/) and [preparing Drums](../dataset/), run from the repository root. Verification uses the standard library. Replay needs the preview dependencies. Refitting is optional and requires CUDA. The study reused a training-only surface warm-up. The public script recomputes it for each new work directory.

```sh
python drums/followup/check.py
python drums/replay.py drums/followup/models/recovered/world.py drums/camera.json 0 --out out/tiny
bash drums/followup/refit.sh recovered runs/input-drums runs/new-tiny
```

Other refit choices are `slab`, `free` and `cp`. Give each one a new work directory. The 30 kB geometry can require several GB of host memory. Review the training code before executing it. Run the script on a managed machine with a separate compute limit.

[Results](results.csv) · [Per-view scores](per-view.csv) · [Study locks](locks/) · [Program previews](previews/)

Fields and images are reconstructions of [Drums by bryanajones](https://www.blendswap.com/blend/13383) credited under CC BY in the [dataset notes](../dataset/).
