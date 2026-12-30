# Drums · executable surface fields

[Blind proposals and search records](search/) · [All training runs](search/training.csv) · [Prepare the data](dataset/) · [Repeat the study](search/#repeat-the-search)

| 1 kB | 10 kB | 30 kB |
|:---:|:---:|:---:|
| ![R1000](previews/R1000.png) | ![R10000](previews/R10000.png) | ![R30000](previews/R30000.png) |

All previews use validation camera 13. The NumPy programs and images are reconstructions of [Drums by bryanajones](https://www.blendswap.com/blend/13383), credited under CC BY in the [dataset notes](dataset/). Changes include multiview fitting, quantization, surface extraction and rerendering. The original images are excluded.

100 training, 100 validation and 200 test views. Benchmark history is marked `fresh`.

A [30 kB rendering study](transport/) reached **23.155 dB** with Cycles plus a learned image response and **23.168 dB** with a three-hit rasterizer. Both scores are test means. Each backend has its own rerendered control.

## Follow-up after the first benchmark

A second round of blind proposals surfaced [a 993 B CP field](followup/models/recovered/world.py) in a fallback. It reached **15.298 dB** on test, +0.302 dB over R1000. Refitting our earlier CP recipe reached **20.990 dB** in [9,841 B](followup/models/CP10/world.py) and **22.819 dB** in [29,112 B](followup/models/CP30/world.py). [See the paired comparisons and prompts](followup/). These replay results are separate from the original locked ladder below.

## Reproduce a preview

Use Python 3.11 in this folder. The first command checks the saved numbers and hashes with the standard library alone. The preview requires Blender's Python package and NumPy.

```sh
python verify.py
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python replay.py models/R1000/world.py camera.json 0 --out render
```

The bundled camera at index 0 is validation view 13. Open `render/0.png`. Use only trusted field programs. The renderer executes Python code.

Replaying a single frame can differ slightly from a batch. On the same host, the standalone R1000 preview differed from the saved frame at 4 of 640,000 pixels. PSNR against the original image changed from 16.014654 to 16.014683 dB. The hashes below refer to the saved outputs.

## Verification notes

The release checks verified 3,000 measurements from the first ladder and 1,800 from the [follow-up](followup/). A separate [integration test](../skills/heuristic-field-search/assets/surface800/tests/test_finalize.py) simulates an interrupted validation run with synthetic records. On the GPU host its first resume attempt failed without a diagnostic. Both reruns passed on the same revision. The cause is unresolved. The test uses temporary directories and does not produce any benchmark scores.

## Paired programs

Each cell shows actual bytes and mean test PSNR in dB. Click a name for its program. Wins count paired views where search improved on base at the same cap.

| Cap (B) | Base | Search | Δ test (dB) | Wins |
|---:|---:|---:|---:|---:|
| 1,000 | [B1000](models/B1000/world.py) · 1,000 B · 14.420 | [R1000](models/R1000/world.py) · 1,000 B · 14.995 | +0.575 | 196 |
| 5,000 | [B5000](models/B5000/world.py) · 4,977 B · 18.698 | [R5000](models/R5000/world.py) · 4,977 B · 19.017 | +0.319 | 196 |
| 10,000 | [B10000](models/B10000/world.py) · 9,960 B · 19.656 | [R10000](models/R10000/world.py) · 9,986 B · 20.079 | +0.423 | 199 |
| 20,000 | [B20000](models/B20000/world.py) · 19,978 B · 20.368 | [R20000](models/R20000/world.py) · 19,990 B · 20.920 | +0.552 | 200 |
| 30,000 | [B30000](models/B30000/world.py) · 29,983 B · 20.790 | [R30000](models/R30000/world.py) · 29,989 B · 21.439 | +0.649 | 200 |

## Validation-selected frontier

Each budget can reuse a smaller field. The highest mean validation PSNR wins, with ties broken by fewer bytes and then by name.

| Cap (B) | Program | Actual B | Val dB | Test dB | Preview |
|---:|---|---:|---:|---:|---|
| 1,000 | [R1000](models/R1000/world.py) | 1,000 | 15.491 | 14.995 | [Image](previews/R1000.png) |
| 5,000 | [R5000](models/R5000/world.py) | 4,977 | 19.461 | 19.017 | [Image](previews/R5000.png) |
| 10,000 | [R10000](models/R10000/world.py) | 9,986 | 20.492 | 20.079 | [Image](previews/R10000.png) |
| 20,000 | [R20000](models/R20000/world.py) | 19,990 | 21.279 | 20.920 | [Image](previews/R20000.png) |
| 30,000 | [R30000](models/R30000/world.py) | 29,989 | 21.772 | 21.439 | [Image](previews/R30000.png) |

The complete NumPy field including decoder and learned state counts toward the cap. The renderer, libraries, offline fitting code and camera are external. RGB scores use 800 × 800 white-background Raw PNGs from Cycles with 8 samples. Compute PSNR for each view with peak 1, then average dB. Foreground uses reference alpha above 0.5. The lower decile uses the nearest rank.

[All scores](results.csv) · [Per-view records](per-view.csv) · [All frontiers](frontier.csv) · [Predicted previews](previews/)

Verification checks the recorded MSE, hashes and selection. Independent pixel verification requires the original dataset. Correlated views of one scene cannot establish general performance.
