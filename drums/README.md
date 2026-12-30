# Drums · validation ladder

Each field uses the same external renderer on 100 held-out 800 × 800 validation images. Both versions fit the same 100 training images. The complete test set is still rendering.

| Cap | Bytes | Control dB | Selected dB | Preview |
|---:|---:|---:|---:|---|
| 1 kB | 1,000 | 14.951 | [15.491](models/R1000/world.py) | [View 13](previews/R1000.png) |
| 5 kB | 4,977 | 19.130 | [19.461](models/R5000/world.py) | [View 13](previews/R5000.png) |
| 10 kB | 9,986 | 20.057 | [20.492](models/R10000/world.py) | [View 13](previews/R10000.png) |
| 20 kB | 19,990 | 20.866 | [21.279](models/R20000/world.py) | [View 13](previews/R20000.png) |
| 30 kB | 29,989 | 21.230 | [21.772](models/R30000/world.py) | [View 13](previews/R30000.png) |

[Training records](search/) · [36 candidate programs](search/training.csv) · [Attribution](dataset/)

Run inside this directory on Linux with Python 3.11.

```sh
python -m pip install -r requirements.txt
python search/check.py
OPENBLAS_NUM_THREADS=1 python replay.py models/R30000/world.py camera.json 0 --out render
```

![Reconstruction](previews/R30000.png)

Fields and previews are reconstructions of [Drums by bryanajones](https://www.blendswap.com/blend/13383), credited under CC BY in the [dataset notes](dataset/).
