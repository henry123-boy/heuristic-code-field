# NeRF Synthetic Drums

The [authors’ NeRF repository](https://github.com/bmild/nerf#replicating-the-paper-results) links to the Synthetic Blender dataset. The [Drums model by bryanajones](https://www.blendswap.com/blend/13383) is credited under CC BY in the [dataset notes](https://huggingface.co/datasets/pablovela5620/nerf-synthetic-mirror/blob/23e7eaa65ff836405329c7b6b4a34afaeb3a70e2/README.txt).

We used the [pinned XayahHina archive](https://huggingface.co/datasets/XayahHina/nerf_synthetic/blob/b7e3565dc1c788adb81624aff73b4a989e88b1f1/nerf_synthetic.zip). All 400 PNG files and three camera JSON files match the independent [pablovela5620 mirror](https://huggingface.co/datasets/pablovela5620/nerf-synthetic-mirror/tree/23e7eaa65ff836405329c7b6b4a34afaeb3a70e2/drums), checked against the LFS SHA-256 and Git blob identifiers respectively. Source bytes are unchanged. No depth or normal maps are exported.

| Split | Frames | ZIP bytes | Unique PNG hashes | Unique poses at six decimals |
|---|---:|---:|---:|---:|
| train | 100 | 36,476,108 | 100 | 100 |
| val | 100 | 36,534,877 | 100 | 100 |
| test | 200 | 71,724,089 | 200 | 200 |

The metadata specifies horizontal field of view 0.6194058656692505 radians for each split. Read the value from the corresponding JSON. PNG files have 800 × 800 pixels and four 8-bit RGBA channels. The packer checks entry CRCs, PNG chunk CRCs and finite homogeneous camera transforms with orthonormal rotations. The splits have zero matching PNG hashes or camera matrices rounded to six decimal places. This does not rule out nearby poses.

## Prepare Drums from scratch

Skip this step if you already have the original scene folder. Use Python 3.11 with normal assertions enabled, curl and a staging directory separate from the study. Run from the repository root. These scripts use the byte offsets in the pinned ZIP and cross-check individual image and camera bytes with the second mirror. Both hosts must be accessible and the archive host must support byte ranges.

```sh
mkdir -p runs/input-drums
cp drums/dataset/*.py drums/dataset/get_metadata.sh runs/input-drums/
(
  cd runs/input-drums
  sh get_metadata.sh
  for split in train val test
  do
    python get_part.py "$split"
    python pack.py "$split"
  done
  python verify.py
)
```

Pass `--data runs/input-drums` to the [controller](../../skills/). The archive digests in the [release manifest](manifest.json) describe the ZIPs used for our study. Compare individual content hashes if ZIP metadata differs. To physically separate the holdouts, keep this staging directory on another host and transfer only the required ZIP when each phase opens. The training ZIP contains only its own cameras and images.
