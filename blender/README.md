# Editable Blender meshes

[Download the three Blender models, Python programs and fitting code](https://github.com/henry123-boy/heuristic-code-field/releases/download/blender-v1/lego-blender.zip)

Open a `.blend` directly in Blender. Select **Recovered surface** and press **Tab** to edit the triangles. The **Albedo** vertex colors include the observed lighting. No textures, plug-ins or startup scripts are required.

| Compact | Mesh | Quality |
|:---:|:---:|:---:|
| ![Compact, view 13](previews/compact.png) | ![Mesh, view 13](previews/mesh.png) | ![Quality, view 13](previews/quality.png) |

The previews show the original Python renders at validation camera 13. Each program decodes a triangle mesh, builds its emission material and renders 100 views in Cycles. Compact stores RGB per vertex. Mesh uses a shared directional basis. Quality stores eight directional terms per color channel at each vertex.

| Model | Source | Python bytes | Vertices | Triangles in Python | Triangles in Blender | PSNR | Foreground |
|---|---|---:|---:|---:|---:|---:|---:|
| [Compact](https://github.com/henry123-boy/heuristic-code-field/releases/download/blender-v1/lego_compact.blend) | [Python](lego_compact.py) | 294,804 | 43,107 | 84,999 | 84,626 | 28.481 dB | 23.633 dB |
| [Mesh](https://github.com/henry123-boy/heuristic-code-field/releases/download/blender-v1/lego_mesh.blend) | [Python](lego_mesh.py) | 294,111 | 50,598 | 100,000 | 99,539 | 29.536 dB | 24.735 dB |
| [Quality](https://github.com/henry123-boy/heuristic-code-field/releases/download/blender-v1/lego_quality.blend) | [Python](lego_quality.py) | 10,823,500 | 614,609 | 1,214,366 | 1,214,366 | 32.480 dB | 28.006 dB |

**Measurement.** We fit the meshes to 100 NeRF Synthetic Lego training images. Scores average [per-view PSNR](psnr.csv) across 100 validation images at 800 × 800 on white. Foreground uses reference alpha above 0.5. The scores belong to the original programs, which include geometry, appearance, rendering and 6,168 bytes of cameras. The field ladder counts only `world.py`.

**Editing.** The exported files bake colors for view 13 and remove duplicate triangles. Moving the camera in Blender keeps the baked colors fixed. Use the Python programs to recompute the directional response for each view.

## Export or render

Run these commands from the project root in a fresh Python 3.11 environment. The scripts reset the scene in their own background process.

```sh
python -m pip install -r requirements.txt
python blender/export.py mesh
```

Open `out/lego_mesh.blend`. Choose `compact`, `mesh` or `quality`. Add `--view 42` to change the baked view or `--keep-duplicates` for the exact original face list. With Blender installed, the equivalent export is `blender -b --factory-startup -P blender/export.py -- mesh`.

To render all 100 validation poses from the embedded mesh, use a separate working directory per program.

```sh
mkdir -p out/mesh
(cd out/mesh && python ../../blender/lego_mesh.py)
```

Images appear under `out/mesh/render/`. The original evaluation used bpy 4.3.0, NumPy 1.26.4 and Cycles CPU. The downloadable meshes were saved and reopened with Blender 4.0.1.

## Reconstruction

We fit sparse volumes from silhouettes and RGB, fuse depth estimates into a signed distance grid and extract a surface with Marching Cubes. We refine vertex positions and colors against the training views, then encode mesh connectivity and quantized vertex attributes. The optional `fitting/` directory in the download contains the Linux/CUDA reconstruction scripts. Rendering the fitted models requires no training images.
