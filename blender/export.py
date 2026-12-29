"""Save an editable mesh in a fresh background process without rendering."""
import argparse
from pathlib import Path
import runpy
import sys

import bpy
import numpy as np


def export(name, view, keep_duplicates=False):
    if not bpy.app.background:
        raise RuntimeError("Run this in a fresh background process.")
    source = Path(__file__).with_name(f"lego_{name}.py")
    model = runpy.run_path(str(source))
    _, transform = model["CAMERAS"][view]
    data = model["scene"]()
    if name == "compact":
        scene = data
    else:
        # Bake the same directional response as the standalone render loop.
        scene, coeff, attr, rgba, base = data
        t = np.asarray(transform[3::4])
        x, y, z = t / np.linalg.norm(t)
        h = np.array([x, y, z, 2*x*y, 2*y*z, 2*x*z, x*x-y*y, z*z-.33], "f")
        rgba[:, :3] = np.clip(base + np.einsum("ijk,j->ik", coeff, h), 0, 1)
        attr.data.foreach_set("color", rgba.ravel())

    scene.camera.data.lens = 36 * model["FOCAL"] / 800
    pose = scene.camera.matrix_world.copy()
    for i in range(3):
        pose[i] = transform[4*i:4*i+4]
    scene.camera.matrix_world = pose
    scene.render.filepath = "//render/"
    obj = scene.objects["Recovered surface"]
    if not keep_duplicates:
        # Some fitted meshes encode the same face in both winding orders.
        obj.data.validate()
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.context.view_layer.update()
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.type = "SOLID"
                space.shading.light = "FLAT"
                space.shading.color_type = "VERTEX"
                space.overlay.show_floor = False
                space.overlay.show_axis_x = space.overlay.show_axis_y = False
                space.overlay.show_cursor = False
                space.overlay.show_outline_selected = False
                space.region_3d.view_perspective = "CAMERA"

    path = Path.cwd() / "out" / f"lego_{name}.blend"
    path.parent.mkdir(exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    print(f"{path.name}: {len(obj.data.vertices)} vertices, {len(obj.data.polygons)} faces")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["mesh", "compact", "quality"])
    parser.add_argument("--view", type=int, default=13, choices=range(100), metavar="0..99")
    parser.add_argument("--keep-duplicates", action="store_true",
                        help="Preserve the original triangle list exactly.")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    export(args.name, args.view, args.keep_duplicates)
