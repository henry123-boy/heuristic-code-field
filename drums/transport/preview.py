"""Replay one of the bundled fields. Run this file from a checkout of the repo."""
from pathlib import Path
import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile

here = Path(__file__).resolve().parent
drums = here.parent
sys.path[:0] = [str(here / 'code'), str(drums)]


def save(file, array):
    from PIL import Image
    import numpy as np
    Image.fromarray(np.rint(array.clip(0, 1)*255).astype('uint8')).save(file)


def main():
    import numpy as np
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=sorted(d.name for d in (here/'models').iterdir() if d.is_dir()))
    p.add_argument("--photos", type=Path, default=drums/'camera.json', help="Camera JSON only")
    p.add_argument("--indices", type=int, nargs='+', default=[0], help="Indices into this JSON")
    p.add_argument("--out", type=Path, default=Path('render'))
    p.add_argument("--backend", choices=['cycles','layers'])
    args = p.parse_args()
    preferred = "cycles" if args.model in ('CP30','AX','AD','DIFF') else "layers"
    backend = args.backend or preferred
    if backend != preferred and args.model not in ('CP30', 'AX'):
        p.error(f'{args.model} was measured with {preferred}. Use that backend.')
    folder = args.out.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    obj = here/'models'/args.model/'world.py'
    spec = importlib.util.spec_from_file_location("world", obj)
    w = sys.modules['world'] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    cameras = json.loads(args.photos.read_text())
    frames = [(i, np.asarray(cameras["frames"][i]["transform_matrix"],dtype='f')[:3]) for i in args.indices]
    focal = 400/math.tan(cameras['camera_angle_x']/2)
    if backend == 'cycles':
        import renderer
        from PIL import Image
        renderer.render(frames, focal, str(folder)+'/')
        if hasattr(w, 'expose'):
            for i, _ in frames:
                f = folder/f'{i}.png'
                with Image.open(f) as im:
                    rgb = np.asarray(im.convert('RGB'), dtype='f')/255
                save(f, w.expose(rgb))
    else:
        from layers import engine
        import cupy as cp
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('volume.cu','raster.cu'):
                shutil.copyfile(drums/'followup'/'fit'/'cp'/name, Path(tmp)/name)
            shutil.copyfile(drums/'renderer.py', Path(tmp)/'renderer.py')
            try:
                os.chdir(tmp)
                render = engine(w)
            finally:
                os.chdir(cwd)
        for i, cam in frames:
            a, b, t = render(cam, focal)
            if hasattr(w, 'bundle'):
                w.n = cp
                pred = cp.asnumpy(w.bundle(a,b,t))
                w.n = np
            else:
                pred = cp.asnumpy(a.mean(0))
                if hasattr(w,'expose'):
                    pred = w.expose(np.rint(pred*255)/255)
            save(folder/f'{i}.png', pred)
    print(f'{args.model} rendered in {folder}')


if __name__ == "__main__":
    main()
