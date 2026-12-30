"""Shared training-only observations, never copied into a scene program."""
import sys,subprocess
import numpy as np
from pathlib import Path
import json
from dataset import read
from hashlib import sha256


def main():
    root=Path(__file__).resolve().parent
    if any(Path(path).exists() for path in ('plan.lock.json','data/val','data/test')):
        raise RuntimeError("Do not run development after freezing")
    indices, _, poses, focal = read('train',False)
    count = len(indices)
    if count != json.loads(Path('experiment.json').read_text())['counts']['train']:
        raise ValueError('Wrong number of training views')
    for args in [
        ('fit.py','scene','train','192,1000','320,2200','448,3200'),
        ('tsdf.py','scene_448','surface','train','.5','2.5','.05','.1')
    ]:
        subprocess.run([sys.executable,'-Bu',str(root/args[0]),*args[1:]],check=True)
    path = Path('fit/surface.npz')
    v = np.load(path)
    n = int(v['n'])
    ids = v['ids'][v['solid']>.5]
    if len(ids)<128:
        raise RuntimeError("No reliable surface. Check camera calibration and scale.")
    xyz = (np.stack(np.unravel_index(ids,(n,)*3),1)+.5)*3/n-1.5
    low, high = xyz.min(0), xyz.max(0)
    result = dict(split="train",frames=count, focal=focal, active=int(len(ids)), lower=low.tolist(),
                  upper=high.tolist(), volume_resolution=n,
                  sha256=sha256(path.read_bytes()).hexdigest())
    print(json.dumps(result))
    Path('fit/observations.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
