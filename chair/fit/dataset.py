from pathlib import Path
from PIL import Image
import numpy as np,math,json,hashlib
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(mode,images=True):
    assert mode in ('dev','internal','train','val')
    if mode=='val':
        lock=json.loads(Path('freeze.json').read_text())
        assert all(digest(k)==v for k,v in lock['files'].items())
    folder='val'if mode=='val'else'train'
    base=Path('data')/folder
    meta=json.loads((base/('transforms_'+folder+'.json')).read_text())
    ids=[i for i in range(100)if mode not in ('dev','internal') or (i%10==3)==(mode=='internal')]
    frames=[meta['frames'][i]for i in ids]
    A=np.array([v['transform_matrix']for v in frames],dtype=np.float64)
    f=400/math.tan(meta['camera_angle_x']*.5)
    px=None
    if images:
        px=np.stack([np.array(Image.open(base/(v['file_path']+'.png')))for v in frames])
        assert px.shape==(len(ids),800,800,4)
    return ids,px,A,f
