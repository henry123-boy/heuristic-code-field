"""Train a signed radiance transport law on a small set of existing train renders.
First 8 training images fit the parameters, another 8 rank their transfers.
"""
from pathlib import Path
import sys, json, hashlib
import numpy as np
from PIL import Image

TRAIN=[0,13,26,39,52,65,78,91]
PROBE=[5,18,31,44,57,70,83,96]

def load(model):
    source=(Path('models')/model/'world.py').read_bytes()
    sha=hashlib.sha256(source).hexdigest()[:12]
    folder,=Path('results',model).glob('preview-train-*-'+sha+'/preview')
    for i in TRAIN+PROBE:
        x=np.asarray(Image.open(folder/f'{i}.png').convert('RGB'),np.float32)/255
        rgba=np.asarray(Image.open(f'data/train/train/r_{i}.png'),np.float32)/255
        yield i,x,1+(rgba[:,:,:3]-1)*rgba[:,:,3:]

def write(model, name, code):
    src=Path('models',model,'world.py').read_bytes()+b'\n'+code.encode('ascii')
    out=Path('models',name)
    out.mkdir(parents=True,exist_ok=True)
    assert len(src)<=30000 and not Path(out,'freeze.json').exists()
    compile(src,'<field>','exec')
    Path(out,'world.py').write_bytes(src)
    print('EXPORT',name,len(src),hashlib.sha256(src).hexdigest())
    print(code)

def quant(x):
    return np.rint(255*x.clip(0,1))/255

def score(x,y):
    return float(-10*np.log10(np.mean((x-y)**2,dtype=np.float64)))
