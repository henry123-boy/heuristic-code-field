import numpy as np,json
from pathlib import Path
from behavior import analyze
from PIL import Image
r={}
for stage in ['early','late']:
    out={}
    for key in ['hinge10','cone10','clasp10','orbit10','power10']:
        data=np.load(f'probes/{key}_{stage}.npz')
        if out: assert np.allclose(data['target'],out['target'])
        else: out['target']=data['target'];out['parent']=np.zeros_like(data['pred'])
        out[key]=data['pred']
    np.savez('probes/shared.npz',**out)
    r[stage]=analyze(Path('probes/shared.npz'))
for tag,keys in [('pilot',['hinge10','clasp10','orbit10','power10']),('bend',['flat10','arc10'])]:
    arrays={m:[] for m in ['target','parent',*keys]}
    rng=np.random.default_rng(7264)
    if not all(next(Path('results',m).glob('preview-train-*/summary.json'),None) for m in keys):continue
    for i in [0,13,26,39,52,65,78,91]:
        pick=rng.choice(640000,30000,replace=False)
        gt=np.asarray(Image.open(f'data/train/train/r_{i}.png')).reshape(-1,4)[pick].astype('f')/255
        arrays['target'].append(1+(gt[:,:3]-1)*gt[:,3:])
        arrays['parent'].append(np.ones((len(pick),3),'f'))
        for key in keys:
            img,=Path('results',key).glob(f'preview-train-*/preview/{i}.png')
            arrays[key].append(np.asarray(Image.open(img).convert('RGB')).reshape(-1,3)[pick].astype('f')/255)
    np.savez('probes/rgb.npz',**arrays)
    r[tag]=analyze(Path('probes/rgb.npz'))
    for a in keys:
        print(a,round(r[tag]['programs'][a]['reduction'],6))
Path('behavior.json').write_text(json.dumps(r,indent=2))
