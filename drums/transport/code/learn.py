"""Fit an optical law on training views. Only public surface dependencies + CuPy."""
from pathlib import Path
import sys, json, hashlib, time
import numpy as np
import cupy as cp
from PIL import Image
sys.path.insert(0,str(Path.cwd()))
import evaluate as ev
from layers import engine
from scipy.optimize import nnls
fit=[0,13,26,39,52,65,78,91]
screen=[5,18,31,44,57,70,83,96]
source='''def bundle(a,b,t):
 x=a.mean(0)
 m=[((b-a)*n.exp(-t/r)).mean(0) for r in (.45,2,8)]
'''
space=''' y=1-x
 for j in (1,3,8):
  u=n.stack([n.roll(y,k,l)for k in(j,-j)for l in(0,1)])
  d=u.mean(0)-y
  h=((u-y)**2).mean(0)
  m+=d,d*y,h,h*y,d/(1+25*h),d*d
'''
def code(w, use):
    return source+(space if use else '')+' return (x+sum(z*k for z,k in zip(m,'+str(np.rint(w*1e4).astype(int).tolist()).replace(' ','')+'))/1e4).clip(0,1)\n'
def main(name):
    assert not any(Path('data',s).exists() for s in ['val','test'])
    w=Path('models',name,'world.py')
    raw=w.read_bytes()
    obj=ev.module_from_bytes('world',w,raw)
    render=engine(obj)
    cams,f,refs,_,_=ev.dataset('train')
    context={'n':cp}
    exec(source+space+' return [x]+m',context)
    gram=0
    trials={}
    results=[]
    for i in fit+screen:
        a,b,t=render(cams[i],f)
        y=cp.asarray(np.asarray(Image.open(refs[i])),dtype=cp.float32)/255
        y=1+(y[:,:,:3]-1)*y[:,:,3:]
        x,*h=context['bundle'](a,b,t)
        if i in fit:
            batch=cp.stack([v.ravel() for v in h+[y-x]])
            gram=gram+cp.asnumpy(batch@batch.T).astype('d')
            del batch
            if i==fit[-1]:
                l=np.linalg.cholesky(gram[:3,:3]+np.eye(3)*5)
                w=nnls(l.T,np.linalg.solve(l,gram[:3,-1]))[0]
                trials['SLAB']=w/max(1,w.sum())
                for j,ridge in enumerate([.005,.1,1,10]):
                    W=gram[:-1,:-1]+np.eye(len(h))*ridge
                    trials['B'+str(j)]=np.linalg.solve(W,gram[:-1,-1])
        else:
            def score(u):
                a=cp.rint(u.clip(0,1)*255)/255
                return float(-10*cp.log10(((a-y)**2).mean(dtype=cp.float64)))
            row={'view':i,'base':score(x)}
            for k,v in trials.items():
                row[k]=score(x+sum(z*float(j) for z,j in zip(h,np.round(v,4))))
            results.append(row)
            print('probe',row,flush=True)
        del h
    scores={k:np.mean([r[k] for r in results]) for k in results[0] if k!='view'}
    print('SCORES',scores,flush=True)
    best=max([k for k in trials if k.startswith('B')],key=scores.get)
    for tag,k in [('CHORD','SLAB'),('MIX',best)]:
        block=code(trials[k],k!='SLAB')
        dest=Path('models',tag)
        dest.mkdir(exist_ok=True)
        exported=raw+b'\n'+block.encode('ascii')
        assert len(exported)<=30000
        t0={'n':np}
        exec(block,t0)
        t1={'n':cp}
        exec(block,t1)
        args=[q[:,:32,:64] for q in [a,b,t]]
        err=np.abs(cp.asnumpy(t1['bundle'](*args))-t0['bundle'](*(cp.asnumpy(q) for q in args))).max()
        assert err<2e-5
        (dest/'world.py').write_bytes(exported)
        print(tag,len(exported),block)
    Path('layers-train.json').write_text(json.dumps(dict(parent=name,fit=fit,probe=screen,picked=best,scores=scores,records=results,weights={k:v.tolist() for k,v in trials.items()}),indent=2))
if __name__=='__main__':main(sys.argv[1])
