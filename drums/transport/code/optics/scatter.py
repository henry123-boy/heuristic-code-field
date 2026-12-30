"""Select a small nonlinear rule on the sampled radiance leaving a surface.
Arguments: CP30 DIFF. Run in a fitwork with 16 training previews only.
"""
from image import *
import itertools
model, out=sys.argv[1:]
assert not any(Path('data',k).exists() for k in ['val','test'])
grid=(1,2,4,8)
# Fit local conditional transport in optical deficit y=1-x. Shared RGB weights.
BASE="""def expose(x):
 y=1-x
 a=y.mean(2,keepdims=True)
 g=[y,y*y,a*y,y-a]
 for r in %s:
  u=n.stack([n.roll(y,j,k)for k in(0,1)for j in(r,-r)])
  b=u.mean(0)
  d=b-y
  v=((u-y)**2).mean(0)
  g+=d,d*a,d*y,d/(1+25*v),d*abs(d),d*d,v,v*a,v*y,(b-b.mean(2,keepdims=True)),(u.min(0)+u.max(0))/2-y
"""
def fun(src):
    w={'n':np}
    exec(src,w)
    return w['expose']
features=fun(BASE%str(grid)+' return g\n')
gram=0
for i,x,y in load(model):
    if i not in TRAIN: break
    idx=np.s_[i%2::2,i//2%2::2,:]
    Z=np.array([f[idx].ravel() for f in features(x)+[x-y]])
    gram=gram+(Z@Z.T).astype('d')
trials=[]
for num in (1,2,3,4):
 for group in itertools.combinations(range(len(grid)),num):
    ids=np.r_[:4]
    for j in group: ids=np.r_[ids,4+j*11:15+j*11]
    for lam in (0.00001,0.0005,0.02):
        h=gram[np.ix_(ids,ids)]
        w=np.linalg.solve(h+np.eye(len(ids))*h[0,0]*lam,gram[ids,-1])
        w=np.rint(w*10000).astype(int)
        code=BASE%str(tuple(grid[j] for j in group))+' return (x-sum(z*k for z,k in zip(g,'+str(w.tolist()).replace(' ','')+'))/10000).clip(0,1)\n'
        if len(code)+1+Path('models',model,'world.py').stat().st_size<=30000:
            trials.append((code,ids,w*.0001))
loss=np.zeros(len(trials))
for i,x,y in load(model):
    if i not in PROBE: continue
    idx=np.s_[i%2::2,i//2%2::2,:]
    Z=np.array([f[idx].ravel() for f in features(x)])
    for k,(_,ix,w) in enumerate(trials):
        p=x[idx].ravel()-w.astype('f')@Z[ix]
        loss[k]+=score(quant(p),y[idx].ravel())
best=loss.argmax()
code=trials[best][0]
print('candidate count',len(trials),'probe average',loss[best]/8)
apply=fun(code)
report={i:[score(x,y),score(quant(apply(x)),y)] for i,x,y in load(model)}
print('measured',report)
print('train',np.mean([report[i] for i in TRAIN],0),'probe',np.mean([report[i] for i in PROBE],0))
write(model,out,code)
Path('optical_train.json').write_text(json.dumps(dict(model=model,out=out,train=TRAIN,probe=PROBE,averages=(loss/8).tolist(),selected=int(best),views=report),indent=2))
