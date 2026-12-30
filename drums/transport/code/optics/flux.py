from image import *
model,out=sys.argv[1:]
assert not any(Path('data',k).exists() for k in ['val','test'])
# Flux and diffusion for three virtual absorbance channels with signed mobility.
prefix="""def expose(x):
 y=1-x
 u=n.stack([n.roll(y,j,k)for k in(0,1)for j in(1,-1)])
 d=u-y
 a=y*(1-y)
 f=d.mean(0)
 g=(d/(1+25*d*d)).mean(0)
 h=(d*d).mean(0)
"""
terms=['f','g','f*y','h','h*y','a','a*y','y','y-y.mean(2,keepdims=True)']
task={'n':np}
exec(prefix+" return "+','.join(terms),task)
F=task['expose']
G=0
for i,x,t in load(model):
    if i not in TRAIN:break
    W=np.stack([q[::2,::2].ravel() for q in (*F(x),x-t)])
    G=G+(W@W.T).astype('d')
p=[]
for size in range(2,len(terms)+1):
 for lam in [1e-5,.001,.01]:
    w=np.linalg.solve(G[:size,:size]+np.eye(size)*G[0,0]*lam,G[:size,-1])
    code=prefix+' return (x-(' + '+'.join(str(round(v*1.e4))+'*('+s+')' for v,s in zip(w,terms))+')/1e4).clip(0,1)\n'
    if len(code)+1+Path('models',model,'world.py').stat().st_size<=30000:p.append((w,code))
loss=np.zeros(len(p))
for i,x,t in load(model):
    if i not in PROBE: continue
    z=np.stack([q[::2,::2] for q in F(x)])
    for k,(w,_) in enumerate(p):
        loss[k]+=score(quant(x[::2,::2]-np.tensordot(np.round(w,4).astype('f'),z[:len(w)],axes=1)),t[::2,::2])
code=p[loss.argmax()][1]
exec(code,task)
views={i:[score(x,t),score(quant(task['expose'](x)),t)] for i,x,t in load(model)}
print('train',np.mean([views[i] for i in TRAIN],0),'probe',np.mean([views[i] for i in PROBE],0))
write(model,out,code)
Path(out+'train.json').write_text(json.dumps(dict(views=views,probe=PROBE,candidates=len(p))))
