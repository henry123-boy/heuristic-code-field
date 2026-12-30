from traincp import *
from codec import emit
import sys,json

def merge(m,_):
    m.groups=[]
    for v in m.vars[:3]:
        val=(v.detach()*m.q).round()
        n,r=val.shape
        ind=t.arange(n*r,device=v.device).view(n,r)
        start=(val!=val.roll(1,0))
        start[0]=True
        rep=(ind*start).cummax(0).values.flatten()
        m.groups.append((rep,(val!=0).float()))

@t.no_grad()
def finalize(m):
    for v,(rep,keep) in zip(m.vars,m.groups):
        v.copy_(v.flatten().index_select(0,rep).view_as(v)*keep)
    del m.groups

def cuts(v,g,lam,m):
    # Weighted Potts denoising on the actual quantizer alphabet.
    n,r=v.shape
    levels=np.arange(-m,m+1,dtype='f')
    unary=(v[:,:,None]-levels)**2*g[:,:,None]+lam*(.17*(levels!=0)+.035*abs(levels)).astype('f')
    dp=unary[0]
    action=np.empty((n,r,len(levels)),bool)
    best=np.empty((n,r),np.int32)
    rid=np.arange(r)
    for i in range(1,n):
        ix=best[i-1]=dp.argmin(1)
        val=dp[rid,ix,None]+lam
        action[i]=(dp>val)
        dp=np.minimum(val,dp)+unary[i]
    ix=best[-1]=dp.argmin(1)
    path=np.empty_like(v)
    path[-1]=levels[ix]
    for i in range(n-1,0,-1):
        ix=np.where(action[i,rid,ix],best[i-1],ix)
        path[i-1]=levels[ix]
    return path

def compact(m,sens,target,params=None):
    *axis,h=m.unpack()
    H=np.rint(h*38)
    if params is None:
        # Randomized proxy used solely for estimating head storage.
        w=np.random.default_rng(80).integers(m.low,m.high+1,25*(m.width+1))
        params=w,1000,100000
    w,s1,s2=params
    raw=[x*m.q for x in axis]
    grad=np.load('fit/'+sens+'_s.npz')
    scale=np.mean([np.mean(grad[z]**2)**.5 for z in 'xyz'])
    weight=[np.clip((grad[z]/max(scale,1.e-12))**1.45,.006,40)for z in 'xyz']
    def encode(axes):return estimate(m.k,axes,H,w,m.lo,m.hi,s1,s2)
    base=[np.rint(a)for a in raw]
    cost=encode(base)
    low=0.;hi=1.
    best=None
    if cost<=target: best=base,cost,0.
    else:
        for _ in range(13):
            out=[cuts(v,g,hi,m.m) for v,g in zip(raw,weight)]
            if encode(out)<=target:break
            hi*=2
        for _ in range(14):
            mid=(low+hi)/2
            out=[cuts(v,g,mid,m.m) for v,g in zip(raw,weight)]
            b=encode(out)
            if b<=target:best=out,b,mid;hi=mid
            else:low=mid
        if best is None:best=out,b,mid
    out,b,lag=best
    print('DP',m.k,'in',round(cost),'out',round(b),'target',target,'lambda',lag,'nonzero',sum(np.count_nonzero(y)for y in out),flush=True)
    for a,x in zip(m.vars,out):
        a.data.copy_(vec(x)/m.q)
    return out,H

def finalize_model(k,key,name,heads=5000,seed=715,transform=None,activation=None,reserve=0):
    from readout import fit
    m=CP(k,'fit/'+key+'.npz')
    if transform is None:transform=lambda s:s
    ax,h=compact(m,'geom'+str(k),1000*k-10-reserve)
    w=np.zeros((m.width+1)*25,'i')
    def src(w,a,b):return transform(emit(k,ax,h,w,m.lo,m.hi,a,b))
    init=src(w,1,1)
    w,a,b,err=fit(k,init,steps=heads,seed=seed,activation=activation)
    result=src(w,a,b)
    print('packed',name,len(result),'train_mse',err,flush=True)
    if len(result)>k*1000:
        ax,h=compact(m,'geom'+str(k),k*1000-reserve-12,(w,a,b))
        result=src(w,a,b)
    folder=Path('models')/name
    folder.mkdir(exist_ok=True,parents=True)
    assert not (folder/'freeze.json').exists()
    assert len(result.encode('ascii'))<=k*1000
    (folder/'world.py').write_bytes(result.encode('ascii'))
    np.savez('fit/'+name+'.npz',**dict(zip('xyz',[x/m.q for x in ax])),h=h/38,w=w,a=a,b=b)
    print(name,len(result),'finished',flush=True)

def seed(k):
    from rayfit import train
    opt=str(k)
    m=CP(k,'fit/geom'+opt+'.npz')
    compact(m,'geom'+opt,k*1000-26)
    m.save('cut'+opt)
    train(k,'cut'+opt,'fix'+opt,5100,0.,.003,714,mode='refine',held=True)
    finalize_model(k,'fix'+opt,'seed'+opt)

if __name__=='__main__':
    for k in sys.argv[1:]:
        seed(int(k))
