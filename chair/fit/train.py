from screen import *
from exporter import source
from readout import fit
def compact(m,sens=None,params=None,reserve=12):
    # estimate rANS cost using smoothed frequencies consistent with the emitted code
    k=m.k
    w,a,b=params or (np.random.default_rng(12).integers(-45,46,25*(m.width+1)),1111,99999)
    init,stream=source(m,w,a,b)
    target=k*1000-reserve-len(init)+stream
    if stream<=target:
        print('ready',len(init),flush=True)
        return
    ax,h=m.codes()
    raw=[v.detach().cpu().numpy()*m.q for v in m.vars[:3]]
    if sens is None:sens=[np.ones_like(x) for x in raw]
    scale=np.mean([np.mean(grad**2)**.5 for grad in sens])
    weight=[np.clip((grad/max(scale,1.e-12))**1.4,.009,40) for grad in sens]
    lo=0.;hi=1.;best=None
    for j in range(26):
        lag=hi if best is None else (lo+hi)/2
        out=[cuts(v,g,lag,m.m)for v,g in zip(raw,weight)]
        cost=size(out,np.r_[h,w],m.m)
        if cost<=target:
            best=out,cost,lag;hi=lag
        else:
            lo=lag
            if best is None:hi*=3
        if best is not None and hi-lo<.0002*hi:break
    assert best is not None,(cost,target)
    for p,z in zip(m.vars,best[0]):p.data.copy_(vec(z)/m.q)
    print('DP',len(init),'->',round(best[1]+len(init)-stream),'lambda',best[2],flush=True)
def recover(m,steps,data,lr=.0024):
    m.groups=[]
    for v in m.vars[:3]:
        val=(v.detach()*m.q).round()
        n,r=v.shape
        ind=t.arange(n*r,device=v.device).view(n,r)
        start=(val!=val.roll(1,0));start[0]=True
        rep=(ind*start).cummax(0).values.flatten()
        m.groups.append((rep,(val!=0).float()))
    solve(m,raystep(m,data,448,192),steps,lr,0.,'refine',500)
    for v,(rep,keep) in zip(m.vars,m.groups):
        v.data.copy_(v.detach().flatten().index_select(0,rep).view_as(v)*keep)
    del m.groups
def finish(m,name,heads=2600,sens=None,width=None,res=None):
    k=m.k
    if width is None:width=getattr(m,'width',24)
    blank,_=source(m,width=width,res=res)
    if hasattr(m,'export') and len(blank)>k*1000:
        width-=math.ceil((len(blank)-k*1000+15)/25)
        assert width>0,width
        blank,_=source(m,width=width,res=res)
    d={}
    exec(blank,d)
    rng=np.random.default_rng(711);p=rng.uniform(-1,1,(4096,3))
    with t.no_grad():
        expected=m.predict(vec(p),m.expand(1.)).cpu().numpy()
    diff=np.abs(d['F'](p)-expected)
    print('roundtrip',name,len(blank),diff.max(),diff.mean(),width,flush=True)
    assert np.isfinite(diff).all() and diff.mean()<.005
    w,a,b,err=fit(width,blank,steps=heads,seed=715,activation='tanh')
    code,l=source(m,w,a,b,width,res)
    if len(code)>k*1000 and not hasattr(m,'export'):
        compact(m,sens,(w,a,b),reserve=6)
        code,l=source(m,w,a,b,width,res)
    print('WRITE',name,len(code),'stream',l,'head',width,err,flush=True)
    path=Path('models')/name
    path.mkdir(parents=True,exist_ok=True)
    assert len(code.encode('ascii'))<=k*1000 and not (path/'freeze.json').exists()
    (path/'world.py').write_text(code)
    (path/'selected.json').write_text(json.dumps(dict(name=name,kind=m.kind,bytes=len(code),stream=l,width=width,mesh_train_hit_mse=err,roundtrip_mean=float(diff.mean()),roundtrip_max=float(diff.max())),indent=2))
    m.save(name)
def train(kind,k,key,name,it=4000,rec=1400,heads=2300,r=None):
    d=Targets()
    if key=='new':m=run(kind,d,k,name,r,steps=4000)
    else:m=model(kind,k,key,r)
    t.manual_seed(713)
    data=observations()
    lr,rate={'orbit':(.002,.000001),'power':(.0008,.0)}.get(kind,(.006,{5:.00071,10:.00035,30:.00013}[k]))
    count=[t.zeros_like(v)for v in m.vars[:3]]
    if not hasattr(m,'export'):
        for v,buf in zip(m.vars,count):
            def record(g,b=buf):b.lerp_(g.detach().square(),.009)
            v.register_hook(record)
    solve(m,raystep(m,data,384 if kind!='power' else 160,128),it,lr,rate,'fit',500)
    m.save(name+'R')
    evaluate(m,d,name,'rays')
    sens=None
    if not hasattr(m,'export'):
        sens=[z.sqrt().cpu().numpy()for z in count]
        np.savez('fit/'+name+'sens.npz',*sens)
        compact(m,sens,reserve=65)
        evaluate(m,d,name,'cut')
        if rec:recover(m,rec,data)
        compact(m,sens,reserve=14)
        evaluate(m,d,name,'end')
        m.save(name+'E')
    del data,d
    t.cuda.empty_cache()
    finish(m,name,heads,sens,width={5:12,10:24,30:64}[k] if hasattr(m,'export')else None)
if __name__=='__main__':
    kind,k,key,name,*a=sys.argv[1:]
    train(kind,int(k),key,name,*map(int,a))
