"""Shared GPU fitter. The temporary sparse target never enters world.py."""
import math, time, numpy as np, torch as t, torch.nn.functional as F
from pathlib import Path
from dataset import read
t.set_num_threads(2)
t.set_float32_matmul_precision("high")
def vec(a):return t.as_tensor(a,device='cuda',dtype=t.float)
def rand(*shape):return t.rand(*shape,device='cuda')
def ids(n,m):return t.randint(n,(m,),device='cuda')
def solve(model,step,steps,lr0,rate,mode,log=500):
    start=time.time()
    lr=vec(lr0);frac=vec(.0);lam=vec(0.);sharp=vec(11.)
    opt=t.optim.Adam(model.vars,lr=lr,capturable=True,fused=True)
    stats=vec([0.]*5)
    def run():
        opt.zero_grad(set_to_none=True)
        loss,*terms=step(frac,sharp)
        reg=model.rate()+lam*0
        loss=loss+lam*reg
        loss.backward()
        opt.step()
        if hasattr(model,'clamp'):model.clamp()
        with t.no_grad():stats.add_(t.stack([loss,*terms,reg]))
    s=t.cuda.Stream();s.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(s):
        for i in range(5):run()
    t.cuda.current_stream().wait_stream(s)
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph):run()
    stats.zero_()
    prev=0
    for j in range(1,steps+1):
        if j%25==1:
            u=j/steps
            lr.fill_(lr0*(.12+.88*.5*(1+math.cos(math.pi*u))))
            if mode=='init':
                frac.fill_(max(0.,min(.36,(u-.35)*.6)))
                lam.fill_(rate*min(1,u*4))
            else:
                frac.fill_(min(1.,(.35 if mode=='fit' else .82)+(.85 if mode=='fit' else .32)*u))
                lam.fill_(rate*(.4+.6*min(1.,u*3)))
                sharp.fill_(12+36*u)
        if mode=="refine" and j>steps*.80:frac.fill_(1.)
        graph.replay()
        if j%log==0 or j==steps:
            av=stats.cpu().numpy()/(j-prev); stats.zero_();prev=j
            assert np.isfinite(av).all(),av
            print(mode,j, ' '.join('%0.6g'%x for x in av),round(time.time()-start,1),flush=True)
def observations():
    _,image,T,f=read('train')
    img=t.as_tensor(image,device='cuda')
    poses=vec(T[:,:3].copy())
    # Balanced rays, edge band based only on the training images.
    fg=(img[:,:,:,3]>12).reshape(-1)
    edge=t.zeros_like(fg).reshape(len(img),800,800)
    for j in range(0,len(img),10):
        rgba=img[j:j+10].float()/255
        rgb=1+(rgba[...,:3]-1)*rgba[...,3:]
        g=rgb.mean(-1)
        slope=(g-t.roll(g,2,2)).abs()+(g-t.roll(g,2,1)).abs()
        edge[j:j+10]=F.max_pool2d((slope>.13).float(),5,1,2)>0
    return img.reshape(-1,4),poses,float(f),t.where(fg)[0],t.where(edge.reshape(-1))[0]


class Targets:
 def __init__(self):
    dat=np.load('fit/surface.npz')
    n=self.n=int(dat['n'])
    ii=t.as_tensor(dat['ids'].astype('int64'),device='cuda')
    self.p=vec(dat['p'])
    self.y=vec(dat['solid'])
    self.x=t.stack([ii//(n*n),ii//n%n,ii%n],1).float()
    self.hot=t.where(self.p[:,3]>.13)[0]
    self.labels=t.zeros(n**3,device='cuda')
    self.labels[ii]=self.y
 def batch(self,m,b=4096):
    x,p,hot,y,labels,n=self.x,self.p,self.hot,self.y,self.labels,self.n
    def coord(x):return (((x+.5)*(3/n)-1.5)-m.center)*m.scale
    i=hot[ids(len(hot),b)]
    sel=t.cat([i,ids(len(x),b)])
    near=(x.index_select(0,i)+(rand(b,3)-.5)*12).round().clamp(0,n-1)
    target=labels.index_select(0,((near[:,0]*n+near[:,1])*n+near[:,2]).long())
    xyz=t.cat([coord(x.index_select(0,sel)),coord(near),2*rand(b,3)-1])
    extra=((xyz[-b:]/m.scale+m.center+1.5)*(n/3)).long().clamp(0,n-1)
    empty=labels.index_select(0,(extra[:,0]*n+extra[:,1])*n+extra[:,2])
    yy=t.cat([y.index_select(0,sel),target,empty])
    return xyz,yy,p.index_select(0,i)[:,:3]-.5
 def step(self,m,frac,sharp):
    xyz,yy,col=self.batch(m)
    b=m.predict(xyz,m.expand(frac,.16))
    g=b[:,0]
    err=(g-yy*.96)
    geom=(err.square()*(1.0+2.5*((yy-.5).abs()<.33))).mean()
    cl=((b[:4096,1:4]-col*g[:4096,None].detach().clamp(.22,1.))**2).mean()
    return geom+cl*.85,geom,cl,(g[-4096:]>.48).float().mean()

def raystep(m,data,B=512,K=144,mask_weight=.11):
    img,poses,f,mass,edges=data
    lin=t.arange(K,device='cuda')[None]
    dt=3.14/K
    def step(frac,sharp):
        h=m.expand(frac,.12)
        ix=t.cat([ids(len(img),B//4),mass[ids(len(mass),B//2)],edges[ids(len(edges),B//4)]])
        cam=poses.index_select(0,ix//640000)
        j=ix%640000
        u=(j%800-399.5)/f;v=(399.5-j//800)/f
        d=cam[:,:,0]*u[:,None]+cam[:,:,1]*v[:,None]-cam[:,:,2]
        direction=F.normalize(cam[:,:,3],dim=1)
        rgba=img.index_select(0,ix).float()/255
        gt=1+(rgba[:,:3]-1)*rgba[:,3:]
        ts=t.linalg.norm(cam[:,:,3],dim=1,keepdim=True)-1.57+(lin+rand(B,1))*dt
        xyz=((cam[:,:,3]-m.center)[:,None]+d[:,None]*ts[...,None])*m.scale
        val=m.predict(xyz.reshape(-1,3),h,True).reshape(B,K)
        val=t.where((xyz.abs()>1).any(-1),0.,val)
        cum=((val-.48)*sharp).sigmoid().cummax(1).values
        weights=cum-F.pad(cum[:,:-1],(1,0))
        mx,idx=weights.detach().topk(4,1)
        curr=val.gather(1,idx)
        prev=val.gather(1,(idx-1).clamp_min(0))
        cut=.48+t.logit((cum.gather(1,idx)-.5*mx).detach().clamp(.001,.999))/sharp
        shift=((curr-cut)/(curr-prev).clamp_min(.035)).clamp(0.,1.)
        shift=shift.detach()*.5+shift*.5
        loc=xyz.gather(1,idx[...,None].expand(-1,-1,3))-shift[...,None]*(d*m.scale)[:,None,:]*dt
        colors=m.predict(loc.reshape(-1,3),h).reshape(B,4,7)
        q=colors[:,:,1:]/colors[:,:,:1].clamp_min(.22)
        rgb=(.5+q[:,:,:3]-(q[:,:,3:]*direction[:,None]).sum(-1,True)).clamp(-.035,1.035)
        if hasattr(m,'rgb'):
            rgb=m.rgb(loc,h,colors,direction)
        alpha=cum[:,-1:]
        W=weights.gather(1,idx)
        W=W*(alpha/W.sum(1,keepdim=True).clamp_min(1.e-5))
        pred=1+((rgb-1)*W[:,:,None]).sum(1)
        col=(pred-gt).square().mean()
        mask=(alpha-rgba[:,3:]).square().mean()
        return col+mask_weight*mask,col,mask,(pred[:B//4]-gt[:B//4]).square().mean()
    return step
