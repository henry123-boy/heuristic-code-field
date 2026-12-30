import math, time, numpy as np, torch as t, torch.nn.functional as F
from pathlib import Path
from codec import SPEC,estimate
from dataset import read
t.set_num_threads(2)
t.set_float32_matmul_precision("high")
def vec(a):return t.as_tensor(a,device='cuda',dtype=t.float)
def rand(*shape):return t.rand(*shape,device='cuda')
def ids(n,m):return t.randint(n,(m,),device='cuda')
def makebox():
    hull=np.load('fit/hull.npz')
    lo=np.floor(hull['lo'].astype(float)*100)/100
    hi=np.ceil(hull['hi'].astype(float)*100)/100
    return lo,hi
Q={5:5,10:6,30:8}
class CP:
    def __init__(self,k,state=None):
        self.k=k
        self.q=Q[k]
        self.r,lens,self.width,self.m,self.low,self.high,_a,_b=SPEC[k]
        self.lens=lens
        self.shape=[lens[0]*2,*lens[1:]]
        self.sign=vec([1.]*(self.r-{5:10,10:16,30:24}[k])+[-1.]*{5:10,10:16,30:24}[k])
        self.lo,self.hi=makebox()
        self.half=(vec(self.shape)-1)*.5
        self.center=vec((self.lo+self.hi)/2)
        self.scale=vec(2/(self.hi-self.lo))
        self.rad=vec([-3,-4,-1] if k==10 else [-2,0,0])/64
        self.post=vec([[.22,0,-.25],[.18,-.01,-.23],[.19,.03,-.29]])
        if state is not None:
            a=np.load(state)
            self.vars=[vec(a[s]).requires_grad_() for s in 'xyzh']
    def init(self,x):
        r=self.r
        pts=x[ids(len(x),r)]
        widths=.09+.42*rand(3,r)**2
        widths[:,:r//4]=.31+.33*rand(3,r//4)
        out=[]
        for i,(n,w) in enumerate(zip(self.lens,widths)):
            u=t.linspace(-1,1,self.shape[i],device='cuda')[-n:,None]
            c=pts[:,i] if i else pts[:,i].abs()
            v=t.exp(-.5*((u-c)/w).square())
            a=F.interpolate((rand(1,r,9)-.5)*.36,size=n,mode='linear',align_corners=True)[0].T
            v=v*(.62+rand(r)*.33)+a
            out.append(v)
        h=(rand(r,7)-.5)*.07
        h[:,0]=.19
        h[:r//4,0]=.077
        h[self.sign<0,0]=.02
        self.vars=[v.requires_grad_() for v in [*out,h]]
    def unpack(self):
        return [v.detach().cpu().numpy() for v in self.vars]
    def save(self,name):
        np.savez('fit/'+name+'.npz',**dict(zip('xyzh',self.unpack())),k=self.k,lo=self.lo,hi=self.hi)
    @t.no_grad()
    def clamp(self):
        for p in self.vars[:3]:p.clamp_(-self.m/self.q,self.m/self.q)
        self.vars[3].clamp_(self.low/38,self.high/38)
    def report(self):
        *v,h=self.unpack()
        size=estimate(self.k,[np.rint(a*self.q)for a in v],np.rint(h*38),np.zeros(25*(self.width+1)),self.lo,self.hi,100,10000)
        return f'{size:.1f}B pre-head'
    def expand(self,frac,noise=0,custom=None):
        xs=[]
        for j,v in enumerate(self.vars):
            q=self.q if j<3 else 38
            if j<3 and hasattr(self,"groups"):
                ix,keep=self.groups[j]
                v=v.flatten().index_select(0,ix).view_as(v)*keep
            a=v*q
            u=a+(a.round()-a).detach()*frac
            if noise:u=u+(t.rand_like(a)-.5)*noise*(1-frac)*a.detach().abs().clamp_max(1.)
            xs.append(u/q)
        h=xs.pop()
        if self.k!=5:
            for j,a in enumerate(xs):
                for _ in range(2):
                    l,r=t.roll(a,1,0),t.roll(a,-1,0)
                    b=(r-l).abs()
                    a=a+self.rad[j]*(((l+r)*.5-a)*(1-b.tanh())+.5*(2*a-l-r).tanh()*b)
                if self.k==30:
                    i,u,v=self.post[j].unbind()
                    l,r=t.roll(a,1,0)-a,t.roll(a,-1,0)-a
                    a=a+i*(l/(1+6*l*l)+r/(1+6*r*r))+u*(r-l)/(1+(r-l)**2)+v*a/(1+4*a*a)
                xs[j]=a
        if custom is not None:xs=custom(xs)
        xs[0]=t.cat([xs[0].flip(0)*self.sign,xs[0]])
        return *xs,h
    def rate(self):
        reg=0.
        for v in self.vars[:3]:
            a=v*self.q
            reg+=.43*t.log1p(a*a).mean()+t.log1p(3*(a[1:]-a[:-1]).square()).mean()
        return reg
    def predict(self,coords,arr):
        feat=1
        for a,u in zip(arr[:3],coords.unbind(1)):
            i=u.long().clamp(0,len(a)-2)
            w=(u-i).clamp(0,1)[:,None]
            feat=feat*(a.index_select(0,i)*(1-w)+a.index_select(0,i+1)*w)
        return feat@arr[3]

def solve(model,step,steps,lr0,rate,mode,log=500):
    start=time.time()
    lr=vec(lr0);frac=vec(.0);lam=vec(0.);sharp=vec(11.)
    opt=t.optim.Adam(model.vars,lr=lr,capturable=True,fused=True)
    stats=vec([0.]*5)
    def run():
        opt.zero_grad(set_to_none=True)
        loss,*terms=step(frac,sharp)
        reg=model.rate()
        loss=loss+lam*reg
        loss.backward()
        opt.step()
        model.clamp()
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
        graph.replay()
        if j%log==0 or j==steps:
            av=stats.cpu().numpy()/(j-prev); stats.zero_();prev=j
            assert np.isfinite(av).all(),av
            print(mode,model.k,j, ' '.join('%0.6g'%x for x in av),model.report(),round(time.time()-start,1),flush=True)
def init(k,it=4200,seed=711):
    t.manual_seed(seed)
    m=CP(k)
    dat=np.load('fit/surface.npz')
    n=int(dat['n'])
    ii=t.as_tensor(dat['ids'].astype('int64'),device='cuda')
    p=vec(dat['p'])
    y=vec(dat['solid'])
    x=t.stack([ii//(n*n),ii//n%n,ii%n],1).float()
    def coord(x):return (((x+.5)*(3/n)-1.5)-m.center)*m.scale
    m.init(coord(x[y>.52]))
    hot=t.where(p[:,3]>.13)[0]
    labels=t.zeros(n**3,device='cuda')
    labels[ii]=y
    print('box',m.lo,m.hi,'n',len(x),'surface',len(hot),'range',coord(x).amin(0),coord(x).amax(0),flush=True)
    def step(frac,sharp):
        i=hot[ids(len(hot),4096)]
        sel=t.cat([i,ids(len(x),4096)])
        near=(x.index_select(0,i)+(rand(4096,3)-.5)*12).round().clamp(0,n-1)
        target=labels.index_select(0,((near[:,0]*n+near[:,1])*n+near[:,2]).long())
        xyz=t.cat([coord(x.index_select(0,sel)),coord(near),2*rand(4096,3)-1])
        extra=((xyz[-4096:]/m.scale+m.center+1.5)*(n/3)).long().clamp(0,n-1)
        empty=labels.index_select(0,(extra[:,0]*n+extra[:,1])*n+extra[:,2])
        yy=t.cat([y.index_select(0,sel),target,empty])
        b=m.predict((xyz+1)*m.half,m.expand(frac,.13))
        g=b[:,0]
        err=g-yy*.96
        geom=(err.square()*(1.0+2.5*((yy-.5).abs()<.33))).mean()
        cl=((b[:4096,1:4]-(p.index_select(0,i)[:,:3]-.5)*g[:4096,None].detach().clamp(.22,1.))**2).mean()
        return geom+cl*.85,geom,cl,(g[-4096:]>.48).float().mean()
    solve(m,step,it,.033,{5:.0028,10:.0018,30:.00075}[k],'init')
    m.save('init'+str(k))
if __name__=='__main__':
    import sys
    for K in sys.argv[1:]:init(int(K))
