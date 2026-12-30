from core import *
from pack import size,header,cuts
import json
# A compact decoder for learned intersecting constraints. Distinct from multiplying three coordinate factors.
class Model:
 def __init__(self,k,kind='hinge',r=None,seed=711,src=None):
    self.k=k;self.kind=kind
    self.r=r or {5:56,10:80,30:128}[k]
    self.width={5:14,10:30,30:72}[k]
    self.lens={5:(48,96,130),10:(57,112,164),30:(89,176,248)}[k]
    self.q={5:6,10:8,30:11}[k];self.m={5:9,10:11,30:15}[k]
    self.center=vec([-.033,0,.025]);self.scale=1/vec([.80,.8,1.16])
    self.hh=vec([self.lens[0]-1,(self.lens[1]-1)/2,(self.lens[2]-1)/2])
    self.od=self.r//8
    self.par=vec([0.]*(self.r-self.od)+[1.]*self.od)
    self.vars=[]
    if src:
        dat=np.load('fit/'+src+'.npz')
        self.vars=[vec(dat['p'+str(i)]).requires_grad_()for i in range(int(dat['count']))]
 def init(self,data):
    r=self.r
    i=data.hot[ids(len(data.hot),r)]
    pts=((data.x[i]+.5)*(3/data.n)-1.5-self.center)*self.scale
    widths=.09+.45*rand(3,r)**2
    widths[:,:r//4]=.32+.54*rand(3,r//4)
    out=[]
    for i,(n,w) in enumerate(zip(self.lens,widths)):
        u=t.linspace(0 if i==0 else -1,1,n,device='cuda')[:,None]
        c=pts[:,i] if i else pts[:,i].abs()
        v=t.exp(-.5*((u-c)/w).square())
        a=F.interpolate((rand(1,r,9)-.5)*.25,size=n,mode='linear',align_corners=True)[0].T
        v=v*(.85+rand(r)*.22)+a
        out.append(v)
    h=(rand(r,7)-.5)*.05
    h[:,0]=.22
    h[:r//4,0]=.085
    h[-self.od:,0]=.01
    self.vars=[v.requires_grad_() for v in [*out,h]]
 def expand(self,frac,noise=0):
    xs=[]
    for j,v in enumerate(self.vars):
        q=self.q if j<3 else 48
        if j<3 and hasattr(self,'groups'):
            ix,keep=self.groups[j]
            v=v.flatten().index_select(0,ix).view_as(v)*keep
        a=v*q
        u=a+(a.round()-a).detach()*frac
        if noise:u=u+(t.rand_like(a)-.5)*noise*(1-frac)
        xs.append(u/q)
    return xs
 def predict(self,p,arr,geo=False):
    x,y,z=p.unbind(1)
    us=[]
    for a,u in zip(arr[:3],(x.abs()*(self.lens[0]-1),(y+1)*self.hh[1],(z+1)*self.hh[2])):
        i=u.long().clamp(0,len(a)-2)
        us.append(t.lerp(a.index_select(0,i),a.index_select(0,i+1),(u-i).clamp(0,1)[:,None]))
    v=self.combine(*us)
    v=v*(1-(x<0).float()[:,None]*self.par*2)
    return v@(arr[-1][:,:1] if geo else arr[-1])
 def combine(self,x,y,z):
    if self.kind=='hinge':return F.relu(x+y+z-2)
    if self.kind=='cone':return F.relu(1-(1-x)**2-(1-y)**2-(1-z)**2)
    if self.kind=='clasp':return F.relu(t.minimum(x,y)+z-1)
    if self.kind=='mirror':return F.relu(1-(x-y)**2-(2-x-y)**2-(1-z)**2)
    raise ValueError(self.kind)
 @t.no_grad()
 def clamp(self):
    for v in self.vars[:3]:v.clamp_(-self.m/self.q,self.m/self.q)
    self.vars[-1].clamp_(-45/48,45/48)
 def rate(self):
    reg=0.
    for v in self.vars[:3]:
        a=v*self.q
        reg+=.35*t.log1p(a*a).mean()+t.log1p(3*(a[1:]-a[:-1]).square()).mean()
    return reg
 def save(self,name):
    np.savez('fit/'+name+'.npz',**{'p'+str(i):v.detach().cpu().numpy() for i,v in enumerate(self.vars)},count=len(self.vars),k=self.k,r=self.r,kind=self.kind)
 def codes(self):
    *v,h=[a.detach().cpu().numpy()for a in self.vars]
    return [np.rint(x*self.q).astype('i')for x in v],np.rint(h.ravel()*48).astype('i')
 def report(self):
    return str(round(size(*self.codes(),self.m)))+' B state'
