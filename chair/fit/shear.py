from train import *
class Shear(Model):
 def __init__(self,k=10,r=96,src=None):
    super().__init__(k,'shear',r,src=src)
    self.width=26
    self.group=8
 def init(self,d):
    super().init(d)
    self.vars+=[vec(np.zeros((6,self.group))).requires_grad_()]
 def codes(self):
    a=[v.detach().cpu().numpy()for v in self.vars]
    return [np.rint(x*self.q).astype('i')for x in a[:3]],np.rint(a[3].ravel()*48).astype('i')
 def predict(self,p,arr,geo=False):
    g=self.group
    x,y,z=p.unbind(1)
    a,b,c,d,e,f=arr[-1]/4
    u=x.abs()[:,None]
    v=y[:,None]-u*a-(u.square()-.333)*b
    w=z[:,None]-u*c-(u.square()-.333)*d-v*e-(v.square()-.333)*f
    us=[]
    for j,(h,o) in enumerate(zip(arr[:3],(u,(v+1)*.5,(w+1)*.5))):
        if not j:
            o=o*(len(h)-1)
            i=o.flatten().long().clamp(0,len(h)-2)
            us.append(t.lerp(h.index_select(0,i),h.index_select(0,i+1),o-i[:,None]))
        else:
            q=o*(len(h)-1)
            k=q.long().clamp(0,len(h)-2)
            i=(k*g+t.arange(g,device='cuda')).flatten()
            h=h.reshape(-1,self.r//g)
            v0=t.lerp(h.index_select(0,i),h.index_select(0,i+g),(q-k).clamp(0,1).reshape(-1,1))
            us.append(v0.reshape(-1,self.r))
    val=F.relu(us[0]+us[1]+us[2]-2)*(1-(x<0).float()[:,None]*self.par*2)
    return val@(arr[3][:,:1] if geo else arr[3])
 def clamp(self):
    super().clamp()
    self.vars[3].data.clamp_(-45/48,45/48)
 def export(self):
    axes,h=self.codes()
    r=self.r
    sh=np.rint(self.vars[-1].detach().cpu().numpy()*48).astype('i').ravel()
    s,_=header(axes,np.r_[h,sh],self.m)
    offsets=list(np.cumsum([x.size for x in axes]+[len(h)]).astype(int).tolist())
    return s+f"""X,Y,Z,H,J=n.split(n.array(b),{offsets})
H=H.reshape(-1,7)/48
A=[a.reshape(8,-1,k).transpose(2,0,1)/8 for a,k in zip((X,Y,Z),{self.lens})]
def F(p):
 a,b,c,d,e,f=J.reshape(6,-1)/192
 x,y,z=p.T;u=abs(x[:,None])
 v=y[:,None]-u*a-(u*u-.333)*b
 w=z[:,None]-u*c-(u*u-.333)*d-v*e-(v*v-.333)*f
 s=-2;r=n.arange(8)
 for h,i in zip(A,(u,(v+1)/2,(w+1)/2)):
  i=i.clip(0,1)*(len(h)-1);j=n.minimum(i.astype(int),len(h)-2)
  s=s+h[j,r]+(h[j+1,r]-h[j,r])*(i-j)[:,:,None]
 t=n.maximum(s.reshape(-1,{r}),0);t[x<0,-{self.od}:]*=-1
 return t@H
"""
def go():
    t.manual_seed(711);d=Targets();m=Shear();m.init(d)
    solve(m,lambda a,b:d.step(m,a,b),2700,.016,.0012,'init',900)
    evaluate(m,d,'shear10','init')
    data=observations()
    t.manual_seed(713)
    solve(m,raystep(m,data,224,144),5500,.005,.00032,'fit',1100)
    m.save('shearR')
    sens=None
    print('prefix',len(m.export()))
    # Constrain the curve stream while reserving all affine terms and head.
    for goal in [8050,7850,7550]:
        if len(m.export())>goal:
            compact2(m,goal)
            break
    recover2(m,1500,data)
    if len(m.export())>8010:compact2(m,7980)
    evaluate(m,d,'shear10','end')
    m.save('shearE')
    sh=m.vars[-1].data
    old=sh.clone()
    print('shears',sh*48,flush=True)
    sh.zero_()
    evaluate(m,d,'shear10','off')
    sh.copy_(old)
    finish(m,'shear10',2400,width=24,res=144)
def compact2(m,goal):
    v,h=m.codes()
    raw=[a.detach().cpu().numpy()*8 for a in m.vars[:3]]
    target=goal-len(m.export())+size(v,h,m.m)-6
    lo=0.;hi=64.;best=None
    for _ in range(16):
        lag=(lo+hi)/2
        out=[cuts(a,np.ones_like(a),lag,m.m)for a in raw]
        if size(out,h,m.m)<target:best=out;hi=lag
        else:lo=lag
    assert best
    for p,z in zip(m.vars,best):p.data.copy_(vec(z)/m.q)
def recover2(m,steps,data):
    solve(m,raystep(m,data,224,152),steps,.0009,.00028,'refine',500)
if __name__=='__main__':go()
