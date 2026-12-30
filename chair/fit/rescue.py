from train import *
import re
# This is an ablation on the final C10 checkpoint. Freeze all spatial codes and original vertex MLP.
class Shell(Model):
 def __init__(self,active):
    super().__init__(10,'hinge',112,src='C10')
    self.active=active
    self.arr=[v.detach() for v in super().expand(1.)]
    self.vars=[(self.arr[-1]*4).requires_grad_(),vec([0.]*8).requires_grad_()]
 def expand(self,frac,noise=0):
    raw,w=self.vars
    h=raw/4
    self.sh=w+(w.mul(16).round().div(16)-w).detach()*frac
    return self.arr[:3]+[h+(h.mul(48).round().div(48)-h).detach()*frac]
 def predict(self,p,arr,geo=False):
    b=super().predict(p,arr)
    g=b[:,:1];x=b[:,1:4];y=b[:,4:]
    bias=self.sh[7]
    if self.active:bias=bias+4*(b[:,1:]@self.sh[:6,None])+16*(x*y).sum(-1,True)*self.sh[6]
    g=g+.078*(1-t.tanh(7*(g-.48)).square())*t.tanh(bias)
    return g if geo else t.cat([g,b[:,1:]],1)
 @t.no_grad()
 def clamp(self):
    self.vars[0].clamp_(-45/12,45/12)
    self.vars[1].clamp_(-4,4)
 def report(self):return str(self.vars[1].detach().cpu().numpy().round(3))
 def rate(self):return self.vars[1].square().mean()
 def write(self,name):
    src=Path('models/C10/world.py').read_text()
    old={}
    exec(src,old)
    w=old['w']
    self.expand(1.)
    a=(self.sh.detach().cpu().numpy()*16).round().astype(int).tolist()
    h=(self.vars[0].detach().cpu().numpy()*12).round().astype('i')
    assert np.array_equal(old['H']*48,np.rint(old['H']*48))
    s,_=header([np.rint(z*8).astype('i')for z in old['A']],np.r_[h.ravel(),w],11)
    s+=src[src.index('X,Y,Z,H,w='):]
    rule=' b=a@H;g=b[:,0]\n'
    rule+=f' k=n.array({a})/16\n t=k[7]+4*b[:,1:]@k[:6]+16*(b[:,1:4]*b[:,4:]).sum(1)*k[6]\n' if self.active else f' t={a[7]}/16\n'
    rule+=' g+=.078*(1-n.tanh(7*(g-.48))**2)*n.tanh(t)\n return b'
    s=s.replace(' return a@H',rule)
    d={}
    exec(s,d)
    q=np.random.default_rng(123).uniform(-1,1,(2048,3))
    diff=abs(self.predict(vec(q),self.expand(1.)).detach().cpu().numpy()-d['F'](q))
    print('end',name,len(s),a,diff.max(),diff.mean(),flush=True)
    assert diff.mean()<.0001 and len(s)<10001
    path=Path('models')/name
    path.mkdir(exist_ok=True)
    (path/'world.py').write_text(s)
    (path/'selected.json').write_text(json.dumps(dict(kind=name,bytes=len(s),gate=a)))
if __name__=='__main__':
    data=observations()
    for i,name in enumerate(['bias10','feedback10']):
        t.manual_seed(718)
        m=Shell(i)
        solve(m,raystep(m,data,304,172),1950,.0045,.000002,'refine',650)
        m.write(name)
