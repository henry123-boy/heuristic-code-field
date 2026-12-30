"""Locally curved power atoms for the folded Chair field.

Suggested schedule with core.solve:
  solve(m, lambda a,b: d.step(m,a,b), 3000, .004, 0., 'init')
  solve(m, raystep(m, obs, 512, 144), 7500, .00135, 0., 'fit')
  solve(m, raystep(m, obs, 768, 192), 2200, .00032, 0., 'refine')

Per atom we encode center, log standard deviations, a Cayley rotation,
even and odd signed mass, green and two color differences, odd lightness,
and three directional coefficients. The fixed-radix code makes the cost
independent of the parameter values, up to leading zeros and quote escapes.
"""
from itertools import permutations
import math
import numpy as np
import torch as t
from core import ids, vec
from pack import _literal


_BASE = [512,1024,1024]+[112]*3+[145]*3+[193,17,97,49,49]+[17]*4
_LO = [0,-512,-512]+[-116]*3+[-72]*3+[-65,-8,-48,-24,-24]+[-8]*4
_Q = [512]*3+[24]*3+[128]*3+[24,24,64,64,64]+[40]*4
_GAIN = [.55]*3+[3.5]*3+[.8]*3+[6.,1.,1.5,1.,1.]+[1.]*4


_BASE.append(17);_LO.append(-8);_Q.append(16);_GAIN.append(1.5)

def _principal_axes(cov):
    # Pick the equivalent eigenframe closest to identity. All pure
    # permutations and axis flips leave an ellipsoid's shape unchanged.
    val, eig = np.linalg.eigh(cov)
    rows = np.arange(len(cov))
    choices = np.array(list(permutations(range(3))))
    order = choices[np.abs(eig[:,np.arange(3),choices]).sum(-1).argmax(1)]
    rot = np.take_along_axis(eig, order[:,None,:], 2)
    diag = rot.diagonal(axis1=1, axis2=2)
    rot = rot * np.where(diag < 0, -1., 1.)[:,None,:]
    rot[rows,:,np.abs(diag).argmin(1)] *= np.where(np.linalg.det(rot)<0,-1.,1.)[:,None]
    skew = rot - rot.transpose(0,2,1)
    cayley = skew[:,[2,0,1],[1,2,0]] / (1+rot.trace(axis1=1,axis2=2)[:,None])
    sigma = np.sqrt(np.take_along_axis(val, order, 1).clip(0))*1.72
    return np.log(sigma.clip(.016,.40)), cayley


class Bent:
    def __init__(self, k=10, kind='bent', r=None, src=None):
        # TF32 rounds the individual terms before a near cancellation at mu.
        t.set_float32_matmul_precision('highest')
        self.k, self.kind = k, kind
        self.r = r or {5:136,10:377,30:1392}[k]
        self.width = {5:12,10:26,30:72}[k]
        self.center = vec([-.033,0,.025])
        self.scale = 1/vec([.80,.8,1.16])
        self.q = vec(_Q)
        self.gain = vec(_GAIN)
        self.lo = vec(_LO)/self.q/self.gain
        self.hi = (vec(_LO)+vec(_BASE)-1)/self.q/self.gain
        self.eye = t.eye(3,device='cuda')
        self.vars = []
        if src:
            with np.load('fit/'+src+'.npz') as d:
                self.r = int(d['r'])
                self.vars = [vec(d['p'+str(i)]).requires_grad_() for i in range(2)]
        self.cost = vec(self.r*sum(math.log(i,95) for i in _BASE))

    @t.no_grad()
    def init(self, data):
        # Lloyd cells from both the interior and the reliably observed shell.
        def folded(i):
            p = ((data.x.index_select(0,i)+.5)*(3/data.n)-1.5-self.center)*self.scale
            p[:,0].abs_()
            return p

        def nearest(p, c):
            bias = (c*c).sum(-1)
            return t.cat([(bias-2*(q@c.T)).argmin(1) for q in p.split(16384)])

        def collect(i, a):
            return a.new_zeros((self.r,)+a.shape[1:]).index_add_(0,i,a)

        r = self.r
        solid = t.where(data.y>.5)[0]
        shell = data.hot[data.y[data.hot]>.34]
        if not len(shell):
            shell = data.hot
        count = max(65536, r*256)
        j = t.cat([solid[ids(len(solid),count)],shell[ids(len(shell),count//2)]])
        p = folded(j)
        # Farthest-first seeds give even the thin, disconnected parts a cell.
        candidates = p[:32768]
        center = p[:r].clone()
        dist = candidates.new_full((len(candidates),),100.)
        for a in range(1,r):
            t.minimum(dist,(candidates-center[a-1]).square().sum(-1),out=dist)
            center[a:a+1].copy_(candidates.index_select(0,dist.argmax().reshape(1)))
        for _ in range(14):
            i = nearest(p,center)
            n = collect(i,t.ones_like(p[:,:1]))
            center = t.where(n>0,collect(i,p)/n.clamp_min(1),center)
        delta = p-center.index_select(0,i)
        cov = collect(i,delta[:,:,None]*delta[:,None,:])/n[:,None].clamp_min(1)
        log_sigma, rot = _principal_axes(cov.cpu().numpy())

        # Color is an independent partition of unity, including carving atoms.
        j = data.hot[ids(len(data.hot),count)]
        i = nearest(folded(j),center)
        col = data.p.index_select(0,j)
        w = col[:,3:4].clamp_min(.1)
        rgb = (collect(i,w*(col[:,:3]-.5)) / collect(i,w).clamp_min(.01))
        raw = p.new_zeros((r,len(_Q)))
        raw[:,:3] = center
        raw[:,3:6] = vec(log_sigma)
        raw[:,6:9] = vec(rot)
        raw[:,9] = 1.4
        raw[:,11] = rgb[:,1]
        raw[:,12:14] = rgb[:,[0,2]]-rgb[:,1:2]
        self.vars = [(raw/self.gain).requires_grad_(),vec(0.).requires_grad_()]
        self.clamp()

    def expand(self, frac, noise=0):
        def ste(z):
            u = z+(z.round()-z).detach()*frac
            if noise:
                u = u+(t.rand_like(z)-.5)*(noise*(1-frac))
            return u
        raw, axis = self.vars
        a = ste(raw*self.gain*self.q)/self.q
        axis = ste(axis*256)/4096
        c = a[:,:3]
        x,y,z = a[:,6:9].unbind(1)
        o = t.zeros_like(x)
        skew = t.stack((o,-z,y,z,o,-x,-y,x,o),1).view(-1,3,3)
        rot = self.eye+(skew+skew@skew)*(2/(1+x*x+y*y+z*z))[:,None,None]
        M = (rot*t.exp(-2*a[:,None,3:6]))@rot.transpose(1,2)
        h = (M@c[:,:,None]).squeeze(2)
        # -1/2 (p-c)' M (p-c) as a single dot product in ten features.
        T = t.cat((-.5*M.diagonal(dim1=1,dim2=2),
                   -t.stack((M[:,0,1],M[:,1,2],M[:,2,0]),1),
                   h,-.5*(h*c).sum(1,keepdim=True)),1).T
        w,u,g,r,b,l,dx,dy,dz = a[:,9:18].unbind(1)
        H = t.stack((w,u,t.ones_like(w),g+r,g,g+b,l,dx,dy,dz),1)
        D=rot*t.exp(-a[:,None,3:6])
        U=t.cat((D,-(D*c[:,:,None]).sum(1,keepdim=True)),1)
        return T,H,axis,U[:,:,0].T,U[:,:,2].T,a[:,18]

    def predict(self, p, arr, geo=False):
        T,H,axis,L,S,bend = arr
        x,y,z = p.unbind(1)
        x = x-axis
        side = t.tanh(40*x[:,None])
        x = x.abs()
        feat = t.stack((x*x,y*y,z*z,x*y,y*z,z*x,x,y,z,t.ones_like(x)),1)
        shift=(feat[:,6:]@L).square()*bend
        v = (feat@T+shift*(feat[:,6:]@S-.5*shift)).exp()@(H[:,:2] if geo else H)
        g = .96*t.sigmoid(4*(v[:,:1]+side*v[:,1:2]-1))
        if geo:
            return g
        color = t.cat((v[:,3:6]+side*v[:,6:7],side*v[:,7:8],v[:,8:]),1)
        # In raystep the surface point is differentiable and the readout
        # divides by this same g. Keep both sides of that cancellation live.
        mass = g if p.requires_grad else g.detach()
        return t.cat((g,color*(mass.clamp_min(.22)/v[:,2:3].clamp_min(.1))),1)

    @t.no_grad()
    def clamp(self):
        self.vars[0].clamp_(min=self.lo,max=self.hi)
        self.vars[1].clamp_(-.5,.5)

    def rate(self):
        return self.cost

    def save(self, name):
        np.savez('fit/'+name+'.npz',p0=self.vars[0].detach().cpu().numpy(),
                 p1=self.vars[1].detach().cpu().numpy(),count=2,k=self.k,r=self.r,kind=self.kind)

    def report(self):
        return f'{self.r} atoms {len(self.export())} B prefix'

    @t.no_grad()
    def export(self):
        # Mixed-radix coding: quantizer bins are exactly the decoder alphabet.
        vals = (self.vars[0]*self.gain*self.q).round().int().cpu().numpy()-_LO
        axis = int((self.vars[1]*256).round().item())
        assert (vals>=0).all() and (vals<_BASE).all()
        j = 0
        for row in vals[::-1].tolist():
            for base, digit in zip(_BASE[::-1],row[::-1]):
                j = j*base+digit
        buf = bytearray()
        while j:
            j,v = divmod(j,95**4)
            for _ in range(4):
                v,d = divmod(v,95)
                buf.append(32+d)
        literal = _literal(buf[::-1].lstrip(b' ').decode('ascii'))
        def compact(a):
            return str(a).replace(' ','')
        return f"""import numpy as n
j=0;u=[]
for i in {literal}:j=j*95+i-32
for i in {compact(_BASE)}*{self.r}:j,d=divmod(j,i);u+=d,
a=(n.reshape(u,(-1,19))+{compact(_LO)})/{compact(_Q)}
c=a[:,:3];x,y,z=a[:,6:9].T;o=x*0;I=n.eye(3)
R=2*n.linalg.inv(I-n.c_[o,-z,y,z,o,-x,-y,x,o].reshape(-1,3,3))-I
M=(R*n.exp(-2*a[:,None,3:6]))@R.transpose(0,2,1)
h=(M@c[:,:,None])[:,:,0]
T=n.c_[-M[:,[0,1,2,0,1,2],[0,1,2,1,2,0]]/[2,2,2,1,1,1],h,-(h*c).sum(1)/2].T
m,u,g,r,b,l,x,y,z,k=a[:,9:].T
E=R*n.exp(-a[:,None,3:6])
J=n.concatenate((E,-(E*c[:,:,None]).sum(1,keepdims=True)),1)
H=n.c_[m,u,o+1,g+r,g,g+b,l,x,y,z]
def F(p):
 x,y,z=p.T;x=x-({axis}/4096);s=n.tanh(40*x[:,None]);x=abs(x)
 f=n.c_[x*x,y*y,z*z,x*y,y*z,z*x,x,y,z,x*0+1];p=f[:,6:]
 q=(p@J[:,:,0].T)**2*k
 t=f@T+q*(p@J[:,:,2].T-q/2)
 v=n.exp(t,t)@H
 g=.96/(1+n.exp(4*(1-v[:,:1]-s*v[:,1:2])))
 return n.c_[g,n.c_[v[:,3:6]+s*v[:,6:7],s*v[:,7:8],v[:,8:]]*(g.clip(.22)/v[:,2:3].clip(.1))]
"""
