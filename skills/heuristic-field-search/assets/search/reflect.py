"""Linearly lifted VM with separate shape and reflectance readouts.

Variant 0 uses a world-space normal and a reflected view vector. Variant 1
keeps the same byte allocation but hides normals and reflection from the
angular head. Neither the grid path nor the initialization path needs normals.
"""
import numpy as np
import torch
from torch.nn.functional import grid_sample


def _dims(shape):
    r, g, l, a, b, c = shape
    k = 3*r + 3
    # Number of signed levels on each side, reciprocal quantization step.
    return [
        ((3, r, g, g), 4, 4), ((3, r, 1, l), 32, 16),
        ((k+1, a), 32, 16), ((a+1, 1), 32, 16),
        ((k+1, b), 32, 16), ((b+1, 6), 32, 32),
        ((k, 3), 32, 32), ((17, c), 32, 16), ((c+1, 3), 32, 32)
    ]


def _source(shape, center, half, raw, payload):
    r, g, l, a, b, c = shape
    n = 159 if g < 44 else 191
    dims = _dims(shape)
    head = ','.join(f'J({x},{y})/{s}' for (x,y),_,s in dims[2:])
    return f"""import numpy as n
N=n.full(3,{n})
A={center}
B={half}
T=n.frombuffer(r'{payload}!'.encode(),'B')[:-1].astype(float)-48
def I(x):
 l,h=n.split(x,2,-1)
 return n.stack((l,(l+n.concatenate((l[...,1:],l[...,-1:]),-1)+h)/2),-1).reshape(x.shape)
def J(x,y):
 global T
 z,T=T[:x*y],T[x*y:]
 return z.reshape(x,y)-32
m=J(1,{3*r*g*g//2})+32
m=(n.stack((m%8,m//8),-1).reshape(3,{r},{g},{g})-4)/4
M=I(I(m).swapaxes(2,3)).transpose(0,3,2,1)
V=I(J({3*r},{l}).reshape(3,{r},{l})/16).transpose(0,2,1)
W,U,Y,H,K,R,S={head}
def D(x,w):return n.einsum('ij,jk->ik',x,w)
def L(x,w,u):return D(n.tanh(D(x,w[:-1])+w[-1]),u[:-1])+u[-1]
def pos(v):return (n.asarray(v)*2/N-1)*B+A
def F(p,q=0):
 p=p.clip(-1,1)
 t=(p+1)*{(g-1)/2}
 i=t.astype('i').clip(0,{g-2})
 u=(p+1)*{(l-1)/2}
 k=u.astype('i').clip(0,{l-2})
 Z=[]
 for j in range(3):
  a,b=i.T[[j,j-2]]
  x,y=(t-i).T[[j,j-2],:,None]
  c=k[:,j-1]
  z=(u-k)[:,j-1,None]
  m,v=M[j],V[j]
  Z.append(((m[b,a]*(1-x)+m[b,a+1]*x)*(1-y)+(m[b+1,a]*(1-x)+m[b+1,a+1]*x)*y)*(v[c]*(1-z)+v[c+1]*z))
 f=n.concatenate(Z+[p],1)
 s=f[:,:-3:{r}].sum(1)+L(f,W,U)[:,0]
 if q:return s
 o=L(f,Y,H)
 return .48*n.tanh(s),.5+.5*n.tanh(o[:,:3]+D(f,K)),n.tanh(o[:,3:])/8
def grid():
 return n.stack([.48*n.tanh(F(n.stack(n.unravel_index(n.arange(i,i+32768),N+1),1)*2/N-1,1)) for i in range(0,{(n+1)**3},32768)]).reshape(N+1)
def values(v):
 p=n.asarray(v)*2/N-1
 s,C,d=F(p)
 m=n.stack([F(p-e,1)-F(p+e,1) for e in n.eye(3)*(.8/{g})],1)/B
 m=m/n.maximum(n.linalg.norm(m,axis=1,keepdims=True),1e-8)*{int(not raw)}
 return s,C,n.concatenate((d,m),1)
def color(C,Z,d):
 u,m=Z[:,:3],Z[:,3:]
 h=(m*d).sum(1,keepdims=True)
 t=n.concatenate((C*2-1,u*8,m,n.broadcast_to(d,m.shape),d-2*h*m,h),1)
 return (C+(u*d).sum(1,keepdims=True)+.2*n.tanh(L(t,R,S))).clip(0,1)
def P(x,y,z,a,b):
 s,C,Z=values((((n.array([[x,y,z]])-A)/B)+1)*N/2)
 return s[0],*color(C,Z,[n.cos(a)*n.sin(b),n.sin(a)*n.sin(b),n.cos(b)])[0]
"""


def _choose(cap, center, half, raw):
    r, a, b, c = ((2, 9, 13, 6) if cap < 8000 else (3, 13, 21, 8) if cap < 15000
                  else (4, 16, 28, 12) if cap < 25000 else (5, 20, 34, 14))
    choices = []
    for g in range(12, 110, 2):
        for j in range(-4, 9):
            shape = r, g, g, a+j//2, b+j, c
            weights = sum(x*y for (x, y), _, _ in _dims(shape)[2:])
            remain = cap - 3*r*g*g//2 - weights - len(_source(shape, center, half, raw, ''))
            if remain < g*3*r:
                continue
            # Extra axial samples need only O(g) storage.
            l = min(3*g, 2*(remain//(6*r)))
            while l >= g:
                shape = r, g, l, a+j//2, b+j, c
                size = len(_source(shape, center, half, raw, '')) + 3*r*(g*g//2+l) + weights
                if size <= cap:
                    penalty = cap - size + abs(j)*5 + abs(l-g*1.5)*.7
                    choices.append((penalty, shape))
                    break
                l -= 2
    if not choices:
        raise ValueError('reflect requires a budget >= 5000 bytes')
    return min(choices)[1]


def _lift(x):
    low, high = x.chunk(2, -1)
    pred = .5*(low + torch.cat((low[..., 1:], low[..., -1:]), -1) + high)
    return torch.stack((low, pred), -1).flatten(-2)


def _mlp(f, w, u):
    return (f @ w[:-1] + w[-1]).tanh() @ u[:-1] + u[-1]


class Reflect:
    lr = .019
    batch = 256
    rate_weight = 0.

    def __init__(self, cap, variant, config):
        self.cap = int(cap)
        self.origin, self.rad = (list(map(float, config[k])) for k in ('center', 'half'))
        self.raw = bool(variant)
        self.shape = _choose(cap, self.origin, self.rad, self.raw)
        r, g, l, a, b, c = self.shape
        self.spec = _dims(self.shape)
        self.vars = [torch.randn(*shape, device='cuda') for shape, _, _ in self.spec]
        m, v, w, u, y, t, k, R, S = self.vars
        m.mul_(.105)
        v.mul_(.19)
        v[..., :l//2].add_(1.)
        for x in (w, y, R):
            x.mul_(1.35/(x.shape[0]-1)**.5)
            x[-1].mul_(.35)
        for x, amp in ((u, .55), (t, .65), (S, .25)):
            x.mul_(amp/(x.shape[0]-1)**.5)
            x[-1].zero_()
        u[-1].fill_(-.35)
        k.mul_(.09)
        self.step = torch.eye(3, device='cuda') * (.8/g)
        self.extent = m.new_tensor(self.rad)
        self.zero = m.new_zeros(())
        for x in self.vars:
            x.requires_grad_()

    def rate(self):
        return self.zero

    @torch.no_grad()
    def clamp(self):
        for x, (_, q, scale) in zip(self.vars, self.spec):
            x.clamp_(-q/scale, (q-1)/scale)

    def expand(self, frac, noise):
        def qat(x, spec):
            _, q, scale = spec
            z = x*scale
            t = z.detach()
            return (z + frac*(t.round().clamp(-q, q-1)-t) + noise*(torch.rand_like(t)-.5))/scale

        m, v, *rest = [qat(x, spec) for x, spec in zip(self.vars, self.spec)]
        return (_lift(_lift(m).transpose(2, 3)).transpose(2, 3), _lift(v), *rest)

    def _field(self, p, h, only):
        m, v, w, u, y, t, k, _, _ = h
        p = p.clamp(-1, 1)
        xy = torch.stack((p, p.roll(-1, 1)), -1).transpose(0, 1).unsqueeze(1)
        z = torch.stack((p.roll(1, 1), torch.zeros_like(p)), -1).transpose(0, 1).unsqueeze(1)
        plane = grid_sample(m, xy, padding_mode='border', align_corners=True)
        line = grid_sample(v, z, padding_mode='border', align_corners=True)
        z = plane*line
        f = torch.cat((z.flatten(0, 2).T, p), 1)
        s = z[:, 0, 0, :].sum(0) + _mlp(f, w, u).flatten()
        if only:
            return s
        o = _mlp(f, y, t)
        return s, (o[:, :3]+f@k).tanh()*.5, o[:, 3:].tanh()*.125

    def predict(self, p, h, only=False):
        if only:
            return self._field(p, h, True).tanh()*.48+.48
        s, diffuse, direct = self._field(p, h, False)
        g = s[:, None].tanh()*.48+.48
        scale = g.clamp_min(.22)
        return torch.cat((g, diffuse*scale, direct*scale), 1)

    @torch.no_grad()
    def _normals(self, p, h):
        # World-space normal. Detaching avoids moving silhouettes to fit
        # glints and saves the six additional grid-sample backwards.
        q = p.reshape(1, -1, 3)
        delta = self.step[:, None]
        x = torch.cat((q-delta, q+delta), 0).reshape(-1, 3)
        f = self._field(x, h, True).reshape(6, -1)
        normal = (f[:3]-f[3:]).T / self.extent
        return (normal/normal.norm(dim=1, keepdim=True).clamp_min(1e-8)).reshape_as(p)

    def rgb(self, loc, h, colors, direction):
        diff, u = (colors[..., 1:]/colors[..., :1].clamp_min(.22)).chunk(2, -1)
        m = torch.zeros_like(loc) if self.raw else self._normals(loc, h)
        d = direction[:, None, :].expand_as(loc)
        nd = (m*d).sum(-1, keepdim=True)
        view = torch.cat((diff*2, u*8, m, d, d-2*nd*m, nd), -1)
        spec = _mlp(view.reshape(-1, 16), *h[-2:]).reshape_as(loc).tanh()*.2
        return (.5 + diff + (u*d).sum(-1, keepdim=True) + spec).clamp(0, 1)

    @torch.no_grad()
    def export(self):
        arrays = [
            (x*scale).round().clamp(-q, q-1).add(q).to(torch.uint8).cpu().numpy().ravel()
            for x, (_, q, scale) in zip(self.vars, self.spec)
        ]
        a = arrays[0]
        arrays[0] = a[::2] + 8*a[1::2]
        encoded = (np.concatenate(arrays) + 48).tobytes().decode('ascii')
        source = _source(self.shape, self.origin, self.rad, self.raw, encoded)
        assert len(source.encode()) <= self.cap
        return source


def build(cap, variant, config):
    return Reflect(cap, variant, config)
