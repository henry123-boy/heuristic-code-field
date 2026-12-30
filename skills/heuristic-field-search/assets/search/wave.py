"""Quantized vector-matrix fields, spatial or separable CDF 5/3.

One ASCII character holds two 3-bit samples, or one 6-bit parameter.
The serialized length is therefore independent of optimizer state.
"""
import numpy as np
import torch
from torch.nn.functional import grid_sample


# The separable lifting is evaluated only once at import.  Each highpass
# has half the step of the adjacent lowpass.  Replicate both endpoints.
_LIFT = """def I(x):
 l,h=n.split(x,2,-1)
 h=h/2
 l=l-(h+n.concatenate((h[...,:1],h[...,:-1]),-1))/4
 return n.stack((l,h+(l+n.concatenate((l[...,1:],l[...,-1:]),-1))/2),-1).reshape(x.shape)
M=I(I(M).swapaxes(2,3)).swapaxes(2,3)
"""


def _source(shape, wave, center, half, payload):
    r, g, h = shape
    k = 3 * r
    p = k * g * g // 2
    end = p + k * g
    # A sentinel keeps a raw string ending with a backslash valid.
    return f"""import numpy as n
N=n.full(3,{159 if g<46 else 191})
A={center}
B={half}
M,V,W,U=n.split(n.frombuffer(r'{payload}!'.encode(),'B')[:-1].astype('f')-48,[{p},{end},{end+(k+1)*h}])
M=(n.stack((M%8,M//8),1).reshape(3,{r},{g},{g})-4)/4
{_LIFT if wave else ''}M=M.transpose(0,2,3,1)
V=(V.reshape(3,{r},{g}).transpose(0,2,1)-32)/16
W=(W.reshape({k+1},{h})-32)/16
U=(U.reshape(-1,7)-32)/32
def pos(v):return (n.asarray(v)*2/N-1)*B+A
def values(v):
 t=n.asarray(v,'f').clip(0,N)*({g-1}/N)
 i=t.astype('i').clip(0,{g-2})
 w=(t-i).astype('f')
 Z=[]
 for j in range(3):
  a,b,c=i.T[[j,j-2,j-1]]
  x,y,z=w.T[[j,j-2,j-1],:,None]
  m,l=M[j],V[j]
  Z.append(((m[b,a]*(1-x)+m[b,a+1]*x)*(1-y)+(m[b+1,a]*(1-x)+m[b+1,a+1]*x)*y)*(l[c]*(1-z)+l[c+1]*z))
 o=n.tanh(n.tanh(n.concatenate(Z,1)@W[:-1]+W[-1])@U[:-1]+U[-1])
 return o[:,0]*.48,.5+.5*o[:,1:4],o[:,4:]/8
def grid():
 s=tuple(N+1)
 return n.stack([values(n.stack(n.unravel_index(n.arange(i,i+32768),s),1))[0] for i in range(0,n.prod(s),32768)]).reshape(s)
def color(C,D,d):return (C+(D@d)[:,None]).clip(0,1)
def P(x,y,z,a,b):
 s,C,D=values((((n.array([[x,y,z]])-A)/B)+1)*N/2)
 return s[0],*color(C,D,[n.cos(a)*n.sin(b),n.sin(a)*n.sin(b),n.cos(b)])[0]
"""


def _choose(cap, wave, center, half):
    # Keep comparable ranks across each pair. Spend the last bytes on
    # hidden channels, accounting for changes in decimal index lengths.
    r, target = ((2, 20) if cap < 8000 else (3, 26) if cap < 15000
                 else (4, 32) if cap < 25000 else (5, 40))
    choices = []
    for g in range(8, 114, 2):
        for h in range(max(10, target - 8), target + 19):
            shape = (r, g, h)
            payload = 3*r*g*g//2 + 3*r*g + (3*r+1)*h + (h+1)*7
            size = len(_source(shape, wave, center, half, '')) + payload
            if size <= cap:
                choices.append((size - 2 * abs(h - target), shape))
    if not choices:
        raise ValueError('Wave VM requires a budget of at least 5000 bytes')
    return max(choices)[1]


def _lift(x):
    low, high = x.chunk(2, -1)
    high = high * .5
    low = low - .25 * (high + torch.cat((high[..., :1], high[..., :-1]), -1))
    high = high + .5 * (low + torch.cat((low[..., 1:], low[..., -1:]), -1))
    return torch.stack((low, high), -1).flatten(-2)


class Wave:
    lr = .023
    rate_weight = 0.

    def __init__(self, cap, variant, config):
        self.cap, self.wave = int(cap), bool(variant)
        self.box_origin, self.half = (list(map(float, config[key])) for key in ('center', 'half'))
        self.shape = _choose(cap, self.wave, self.box_origin, self.half)
        r, g, h = self.shape
        k = 3*r

        def draw(*dims):
            return torch.randn(*dims, device='cuda')

        planes = draw(3, r, g, g) * .115
        lines = draw(3, r, 1, g) * .23 + 1.
        first = draw(k+1, h) * (1.25 / k**.5)
        first[-1] *= .5
        last = draw(h+1, 7) * (.6 / h**.5)
        last[-1].zero_()
        last[-1, 0] = -.28
        self.vars = [x.requires_grad_() for x in (planes, lines, first, last)]
        self.spec = ((4, 4), (16, 32), (16, 32), (32, 32))
        self.zero = planes.new_zeros(())

    def rate(self):
        return self.zero

    @torch.no_grad()
    def clamp(self):
        for x, (scale, q) in zip(self.vars, self.spec):
            x.clamp_(-q/scale, (q-1)/scale)

    def expand(self, frac, noise):
        def quant(x, scale, q):
            z = x * scale
            target = z.detach().round().clamp(-q, q-1)
            # Straight-through derivative, also for a clipped parameter.
            return (z + frac*(target - z.detach()) + noise*(torch.rand_like(z)-.5))/scale

        m, v, w, u = (quant(x, *spec) for x, spec in zip(self.vars, self.spec))
        if self.wave:
            m = _lift(_lift(m).transpose(2, 3)).transpose(2, 3)
        return m, v, w, u

    def predict(self, p, h, only=False):
        m, v, w, u = h
        # Each batch element interpolates one orientation at every point.
        # Grid sample orders the coordinates as (column, row).
        xy = torch.stack((p, p.roll(-1, 1)), -1).transpose(0, 1).unsqueeze(1)
        z = torch.stack((p.roll(1, 1), torch.zeros_like(p)), -1).transpose(0, 1).unsqueeze(1)
        a = grid_sample(m, xy, padding_mode='border', align_corners=True)
        b = grid_sample(v, z, padding_mode='border', align_corners=True)
        f = (a*b).flatten(0, 2).T
        hidden = torch.tanh(f @ w[:-1] + w[-1])
        if only:
            return (hidden @ u[:-1, :1] + u[-1, :1]).tanh().flatten()*.48 + .48
        o = torch.tanh(hidden @ u[:-1] + u[-1])
        g = o[:, :1]*.48 + .48
        d = g.clamp_min(.22)
        return torch.cat((g, o[:, 1:4]*(d*.5), o[:, 4:]*(d*.125)), 1)

    @torch.no_grad()
    def export(self):
        arrays = [
            (x*scale).round().clamp(-q, q-1).add(q).to(torch.uint8).cpu().numpy().ravel()
            for x, (scale, q) in zip(self.vars, self.spec)
        ]
        a = arrays[0]
        arrays[0] = a[::2] + 8*a[1::2]
        payload = (np.concatenate(arrays) + 48).tobytes().decode('ascii')
        program = _source(self.shape, self.wave, self.box_origin, self.half, payload)
        assert len(program.encode()) <= self.cap
        return program


def build(cap, variant, config):
    return Wave(cap, variant, config)
