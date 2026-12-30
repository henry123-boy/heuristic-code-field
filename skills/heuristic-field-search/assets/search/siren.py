"""Byte-matched two-hidden-layer SIREN from the blind judge's proposal.

Only scene-independent architecture choices are set here. Each export packs
the fitted coordinates, layer parameters, decoding and all field functions.
"""
import math


def _triple(values):
    return "[" + ",".join(str(round(float(v), 3)) for v in values) + "]"


def _source(layout, payload):
    grid, center, half, shapes, first, scale = layout
    m, n = (r*c for r, c in shapes[:2])
    code = f'''import numpy as n
N=n.full(3,{grid})
C=n.r_{center};H={half}
a,b,c=n.split((n.frombuffer(br"""{payload}~""","B")[:-1]-80.)/{scale},[{m},{m+n}])
def pos(i):return(i/{grid//2}-1)*H+C
'''
    # The final scalar is positive inside. A view-independent color is enough
    # for the tiny control. Both paths materialize only one grid slice at once.
    if shapes[-1][1] == 4:
        return code + f'''def values(i):
 x=i/{grid//2}-1
 for m in a*{scale//first},b,c:
  x=n.c_[x,x[:,0]**0]@m.reshape(x.shape[1]+1,-1)
  if m is not c:x=n.sin(x)
 y=n.tanh(x)*.5
 return y[:,0]*.96,y[:,1:]+.5,y[:,1:]*0
def grid():return n.array([values(i)[0]for i in n.indices(N+1).T.reshape({grid+1},-1,3)]).reshape(N+1).T
def color(c,d,h):return c
def P(x,y,z,a,b):s,c,d=values((([[x,y,z]]-C)/H+1)*{grid//2});return n.r_[s,c[0]]'''
    return code + f'''def F(i):
 x=i/{grid//2}-1
 for m in a*{scale//first},b,c:
  w=m.reshape(x.shape[1]+1,-1)
  x=x@w[:-1]+w[-1]
  if m is not c:x=n.sin(x)
 return n.tanh(x)*.5
def values(i):
 y=n.vstack([F(v)for v in n.array_split(i,len(i)//16384+1)])
 return y[:,0]*.96,y[:,1:4]+.5,y[:,4:]
def grid():
 j=n.indices(({grid+1},)*2).reshape(2,-1).T
 return n.array([F(n.c_[j[:,0]*0+i,j])[:,0]for i in range({grid+1})]).reshape(N+1)*.96
def color(c,d,h):return(c+(d@h)[:,None]).clip(0,1)
def P(x,y,z,a,b):
 s,c,d=values((([[x,y,z]]-C)/H+1)*{grid//2});t=n.sin(b)
 return n.r_[s,color(c,d,[n.cos(a)*t,n.sin(a)*t,n.cos(b)])[0]]
'''


def _layout(cap, variant, config):
    if variant not in (0, 1):
        raise ValueError("SIREN variants are 0 and 1")
    center = _triple(config["center"])
    half = _triple(config["half"])
    tiny = cap < 2000
    grid = 96 if tiny else 128 if cap < 8000 else 160 if cap < 16000 else 192
    first = 4 if variant == 0 else 8
    scale = 32 if tiny else 48 if cap < 8000 else 64 if cap < 16000 else 80
    # Fit the complete printable source, accounting for shape and coordinate
    # literals. Allow modest asymmetry to avoid leaving a full row unused.
    best = None
    for h in range(4, math.isqrt(2*cap)+1):
        for k in range(max(4, h*4//5), h*5//4+1):
            shapes = ((4, h), (h+1, k), (k+1, 4 if tiny else 7))
            layout = grid, center, half, shapes, first, scale
            count = sum(r*c for r, c in shapes)
            if count + 480 > cap or count + len(_source(layout, "")) > cap:
                continue
            score = count - 1.5*abs(h-k)
            if not tiny:
                score += 12*((h % 8 == 0) + (k % 8 == 0))
            if best is None or score > best[0]:
                best = score, layout
    if best is None:
        raise ValueError(f"SIREN decoder cannot fit in {cap} bytes")
    return best[1]


class Siren:
    # Train first-layer phases in quarter-radians so the same Adam learning
    # rate yields a somewhat faster update in the input layer.
    gain = 4

    def __init__(self, cap, variant, config):
        import torch
        self.cap = cap
        self.layout = _layout(cap, variant, config)
        _, _, _, shapes, first, scale = self.layout
        self.tiny = shapes[-1][1] == 4
        self.lr = .009 if self.tiny else .0035 if cap < 8000 else .0025 if cap < 16000 else .0018
        self.divisors = (first*self.gain, scale, scale)
        self.vars = []
        for j, shape in enumerate(shapes):
            w = torch.empty(shape, device="cuda")
            if j == 0:
                # SIREN first layer with omega_0=30 or 15 in normalized space.
                bound = (30 if variant == 0 else 15) / (3*self.gain)
                w[:-1].uniform_(-bound, bound)
                w[-1].uniform_(-math.pi/self.gain, math.pi/self.gain)
            else:
                # Absorb the hidden frequency multiplier into the weights.
                bound = math.sqrt(6/(shape[0]-1))
                if j == 2:
                    bound *= .25
                w[:-1].uniform_(-bound, bound)
                w[-1].zero_()
                if j == 2:
                    w[-1, 0] = -.35
                    w[:, 4:].zero_()
            self.vars.append(w.requires_grad_())

    def expand(self, frac, noise):
        import torch
        params = []
        for w, divisor in zip(self.vars, self.divisors):
            v = w * divisor
            q = (v + (torch.rand_like(w) - .5)*noise).round().clamp(-45, 45)
            params.append((v + (q-v).detach()*frac) / divisor)
        params[0] = params[0] * self.gain
        return params

    def predict(self, p, h, only=False):
        import torch
        x = p
        for w in h[:2]:
            x = torch.addmm(w[-1], x, w[:-1]).sin()
        w = h[-1]
        if only:
            w = w[:, :1]
        y = .5 * torch.addmm(w[-1], x, w[:-1]).tanh()
        g = .48 + .96*y[:, :1]
        if only:
            return g[:, 0]
        channels = y[:, 1:] * g.clamp_min(.22)
        if self.tiny:
            return torch.cat((g, channels, torch.zeros_like(channels)), dim=1)
        return torch.cat((g, channels), dim=1)

    def rate(self):
        return self.vars[0].new_zeros(())

    def clamp(self):
        for w, divisor in zip(self.vars, self.divisors):
            w.detach().clamp_(-45/divisor, 45/divisor)

    def export(self):
        import torch
        v = torch.cat([(w.detach()*scale).flatten() for w, scale in zip(self.vars, self.divisors)])
        if not bool(torch.isfinite(v).all()):
            raise ValueError("Nonfinite SIREN parameters")
        # 35..125 are printable and exclude the quote. The terminal tilde
        # protects a trailing backslash in the packed bytes literal.
        data = bytes((v.round().clamp(-45, 45)+80).byte().tolist())
        source = _source(self.layout, data.decode("ascii"))
        if len(source.encode("ascii")) > self.cap:
            raise ValueError("Oversized SIREN source")
        return source


def build(cap, variant, config):
    return Siren(cap, variant, config)
