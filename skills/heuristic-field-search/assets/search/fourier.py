"""Fourier-MLP control from the independent proposal, sized by exported source.

Each packed weight occupies one printable ASCII byte. The importer decodes the
same integer lattice trained with a straight-through gradient. Scene pose and
scale come exclusively from the common training-only fit.
"""
import math


def _vector(values):
    return "[" + ",".join(str(round(float(x), 3)) for x in values) + "]"


def _source(layout, payload):
    grid, center, half, bands, shapes, divisor, tiny, skip = layout
    names = "abcdef"[:len(shapes)]
    offsets = []
    for a, b in shapes[:-1]:
        offsets.append((offsets[-1] if offsets else 0) + a*b)
    freq = "[" + ",".join(map(str, bands)) + "]"
    code = f'''import numpy as n
N=n.full(3,{grid})
C=n.r_{center};H={half}
{','.join(names)}=n.split((n.frombuffer(br"""{payload}~""","B")[:-1]-80.)/{divisor},{str(offsets).replace(" ", "")})
def pos(i):return(i/{grid//2}-1)*H+C
'''
    encoding = f'p=i/{grid//2}-1;u=(p[:,:,None]*n.pi*{freq}).reshape(-1,{3*len(bands)})'
    if tiny:
        expr = "n.c_[p,n.sin(u),n.cos(u),p[:,0]*0+1]"
        for name, (_, width) in zip(names, shapes):
            expr = f"t({expr}@{name}.reshape(-1,{width}))"
        # Generate one plane at a time, with no [x,y,z,hidden] allocation.
        code += f'''def values(i):
 {encoding};t=n.tanh
 y={expr}*.5
 return y[:,0]*.96,y[:,1:4]+.5,y[:,4:]
def grid():return n.array([values(u.T)[0]for u in n.indices(N+1).reshape(3,{grid+1},-1).transpose(1,0,2)]).reshape(N+1)
'''
    else:
        code += f'''def F(i):
 {encoding}
 x=y=n.c_[p,n.sin(u),n.cos(u)]
'''
        for j, (name, (_, width)) in enumerate(zip(names, shapes)):
            if j == 1 and skip:
                code += " y=n.c_[y,x]\n"
            code += f" w={name}.reshape(-1,{width});y=y@w[:-1]+w[-1]\n"
            if j + 1 < len(shapes):
                code += " y/=1+n.exp(-y)\n"
        code += f''' return n.tanh(y)*.5
def values(i):
 y=n.vstack([F(v)for v in n.array_split(i,len(i)//16384+1)])
 return y[:,0]*.96,y[:,1:4]+.5,y[:,4:]
def grid():
 r=n.indices(({grid+1},)*2).reshape(2,-1).T
 return n.array([F(n.c_[r[:,0]*0+i,r])[:,0]for i in range({grid+1})]).reshape(N+1)*.96
'''
    return code + f'''def color(c,d,h):return(c+(d@h)[:,None]).clip(0,1)
def P(x,y,z,a,b):
 s,c,d=values((([[x,y,z]]-C)/H+1)*{grid//2});t=n.sin(b)
 return n.r_[s,color(c,d,[n.cos(a)*t,n.sin(a)*t,n.cos(b)])[0]]
'''


def _layout(cap, variant, config):
    center, half = (_vector(config[k]) for k in ("center", "half"))
    tiny = cap < 2000
    grid = 96 if tiny else 128 if cap < 8000 else 160 if cap < 16000 else 192
    count = 3 if tiny else 5 if cap < 8000 else 6
    # Baseline uses integer dyadic frequencies. The remaining arms change
    # bandwidth or route input features around the first layer.
    shift = variant % 2
    bands = [2**(k - shift) for k in range(count)]
    skip = variant >= 2 and not tiny
    depth = 2 if cap < 8000 else 3
    inputs = 3 + 6*count
    divisor = 24 if tiny else 40 if cap < 8000 else 56
    best = None
    for width in range(4, int(math.sqrt(cap)) + 1):
        # Use the actual decoder length. Vary the last width independently
        # to fill gaps that a single square width would leave.
        for last in range(max(3, width*3//4), width*5//4 + 1):
            shape = []
            n = inputs
            for j, units in enumerate([width]*(depth - 1) + [last, 7]):
                if j == 1 and skip:
                    n += inputs
                bias = (not tiny) or j == 0
                shape.append((n + int(bias), units))
                n = units
            total = sum(a*b for a, b in shape)
            if total + 580 > cap:
                continue
            layout = (grid, center, half, bands, shape, divisor, tiny, skip)
            size = total + len(_source(layout, ""))
            if size > cap:
                continue
            # Favor balanced hidden widths and CUDA-friendly tile multiples.
            score = total - 2*abs(width - last)
            if not tiny:
                score += 20*(width % 8 == 0) + 10*(last % 8 == 0)
            if best is None or score > best[0]:
                best = (score, layout)
    if best is None:
        raise ValueError(f"No Fourier model fits {cap} bytes")
    return best[1]


class Fourier:
    def __init__(self, cap, variant, config):
        import torch
        self.cap = cap
        self.layout = _layout(cap, variant, config)
        _, _, _, bands, shapes, self.divisor, self.tiny, self.skip = self.layout
        self.omega = torch.tensor(bands, dtype=torch.float32, device="cuda") * math.pi
        self.lr = .012 if self.tiny else .004 if cap < 8000 else .0025
        self.vars = []
        for j, (rows, width) in enumerate(shapes):
            last = j == len(shapes) - 1
            gain = .35 if last else 1.25 if self.tiny else 1.65
            w = torch.randn((rows, width), device="cuda") * (gain / math.sqrt(rows))
            if not self.tiny or j == 0:
                w[-1].zero_()
                if last:
                    w[-1, 0] = -.35
            self.vars.append(w.requires_grad_())

    def expand(self, frac, noise):
        import torch
        params = []
        for w in self.vars:
            value = w * self.divisor
            q = (value + (torch.rand_like(w) - .5)*noise).round().clamp(-45, 45)
            # STE. At frac=1, noise=0 these are the exact exported weights.
            params.append((value + (q-value).detach()*frac) / self.divisor)
        return params

    def predict(self, p, h, only=False):
        import torch
        v = (p[:, :, None] * self.omega).flatten(1)
        features = x = torch.cat((p, v.sin(), v.cos()), dim=1)
        for j, w in enumerate(h):
            if self.skip and j == 1:
                x = torch.cat((x, features), dim=1)
            if self.tiny and j:
                x = x @ w
            else:
                x = torch.addmm(w[-1], x, w[:-1])
            if j + 1 < len(h):
                x = x.tanh() if self.tiny else torch.nn.functional.silu(x)
        y = .5 * x.tanh()
        g = .48 + .96*y[:, :1]
        if only:
            return g[:, 0]
        return torch.cat((g, y[:, 1:]*g.clamp_min(.22)), dim=1)

    def rate(self):
        return self.vars[0].new_zeros(())

    def clamp(self):
        for w in self.vars:
            w.detach().clamp_(-45/self.divisor, 45/self.divisor)

    def export(self):
        import torch
        # Codes 35 through 125 exclude the delimiter. A discarded sentinel
        # permits the last encoded byte to be a backslash in a raw string.
        w = torch.cat([v.detach().flatten() for v in self.vars])
        if not bool(torch.isfinite(w).all()):
            raise ValueError("Nonfinite Fourier coefficients")
        payload = bytes(((w*self.divisor).round().clamp(-45, 45) + 80).byte().tolist())
        source = _source(self.layout, payload.decode("ascii"))
        if len(source.encode()) > self.cap:
            raise ValueError("Oversized Fourier export")
        return source


def build(cap, variant, config):
    return Fourier(cap, variant, config)
