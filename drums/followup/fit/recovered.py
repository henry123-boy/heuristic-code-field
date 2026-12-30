"""Rank-10 diffuse CP fallback from proposal 6, specialized to 1,000 bytes.

Use a fixed-rate code instead of delta coding and a general compressor. The
three factor tables cost 360 bytes and the four-channel readout costs 40.
The export interpolates each axis before multiplying. Training uses the
equivalent trilinear lookup in the expanded 24^3 tensor.
"""
import torch
from torch.nn.functional import grid_sample


def _source(config, payload):
    def triple(key):
        return "[" + ",".join(f"{float(v):.3f}" for v in config[key]) + "]"

    # Codes 48..111 exclude the delimiter. A sentinel protects a trailing
    # backslash. Each cell spans six intervals of the surface extraction grid.
    return f"""import numpy as n
N=n.full(3,138)
C=n.r_{triple("center")};H={triple("half")}
t,w=n.split(n.frombuffer(rb'{payload}!','B')[:-1]-48.,[360])
A=n.c_[t%8,t//8].reshape(24,3,10)-4
W=(w.reshape(-1,4)-32)/1024
pos=lambda i:(i/69-1)*H+C
def values(i):
 p=(i/6).clip(0,23)
 x=p.astype('i').clip(0,22);j=[0,1,2];u=A[x,j]
 y=(u+(A[x+1,j]-u)*(p-x)[:,:,None]).prod(1)@W
 return y[:,0]-.48,(y[:,1:]+.5).clip(0,1),y[:,1:]*0
grid=lambda:n.array([values(i)[0]for i in n.indices(N+1).T.reshape(139,-1,3)]).reshape(N+1).T
color=lambda c,d,h:c
def P(x,y,z,a,b):s,c,d=values((([[x,y,z]]-C)/H+1)*69);return n.r_[s,c[0]]"""


class TinyCP:
    lr = .022
    batch = 512
    rate_weight = 0.

    def __init__(self, config):
        self.config = config
        if len(_source(config, "").encode("ascii")) + 400 > 1000:
            raise ValueError("Bounds exceed the tiny decoder's byte allowance")
        self.axes = torch.empty(24, 3, 10, device="cuda", requires_grad=True)
        self.head = torch.empty(10, 4, device="cuda", requires_grad=True)
        self.vars = [self.axes, self.head]
        self.zero = self.axes.new_zeros(())

    @torch.no_grad()
    def initialize(self, target):
        # Give each component a local patch of the training surface. A product
        # of three negative Gaussians uses the extra negative code on each axis.
        sample = target.hot[torch.randint(len(target.hot), (8192,), device="cuda")]
        x = ((target.x[sample] + .5) * (3 / target.n) - 1.5 - self.center) * self.scale
        x = x.clamp(-1, 1)
        centers = x[:10]
        for _ in range(10):
            distance = (x[:, None] - centers).square().sum(-1)
            membership = torch.nn.functional.one_hot(distance.argmin(1), 10).float().T
            weights = membership / membership.sum(1, keepdim=True).clamp_min(1)
            centers = weights @ x
        variance = weights @ x.square() - centers.square()
        width = (variance.clamp_min(0).sqrt() * 1.35).clamp(.17, .47)
        knots = torch.linspace(-1, 1, 24, device="cuda")[:, None, None]
        delta = (knots - centers.T) / width.T
        self.axes.copy_(-.81 * torch.exp(-.5 * delta.square()))
        self.head[:, 0] = -1.05
        self.head[:, 1:] = (.5 - weights @ target.p[sample, :3]) * 1.8

    def expand(self, frac, noise):
        def quant(v, divisor, offset):
            scaled = v * divisor
            q = (scaled + noise * (torch.rand_like(v) - .5)).round().clamp(-offset, offset-1)
            return v + frac * (q / divisor - v).detach()

        x, y, z = quant(self.axes, 4, 4).unbind(1)
        w = quant(self.head, 16, 32)
        # A single matrix product builds all channels in (z,y,c,x) order.
        zy = (z[:, None] * y[None]).reshape(-1, 10)
        cx = (w.T[:, None] * x[None]).reshape(-1, 10)
        return (zy @ cx.T).reshape(24, 24, 4, 24).permute(2, 0, 1, 3).contiguous()

    def predict(self, points, state, only=False):
        field = state[:1] if only else state
        sampled = grid_sample(field[None], points.reshape(1, 1, 1, -1, 3),
                              padding_mode="border", align_corners=True)
        if only:
            return sampled.flatten()
        v = sampled.reshape(4, -1).T
        g = v[:, :1]
        color = v[:, 1:].clamp(-.5, .5) * g.clamp_min(.22)
        return torch.cat((g, color, torch.zeros_like(color)), 1)

    def rate(self):
        return self.zero

    @torch.no_grad()
    def clamp(self):
        self.axes.clamp_(-1, .75)
        self.head.clamp_(-2, 31/16)

    @torch.no_grad()
    def export(self):
        if not all(torch.isfinite(v).all().item() for v in self.vars):
            raise ValueError("Nonfinite CP coefficients")
        a = (self.axes * 4).round().clamp(-4, 3).flatten() + 4
        w = (self.head * 16).round().clamp(-32, 31).flatten() + 32
        packed = torch.cat((a[::2] + 8*a[1::2], w))
        payload = bytes((packed + 48).byte().tolist()).decode("ascii")
        source = _source(self.config, payload)
        if len(source.encode("ascii")) > 1000:
            raise ValueError("Oversized CP export")
        return source


def build(cap, variant, config):
    if cap != 1000 or variant != 0:
        raise ValueError("TinyCP supports cap 1000 and variant 0 only")
    return TinyCP(config)
