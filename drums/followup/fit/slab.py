"""Three antipodal orthographic interval maps, with six views of radiance.

The study's NumPy-only contract rules out the proposed zlib and base85
imports. Budget is fixed by the grid dimensions and 6/3-bit direct coding.
No training state, cameras or data files are required by the exported field.
"""
import torch
from torch.nn.functional import grid_sample


# For axis j, texture columns index p[j+1], rows index p[j+2] (modulo 3).
# Sign order in the texture is (+,-). Renderer d points towards the origin.
def _source(center, half, k, payload):
    return f"""import numpy as n
N=n.full(3,191)
A={center}
B={half}
M,T=n.split(n.frombuffer(r'{payload}!'.encode(),'B')[:-1].astype(float)-48,[6144])
Y,H=n.split(n.stack((T%8,T//8),1).ravel(),[3456])
def R(m,g):return m.reshape(3,-1,g,g).transpose(0,2,3,1)
M=(R(M,32)-[32,7])/[32,50]
Y=R(Y,24)/7
H=(R(H,9)-3)/8
def I(m,p):
 g=len(m[0])-1
 t=(p.clip(-1,1)+1)*(g/2)
 i=t.astype('i').clip(0,g-1)
 j=n.arange(3)
 a,b=i[:,j-2],i[:,j-1]
 u=(t-i)[:,:,None]
 x,y=u[:,j-2],u[:,j-1]
 return ((1-x)*m[j,b,a]+x*m[j,b,a+1])*(1-y)+((1-x)*m[j,b+1,a]+x*m[j,b+1,a+1])*y
def pos(v):return (n.asarray(v)*2/N-1)*B+A
def F(p,q=0):
 c,h=I(M,p).transpose(2,0,1)
 r=p-c
 t=n.maximum(abs(p)-1,0)
 s=.48*n.tanh(12*(h-abs(r)-n.maximum(t[:,[1,2,0]],t[:,[2,0,1]])).min(1))
 if q:return s
 w=-36*((h[:,:,None]-r[:,:,None]*[1,-1])**2+n.minimum(h[:,:,None],0)**2)
 L=(I(Y,p)[:,:,:,None]+I(H,p).reshape(-1,3,2,2)@[[1,-.51,0],[0,-.194,1]]).clip(0,1).reshape(-1,6,3)
 C=L.mean(1)
 return s,C,n.c_[w.reshape(-1,6),(L-C[:,None]).reshape(-1,18)]
def values(v):return F(n.asarray(v)*2/N-1)
def grid():
 return n.stack([F(n.stack(n.unravel_index(n.arange(i,i+32768),N+1),1)*2/N-1,1) for i in range(0,192**3,32768)]).reshape(N+1)
def color(C,D,d):
 w=(D[:,:6].reshape(-1,3,2)-n.asarray(d)[:,None]*[1,-1]*({k})).reshape(-1,6)
 w=n.exp(w-w.max(1,keepdims=True))
 return (C+(D[:,6:].reshape(-1,6,3)*w[:,:,None]).sum(1)/w.sum(1,keepdims=True)).clip(0,1)
def P(x,y,z,a,b):
 s,C,D=F((n.array([[x,y,z]])-A)/B)
 return s[0],*color(C,D,[n.cos(a)*n.sin(b),n.sin(a)*n.sin(b),n.cos(b)])[0]
"""


class Slab:
    # Geometry learns at 1/4 of the atlas learning rate. A fixed-width
    # codec gives zero derivative of the encoded length w.r.t. parameters.
    lr = .021
    batch = 384
    rate_weight = 0.

    def __init__(self, cap, config):
        self.cap = cap
        self.origin, self.half = (list(map(float, config[t])) for t in ('center', 'half'))
        geom = torch.zeros((3, 2, 32, 32), device='cuda')
        geom[:, 1].fill_(2.)
        luma = geom.new_full((3, 2, 24, 24), .35)
        chroma = geom.new_zeros((3, 4, 9, 9))
        k = geom.new_tensor(1.2)
        self.vars = [x.requires_grad_() for x in (geom, luma, chroma, k)]
        self.zero = geom.new_zeros(())
        self.scale_g = geom.new_tensor([8., 12.5]).view(1, 2, 1, 1)
        self.bias_g = geom.new_tensor([32., 7.]).view(1, 2, 1, 1)
        self.sign = geom.new_tensor([1., -1.])
        self.decode = geom.new_tensor([[1., -.51, 0.], [0., -.194, 1.]])

    @torch.no_grad()
    def initialize(self, target):
        # The shared target already fuses training views. Project occupied
        # voxels onto each axis. Use nearest midpoint and negative distance
        # beyond the silhouette to avoid jumping to an arbitrary depth.
        def coord(x):
            return (((x+.5)*(3/target.n)-1.5)-self.center)*self.scale

        def indices(p, j, n):
            i = ((p.clamp(-1, 1)+1)*((n-1)/2)).round().long()
            return i[:, (j+2)%3]*n + i[:, (j+1)%3]

        geom, y, uv, _ = self.vars
        p = coord(target.x[target.y > .5])
        t = torch.arange(1024, device='cuda')
        xy = torch.stack((t%32, t//32), 1).float()
        distances = torch.cdist(xy, xy)
        for j in range(3):
            idx = indices(p, j, 32)
            lo, hi = p.new_full((1024,), 2.), p.new_full((1024,), -2.)
            lo.scatter_reduce_(0, idx, p[:, j], reduce='amin')
            hi.scatter_reduce_(0, idx, p[:, j], reduce='amax')
            valid = lo <= hi
            dist, near = distances.masked_fill(~valid[None], 100.).min(1)
            center = ((lo+hi)*.5)[near]
            radius = torch.where(valid, (hi-lo)*.5+.021, -.04*dist)
            geom[j].copy_(4*torch.stack((center, radius)).reshape(2, 32, 32))

        # Initialize each sign with the training colors nearest its endpoint.
        # Average over orthographic texels and keep a neutral prior in holes.
        hot = target.hot
        p = coord(target.x.index_select(0, hot))
        rgba = target.p.index_select(0, hot)
        lum = (rgba[:, :3]*p.new_tensor([.299, .587, .114])).sum(1)
        cbcr = rgba[:, [0, 2]]-lum[:, None]
        for j in range(3):
            g = geom[j].reshape(2, -1)/4
            center, radius = g[:, indices(p, j, 32)]
            for side, sign in enumerate((1, -1)):
                w = rgba[:, 3]*torch.exp(-36*(p[:, j]-center-sign*radius).square())
                for n, dst, src in ((24, y[j, side:side+1], lum[:, None]),
                                    (9, uv[j, 2*side:2*side+2], cbcr)):
                    idx = indices(p, j, n)
                    acc = dst.flatten(1)
                    acc.index_add_(1, idx, (src*w[:, None]).T)
                    mass = w.new_ones((n*n,)).index_add_(0, idx, w)
                    acc.div_(mass)
        self.clamp()

    def rate(self):
        return self.zero

    @torch.no_grad()
    def clamp(self):
        g, y, uv, k = self.vars
        g[:, 0].clamp_(-4, 3.875)
        g[:, 1].clamp_(-.56, 4.48)
        y.clamp_(0., 1.)
        uv.clamp_(-.375, .5)
        k.clamp_(-4., 4.)

    def expand(self, frac, noise):
        def quant(x, scale):
            q = x * scale
            a = q.detach()
            # Straight-through rounding. Do not move the zero level.
            return (q+frac*(a.round()-a)+noise*(torch.rand_like(q)-.5))/scale

        geom, y, uv, k = self.vars
        geom = quant(geom, self.scale_g)/4
        y = quant(y, 7.)
        uv = quant(uv, 8.)
        return geom, y, uv, k, 6.+6.*frac, .035*(1.-frac)

    def _field(self, p, state, only=False):
        geom, y, uv, k, sharp, softness = state
        xy = torch.stack((p.roll(-1, 1), p.roll(1, 1)), -1).transpose(0, 1).unsqueeze(1)

        def sample(tex):
            v = grid_sample(tex, xy, align_corners=True, padding_mode='border')
            return v[:, :, 0].permute(2, 0, 1)

        c, h = sample(geom).unbind(-1)
        r = p-c
        overflow = (xy.abs().amax(-1)[:, 0].T-1).clamp_min(0)
        margin = h-r.abs()-overflow
        # Interpolate from a soft minimum to the exact slab intersection.
        m = margin.amin(1)
        s = m-softness*torch.logsumexp((m[:, None]-margin)/(softness+.0001), 1)
        g = .48+.48*torch.tanh(sharp*s)
        if only:
            return g
        hs = h[..., None]
        logits = -36*((hs-r[..., None]*self.sign).square()+hs.clamp_max(0).square())
        chroma = sample(uv).reshape(-1, 3, 2, 2)
        rgb = (sample(y)[..., None]+chroma@self.decode).clamp(0, 1)
        return g, logits, rgb

    @staticmethod
    def _blend(logits, rgb):
        weights = logits.flatten(1).softmax(1)
        return (weights[..., None]*rgb.flatten(1, 2)).sum(1)

    def predict(self, p, state, only=False):
        if only:
            return self._field(p, state, True)
        g, logits, rgb = self._field(p, state)
        # Shared target loss expects centered color multiplied by occupancy.
        diff = (self._blend(logits, rgb)-.5)*g[:, None].detach().clamp(.22, 1.)
        return torch.cat((g[:, None], diff, torch.zeros_like(diff)), 1)

    def rgb(self, loc, state, colors, direction):
        # The trainer supplies +camera/|camera|, renderer supplies its negative.
        _, logits, rgb = self._field(loc.reshape(-1, 3), state)
        d = direction[:, None].expand_as(loc).reshape(-1, 3, 1)
        return self._blend(logits+state[3]*d*self.sign, rgb).reshape_as(loc)

    @torch.no_grad()
    def export(self):
        g, y, uv, k = self.vars
        geometry = ((g*self.scale_g).round()+self.bias_g).flatten()
        colors = torch.cat(((y*7).round().flatten(), (uv*8).round().flatten()+3))
        packed = torch.cat((geometry, colors[::2]+8*colors[1::2]))
        # ASCII 48..111 excludes quotes. A sentinel protects the raw string
        # when its final encoded byte happens to be a backslash.
        payload = (packed+48).to(torch.uint8).cpu().numpy().tobytes().decode('ascii')
        source = _source(self.origin, self.half, round(k.item(), 6), payload)
        assert len(source.encode()) < self.cap
        return source


def build(cap, variant, config):
    if cap != 10000 or variant != 0:
        raise ValueError("Slab supports only the 10000-byte variant 0")
    return Slab(cap, config)
