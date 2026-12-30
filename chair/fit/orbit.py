"""Continuous 3-D folding with causal parity feedback and a shared field head.

Each orbit step moves all three creases according to the previous itinerary.
The head sees the entire trajectory so that coincident folded points can
still have different occupancy and color. All saved weights cost one ASCII
byte each, including the crease controls and all biases.
"""
from pathlib import Path

import numpy as np
import torch as t

from pack import _literal


class Orbit:
    def __init__(self, k=10, kind='orbit', r=None, seed=711, src=None):
        self.k, self.kind, self.seed = k, kind, seed
        self.r = r or {5: 24, 10: 48, 30: 96}[k]
        self.center = t.tensor([-.033, 0., .025], device='cuda', dtype=t.float32)
        self.scale = 1 / self.center.new_tensor([.80, .80, 1.16])
        self.vars = []
        if src:
            with np.load(Path('fit') / (str(src) + '.npz')) as d:
                self.r = int(d['r'])
                self.vars = [self.center.new_tensor(d['p' + str(i)]).requires_grad_()
                             for i in range(int(d['count']))]

    @staticmethod
    def _orbit(p, controls):
        x = p[:, :1]
        h = q = t.cat((2*x.abs()-1, p[:, 1:]), 1)
        features = [1.5*q, .16*x/t.sqrt(x*x+.0025)]
        for j, w in enumerate(controls.unbind()):
            r = q + (h @ w[:3]) + w[3]
            d = r*r
            s = r / t.sqrt(d+.0625)
            q = 1 - 1.94*t.sqrt(d+.0001).clamp_max(1)
            h = .5*(h+s)
            gain = 1-.13*j
            features.extend((q*gain, s*gain))
        return t.cat(features, 1)

    @t.no_grad()
    def init(self, data):
        # Keep the same sampling stream for the following training probes.
        with t.random.fork_rng(devices=[self.center.device.index]):
            t.cuda.manual_seed(self.seed)
            p, y, color = data.batch(self)
            r = self.r
            controls = p.new_zeros((6, 4, 3))
            z = self._orbit(p, controls)
            params = [controls]
            for j in range(3):
                fan = z.shape[1]
                w = p.new_empty((fan+1, r)).normal_(0, 1.4/fan**.5)
                # Center a band of each first-layer response on a training hit.
                if j == 0:
                    w[-1] = -.6*(w[:-1]*z[:r].T).sum(0)
                else:
                    w[-1] = 0
                w.clamp_(-.9, .9)
                params.append(w)
                z = t.addmm(w[-1], z, w[:-1]).tanh()

            # Ridge fit the occupancy logits and the centered color separately.
            # Directional terms start at zero until ray supervision is available.
            z = t.cat((z, t.ones_like(z[:, :1])), 1)
            eye = t.eye(r+1, device=z.device, dtype=z.dtype)
            eye[-1, -1] = .1

            def fit(a, b):
                return t.linalg.solve(a.T @ a + (.005*len(a))*eye, a.T @ b)

            out = p.new_zeros((r+1, 7))
            out[:, 0] = fit(z, ((.96*y-.48)/.55).clamp(-.95, .95).atanh())
            out[:, 1:4] = fit(z[:len(color)], 4*color)
            params.append(out.clamp_(-.95, .95))
            self.vars = [v.requires_grad_() for v in params]

    def expand(self, frac, noise=0):
        arr = []
        for j, w in enumerate(self.vars):
            x = w*48
            u = x + (x.round().clamp(-47, 47)-x).detach()*frac
            if noise:
                u = u + (t.rand_like(x)-.5)*noise*(1-frac)
            # A small early crease displacement is amplified by later folds.
            arr.append(u/(2048 if j == 0 else 48))
        return arr

    def predict(self, p, arr, geo=False):
        z = self._orbit(p, arr[0])
        for w in arr[1:-1]:
            z = t.addmm(w[-1], z, w[:-1]).tanh()
        w = arr[-1][:, :1] if geo else arr[-1]
        z = t.addmm(w[-1], z, w[:-1])
        g = .48 + .55*z[:, :1].tanh()
        if geo:
            return g
        return t.cat((g, z[:, 1:]*.25*g.clamp_min(.22)), 1)

    def rate(self):
        # The byte budget is fixed. Use the regularization slot for drift.
        return sum(w.square().mean() for w in self.vars)

    @t.no_grad()
    def clamp(self):
        for w in self.vars:
            w.clamp_(-47/48, 47/48)

    def save(self, name):
        params = {'p' + str(i): w.detach().cpu().numpy()
                  for i, w in enumerate(self.vars)}
        np.savez(Path('fit') / (str(name) + '.npz'), **params,
                 count=len(params), k=self.k, r=self.r, kind=self.kind)

    def report(self):
        return f'{len(self.export().encode())} B incl. F'

    @t.no_grad()
    def export(self):
        w = t.cat([a.flatten() for a in self.vars])
        raw = (w*48).round().clamp(-47, 47).add(79).byte().cpu().numpy()
        stream = _literal(raw.tobytes().decode('ascii'))
        r = self.r
        end = (r+1)*7
        return f"""import numpy as n
_ow=n.frombuffer({stream},'u1').astype('f')-79
_oa=_ow[:72].reshape(6,4,3)/2048
_ob=[v.reshape(-1,{r})/48 for v in n.split(_ow[72:-{end}],({41*r},{(42+r)*r}))]
_oc=_ow[-{end}:].reshape(-1,7)/48
def F(p):
 p=n.asarray(p,'f')
 x=p[:,:1];h=q=n.hstack((2*abs(x)-1,p[:,1:]))
 l=[1.5*q,.16*x/n.sqrt(x*x+.0025)]
 for j,w in enumerate(_oa):
  r=q+h@w[:3]+w[3];d=r*r;s=r/n.sqrt(d+.0625)
  q=1-1.94*n.minimum(1,n.sqrt(d+.0001));h=.5*(h+s)
  a=1-.13*j;l.extend((q*a,s*a))
 z=n.hstack(l)
 for w in _ob:z=n.tanh(z@w[:-1]+w[-1])
 z=z@_oc[:-1]+_oc[-1];g=.48+.55*n.tanh(z[:,:1])
 return n.hstack((g,z[:,1:]*.25*n.maximum(.22,g)))
"""
