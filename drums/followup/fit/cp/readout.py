"""Train a fixed-sized, integer vertex readout on the decoded Chair mesh.

Adapted from the Lego micro26/head73 training path. No Blender import, evaluation
images or held-out poses. Source must be trusted output of the local exporter.
The returned MSE only covers sampled training hits, not full rendered images.
"""
from pathlib import Path
import re
import numpy as np

from codec import SPEC, bounds
from dataset import read

ROOT = Path(__file__).resolve().parent


def _extract(source):
    # Keep the original CP interpolation, geometry, gradient and base response.
    pattern = r'(?m)^(\s*)return\s+b\[:,\s*0\]\s*-\s*\.48\s*,\s*u\[:,\s*:3\]\s*,\s*u\[:,\s*3:\]\s*$'
    source, changed = re.subn(pattern, r'\1return b[:,0]-.48,X,B', source)
    if changed != 1:
        raise ValueError("could not instrument the vertex feature return in world.py")
    world = {}
    exec(compile(source, '<frozen world>', 'exec'), world)
    renderer = (ROOT / 'renderer.py').read_text()
    net = 'def net(' + renderer.split('def net(', 1)[1].split('def unpack_scene', 1)[0]
    scope = {'np': np}
    exec(compile(net, '<shared surface nets>', 'exec'), scope)
    v, f = scope['net'](world['grid']())
    if not len(f) or not len(v) or f.min() < 0 or f.max() >= len(v):
        raise ValueError('invalid or empty mesh from the frozen field')
    X = np.empty((len(v), 14), 'f')
    B = np.empty((len(v), 11), 'f')
    # The smallest template has no internal chunking.
    for i in range(0, len(v), 8192):
        part = slice(i, i+8192)
        _, X[part], B[part] = world['values'](v[part])
    V = np.ascontiguousarray(world['pos'](v), dtype='f')
    if not all(np.isfinite(a).all() for a in (X, B, V)):
        raise FloatingPointError('non-finite field features or vertex positions')
    return V, np.ascontiguousarray(f, dtype='i'), X, B, world['color']


_PICK = r"""
extern "C" __global__ void pick(const float* A,float f,const int3* faces,
                               const float3* V,const Hit* hits,float3* out) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=P)return;
 int k=(int)hits[i]; if(k<0)return;
 int3 F=faces[k];
 float3 a=projected(A,V[F.x],f), b=projected(A,V[F.y],f), c=projected(A,V[F.z],f);
 float3 w=bary(a,b,c,i%800+.5f,i/800+.5f);
 w.x/=a.z; w.y/=b.z; w.z/=c.z;
 out[i]=mul(w,1.f/(w.x+w.y+w.z));
}
"""


def _rays(V, F, color, seed, limit=22500):
    import cupy as cp
    ids, img, T, focal = read('train')
    if len(ids) != 100 or img.shape != (100,800,800,4):
        raise ValueError('expected 100 training views, 800x800 RGBA')
    # Use the same camera-to-scene sign as renderer.render. Probe the actual
    # exported directional basis, including any train-only branch B change.
    direction = -T[:, :3, 3]
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    c0 = np.full((8,3), .5)
    D = np.eye(8)/64
    basis = np.stack([(color(c0,D,d)[:,0]-.5)*64 for d in direction]).astype('f')
    if not np.isfinite(basis).all() or np.abs(basis).max() >= 32:
        raise ValueError('invalid or clipped directional basis')
    vector = (ROOT/'volume.cu').read_text().split('extern "C"')[0]
    raster = (ROOT/'raster.cu').read_text().split('__device__ void hist')[0]
    raster = raster.replace('a.z*w.x+b.z*w.y+c.z*w.z','1.f/(w.x/a.z+w.y/b.z+w.z/c.z)')
    mod = cp.RawModule(code=vector + '\n' + raster + '\n' + _PICK)
    rast, pick = mod.get_function('raster'), mod.get_function('pick')
    faces, verts = cp.asarray(F), cp.asarray(V)
    cams = cp.asarray(np.ascontiguousarray(T[:,:3],dtype='f'))
    hits = cp.empty(800*800,'u8')
    weights = cp.empty((800*800,3),'f')
    rng = np.random.default_rng(seed)
    rows = []
    for j in range(len(T)):
        args = cams[j], np.float32(focal), faces, verts
        hits.fill(np.uint64(0xffffffffffffffff))
        rast(((len(F)+255)//256,), (256,), args+(np.int32(len(F)),hits,np.float32(.5),np.float32(.5)))
        pick(((len(hits)+255)//256,), (256,), args+(hits,weights))
        idx = hits.get().astype(np.int32)
        visible = np.flatnonzero(idx >= 0)
        if not visible.size:
            continue
        chosen = rng.choice(visible, size=min(limit,len(visible)), replace=False)
        bary = weights[cp.asarray(chosen)].get()
        good = np.isfinite(bary).all(1) & (np.abs(bary.sum(1)-1) < 1.e-3)
        chosen, bary = chosen[good], bary[good]
        if not len(chosen):
            continue
        x = img[j].reshape(-1,4)[chosen].astype('f')/255
        gt = 1 + (x[:,:3]-1)*x[:,3:]
        rows.append((F[idx[chosen]], bary, np.full(len(chosen),j,'i'), gt))
    if not rows:
        raise ValueError('no training hits for this geometry')
    tri, bary, which, gt = (np.concatenate(group) for group in zip(*rows))
    print('head_mesh',len(V),'vertices',len(F),'faces',len(rows),'views',len(tri),'hits',flush=True)
    return tri, bary, which, basis, gt


def _train(k, X, B, rays, steps, seed, activation):
    import torch as t
    from torch.nn.functional import silu
    width = SPEC[k][2]
    _, _, low, high = bounds(k)
    act = {'tanh': t.tanh, 'mix': lambda z:.73*z.tanh()+.27*z.sin(), 'sin': t.sin,
           'rational': lambda z:z/(1+z.abs()), 'sq': lambda z:z.tanh()+.2*z.tanh().square(),
           'silu': silu,'gate': None}[activation]
    device = 'cuda'
    if activation=='gate':
        n=width//4
        freq=t.linspace(2,6,n,device=device)
        def act(z):
            u=z[:,:-n].tanh()
            return t.cat([u,(1+u[:,:n])*(z[:,-n:]*freq).sin()],1)
    g = t.Generator(device=device).manual_seed(int(seed))
    tri, bar, ix, basis, gt = rays
    m = len(tri)
    x, base, faces, wt, vi, h, target = [
        t.as_tensor(z, device=device, dtype=dtype) for z,dtype in (
            (X,t.float32), (B,t.float32), (tri,t.long), (bar,t.float32),
            (ix,t.long), (basis,t.float32), (gt,t.float32))]
    # Normalize features only during training. Fold the affine transform
    # into the first matrix's constant row before quantizing the weights.
    std, mean = t.std_mean(x[:,:13],dim=0,unbiased=False)
    inv = std.clamp_min(.055).reciprocal()
    change = t.eye(14, device=device)
    change[:13,:13].diagonal().copy_(inv)
    change[13,:13] = -mean*inv
    a = (t.randn((14,width), generator=g, device=device)*.18).requires_grad_()
    b = (t.randn((width,11), generator=g, device=device)*.012).requires_grad_()
    opt = t.optim.Adam([a,b],lr=.017,foreach=False)
    batch = min(m,4096)
    grid = t.arange(min(m,65536),device=device)
    check = grid if len(grid)==m else t.randint(m,(len(grid),),device=device,generator=g)

    def errors(j, A, W, learn=False):
        ids = faces[j].reshape(-1)
        field = (base[ids] + act(x[ids] @ A) @ W).reshape(-1,3,11)
        angular = (field[...,3:]*h[vi[j]][:,None,:]).sum(-1,keepdim=True)
        raw = field[...,:3] + angular
        rgb = raw.clamp(0,1)
        if learn:
            # Forward remains exactly clipped. A small STE component lets
            # saturated vertices move back inside the RGB interval.
            rgb = rgb + .04 * ((raw-rgb) - (raw-rgb).detach())
        pixels = (rgb*wt[j][:,:,None]).sum(1)
        return (pixels-target[j]).square().mean(-1)

    @t.no_grad()
    def evaluate(A,W,all_hits=False):
        total = t.zeros((),dtype=t.float64,device=device)
        n = m if all_hits else len(check)
        for i in range(0,n,8192):
            j = t.arange(i,min(i+8192,m),device=device) if all_hits else check[i:i+8192]
            total += errors(j,A,W).sum(dtype=t.float64)
        return float(total.item()/n)

    @t.no_grad()
    def calibrate(z,axis,cap):
        # Account for different signed alphabets in the three fixed decoders.
        span = t.maximum(z.amax(axis,keepdim=True)/high, z.amin(axis,keepdim=True)/low)
        q = (.78*high/span.max().clamp_min(1.e-9)).floor().clamp(1,cap)
        gain = (q*span/.89).ceil().clamp(1,high)
        return q,gain

    def quant(z,q,gain,frac):
        code = z*q/gain
        packed = code.detach().round().clamp(low,high)
        penalty = ((code-code.clamp(low,high)).square()).mean()
        return z+frac*(packed*gain/q-z).detach(), penalty

    cut = int(.52*steps)
    best = None
    qa=ga=qb=gb=None
    for step in range(steps):
        pct = (step+1)/steps
        opt.param_groups[0]['lr'] = (.017 if pct<.25 else .009 if pct<.52 else
                                      .0045 if pct<.73 else .002 if pct<.86 else
                                      .00075 if pct<.95 else .00022)
        opt.zero_grad(set_to_none=True)
        A,W = change@a, b*.10
        penalty = 0
        if step >= cut:
            if step == cut:
                qa,ga = calibrate(A,1,99999)
                qb,gb = calibrate(W,0,999999)
            frac = min(1.,max(0.,(pct-.52)/.21))
            A,pa = quant(A,qa,ga,frac)
            W,pb = quant(W,qb,gb,frac)
            penalty = .00001*frac*(pa+pb)
        j = t.randint(m,(batch,),device=device,generator=g)
        loss = errors(j,A,W,True).mean() + penalty + .000003*(a.square().mean()+b.square().mean())
        loss.backward()
        opt.step()
        if step==cut or step+1==steps or (pct>=.74 and (step+1)%max(1,steps//20)==0):
            with t.no_grad():
                aq = ((change@a)*qa/ga).round().clamp(low,high)
                bq = (b*.10*qb/gb).round().clamp(low,high)
                err = evaluate(aq*ga/qa,bq*gb/qb)
                if np.isfinite(err) and (best is None or err < best[0]):
                    best = err, step+1, aq, bq
    base_err = evaluate(t.zeros_like(a), t.zeros_like(b), True)
    if not np.isfinite(base_err):
        raise FloatingPointError('non-finite readout baseline')
    zeros = np.zeros((width+1)*25,dtype=np.int32)
    if best is None:
        print('head: no finite checkpoint, using frozen base',flush=True)
        return zeros,1,1,base_err
    _, chosen, aq, bq = best
    fitted_err = evaluate(aq*ga/qa,bq*gb/qb,True)
    print('head_mse',activation,width,'step',chosen,'base',base_err,'fit',fitted_err,flush=True)
    if not np.isfinite(fitted_err) or fitted_err >= base_err:
        return zeros,1,1,base_err
    w = t.cat([z.flatten() for z in (ga,aq,bq,gb)]).cpu().numpy().astype('i')
    return w, int(qa.item()), int(qb.item()), fitted_err


def fit(k, source, steps=4500, seed=711, activation=None):
    """Return integer w, first/second positive divisors, training-hit RGB MSE."""
    import torch
    import cupy as cp
    if int(steps) < 1:
        raise ValueError('positive number of readout steps required')
    activation = activation or ('mix' if k==30 else 'tanh')
    if activation not in ('tanh','mix','sin','rational','sq','silu'):
        raise ValueError('unrecognized activation '+str(activation))
    torch.cuda.empty_cache()
    V,F,X,B,color = _extract(source)
    rays = _rays(V,F,color,int(seed))
    del V,F,color
    cp.get_default_memory_pool().free_all_blocks()
    with torch.enable_grad():
        return _train(k,X,B,rays,int(steps),int(seed),activation)
