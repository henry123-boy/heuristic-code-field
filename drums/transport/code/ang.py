"""Fit a moving Cauchy band on a frozen CP30 surface.

Run from a Drums study with the CP fitter, renderer and train split staged:
    python -Bu ang.py base.py models/ANG/world.py
    python -Bu ang.py base.py models/CONT/world.py --control
Inputs must be trusted. The fitter executes the published CP30 source locally.
"""
import argparse
import os
from pathlib import Path
import re
import sys

os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import codec
from readout import _extract, _rays
from dataset import read


def parse(source):
    prefix = source.index("for i in ")+9
    suffix = source.index(":x=x*95+i-32\n",prefix)
    stub = source[:prefix]+"@PAYLOAD@"+source[suffix:]
    gate = re.search(r"reshape\(-1,83\)/(\d+);u=B\+.*w\[-11:\]/(\d+)",stub)
    assert gate and 'range(94100)' in stub and 'return b[:,0]-.48,u[:,:3],u[:,3:]' in stub
    den = tuple(map(int,gate.groups()))
    env = {}
    exec(source[:source.index('\nX,Y,Z,H,w=')],env)
    q = np.asarray(env['b'],np.int32)
    assert q.shape == (94100,)
    return stub, q, den


def emit(stub, q, codes, radius, control, sharp):
    # Preserve the original integer stream through H. The enlarged head still uses
    # context 3. Every additional integer and operator is charged to world.py.
    raw = q[:90880]
    u = np.r_[0, raw[:-1]]
    key = np.abs(u)+16*(u!=np.r_[0,u[:-1]])
    tail = np.r_[q[90880:92000],codes]
    i = np.arange(90880,90880+len(tail))
    ctx = np.where(i<92000,i%7//3,3)
    assert tail.min()>=-40 and tail.max()<=51
    digits = codec._digits([(key,14+raw*(1-2*(u<0)),29),(ctx,tail+40,92)],5)
    if not control:
        stub = stub.replace('range(94100)',f'range({92000+len(codes)})')
        stub = stub.replace('b[:,:5]*0]', 'n.zeros((len(b),10))]')
        stub = stub.replace('w[1176:-11].reshape(-1,11)*w[-11:]','w[1176:-16].reshape(-1,16)*w[-16:]')
        stub = stub.replace('-.48,u[:,:3],u[:,3:]','-.48,u[:,:3],n.c_[u[:,3:],pos(v)]')
        start,end = stub.index(' x,y,z=-n.array(d)'),stub.index('def P(')
        stub = stub[:start]+f''' x,y,z=-n.array(d)
 r=-n.array(d)-D[:,13:]/{radius}
 t=(D[:,8:11]*r).sum(1)/n.sqrt((r*r).sum(1)+1e-12)-D[:,11]
 a=D[:,:8]@[x,y,z,2*x*y,2*y*z,2*x*z,x*x-y*y,z*z-.33]
 return (C+(a+D[:,12]/(1+({sharp}*t)**2))[:,None]).clip(0,1)
'''+stub[end:]
    return stub.replace('@PAYLOAD@',codec._literal(digits))


def fit(q, den, X, B, rays, radius, args):
    import torch as t
    t.backends.cuda.matmul.allow_tf32=False
    gpu = 'cuda'
    tri, bar, ix, basis, gt = rays
    x, base, faces, wt, vi, h, target = [
        t.as_tensor(z, device=gpu, dtype=dtype) for z,dtype in (
            (X,t.float32), (B,t.float32), (tri,t.long), (bar,t.float32),
            (ix,t.long), (basis,t.float32), (gt,t.float32))]
    # h[:,:3] is the camera position normalized to the training orbit.
    n = len(tri)
    qa,qb = den
    w = q[92000:]
    a0 = w[14:1176].reshape(14,83)
    b0 = w[1176:-11].reshape(83,11)
    gain = w[-11:]
    if not args.control:
        # Zero amplitude initializes the response exactly at the old SH head.
        gate = np.rint(np.random.default_rng(args.seed).normal(0,8,(83,4))).clip(-40,51)
        b0 = np.c_[b0,gate,np.zeros(83)]
        gain = np.r_[gain,14,14,14,14,22]
    f32 = lambda a:t.as_tensor(a,dtype=t.float32,device=gpu)
    g1, g2 = f32(w[:14])[:,None]/qa, f32(gain)/qb
    a0,b0 = f32(a0),f32(b0)
    a,b = [v.clone().requires_grad_() for v in (a0,b0)]
    rng=t.Generator(device=gpu).manual_seed(args.seed)
    opt=t.optim.Adam([a,b],lr=.055,foreach=False)
    probes = t.randint(n,(min(n,131072),),generator=rng,device=gpu)

    def loss(j, A, W, learn=False):
        ids = faces[j].reshape(-1)
        z = x[ids]
        u = z @ (A*g1)
        field = ((.73*u.tanh()+.27*u.sin()) @ (W*g2)).reshape(-1,3,W.shape[1])
        coarse = base[ids].reshape(-1,3,11)+field[:,:,:11]
        d = h[vi[j]][:,None]
        level = (coarse[:,:,3:]*d).sum(-1)
        if not args.control:
            # The offset determines a small circle on the viewing sphere.
            # Scaling normal and offset jointly controls the band's angular width.
            r = d[:,:,:3]-z[:,10:13].reshape(-1,3,3)/radius
            phase = (field[:,:,11:14]*r).sum(-1)*t.rsqrt((r*r).sum(-1)+1.e-12)-field[:,:,14]
            level = level + field[:,:,15]/(1+(args.sharp*phase).square())
        raw = coarse[:,:,:3]+level[:,:,None]
        rgb = raw.clamp(0,1)
        if learn:
            residual = raw-rgb
            rgb = rgb+.04*(residual-residual.detach())
        return (((rgb*wt[j][:,:,None]).sum(1)-target[j])**2).mean(-1)

    @t.no_grad()
    def score(A,W):
        return t.cat([loss(j,A,W) for j in probes.split(8192)]).mean().item()

    def codes(A,W):
        return np.concatenate((w[:14], A.detach().cpu().numpy().ravel(),
                               W.detach().cpu().numpy().ravel(), gain)).astype(np.int32)

    start = score(a0,b0)
    print('sampled training hit MSE, inherited head',start,flush=True)
    best = (float('inf'),None,None)
    for step in range(1,args.steps+1):
        phase = step/args.steps
        opt.param_groups[0]['lr'] = .065 if phase<.4 else .032 if phase<.68 else .013 if phase<.88 else .004
        opt.zero_grad(set_to_none=True)
        j=t.randint(n,(4096,),generator=rng,device=gpu)
        beta = max(0.,min(1.,(phase-.3)/.35))
        def ste(v):
            return v+beta*(v.round()-v).detach()
        err = loss(j,ste(a),ste(b),True).mean()
        penalty = 2.e-7*((a-a0).square().mean()+(b[:,:11]-b0[:,:11]).square().mean())
        if not args.control:
            penalty = penalty+2.e-8*b[:,11:].square().mean()
        (err+penalty).backward()
        opt.step()
        with t.no_grad():
            a.clamp_(-40,51)
            b.clamp_(-40,51)
            if step%max(args.steps//12,1)==0 or step==args.steps:
                A,W = a.round(),b.round()
                e = score(A,W)
                if np.isfinite(e) and e<best[0]:
                    best = (e,step,codes(A,W))
                print('step',step,'sampled training hit MSE',e,flush=True)
    if best[2] is None:
        raise FloatingPointError('No finite quantized head')
    print('selected step',best[1],'hit MSE',best[0],'base',start,flush=True)
    return best[2]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('base',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--steps',type=int,default=5000)
    ap.add_argument('--seed',type=int,default=715)
    ap.add_argument('--sharp',type=int,default=32)
    ap.add_argument('--control',action='store_true')
    args=ap.parse_args()
    if args.out.exists() or (args.out.parent/'freeze.json').exists():
        raise FileExistsError(str(args.out))
    source = args.base.read_text('ascii')
    stub,q,den = parse(source)
    _,_,T,_ = read('train',images=False)
    dist = np.linalg.norm(T[:,:3,3],axis=1)
    radius = round(float(dist.mean()),6)
    assert radius>0 and np.ptp(dist)<1.e-3
    print('train camera radius',radius,'source bytes',len(source),flush=True)
    from hashlib import sha256
    cache = Path('fit')/('hits-'+sha256(args.base.read_bytes()).hexdigest()[:16]+'-'+str(args.seed)+'.npz')
    if cache.exists():
        data=np.load(cache)
        X,B = data['X'],data['B']
        rays=tuple(data['y'+str(i)] for i in range(5))
    else:
        V,F,X,B,color = _extract(source)
        rays = _rays(V,F,color,args.seed)
        tmp=cache.with_suffix('.tmp.npz')
        np.savez(tmp,X=X,B=B,**{f'y{i}':y for i,y in enumerate(rays)})
        tmp.replace(cache)
        print('Saved paired observations. Restart fitter in isolated worker.')
        os.execv(sys.executable,[sys.executable,'-Bu',*sys.argv])

    codes = fit(q,den,X,B,rays,radius,args)
    result = emit(stub,q,codes,radius,args.control,args.sharp)
    count = len(result.encode('ascii'))
    print('packed',args.out,count,flush=True)
    assert count<=30000
    # Decode again to ensure geometry and the revised readout survive serialization.
    env={}
    exec(result,env)
    assert np.array_equal(env['b'],np.r_[q[:92000],codes])
    sample = np.random.default_rng(777).uniform(.01,.99,size=(32,3))*env['N']
    s,C,D=env['values'](sample)
    col=env['color'](C,D,[0.,0.,1.])
    query = np.array([env['P'](*p,0.,0.) for p in env['pos'](sample)])
    assert np.isfinite(query).all() and np.allclose(query,np.c_[s,col],rtol=2e-5,atol=2e-5)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes(result.encode('ascii'))


if __name__=='__main__':
    main()
