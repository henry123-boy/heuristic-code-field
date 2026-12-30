"""Compare changes made by programs on aligned training probes, using NumPy.

NPZ keys: 'target', 'parent', one or more candidate IDs. Each array has
identical shape (groups, ...), in the same units and order. Group by view,
trajectory, or independent spatial block. Do not include validation/test.
Use with: python behavior.py probes.npz > behavior.json
"""
import argparse
import json
import numpy as np

def analyze(path):
    with np.load(path, allow_pickle=False) as archive:
        names = sorted(set(archive.files) - {'parent','target'})
        target = np.asarray(archive['target'],dtype=np.float64)
        if not names or target.ndim < 1 or len(target)<2 or not target.size:
            raise ValueError('need >=2 groups and >=1 candidate')
        def read(key):
            x = np.asarray(archive[key],dtype=np.float64)
            if x.shape != target.shape or not np.isfinite(x).all():
                raise ValueError('non-finite value or wrong shape: '+key)
            return x
        parent = read('parent')
        residual = read('target')-parent
        moves = np.stack([read(n)-parent for n in names])
    def gram(z):
        x = z.reshape(len(z),-1)
        return x@x.T
    data = np.concatenate([residual[None],moves],axis=0)
    grams = [gram(data[:,i::2]) for i in (0,1)]
    total = sum(grams)
    base = float(total[0,0])
    if not 0 < base < np.inf or not np.isfinite(total).all():
        raise ValueError('need finite data with nonzero parent error')
    a = np.diag(total)
    def gain(i,g):
        return 2*g[0,i]-g[i,i]
    def cosine(i,j):
        if min(a[i],a[j]) <= base*1.e-16:
            return None
        return float(np.clip(total[i,j]/np.sqrt(a[i]*a[j]),-1,1))
    summary={}
    pairs=[]
    for i,ni in enumerate(names,1):
        summary[ni] = dict(reduction=float(gain(i,total)/base),
                           move_energy=float(a[i]/base),
                           alignment=cosine(i,0))
        for j,nj in enumerate(names[:i-1],1):
            delta = 0.
            for train,check in (grams,grams[::-1]):
                # Fit a convex mixture on one group split. Score on the other.
                denom=train[i,i]+train[j,j]-2*train[i,j]
                w=np.clip((train[0,i]-train[0,j]-train[i,j]+train[j,j])/denom,0,1) if denom>base*1.e-16 else .5
                delta+=w*gain(i,check)+(1-w)*gain(j,check)+w*(1-w)*(check[i,i]+check[j,j]-2*check[i,j])
            pairs.append(dict(a=nj,b=ni,cosine=cosine(i,j),blend_reduction=float(delta/base),
                              blend_extra=float((delta-max(gain(i,total),gain(j,total)))/base)))
    return dict(shape=target.shape, parent_sse=base, programs=summary, pairs=pairs)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('probes')
    print(json.dumps(analyze(p.parse_args().probes),indent=2,allow_nan=False))
