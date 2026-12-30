def _digits(groups, step):
    """Exact inverse of the templates' count-domain rANS."""
    events = []
    for context, symbols, size in groups:
        tables = {}
        for key, j in zip(context.tolist(), symbols.tolist()):
            t = tables.get(key)
            if t is None:
                t = tables[key] = [1] * size
            events.append((sum(t), sum(t[:j]), t[j]))
            t[j] += step
    x = 0
    for total, start, freq in reversed(events):
        q, r = divmod(x, freq)
        x = q * total + start + r
    out = bytearray()
    while x:
        x, chunk = divmod(x, 95**4)
        for _ in range(4):
            chunk, digit = divmod(chunk, 95)
            out.append(32 + digit)
    return bytes(out[::-1]).lstrip(b' ').decode('ascii')


def _literal(s):
    """Render arbitrary printable ASCII digits without changing their values."""
    for q in ("'", '"'):
        if q*3 not in s and not s.endswith((q, chr(92))):
            return 'br' + q*3 + s + q*3
    for q in ("'", '"'):
        if q*3 not in s:
            return 'br' + q*3 + s + '!' + q*3 + '[:-1]'
    p = len(s) // 2
    return '(' + _literal(s[:p]) + '+' + _literal(s[p:]) + ')'


import numpy as np
def groups(v,tail,m):
    a=np.concatenate([x.T.flatten() for x in v]).astype('i')
    assert abs(a).max()<=m and abs(tail).max()<=45
    u=np.r_[0,a[:-1]]
    return ((abs(u),m+a*(1-2*(u<0)),2*m+1),(np.zeros(len(tail),'i'),tail.astype('i')+45,91))
def header(v,tail,m):
    g=groups(v,tail,m)
    stream=_digits(g,5)
    l=sum(x.size for x in v)
    return f"""import numpy as n
x=u=0;c={{}};b=[]
for i in {_literal(stream)}:x=95*x+i-32
for i in range({l+len(tail)}):
 a=i<{l};t=c.setdefault(abs(u)if a else-1,[1]*({2*m+1} if a else 91))
 x,r=divmod(x,sum(t));j=0
 while r>=t[j]:r-=t[j];j+=1
 x=x*t[j]+r;t[j]+=5;u=(j-{m})*(1-2*(u<0))if a else j-45
 b+=u,
""",len(stream)
def size(v,tail,m):
    import math
    cost=0
    for ctx,symbols,n in groups(v,tail,m):
        vals=np.bincount(ctx*n+symbols,minlength=(max(ctx)+1)*n).reshape(-1,n)
        for row in vals:
            cost+=math.lgamma(row.sum()+n/5)-math.lgamma(n/5)-sum(math.lgamma(x+.2)-math.lgamma(.2)for x in row if x)
    return cost/math.log(95)
def cuts(v,g,lam,m):
    # Weighted Potts denoising on the actual quantizer alphabet.
    n,r=v.shape
    levels=np.arange(-m,m+1,dtype='f')
    unary=(v[:,:,None]-levels)**2*g[:,:,None]+lam*(.17*(levels!=0)+.035*abs(levels)).astype('f')
    dp=unary[0]
    action=np.empty((n,r,len(levels)),bool)
    best=np.empty((n,r),np.int32)
    rid=np.arange(r)
    for i in range(1,n):
        ix=best[i-1]=dp.argmin(1)
        val=dp[rid,ix,None]+lam
        action[i]=(dp>val)
        dp=np.minimum(val,dp)+unary[i]
    ix=best[-1]=dp.argmin(1)
    path=np.empty_like(v)
    path[-1]=levels[ix]
    for i in range(n-1,0,-1):
        ix=np.where(action[i,rid,ix],best[i-1],ix)
        path[i-1]=levels[ix]
    return path
