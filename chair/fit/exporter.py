from language import *
from pack import _literal
def prefix(m,w):
    axes,h=m.codes()
    s,l=header(axes,np.r_[h,w],m.m)
    offsets=list(np.cumsum([x.size for x in axes]+[len(h)]).astype(int).tolist())
    op={'hinge':'x+y+z-2','cone':'1-(1-x)**2-(1-y)**2-(1-z)**2','clasp':'n.minimum(x,y)+z-1','mirror':'1-(x-y)**2-(2-x-y)**2-(1-z)**2'}[m.kind]
    return s+f"""X,Y,Z,H,w=n.split(n.array(b),{offsets})
H=H.reshape(-1,7)/48
A=[a.reshape({m.r},-1).T/{m.q} for a in(X,Y,Z)]
def F(p):
 u=[]
 for a,i in zip(A,n.c_[abs(p[:,0]),(1+p[:,1:])/2].T):
  i=i*(len(a)-1);j=i.astype('i').clip(0,len(a)-2)
  u+=a[j]+(a[j+1]-a[j])*(i-j)[:,None],
 x,y,z=u
 a=n.maximum({op},0);a[p[:,0]<0,-{m.od}:]*=-1
 return a@H
""",l
def source(m,w=None,a=1,b=1,width=None,res=None):
    width=width or m.width
    if w is None:w=np.zeros((width+1)*25,'i')
    if hasattr(m,'export'):
        s=m.export()
        if not s.endswith('\n'):s+='\n'
        s+=f"w=n.frombuffer({_literal(''.join(chr(int(i)+77)for i in w))},'B')-77.\n"
        l=None
    else:s,l=prefix(m,w)
    n=res or {5:144,10:176,30:224}[m.k]
    z=round(n*1.45)
    h=14*(width+1)
    s+=f"""N=n.r_[{n},{n},{z}]
L=n.r_[.8,.8,1.16]
O=n.r_[.033,0,-.025]
def pos(v):return (2*v/N-1)*L-O
def grid():
 r=n.indices(N[1:]+1).reshape(2,-1).T
 return n.array([F(n.c_[r[:,0]*0+i,r]*2/N-1)[:,0]for i in range(N[0]+1)],'f').reshape(N+1)-.48
def values(v):
 p=v*2/N-1
 b=F(p)
 b[:,1:]/=n.maximum(b[:,:1],.22)
 g=n.array([F(p+d)[:,0]-F(p-d)[:,0]for d in n.eye(3)/N]).T;r=n.linalg.norm(g,axis=1)
 X=n.c_[b[:,1:],g/(r[:,None]+1e-8),n.log1p(r),pos(v),r*0+1]
 B=n.c_[b[:,1:4]+.5,-b[:,4:],b[:,:5]*0]
 u=B+n.tanh(X*w[:14]@w[14:{h}].reshape(-1,{width})/{a})@w[{h}:-11].reshape(-1,11)*w[-11:]/{b}
 return b[:,0]-.48,u[:,:3],u[:,3:]
def color(C,D,d):
 x,y,z=-n.array(d)
 return (C+(D@[x,y,z,2*x*y,2*y*z,2*x*z,x*x-y*y,z*z-.33])[:,None]).clip(0,1)
def P(x,y,z,a,b):
 i=(([[x,y,z]]+O)/L+1)*N/2
 if ((i<0)|(i>N)).any():return n.r_[-1.,0,0,0]
 s,c,h=values(i);t=n.sin(b)
 return n.r_[s,color(c,h,[t*n.cos(a),t*n.sin(a),n.cos(b)])[0]]
"""
    return s,l
