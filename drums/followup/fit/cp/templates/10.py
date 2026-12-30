import numpy as n
x=u=0;c={};b=[]
for i in b'':x=x*95+i-32
for i in range(40146):
 a=i<38400;t=c.setdefault(abs(u) if a else (i>=39296,),[1]*(21 if a else 86))
 x,r=divmod(x,sum(t));j=0
 while r>=t[j]:r-=t[j];j+=1
 x=x*t[j]+r;t[j]+=3;u=(j-10)*(1-2*(u<0)) if a else j-44
 b+=u,
X,Y,Z,H,w=n.split(n.array(b,'i'),[5376,24832,38400,39296])
H=H.reshape(-1,7)
def f(a,k):
 a=a.reshape(128,-1).T/6
 for _ in 0,1:
  l,r=n.roll(a,1,0),n.roll(a,-1,0)
  t=abs(r-l);a+=k/64*((.5*(l+r)-a)*(1-n.tanh(t))+.5*n.tanh(2*a-l-r)*t)
 return a*6
X,Y,Z=map(f,(X,Y,Z),[-3,-4,-1])
a=X[::-1]*([1]*112+[-1]*16)
x,y,z=[n.stack([b,(b+n.roll(b,-1,0))/2],1).reshape(-1,128)[:-1]for b in(n.r_[a,X],Y,Z)]
N=n.r_[166,302,210]
L=n.r_[1.312,2.352,1.62]
O=n.r_[.656,1.168,.58]
def pos(v):return v/N*L-O
def grid():return (x*H[:,0]@(y[:,None]*z).reshape(-1,128).T).reshape(N+1)/8208-.48
def values(v):
 if len(v)>20000:return tuple(map(n.concatenate,zip(*map(values,n.array_split(v,1+len(v)//20000)))))
 u=[];d=[]
 for a,i in zip((x,y,z),v.T):
  j=i.astype('i').clip(0,len(a)-2)
  for m,h in (u,a),(d,n.gradient(a,axis=0)):m+=h[j]+(h[j+1]-h[j])*(i-j)[:,None],
 b=u[0]*u[1]*u[2]@H
 b=n.c_[b[:,0]/8208,b[:,1:]/n.maximum(b[:,:1],1806)]
 g=n.array([d[i]*u[i-1]*u[i-2]@H[:,0]for i in range(3)]).T/8208;r=n.linalg.norm(g,axis=1)
 X=n.c_[b[:,1:],g/(r[:,None]+1e-8),n.log1p(r),pos(v),b[:,0]*0+1]
 B=n.c_[b[:,1:4]+.5,-b[:,4:],b[:,:5]*0]
 u=B+n.tanh(X*w[:14]@w[14:476].reshape(-1,33)/106)@w[476:-11].reshape(-1,11)*w[-11:]/11225
 return b[:,0]-.48,u[:,:3],u[:,3:]
def color(C,D,d):
 x,y,z=-n.array(d)
 return (C+(D@[x,y,z,2*x*y,2*y*z,2*x*z,x*x-y*y,z*z-.33])[:,None]).clip(0,1)
def P(x,y,z,a,b):
 i=([[x,y,z]]+O)/L*N
 if ((i<0)|(i>N)).any():return n.r_[-1.,0,0,0]
 s,c,h=values(i);t=n.sin(b)
 return n.r_[s,color(c,h,[t*n.cos(a),t*n.sin(a),n.cos(b)])[0]]
