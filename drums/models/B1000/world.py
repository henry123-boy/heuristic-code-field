import numpy as n
N=n.full(3,96)
C=n.r_[-0.003,0.107,0.201];H=[1.185,0.898,0.777]
a,b,c=n.split((n.frombuffer(br"""XXjugM_MH?GS`m[`\OD4ErU\^DQW6YQ@PYGbOZ<D^X[MTTZSBPRNPNJM[}^YYT6_J;6N=DPUUNOKRRPRMjZCLAZg3Y3OVIlIQVK\IURdMWMN|rbaEJQCyFOYZXXHfIKG^XUQSRP6h1FJCGdGf[U_MHFVIROTQQRSRKmEK1#JL^DCHFCIPLRWQGKWHLVMQ4\?]`hH@<OiPZ:ea:LQLhIKCak>\Ed\NXnGO4P;hxJZY[VJk5\;na<caKgRa5De\nlvDCLJVEENRPSV_NKLQRUCEJMNPSZXYWSOM_FJMQUTACHMOPR]X]]RMM~""","B")[:-1]-80.)/24,[198,261])
def pos(i):return(i/48-1)*H+C
def values(i):
 p=i/48-1;u=(p[:,:,None]*n.pi*[1,2,4]).reshape(-1,9);t=n.tanh
 y=t(t(t(n.c_[p,n.sin(u),n.cos(u),p[:,0]*0+1]@a.reshape(-1,9))@b.reshape(-1,7))@c.reshape(-1,7))*.5
 return y[:,0]*.96,y[:,1:4]+.5,y[:,4:]
def grid():return n.array([values(u.T)[0]for u in n.indices(N+1).reshape(3,97,-1).transpose(1,0,2)]).reshape(N+1)
def color(c,d,h):return(c+(d@h)[:,None]).clip(0,1)
def P(x,y,z,a,b):
 s,c,d=values((([[x,y,z]]-C)/H+1)*48);t=n.sin(b)
 return n.r_[s,color(c,d,[n.cos(a)*t,n.sin(a)*t,n.cos(b)])[0]]
