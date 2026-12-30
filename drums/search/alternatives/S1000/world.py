import numpy as n
N=n.full(3,96)
C=n.r_[-0.003,0.107,0.201];H=[1.185,0.898,0.777]
a,b,c=n.split((n.frombuffer(br"""DR>peL:2F4FU9^J=c]>d]N;EKVd193N:ke^?Ss8SIW@Jg[GQC`DONUJKLWGSNUJZVQEB]a]GQ8IZ;1RoZGEb`Oe>@O=YH<>J<NEKb=sHIBM65^mr2NF]XWBCWN[HLCXK<TKVIIb7pYQbUXh9^fHMgMXCNP<DPY<[]AS.p(Qm;[.q>L565`j[Q>/TCMN2eK8CROWVaDJB6]INr`gWXV\CH:wY>PQ[:@QU@MHg9OS[KBYKCiXKT>OKGUC>ScOIOaJW_6TFDE_GF[})_ZN=9TI<RY^N][VN8\UDV\E^WbsGPZ\QTuhnJpCiL9=fe8WSaTY>Y=nGZR\LE:eUWSYiUORKR?NZ\ad>;35D`RWQWVD5APSE`=9V`a9FpJUPNOHGHK[RRRXOPO;MKKZLHK\]`\^[ZWAOSSZNOOXTSQKOMMVUUTZOMNZLHI]LJJUJMM;UPM~""","B")[:-1]-80.)/32,[68,374])
def pos(i):return(i/48-1)*H+C
def values(i):
 x=i/48-1
 for m in a*8,b,c:
  x=n.c_[x,x[:,0]**0]@m.reshape(x.shape[1]+1,-1)
  if m is not c:x=n.sin(x)
 y=n.tanh(x)*.5
 return y[:,0]*.96,y[:,1:]+.5,y[:,1:]*0
def grid():return n.array([values(i)[0]for i in n.indices(N+1).T.reshape(97,-1,3)]).reshape(N+1).T
def color(c,d,h):return c
def P(x,y,z,a,b):s,c,d=values((([[x,y,z]]-C)/H+1)*48);return n.r_[s,c[0]]