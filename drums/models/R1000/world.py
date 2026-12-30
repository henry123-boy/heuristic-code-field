import numpy as n
N=n.full(3,96)
C=n.r_[-0.003,0.107,0.201];H=[1.185,0.898,0.777]
a,b,c=n.split((n.frombuffer(br"""hbRI%NOY=<O>N#jV?h}Db54vUgt@J:hI[TlYQQpEMmEDJLNNRLIIOMTR|?&s\LsXM'La5`JFHIYPJRNQMQ[BI=tGf9JIXK'bTJROMIR4;NQN:EtkXHs-WQKP>R^[HXZUBVIVSQSEHO;Ol|R7LN`>^P{^TNQ?NHS\TQ:;:Kj`]IOLSFZ`C5NOPKaOXJ>INBxX2s#FwI`=dH_zieI(i;*3qFG^DRR07qZUZ=)BVQ[==4BjMBO[Wo`Q?SQC%?.dwQckP&X5b@DLMOQQ^URPSPJkKMONTVtq^VQPKGPPQPOP]YZVTQLTmb^QMI~""","B")[:-1]-80.)/24,[198,261])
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
