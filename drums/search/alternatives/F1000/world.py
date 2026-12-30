import numpy as n
N=n.full(3,96)
C=n.r_[-0.003,0.107,0.201];H=[1.185,0.898,0.777]
a,b,c=n.split((n.frombuffer(br"""KSbLYNXHM6?TW^MEUEH6^XLVX]_BD5VO^][M@5@XAYAPPilGDKFRKaEC^MOKSqC?OYBKD6[e[GQ#Rb^KPJO#qN}lTYSLlDNIVG[`PLQW<GmGzo3^FNIScU4HgKEOFLnTSsHPM:Wm`I6QWSTXWQNn3M]HAEQo@Y6VLV^#-RY@eFGO:Hj>\uCO/_v,CdCyDITSzC26ELG`^uj/*^Qu8m}ZJ;A>h`YWnF`@:F'`S}}}\lABrFAi^SPNOQM]PNNNQN_YWRQQLaVVSPOIZ[YWPOQ@^SKPIKEFPQRUQy^VTPTN~""","B")[:-1]-80.)/24,[176,240])
def pos(i):return(i/48-1)*H+C
def values(i):
 p=i/48-1;u=(p[:,:,None]*n.pi*[0.5,1,2]).reshape(-1,9);t=n.tanh
 y=t(t(t(n.c_[p,n.sin(u),n.cos(u),p[:,0]*0+1]@a.reshape(-1,8))@b.reshape(-1,8))@c.reshape(-1,7))*.5
 return y[:,0]*.96,y[:,1:4]+.5,y[:,4:]
def grid():return n.array([values(u.T)[0]for u in n.indices(N+1).reshape(3,97,-1).transpose(1,0,2)]).reshape(N+1)
def color(c,d,h):return(c+(d@h)[:,None]).clip(0,1)
def P(x,y,z,a,b):
 s,c,d=values((([[x,y,z]]-C)/H+1)*48);t=n.sin(b)
 return n.r_[s,color(c,d,[n.cos(a)*t,n.sin(a)*t,n.cos(b)])[0]]
