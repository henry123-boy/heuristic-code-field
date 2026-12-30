import numpy as n
N=n.full(3,138)
C=n.r_[-0.003,0.107,0.201];H=[1.185,0.898,0.777]
t,w=n.split(n.frombuffer(rb'DLDTMUg^nF[VnAn]aNLB2DJLOFSI_:gXS[B8SC3H7SJV1iHRZA8JC5J4TQ9:dHTKA1IM7J1JQBC\8LLC:RS7X0JZ3CY1LlD2I[5X1JR2KK3UcN1Pb:H2KR2K@4T3WAHi<B:;[3T3FS3T2HbD9=3X;S6KC=B=8ec:G;H2L4J9>;M1GX0W3I;U1C019_04I3E4LSDH290Me12H3N;kH>K::IG\33XB=biITDA2Z7[B4QKDRkB;EI;NGR\1QICHkT;EXKW=eS@D=TXjJB=PNO4dSHDC>R[ZdTQOk3TK@K[NbSJ]WHUdB^VHL\UYbTWWJL[KLWKKJ=X\Toa\OTIM_KeIN`^LgS[U]ULSTTKkZ\[fGQSSISTTHIKNEPWWFROPHV[ZDKLMGJTUGJKNGQRR!','B')[:-1]-48.,[360])
A=n.c_[t%8,t//8].reshape(24,3,10)-4
W=(w.reshape(-1,4)-32)/1024
pos=lambda i:(i/69-1)*H+C
def values(i):
 p=(i/6).clip(0,23)
 x=p.astype('i').clip(0,22);j=[0,1,2];u=A[x,j]
 y=(u+(A[x+1,j]-u)*(p-x)[:,:,None]).prod(1)@W
 return y[:,0]-.48,(y[:,1:]+.5).clip(0,1),y[:,1:]*0
grid=lambda:n.array([values(i)[0]for i in n.indices(N+1).T.reshape(139,-1,3)]).reshape(N+1).T
color=lambda c,d,h:c
def P(x,y,z,a,b):s,c,d=values((([[x,y,z]]-C)/H+1)*69);return n.r_[s,c[0]]