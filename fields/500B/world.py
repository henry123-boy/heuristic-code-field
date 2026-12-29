from numpy import*
p,s,c=reshape([*b'''!O'/R//g."_1!g;!U> iJ#mE%eE 8U 0N/6S';T'DM(JG D87O()d'#H5Q|"&5-&412N488&0@+.2,),3)*.?$.A0!!+)-&.(-)'/(+)0%{#4Q",%4oi[10///.><6XO4ZN2|n8KA1VPDxh3vi=bU1KG;WPAZQ>PI?@73+28RE-'''],(3,-1,3))-32
o=26,47.04,20.11
pos=lambda v:(v-o)/40
def values(v):w=1/prod(1+exp(abs(abs(v-[26,0,0])[...,None,:]-p)*1.8-s*.9),-1);d=w.sum(-1);return d-.51,(w.T/d.T).T@c/94,0
grid=lambda:values(mgrid[:53,:95,:65].T)[0].T
color=lambda c,*a:c
P=lambda*a:r_[values(r_[a[:3]]*40+o)[:2]]