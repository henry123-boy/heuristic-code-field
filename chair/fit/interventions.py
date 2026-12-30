from screen import *
from behavior import analyze
from orbit import Orbit
d=Targets()
for kind in ['orbit','power']:
    m=model(kind,10,kind+'10I')
    saved=m.vars[0].detach().clone()
    if kind=='orbit':
        a=m.vars[0].data
        a[:,:3].zero_()
        evaluate(m,d,'orbit10','nohistory')
        a.copy_(saved)
        a.zero_()
        evaluate(m,d,'orbit10','nocontrol')
    else:
        a=m.vars[0].data
        a[:,9].clamp_min_(0.)
        evaluate(m,d,'power10','positive')
        a.copy_(saved)
        a[:,6:9]=a[:,6:9].roll(1,0)
        evaluate(m,d,'power10','shuffled')
