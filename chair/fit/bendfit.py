from train import *
from bent import Bent
from power import Power
def run1(kind,k,name,r):
    t.manual_seed(711)
    m=(Bent if kind=='bent' else Power)(k,r=r)
    d=Targets()
    m.init(d)
    solve(m,lambda a,b:d.step(m,a,b),2400,.004,0.,'init',800)
    evaluate(m,d,name,'init')
    data=observations()
    t.manual_seed(713)
    solve(m,raystep(m,data,176,144),5150,.00118,0.,'fit',1000)
    solve(m,raystep(m,data,176,200),1350,.00028,0.,'refine',450)
    m.save(name+'E')
    evaluate(m,d,name,'end')
    del d,data
    if kind=='bent':
        t.manual_seed(719)
        w=m.vars[0].data[:,-1]
        c=w.clone()
        print('curvatures',((c*24).round()!=0).sum(),flush=True)
        w.zero_()
        evaluate(m,Targets(),name,'straight')
        w.copy_(c)
    t.cuda.empty_cache()
    finish(m,name,2800,width=24,res=144)
if __name__=='__main__':
    for kind,r in [('bent',375),('power',400)]:
        run1(kind,10,'arc10' if kind=='bent' else 'flat10',r)
