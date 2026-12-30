from train import *
from power import Power
def main(k,name,r=None,src=None):
    t.manual_seed(711)
    m=Power(k,r=r,src=src)
    d=Targets()
    if not src:
        m.init(d)
        solve(m,lambda a,b:d.step(m,a,b),3200,.004,0.,'init',800)
        m.save(name+'I')
    evaluate(m,d,name,'init')
    print('prefix bytes',m.report(),flush=True)
    data=observations()
    t.manual_seed(713)
    B={5:576,10:384,30:160}[k]
    solve(m,raystep(m,data,B,176),7800,.00135,0.,'fit',1000)
    m.save(name+'R')
    evaluate(m,d,name,'ray')
    solve(m,raystep(m,data,B,272),2600,.00031,0.,'refine',650)
    m.save(name+'E')
    evaluate(m,d,name,'end')
    del d,data
    t.cuda.empty_cache()
    finish(m,name,4100,width=m.width,res={5:136,10:168,30:196}[k])
if __name__=='__main__':
    k,name,*a=sys.argv[1:]
    main(int(k),name,*map(int,a))
