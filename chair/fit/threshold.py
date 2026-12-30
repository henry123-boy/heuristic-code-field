from train import *
def build(k,name,kind='hinge',r=0):
    r=r or {5:68,10:112,30:176}[k]
    t.manual_seed(711);d=Targets()
    m=Model(k,kind,r);m.init(d)
    m.width={5:14,10:32,30:78}[k]
    solve(m,lambda a,b:d.step(m,a,b),3800,.020,{5:.0016,10:.00085,30:.00042}[k],'init',950)
    m.save(name+'I')
    evaluate(m,d,name,'init')
    data=observations()
    t.manual_seed(713)
    B={5:448,10:416,30:288}[k]
    count=[t.zeros_like(v)for v in m.vars[:3]]
    for v,buf in zip(m.vars,count):
        def record(g,b=buf):b.lerp_(g.detach().square(),.009)
        v.register_hook(record)
    solve(m,raystep(m,data,B,184),10100,.006,{5:.00045,10:.00020,30:.000082}[k],'fit',1000)
    m.save(name+'R')
    sens=[z.sqrt().cpu().numpy()for z in count]
    np.savez('fit/'+name+'sens.npz',*sens)
    compact(m,sens,reserve=85)
    evaluate(m,d,name,'cut')
    recover(m,3400,data,lr=.0020)
    compact(m,sens,reserve=15)
    evaluate(m,d,name,'end')
    m.save(name+'E')
    del d,data
    t.cuda.empty_cache()
    finish(m,name,4500,sens,res={5:164,10:192,30:216}[k])
if __name__=='__main__':
    k,name,*args=sys.argv[1:]
    build(int(k),name,*args)
