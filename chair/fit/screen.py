from language import *
import sys
def model(kind,k=10,src=None,r=None):
 if kind=='orbit':
    from orbit import Orbit
    return Orbit(k,src=src)
 if kind=='power':
    from power import Power
    return Power(k,src=src)
 return Model(k,kind,r,src=src)
def evaluate(m,d,label,stage):
 t.manual_seed(719)
 xx=[];yy=[];zz=[];cc=[]
 with t.no_grad():
    for i in range(8):
        p,y,c=d.batch(m)
        h=m.predict(p,m.expand(1.))
        xx.append(h[:,0]);yy.append(y*.96)
        cc.append(((h[:4096,1:4]/h[:4096,:1].clamp_min(.22))-c).square().mean())
    g=t.stack(xx); y=t.stack(yy)
    mask=(g>.48)!=(y>.48)
    edge=(y>.15)&(y<.8)
    # common no-surface predictor is a reference for the behavior probe
    r=dict(name=label,stage=stage,geom=(g-y).square().mean().item(),bad=mask.float().mean().item(),edge=mask[edge].float().mean().item(),rgb=t.stack(cc).mean().item(),size=m.report())
    print('PROBE',json.dumps(r),flush=True)
    Path('probes').mkdir(exist_ok=True)
    np.savez(f'probes/{label}_{stage}.npz',target=y.cpu().numpy(),pred=g.cpu().numpy())
    with open('probes/screen.jsonl','a')as f: print(json.dumps(r),file=f)
def run(kind,d,k=10,label=None,r=None,steps=2000):
    label=label or kind+str(k)
    t.manual_seed(711)
    m=model(kind,k,r=r);m.init(d)
    lr,rate={'orbit':(.009,.00001),'power':(.004,0.)}.get(kind,(.019,{5:.0019,10:.0012,30:.0006}[k]))
    solve(m,lambda a,b:d.step(m,a,b),steps//4,lr,rate,'init')
    evaluate(m,d,label,'early')
    solve(m,lambda a,b:d.step(m,a,b),3*steps//4,lr*.68,rate,'init')
    evaluate(m,d,label,'late')
    m.save(label+'I')
    return m
if __name__=='__main__':
    d=Targets()
    for kind in sys.argv[1:]:
        run(kind,d)
