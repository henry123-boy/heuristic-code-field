"""Open-track paired evaluation with a separate validation selection, plus replay."""
from pathlib import Path
import sys, os, time, hashlib, json
from PIL import Image
import numpy as np
sys.path.insert(0,str(Path.cwd()))
import evaluate as ev
import run
from lock import record
root=Path('open')
groups={'axes':['AX','CHORD','MIX'],'legacy':['CP30'],'angular':['CONT','ANG','FANO','BAND']}
pairs={'CP30':'DIFF','AX':'AD'}
def world(k):
    p=Path('models',k,'world.py')
    return ev.module_from_bytes('law'+k,p,p.read_bytes())
def save(folder,k,i,arr,ref,ref_sha):
    p=folder/k
    p.mkdir(parents=True,exist_ok=True)
    raw=p/(str(i)+'.png')
    assert np.isfinite(arr).all() and arr.shape==(800,800,3)
    Image.fromarray(np.rint(arr.clip(0,1)*255).astype('uint8')).save(raw,compress_level=1)
    row=ev.measure(raw,ref,ref_sha)
    assert not row['blank']
    ev.dump(p/f'{i}.json',dict(model=k,view=i,**row))
    if i not in (0,13,26,70,99,150,199):raw.unlink()
def completed(folder,k,i):
    return (folder/k/f'{i}.json').exists()
def summary(s):
    finished={}
    cams,focal,refs,digests,sig=ev.dataset(s)
    for tag,names in [('cycles',['CP30','DIFF','AX','AD']),('layers',sum(groups.values(),[]))]:
        for k in names:
            folder=root/s/tag/k
            rows=[ev.read(folder/f'{i}.json') for i in range(len(refs))]
            assert all(x['model']==k and x['view']==i and x['reference_sha256']==digests[i] and not x['blank'] and abs(x['psnr']+10*np.log10(x['mse']))<1e-8 for i,x in enumerate(rows))
            ev.store(folder/'per-view.csv',ev.csv_text(list(rows[0]),rows))
            finished[tag+'/'+k]={'psnr':np.mean([x['psnr'] for x in rows]),'fg':np.mean([x['fg'] for x in rows]),'scores':ev.digest(folder/'per-view.csv')}
    return finished
def main(s,task):
    assert s in ('val','test')
    meta=ev.read(Path('open-plan.json'))
    meta.pop('frozen')
    assert record()==meta
    if s=='test':
        gate=ev.read(Path('open-lock.json'))
        assert gate['plan']==ev.digest(Path('open-plan.json')) and gate['scores']==summary('val')
        run.verify_lock(run.frozen())
    if task=='finish':
        scores=summary(s)
        if s=='val':
            run.withheld('test')
            chosen={g:max((k for k in scores if k.startswith(g+'/')),key=lambda k:scores[k]['psnr']) for g in ('cycles','layers')}
            ev.dump(Path('open-lock.json'),dict(plan=ev.digest(Path('open-plan.json')),scores=scores,chosen=chosen,at=ev.now()),new=True)
        ev.dump(root/(s+'.json'),scores)
        print({k:round(r['psnr'],5) for k,r in scores.items()})
        return
    cams,focal,refs,digests,sig=ev.dataset(s)
    if task in pairs:
        k=pairs[task];w=world(k)
        assert Path('models',k,'world.py').read_bytes().startswith(Path('models',task,'world.py').read_bytes())
        folder=root/s/'cycles'
        for i in range(len(cams)):
            if completed(folder,k,i):continue
            raw=Path('results',task,s,'preview',str(i)+'.png')
            while not raw.exists():time.sleep(2)
            x=np.asarray(Image.open(raw).convert('RGB'),np.float32)/255
            save(folder,task,i,x,refs[i],digests[i])
            save(folder,k,i,w.expose(x),refs[i],digests[i])
            if i%10==0: print('sensor',i,k)
        print('DONE',task,s)
        return
    import cupy as cp
    from layers import engine
    folder=root/s/'layers'
    start=time.monotonic()
    pending=groups[task]
    for tag in (['ANG','CONT','FANO'] if task=='angular' else [pending[0]]):
        labels=['ANG','BAND'] if tag=='ANG' else [tag] if task=='angular' else pending
        todo=[i for i in range(len(cams)) if not all(completed(folder,k,i) for k in labels)]
        if not todo: continue
        fields={k:world(k) for k in labels}
        for k,w in fields.items():
            assert Path('models',k,'world.py').read_bytes().startswith(Path('models',tag,'world.py').read_bytes())
            print('audit',k,ev.audit_queries(w))
        render=engine(fields[tag])
        for i in todo:
            a,b,t=render(cams[i],focal)
            x=cp.asnumpy(a.mean(0))
            for k in labels:
                if k==tag: pred=x
                elif k=='BAND': pred=fields[k].expose(np.rint(x*255)/255)
                else:
                    op=fields[k]
                    op.n=cp
                    pred=cp.asnumpy(op.bundle(a,b,t))
                    if i==todo[0]:
                        op.n=np
                        ref=op.bundle(*map(cp.asnumpy,(a,b,t)))
                        err=abs(ref-pred).max()
                        print('cpu check',k,err)
                        assert err<2e-5
                save(folder,k,i,pred,refs[i],digests[i])
            if i%10==0: print(tag,i,round(time.monotonic()-start,2))
        del render,fields,a,b,t
        cp.get_default_memory_pool().free_all_blocks()
    print('DONE',task,s)
if __name__=='__main__':main(*sys.argv[1:])
