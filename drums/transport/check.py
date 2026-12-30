"""Check exported fields, predictions on file, counts, locks and score tables without executing a field."""
from pathlib import Path
from hashlib import sha256
import csv
import math
import json
import statistics
import sys

root=Path(__file__).resolve().parent
load=lambda p:json.loads(p.read_bytes())
digest=lambda p:sha256(p.read_bytes()).hexdigest()
stages=('val','test')
tracks={'cycles':{'CP30':'CP30','AX':'CP30','DIFF':'CP30','AD':'AX'},
        'layers':{'CP30':'CP30','AX':'CP30','CHORD':'AX','MIX':'AX','ANG':'CONT','FANO':'CONT','BAND':'ANG','CONT':'CP30'}}


def read_csv(path):
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def table(splits=stages):
    plan=load(root/'locks/open-plan.json')
    lock=load(root/'locks/open-lock.json')
    assert lock['plan']==digest(root/'locks/open-plan.json')
    sizes={}
    for name,expect in plan['fields'].items():
        path=root/'models'/name/'world.py'
        sizes[name]=path.stat().st_size
        assert sizes[name]<=30000 and digest(path)==expect
    for name in ['layers.py','measure.py','lock.py']:
        assert plan['code'][name]==digest(root/'code'/name)
    if (root.parent/'renderer.py').exists():
        assert plan['code']['renderer.py']==digest(root.parent/'renderer.py')
        for name in ['volume.cu','raster.cu']:
            assert plan['code'][name]==digest(root.parent/'followup/fit/cp'/name)
    frames={}
    means={}
    for split in splits:
        count={'val':100,'test':200}[split]
        ref=None
        report=load(root/'locks'/f'{split}.json')
        if split=='val':assert lock['scores']==report
        for kind,names in tracks.items():
            for model in names:
                path=root/'measures'/f'{kind}-{model}-{split}.csv'
                data=read_csv(path)
                sig=report[f'{kind}/{model}']
                assert digest(path)==sig['scores']
                assert [int(r['view']) for r in data]==list(range(count))
                hashes=[r['reference_sha256'] for r in data]
                if ref is None:ref=hashes
                assert hashes==ref
                for r in data:
                    assert r['model']==model and not int(r['blank'])
                    for key,m in [('psnr','mse'),('fg','fg_mse')]:
                        assert abs(float(r[key])+10*math.log10(float(r[m])))<1e-8
                if split=='val':
                    assert data[13]['pred_sha256']==digest(root/'previews'/f'{kind}-{model}.png')
                q=[float(i['psnr']) for i in data]
                fg=statistics.mean(float(i['fg']) for i in data)
                assert abs(statistics.mean(q)-sig['psnr'])<1e-8 and abs(fg-sig['fg'])<1e-8
                frames[kind,model,split]=q
                means[kind,model,split]=(statistics.mean(q),fg)
            top=max(names,key=lambda m:means[kind,m,'val'][0])
            assert lock['chosen'][kind]==kind+'/'+top
    derivatives = read_csv(root/'measures/validation-gradients.csv')
    assert len(derivatives) == 300
    for name in ['CP30','AX','AD']:
        data = read_csv(root/'measures'/f'cycles-{name}-val.csv')
        grad = [r for r in derivatives if r['model']==name]
        assert [int(r['view']) for r in grad]==list(range(100))
        for obs, score in zip(grad,data):
            assert abs(float(obs['rgb_sse'])/(3*800**2)-float(score['mse']))<1e-10
            assert abs(float(obs['mask_sse'])/(3*int(obs['mask_pixels']))-float(score['fg_mse']))<1e-10
    rows=[]
    for kind,names in tracks.items():
        for model,base in names.items():
            r=dict(renderer=kind,model=model,bytes=sizes[model],parent=base)
            for split in splits:
                q,fg=means[kind,model,split]
                parent=frames[kind,base,split]
                d=[a-b for a,b in zip(frames[kind,model,split],parent)]
                r.update({split:f'{q:.6f}',split+'_fg':f'{fg:.6f}',split+'_delta':f'{statistics.mean(d):.6f}',split+'_wins':sum(e>0 for e in d)})
            rows.append(r)
    return rows


if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O')
    rows=table()
    pub=read_csv(root/'results.csv')
    assert [{k:str(v) for k,v in row.items()} for row in rows]==pub
    print('Verified 10 programs, 12 paired-track entries and 3,600 recorded views.')
    for row in rows:print(row['renderer'],row['model'],row['bytes'],row['val'],row['test'])
