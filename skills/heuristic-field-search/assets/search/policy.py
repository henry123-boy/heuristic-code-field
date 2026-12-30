"""Turn paired training measurements into independent, budget-matched refits.

An external critic may set bounded numeric parameters only. Its text never
becomes executable source. Unknown instructions fail closed.
"""
import hashlib, json, math, re
from pathlib import Path
from plan import write, registry


def read(p):
    return json.loads(Path(p).read_text())


def collect():
    plans={**read("controls.json"),**read("pilots.json"),**read("extensions.json")}
    observations=[read("train-base.json"),read("train-pilot.json"),read("train-extensions.json")]
    if any(o['split']!='train' or o['dataset_sha256']!=observations[0]['dataset_sha256']
           or o['ids']!=observations[0]['ids'] for o in observations):
        raise ValueError("Use aligned training measurements")
    rows=[]
    for result in observations:
        for row in result['rows']:
            key=row['name']
            if row['sha256']!=hashlib.sha256((Path('models')/key/'world.py').read_bytes()).hexdigest():
                raise ValueError(f"Changed trial {key}")
            rows.append({**{k:row[k] for k in ('name','bytes','psnr','fg','p10','contour_mse','interior_mse')},
                         **plans[key]})
    if set(r['name'] for r in rows)!=set(plans) or len(rows)!=len(plans):
        raise ValueError("Incomplete pilots, inspect the preview errors before continuing")
    rows.sort(key=lambda r:(r['cap_B'],-r['psnr'],r['bytes'],r['name']))
    data=dict(split='train',ids=observations[0]['ids'],rows=rows,
              available={'fourier':'0 control, 1 shifted, 2 skip (>= 5000 B only)',
                         'wave':'0 spatial, 1 lifting, both >= 5000 B','siren':'0 standard, 1 lower bandwidth','reflect':'0 reflection, 1 direct, >= 5000 B'},
              defaults={'mask_weight':.11,'lr_scale':1.,'steps':[2400,6000,1400]})
    if any(r['algorithm']=='retained' for r in rows):
        data['available']['retained']='Fixed control only. Never select as refit parent.'
    for name,entry in registry().items():
        data['available'][name]=dict(description=entry['description'],variants=list(range(entry['variants'])))
    write(Path('diagnostics.json'),data)
    return rows


def parse(text):
    matches=re.findall(r'```(?:json)?\s*(\{.*?\})\s*```',text,re.S|re.I)
    def unique(pairs):
        out={}
        for k,v in pairs:
            if k in out:raise ValueError(f"Duplicate decision key {k}")
            out[k]=v
        return out
    if len(matches)>1 or (matches and text.count('```')!=2):
        raise ValueError("Expected exactly one fenced JSON object")
    obj=json.loads(matches[0] if matches else text,object_pairs_hook=unique)
    if not isinstance(obj,dict) or set(obj)!={'actions'} or not isinstance(obj['actions'],list):
        raise ValueError('Expected actions')
    if not all(isinstance(a,dict) for a in obj['actions']):
        raise ValueError("Malformed action")
    return obj['actions']


def propose(rows):
    # The internal policy responds separately to each budget and error region.
    actions=[]
    for cap in sorted(set(r['cap_B'] for r in rows)):
        pool=[r for r in rows if r['cap_B']==cap and r['algorithm']!='retained']
        top=max(pool,key=lambda r:(r['psnr'],-r['bytes']))
        contour=top.get('contour_mse') or 0.
        inside=top.get('interior_mse') or 0.
        profile=top['variant']
        if top['algorithm']=='fourier' and cap>=5000:profile=2
        actions.append(dict(parent=top['name'],variant=profile,
                            mask_weight=.22 if contour>2*inside else .085,
                            lr_scale=.84,steps_scale=1.45))
    return actions


def compile_plan(rows,actions):
    index={r['name']:r for r in rows}
    caps={r['cap_B'] for r in rows}
    plan={}
    if not isinstance(actions,list):raise ValueError("Expected an action list")
    for a in actions:
        if not isinstance(a,dict) or not isinstance(a.get('parent'),str):
            raise ValueError("Malformed action")
        if set(a)!={'parent','variant','lr_scale','mask_weight','steps_scale'} or a['parent'] not in index:
            raise ValueError('Unknown trial, incomplete action or unrecognized control')
        src=index[a['parent']]
        if src['algorithm']=='retained':raise ValueError('Retained controls cannot be refit')
        k=src['cap_B']
        v=a['variant']
        variants=3 if src['algorithm']=='fourier' and k>=5000 else 2
        variants=registry().get(src['algorithm'],{}).get('variants',variants)
        if k not in caps or type(v)!=int or v not in range(variants):
            raise ValueError("Duplicate cap or invalid profile")
        for field,lo,hi in [('lr_scale',.45,1.6),('mask_weight',.03,.4),('steps_scale',1.,2.5)]:
            x=a[field]
            if type(x) not in (int,float) or not math.isfinite(x) or not lo<=x<=hi:
                raise ValueError("Numeric action outside the agreed range")
        caps.remove(k)
        plan['R'+str(k)] = dict(cap_B=k,algorithm=src['algorithm'],variant=v,family='search',
            mask_weight=a['mask_weight'],lr_scale=a['lr_scale'],seed=809,
            steps=[round(n*a['steps_scale']) for n in (2400,6000,1400)],parent=a['parent'])
    if caps:raise ValueError("Missing budget")
    return dict(sorted(plan.items(),key=lambda pair:pair[1]['cap_B']))


def schedule(review=None):
    rows=collect()
    if review is None:
        origin='internal'
        actions=propose(rows)
    else:
        origin='external'
        actions=parse(Path(review).read_text())
    refinements=compile_plan(rows,actions)
    write(Path('decision.json'),dict(policy=origin,actions=actions))
    write(Path('refits.json'),refinements)
    write(Path('trials.json'),{**read('controls.json'),**read('pilots.json'),**read('extensions.json'),**refinements})


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--review',type=Path)
    p.add_argument('--collect',action='store_true')
    args=p.parse_args()
    if args.collect:collect()
    else:schedule(args.review)
