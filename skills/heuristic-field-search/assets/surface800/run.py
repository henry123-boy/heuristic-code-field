"""Run a predeclared set of byte-limited surface programs, one process per render.
Use only reviewed self-contained NumPy programs in an isolated compute environment.
"""
import argparse,ast,csv,math,statistics,subprocess,sys
from pathlib import Path
import compare
import evaluate as ev
from evaluate import ROOT,LOCK,COUNT,check,digest,read,dump,directory
CONTRACT=ROOT/'experiment.json'
PLAN=ROOT/'plan.lock.json'
CHOSEN=ROOT/'validation-choice.json'


def withheld(split):
    for path in (ROOT/'data'/split,ROOT/split,ROOT/'data'/(split+'.zip'),ROOT/(split+'.zip'),ROOT.parent/(split+'.zip')):
        check(not path.exists(), f"Stage {split} only after locking. Found {path}")


def engine():
    return {k:digest(ROOT/k) for k in ['evaluate.py','renderer.py','compare.py','run.py','ladder.py']}


def validate_entry(name,spec):
    p=directory(name)/'world.py'
    check(not p.is_symlink() and p.resolve().is_relative_to((ROOT/'models').resolve()),"Invalid field path")
    if not p.is_file():raise ValueError(f"{name} missing world.py")
    check(isinstance(spec,dict),f"Malformed spec {name}")
    cap=spec.get("cap_B")
    check(type(cap)==int and cap in read(CONTRACT)['caps'] and 0<p.stat().st_size<=cap,f"{name} byte cap")
    family=spec.get("family")
    check(isinstance(family,str) and family.strip()==family and family and family!='*',f"{name} needs a family")
    # Accounting checks only. This is not an execution sandbox.
    tree=ast.parse(p.read_bytes())
    arity={"pos":1,"grid":0,"values":1,"color":3,"P":5}
    found=set()
    for node in tree.body:
        if isinstance(node,ast.FunctionDef):
            key=node.name
            args=node.args
        elif isinstance(node,(ast.Assign,ast.AnnAssign)):
            targets=node.targets if isinstance(node,ast.Assign) else [node.target]
            names=[t.id for target in targets for t in ast.walk(target) if isinstance(t,ast.Name) and isinstance(t.ctx,ast.Store)]
            if "N" in names and node.value is not None:found.add("N")
            if not isinstance(node.value,ast.Lambda) or len(names)!=1:continue
            key=names[0]
            args=node.value.args
        else:continue
        if key not in arity:continue
        n=len(args.posonlyargs)+len(args.args)
        check(n-len(args.defaults)<=arity[key] and (n>=arity[key] or args.vararg) and
              None not in args.kw_defaults,f"{name} wrong signature for {key}")
        found.add(key)
    missing=(set(arity)|{"N"})-found
    check(not missing,f"{name} missing declarations {sorted(missing)}")
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            check(all(a.name=='numpy' for a in node.names),"Only NumPy allowed")
        if isinstance(node,ast.ImportFrom):
            check(node.level==0 and node.module=='numpy',"Only NumPy allowed")
        if isinstance(node,ast.Name):
            check(node.id not in {'open','exec','eval','__import__','compile'},"Review dynamic access")
        if isinstance(node,ast.Attribute):
            check(node.attr not in {'load','save','fromfile','memmap','loadtxt','genfromtxt'},"Review file dependency")
    if (p.parent/'freeze.json').exists():
        meta=ev.frozen(name)[0]
        check(meta['cap_B']==cap and meta['recipe']==family,"Existing freeze does not match")


def screen(inputs,ids):
    """A measured ranking reversal informs triage. It never grants a test pass."""
    withheld('val');withheld('test')
    check(not PLAN.exists(),"Development is closed")
    ids=sorted(map(int,ids.split(',')))
    check(bool(ids) and len(ids)==len(set(ids)) and min(ids)>=0 and max(ids)<COUNT['train'],"Invalid preview set")
    records={}
    merged=read(inputs)
    check(isinstance(merged,dict) and merged,"No candidates")
    for name,spec in merged.items():
        validate_entry(name,spec)
        info,_=ev.world_info(name)
        folder=ROOT/"results"/name/("preview-train-"+"-".join(map(str,ids))+"-"+info["sha256"][:12])
        s=read(folder/"summary.json")
        run=read(folder/"run.json")
        check(run["split"]=="train" and run["preview_only"] and run["ids"]==ids and
              all(s[k]==v for k,v in run.items()) and all(run[k]==v for k,v in info.items()) and
              digest(folder/"run.json")==s["manifest_sha256"] and
              digest(folder/"per-view.csv")==s["scores_sha256"],"Changed or mismatched training preview")
        key={k:run[k] for k in ("protocol","model","recipe","bytes","sha256","artifact","cap_B","split")}
        rows=ev.scores_csv(folder/"per-view.csv",key,ids)
        check(set(rows)==set(ids) and not any(int(r["blank"]) for r in rows.values()),"Invalid training preview")
        data=ev.stats(list(rows.values()))
        check(math.isclose(data["psnr"],s["psnr"]),"Score mismatch")
        err=spec.get('point_error')
        check(err is None or (isinstance(err,(float,int)) and math.isfinite(err) and err>=0),"Invalid point_error")
        check(err is None or bool(spec.get('probe_id')),"Describe the common point probe and checkpoint")
        records[name]=dict(family=spec["family"],cap_B=spec["cap_B"],bytes=info["bytes"],sha256=info['sha256'],
                           dataset=run['dataset_sha256'],point_error=err,probe_id=spec.get('probe_id'),
                           psnr=data["psnr"],fg=data["fg"],p10=data["p10"])
    check(len({r['dataset'] for r in records.values()})==1,"Mismatched training data")
    by_cap=[]
    for cap in read(CONTRACT)['caps']:
        names=[name for name,r in records.items() if r['bytes']<=cap]
        if not names:continue
        top=min(names,key=lambda n:(-records[n]['psnr'],records[n]['bytes'],n))
        reversals=[]
        for a in names:
            x=records[a]
            for b in names:
                y=records[b]
                if (x['point_error'] is not None and y['point_error'] is not None and x['probe_id']==y['probe_id']
                    and x['point_error']<y['point_error'] and x['psnr']<y['psnr']):
                    reversals.append(dict(point_winner=a,render_winner=b))
        by_cap.append(dict(cap_B=cap,best_preview=top,reversals=reversals))
    output=dict(train_ids=ids,candidates=records,by_cap=by_cap)
    dump(ROOT/'screen.json',output)
    for r in by_cap:print(r)


def inspect_plan(inputs,strict):
    c=read(CONTRACT)
    check(c["format"]=="surface800-v1" and c["history"] in ("fresh","replay"),"Invalid experiment")
    check(c["scene"]+"-800-cycles8-white-raw-png-meanPSNR-field-"+ev.RENDER_SHA[:12]==ev.PROTOCOL and
          c["counts"]==COUNT and c["renderer_sha256"]==ev.RENDER_SHA==digest(ev.RENDERER),
          "Experiment differs from evaluator. Generate a new directory.")
    caps=c["caps"]
    check(caps and all(type(k)==int and k>0 for k in caps) and sorted(set(caps))==caps,"Invalid caps")
    models=read(inputs)
    check(isinstance(models,dict) and models,"Need at least one entrant")
    seen={}
    slots=set()
    issues=[]
    for name,spec in models.items():
        validate_entry(name,spec)
        p=directory(name)/'world.py'
        sha=digest(p)
        size=p.stat().st_size
        cap=spec['cap_B']
        slots.add((spec['family'],cap))
        print(name,spec['family'],size,'B',cap-size,'B free',sha)
        if sha in seen:issues.append(f"{name} duplicates {seen[sha]}")
        seen[sha]=name
    for family in sorted({m['family'] for m in models.values()}):
        for cap in caps:
            if (family,cap) not in slots:issues.append(f"No independent entry for {family} at {cap} B")
    for issue in issues:print("Warning",issue,file=sys.stderr)
    check(not strict or not issues,"Strict comparison requires distinct files and complete coverage")
    return models


def freeze(inputs,strict):
    check(not PLAN.exists() and not LOCK.exists(),"Already frozen")
    withheld("val");withheld("test")
    models=inspect_plan(inputs,strict)
    record={}
    for name,spec in models.items():
        ev.freeze(argparse.Namespace(model=name,recipe=spec['family'],cap=spec['cap_B']))
        record[name]={**spec,'freeze':digest(directory(name)/"freeze.json")}
    dump(PLAN,dict(contract=digest(CONTRACT),strict=strict,models=record,engine=engine(),frozen_at=ev.now()),new=True)


def frozen():
    p=read(PLAN)
    check(p['contract']==digest(CONTRACT) and p['engine']==engine(),"Engine or experiment changed")
    for name,spec in p['models'].items():
        check(digest(directory(name)/'freeze.json')==spec['freeze'],f'Changed freeze {name}')
        ev.frozen(name)
    return p['models']


def replay(name,split,ids=None):
    cmd=[sys.executable,'-Bu',str(ROOT/'evaluate.py'),name,split]
    if ids is not None:cmd+=['--ids',ids]
    subprocess.run(cmd,check=True,cwd=ROOT)


def collect(split,models):
    runs={name:compare.completed(name,split) for name in models}
    base,rows=next(iter(runs.values()))
    for name,(r,scores) in runs.items():
        check(not r['blanks'],f"{name} has blank views")
        check(all(base[k]==r[k] for k in ('dataset_sha256','numpy','bpy','ids','protocol')),f"{name} different protocol")
        check(all(rows[i]['reference_sha256']==scores[i]['reference_sha256'] for i in scores),f"{name} reference mismatch")
    return runs


def picks(models,val):
    choices=[]
    for family in ['*']+sorted({m['family'] for m in models.values()}):
        for cap in read(CONTRACT)['caps']:
            eligible=[name for name,s in models.items() if (family=='*' or family==s['family']) and val[name][0]['bytes']<=cap]
            chosen=min(eligible,key=lambda n:(-val[n][0]['psnr'],val[n][0]['bytes'],n),default=None)
            choices.append(dict(family=family,cap_B=cap,model=chosen))
    return dict(plan=digest(PLAN),val_scores={n:val[n][0]['scores_sha256'] for n in val},choices=choices)


def lock(models):
    withheld('test')
    winner=picks(models,collect('val',models))
    if CHOSEN.exists():check(read(CHOSEN)==winner,'Validation choice changed')
    else:dump(CHOSEN,winner,new=True)
    compare.lock_test(list(models))


def verify_lock(models):
    check(LOCK.exists() and CHOSEN.exists(),"Run lock after complete validation before testing")
    check(set(read(LOCK)['models'])==set(models),'Wrong test membership')
    check(read(CHOSEN)==picks(models,collect('val',models)),'Selection changed')
    for name in models:ev.test_permission(name)


def report(models,include_test):
    val=collect('val',models)
    groups={'val':val}
    if include_test:
        verify_lock(models)
        groups['test']=collect('test',models)
    for split,runs in groups.items():
        merged=[row for _,rows in runs.values() for row in rows.values()]
        ev.store(ROOT/(split+'.csv'),ev.csv_text(ev.COLUMNS,merged))
    rows=[]
    for entry in picks(models,val)['choices']:
        name=entry['model']
        detail=dict(entry)
        if name:
            info=val[name][0]
            detail.update(bytes=info['bytes'],slack_B=entry['cap_B']-info['bytes'],sha256=info['sha256'])
            for key,runs in groups.items():
                for k in ('psnr','fg','p10','n'):detail[key+'_'+k]=runs[name][0][k]
        rows.append(detail)
    fields=['family','cap_B','model','bytes','slack_B','sha256']+[s+'_'+k for s in groups for k in ('psnr','fg','p10','n')]
    ev.store(ROOT/('frontier.csv' if include_test else 'frontier-val.csv'),ev.csv_text(fields,rows))
    print(ev.csv_text(fields,rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    preview=sub.add_parser('preview')
    preview.add_argument('name');preview.add_argument('--ids',required=True)
    triage=sub.add_parser('screen')
    triage.add_argument('entrants',type=Path);triage.add_argument('--ids',required=True)
    for op in ('check','freeze'):
        parser=sub.add_parser(op)
        parser.add_argument('entrants',type=Path)
        parser.add_argument('--strict',action='store_true',help='Require every family at every cap with distinct fields')
    sub.add_parser('verify')
    for stage in ('val','test'):sub.add_parser(stage).add_argument('names',nargs='*')
    sub.add_parser('lock')
    sub.add_parser('report').add_argument('--test',action='store_true')
    pair=sub.add_parser('pair')
    pair.add_argument('split',choices=['val','test']);pair.add_argument('a');pair.add_argument('b')
    a=p.parse_args()
    if a.action=='preview':
        check(not PLAN.exists(),"Development is closed")
        withheld('val');withheld('test')
        replay(a.name,'train',a.ids)
    elif a.action=='screen':screen(a.entrants,a.ids)
    elif a.action=='check':inspect_plan(a.entrants,a.strict)
    elif a.action=='freeze':freeze(a.entrants,a.strict)
    else:
        models=frozen()
        if a.action=='verify':print('Verified frozen files',*models)
        elif a.action=='lock':lock(models)
        elif a.action=='report':report(models,a.test)
        elif a.action=='pair':
            check(a.a in models and a.b in models and a.a!=a.b,'Bad comparison')
            if a.split=='test':verify_lock(models)
            compare.compare(a.a,a.b,a.split)
        else:
            if a.action=='val':
                check(not LOCK.exists(),"Validation is locked")
                withheld('test')
            else:verify_lock(models)
            check(set(a.names)<=set(models),'Unregistered model')
            for name in a.names or models:replay(name,a.action)


if __name__=='__main__':main()
