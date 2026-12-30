"""Lock the open-track list and its measurement code before uploading validation."""
import json,hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import run,evaluate as ev
def record():
    models=['CP30','AX','CHORD','MIX','DIFF','AD','FANO','ANG','CONT','BAND']
    code=[Path(__file__).with_name(s+'.py') for s in ('layers','measure','lock')]+[Path(s) for s in ('renderer.py','volume.cu','raster.cu','evaluate.py','run.py')]
    for k in models:run.validate_entry(k,dict(cap_B=30000,family={'AX':'axis','CP30':'legacy'}.get(k,k)))
    return dict(variants=models,protocol='Drums, 800x800 white Raw 8 samples, separate optical and raster comparisons',code={p.name:ev.digest(p) for p in code},fields={k:ev.digest(Path('models',k,'world.py')) for k in models})
if __name__=='__main__':
    lock=Path('open-plan.json')
    if not lock.exists():
        run.withheld('val');run.withheld('test')
        ev.dump(lock,dict(record(),frozen=ev.now()),new=True)
    obj=ev.read(lock);obj.pop('frozen')
    assert obj==record()
    print('VERIFIED',obj['variants'])
