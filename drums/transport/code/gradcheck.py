"""Descriptive statistics for already frozen validation predictions only."""
from pathlib import Path
import sys,csv,json,io,hashlib
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path.cwd()))
import evaluate as ev
p=Path('models/AD/world.py')
ad=ev.module_from_bytes('world',p,p.read_bytes())
cams,focal,refs,sigs,_=ev.dataset('val')
with open('validation-gradients.csv','w') as f:
 writer=csv.writer(f,lineterminator='\n')
 writer.writerow(['view','model','target_gradient_energy','prediction_gradient_energy','gradient_error','rgb_sse','mask_pixels','mask_sse'])
 for i,path in enumerate(refs):
    assert ev.digest(path)==sigs[i]
    rgba=np.asarray(Image.open(path),dtype=np.float64)/255
    ref=1+(rgba[:,:,:3]-1)*rgba[:,:,3:]
    mask=rgba[:,:,3]>.5
    gradient=lambda image:sum(np.sum(np.diff(image,axis=j)**2) for j in (0,1))
    target=gradient(ref)
    for name in ['CP30','AX','AD']:
        if name=='AD':
            pixels=np.rint(255*ad.expose(ax)).astype('uint8')
        else:
            pixels=np.asarray(Image.open(Path('results',name,'val/preview',f'{i}.png')).convert('RGB'))
            if name=='AX':ax=pixels.astype('f')/255
        scores=ev.read(Path('open/val/cycles',name,f'{i}.json'))
        out=io.BytesIO()
        Image.fromarray(pixels).save(out,format='PNG',compress_level=1)
        assert hashlib.sha256(out.getvalue()).hexdigest()==scores['pred_sha256']
        pred=pixels.astype(np.float64)/255
        err=pred-ref
        sse=(err*err).sum()
        assert abs(sse/err.size-scores['mse'])<1e-10
        writer.writerow([i,name,target,gradient(pred),gradient(err),sse,mask.sum(),(err[mask]**2).sum()])
    if i%10==0:print('verified gradient',i);f.flush()
print('DONE gradients')
