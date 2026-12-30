import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from io import BytesIO
def compare(m):
    p=next(Path('results',m).glob('preview-train-*/summary.json'))
    stat=json.loads(p.read_text())
    scores=[]
    for idx in [0,13,26,39,52,65,78,91]:
        image=Image.open('data/train/train/r_%d.png'%idx)
        mask=image.getchannel('A')
        truth=np.asarray(image,dtype='f')/255
        rgb=1+(truth[:,:,:3]-1)*truth[:,:,3:]
        pred=np.asarray(Image.open(p.parent/'preview'/f'{idx}.png').convert('RGB'),dtype='f')/255
        err=((pred-rgb)**2).mean(-1)
        contour=(np.asarray(mask.filter(ImageFilter.MaxFilter(7)))>127) & (np.asarray(mask.filter(ImageFilter.MinFilter(7)))<=127)
        fg=truth[:,:,3]>.5
        scores.append([err[contour].mean(),err[fg&~contour].mean(),err[~fg&~contour].mean(),err[contour].sum()/err.sum()])
    return [m,stat['bytes'],stat['psnr'],*np.mean(scores,0).tolist()]
table=[]
for m in sorted(Path('results').glob('*')):
    if m.is_dir() and next(m.glob('preview-train-*/summary.json'),None):
        table.append(compare(m.name))
out={'columns':['program','B','psnr','contour_mse','foreground_interior_mse','background_mse','error_fraction_contour'],'rows':table}
print(*table,sep='\n')
Path('train_probes.json').write_text(json.dumps(out,indent=2))
