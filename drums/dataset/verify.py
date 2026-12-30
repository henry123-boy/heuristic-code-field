"""Verify the Drums split packages from their bytes; never read pixel values."""
import itertools, json, math, hashlib, struct, zipfile
from pathlib import Path
digest=lambda data:hashlib.sha256(data).hexdigest()
db={}; splits={}; manifest={}
mirror={x['path'].removeprefix('drums/'):x for x in json.loads(Path('mirror.json').read_text())}
for name,n in [('train',100),('val',100),('test',200)]:
    t=Path(name+'.zip');summary=json.loads(Path(name+'.manifest.json').read_text())
    assert digest(t.read_bytes())==summary['archive_sha256']
    poses=set();ids=set();files=set()
    with zipfile.ZipFile(t)as z:
        tf='transforms_'+name+'.json';cam=z.read(tf);tag=json.loads(cam)
        assert len(tag['frames'])==n and len(z.infolist())==n+1
        assert hashlib.sha1(b'blob %d\0'%len(cam)+cam).hexdigest()==mirror[tf]['oid']
        assert digest(cam)==summary['cameras_sha256']
        for i,r in enumerate(tag['frames']):
            assert r['file_path']==f'./{name}/r_{i}'
            filename=r['file_path'][2:]+'.png'
            img=z.read(filename)
            assert struct.unpack_from('>IIBB',img,16)==(800,800,8,6)
            hexd=digest(img); files.add(hexd);ids.add(filename)
            assert hexd==summary['png_sha256'][filename]==mirror[filename]['lfs']['oid']
            poses.add(tuple(round(x,6)for row in r['transform_matrix']for x in row))
        assert len(poses)==len(files)==len(ids)==n
        assert set(z.namelist())==ids|{tf}
    splits[name]=(poses,files)
    manifest[name]={k:v for k,v in summary.items()if k!='png_sha256'}
for (i,(poses,files)),(j,(p,f))in itertools.combinations(splits.items(),2):
    db[i+'-'+j]=dict(overlap_poses_round6=len(poses&p),overlap_png_sha256=len(files&f))
print(db); assert all(not any(x.values())for x in db.values())
evidence=dict(source='https://huggingface.co/datasets/XayahHina/nerf_synthetic/resolve/b7e3565dc1c788adb81624aff73b4a989e88b1f1/nerf_synthetic.zip',mirror='https://huggingface.co/api/datasets/pablovela5620/nerf-synthetic-mirror/tree/23e7eaa65ff836405329c7b6b4a34afaeb3a70e2/drums?recursive=true',scene='drums',width=800,height=800,channels='RGBA',bits=8,splits=manifest,cross_split=db)
Path('manifest.json').write_text(json.dumps(evidence,indent=2)+'\n')
Path('SHA256SUMS').write_text(''.join(f"{v['archive_sha256']}  {k}.zip\n" for k,v in manifest.items()))
print(Path('SHA256SUMS').read_text())
