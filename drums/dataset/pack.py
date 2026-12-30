from pathlib import Path
import io, zipfile, struct, zlib, hashlib, json, math, sys
H=lambda b:hashlib.sha256(b).hexdigest()
meta={x['path']:x for x in json.loads(Path('mirror.json').read_text())}
def source(tag,start,last,prefix):
    data=b''.join((Path('parts')/str(i)).read_bytes() for i in range(start,last,4*1024**2))
    assert len(data)==last-start
    with zipfile.ZipFile(tag+'.tail')as z:
        off=zipfile._EndRecData(z.fp)[6]-z.start_dir-start
        def read(name):
            item=z.getinfo(prefix+name)
            i=item.header_offset+off
            assert i>=0 and data[i:i+4]==b'PK\x03\x04' and item.compress_type==8, (name,i)
            n,m=struct.unpack_from('<HH',data,i+26)
            assert data[i+30:i+30+n].decode()==prefix+name
            j=i+30+n+m
            v=zlib.decompress(data[j:j+item.compress_size],-15)
            assert zlib.crc32(v)==item.CRC and len(v)==item.file_size
            spec=meta['drums/'+name]
            assert len(v)==spec['size']
            if 'lfs'in spec:assert H(v)==spec['lfs']['oid'],name
            else:assert hashlib.sha1(b'blob %d\0'%len(v)+v).hexdigest()==spec['oid']
            return v
    return read
def build(split,read,read_cams):
    fn='transforms_'+split+'.json';cams=read_cams(fn)
    doc=json.loads(cams); poses=set(); hashes={}
    n=dict(train=100,val=100,test=200)[split]
    assert len(doc['frames'])==n and 0<doc['camera_angle_x']<math.pi
    target=Path(split+'.zip')
    with zipfile.ZipFile(split+'.tmp','w',compression=zipfile.ZIP_STORED)as z:
        def put(name,buf):z.writestr(zipfile.ZipInfo(name),buf)
        put(fn,cams)
        for i,r in enumerate(doc['frames']):
            assert r['file_path']==f'./{split}/r_{i}'
            M=r['transform_matrix']
            assert len(M)==4 and all(len(row)==4 and all(map(math.isfinite,row)) for row in M)
            assert M[-1]==[0,0,0,1]
            for l in range(3):
                for k in range(3):
                    assert abs(sum(M[a][l]*M[a][k]for a in range(3))-(k==l))<1e-4
            det=sum(M[0][k]*(M[1][(k+1)%3]*M[2][(k+2)%3]-M[1][(k+2)%3]*M[2][(k+1)%3])for k in range(3))
            assert abs(det-1)<1e-4
            poses.add(tuple(round(x,6) for row in M for x in row))
            name=f'{split}/r_{i}.png';img=read(name)
            assert img[:8]==b'\x89PNG\r\n\x1a\n' and img[12:16]==b'IHDR'
            assert struct.unpack_from('>IIBB',img,16)==(800,800,8,6)
            pos=8
            while pos<len(img):
                length,kind=struct.unpack_from('>I4s',img,pos)
                stop=pos+8+length
                assert zlib.crc32(img[pos+4:stop])==struct.unpack_from('>I',img,stop)[0]
                pos=stop+4
            assert pos==len(img) and kind==b'IEND'
            hashes[name]=H(img)
            put(name,img)
    with zipfile.ZipFile(split+'.tmp')as z:assert z.testzip()is None and len(z.namelist())==n+1
    Path(split+'.tmp').replace(target)
    info=dict(split=split,n=n,fov=doc['camera_angle_x'],unique_poses_round6=len(poses),unique_png_sha256=len(set(hashes.values())),archive_sha256=H(target.read_bytes()),archive_bytes=target.stat().st_size,cameras_sha256=H(cams))
    print(info,flush=True)
    Path(split+'.manifest.json').write_text(json.dumps(dict(**info,png_sha256=hashes),indent=2)+'\n')
    return poses,set(hashes.values())
if __name__=='__main__':
    def src(i,j):return source('XayahHina',i,j,'drums/')
    read=src(207988040,244282186)
    for split in sys.argv[1:]:
        build(split,read if split=='train' else src(*{'val':(244282186,280582938),'test':(129408243,207913869)}[split]),read)
