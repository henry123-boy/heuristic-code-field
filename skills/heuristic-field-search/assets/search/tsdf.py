from dataset import *
import sys,time
import cupy as cp
def kernel(fn,n,*args):
    fn(((n+255)//256,),(256,),args)
model=cp.RawModule(code=Path(__file__).with_name('volume.cu').read_text()+Path(__file__).with_name('tsdf.cu').read_text(),options=('--use_fast_math',))
depths,fuse=[model.get_function(k)for k in ['depths','fuse']]
def tsdf(m,nm,train,target=.52,trunc=2.5,prior=.05,fat=.1):
    print(m,nm,train,target,trunc,prior,fat,time.ctime(),flush=True)
    _,px,A,f=read(train)
    img=cp.asarray(px)
    A=cp.asarray(A[:,:3].copy(),cp.float32)
    data=np.load('fit/'+m+'.npz')
    I,F=np.int32,np.float32
    n=int(data['n']);s=3/n;ids=cp.asarray(data['ids'])
    d=cp.zeros(n**3,cp.float32);p=data['p'];d[ids]=cp.asarray(p[:,3])
    z=cp.empty((640000*len(A),2),cp.float32)
    kernel(depths,len(z),A,F(f),I(n),F(s),d,img,I(len(z)),z,F(target))
    print('mean depth weight',float(z[:,1].mean()),time.ctime(),flush=True)
    values=cp.empty(len(ids),cp.float32)
    kernel(fuse,len(ids),A,F(f),I(len(A)),I(n),F(s),ids,I(len(ids)),z,values,F(trunc),F(prior),F(fat))
    print('occ',float(cp.mean(values>.5)),time.ctime(),flush=True)
    np.savez('fit/'+nm+'.npz',ids=data['ids'],n=n,p=p,solid=cp.asnumpy(values))
if __name__=='__main__':
    m,nm,train,*args=sys.argv[1:]
    assert train in ('dev','train')
    tsdf(m,nm,train,*map(float,args))
