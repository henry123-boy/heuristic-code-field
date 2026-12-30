from dataset import *
import time,sys,os
import cupy as cp
F,I=np.float32,np.int32
def launch(kernel,n,*args):
    kernel(((n+255)//256,),(256,),args)
mod=cp.RawModule(code=Path(__file__).with_name('volume.cu').read_text(),options=('--use_fast_math',))
carve,init,integrate,update=[mod.get_function(k)for k in ['carve','init','integrate','update']]
def level(n,steps,batch,old,stage,save):
    s=3/n
    print('level',n,steps,time.ctime(),flush=True)
    ind=cp.empty(n**3,cp.int32)
    launch(carve,n**3,img,A,m,f,F(s),I(n),ind,I(0 if n<250 else 1))
    ids=cp.flatnonzero(ind>=0).astype(cp.int32)
    j=len(ids)
    ind[ids]=cp.arange(j,dtype=cp.int32)
    p=cp.empty((j,4),cp.float32)
    if old is None:prev=(I(0),ind,p)
    else:prev=old
    launch(init,j,img,A,m,f,F(s),I(n),ids,I(j),p,*prev,F(.055))
    cp.cuda.Stream.null.synchronize()
    print('active',j,'mem',cp.get_default_memory_pool().total_bytes()/1e6,flush=True)
    if save:
        np.savez(f'fit/{tag}_{n}_start.npz',ids=cp.asnumpy(ids),p=cp.asnumpy(p),n=n)
    grad=cp.zeros_like(p);mom=cp.zeros_like(p);v=cp.zeros_like(p)
    loss=cp.empty(batch,cp.float32)
    for t in range(steps):
        # tiles of nearby rays improve locality
        tile=4
        starts=cp.random.randint(0,len(img)*640000,size=batch//tile**2,dtype=cp.int32)
        rays=((starts//3200)*3200+((starts%800)//4)*4)[:,None]+tiles[None,:]
        noise=cp.random.random((batch,4),dtype=cp.float32)
        noise[:,:2]-=.5;noise[:,:2]*=.85
        u=t/steps
        launch(integrate,batch,img,A,m,f,I(n),F(s),ind,p,rays,noise,I(batch),grad,loss,F(.32),F(.023*(1-u)+.004),F(1))
        lr=.25+.75*.5*(1+math.cos(math.pi*u))
        launch(update,j,p,grad,mom,v,I(j),F(.025*lr),F(.012*lr),F(.0),F(.0),F(.00012*lr))
        if t%100==0 or t+1==steps:
            print('step',n,t,float(loss.mean()),'coverage',float(p[:,3].mean()),'time',round(time.time()-start,2),'mem',round(cp.get_default_memory_pool().total_bytes()/1e6),flush=True)
    np.savez(f'fit/{tag}_{n}.npz',ids=cp.asnumpy(ids),p=cp.asnumpy(p),n=n)
    return (I(n),ind,p)
if __name__=='__main__':
    tag,mode,*levels=sys.argv[1:]
    assert mode in ('dev','train')
    start=time.time()
    np.random.seed(711);cp.random.seed(711)
    Path('fit').mkdir(exist_ok=True)
    ids,pixels,T,f0=read(mode)
    print(mode,ids,'focal',f0,flush=True)
    img=cp.asarray(pixels);A=cp.asarray(T[:,:3].copy(),cp.float32);f=F(f0);m=I(len(T))
    tiles=cp.asarray(np.array([i*800+j for i in range(4)for j in range(4)],np.int32))
    state=None
    for st,lev in enumerate(levels):
        n,steps=map(int,lev.split(','))
        state=level(n,steps,32768,state,st,st==0)
        cp.get_default_memory_pool().free_all_blocks()
    print('done',tag,time.ctime(),flush=True)
