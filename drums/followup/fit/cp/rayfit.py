from traincp import *
import json,sys
def observations():
    _,image,T,f=read('train')
    img=t.as_tensor(image,device='cuda')
    poses=vec(T[:,:3].copy())
    # Balanced rays, edge band based only on the training images.
    fg=(img[:,:,:,3]>12).reshape(-1)
    edge=t.zeros_like(fg).reshape(100,800,800)
    for j in range(0,100,10):
        rgba=img[j:j+10].float()/255
        rgb=1+(rgba[...,:3]-1)*rgba[...,3:]
        g=rgb.mean(-1)
        slope=(g-t.roll(g,2,2)).abs()+(g-t.roll(g,2,1)).abs()
        edge[j:j+10]=F.max_pool2d((slope>.13).float(),5,1,2)>0
    return img.reshape(-1,4),poses,float(f),t.where(fg)[0],t.where(edge.reshape(-1))[0]

def train(k,key,name,it,rate,lr,seed,mode='fit',custom=None,held=False):
    t.manual_seed(seed)
    m=CP(k,'fit/'+key+'.npz')
    img,poses,f,mass,edges=observations()
    B=1024;K=384
    lin=t.arange(K,device='cuda')[None]
    dt=3.14/K
    logit=.48
    s=t.ones((),device='cuda')
    print('train',k,key,name,'counts',len(mass),len(edges),'n',it,'seed',seed,'rate',rate,'lr',lr,flush=True)
    # Optional fixed partition for post-quantization refinement.
    if held:
        from rate import merge
        merge(m,held)
    count=[t.zeros_like(v) for v in m.vars[:3]]
    def step(frac,sharp):
        a,b,c,h=m.expand(frac,.32,custom)
        ix=t.cat([ids(64000000,B//4),mass[ids(len(mass),B//2)],edges[ids(len(edges),B//4)]])
        cam=poses.index_select(0,ix//640000)
        j=ix%640000
        u=(j%800-399.5)/f;v=(399.5-j//800)/f
        d=cam[:,:,0]*u[:,None]+cam[:,:,1]*v[:,None]-cam[:,:,2]
        direction=F.normalize(cam[:,:,3],dim=1)
        rgba=img.index_select(0,ix).float()/255
        gt=1+(rgba[:,:3]-1)*rgba[:,3:]
        field=((a*h[:,0])@(b[:,None]*c).reshape(-1,m.r).T).reshape(m.shape)
        ts=2.45+(lin+rand(B,1))*dt
        xyz=((cam[:,:,3]-m.center)[:,None]+d[:,None]*ts[...,None])*m.scale
        val=F.grid_sample(field.permute(2,1,0)[None,None],xyz[None,None],align_corners=True)[0,0,0]
        cum=((val-logit)*sharp).sigmoid().cummax(1).values
        weights=cum-F.pad(cum[:,:-1],(1,0))
        mx,idx=weights.detach().topk(4,1)
        curr=val.gather(1,idx)
        prev=val.gather(1,(idx-1).clamp_min(0))
        cut=logit+t.logit((cum.gather(1,idx)-.5*mx).detach().clamp(.001,.999))/sharp
        stepback=((curr-cut)/(curr-prev).clamp_min(.035)).clamp(0.,1.)
        stepback=stepback.detach()*.5+stepback*.5
        loc=xyz.gather(1,idx[...,None].expand(-1,-1,3))-stepback[...,None]*(d*m.scale)[:,None,:]*dt
        colors=m.predict((loc.reshape(-1,3)+1)*m.half,(a,b,c,h)).reshape(B,4,7)
        q=colors[:,:,1:]/colors[:,:,:1].clamp_min(1806/8208)
        rgb=(.5+q[:,:,:3]-(q[:,:,3:]*direction[:,None]).sum(-1,True)).clamp(-.035,1.035)
        alpha=cum[:,-1:]
        W=weights.gather(1,idx)
        W=W*(alpha/W.sum(1,keepdim=True).clamp_min(1.e-5))
        pred=1+((rgb-1)*W[:,:,None]).sum(1)
        col=(pred-gt).square().mean()
        mask=(alpha-rgba[:,3:]).square().mean()
        loss=col+.11*mask
        return loss,col,mask,(pred[:B//4]-gt[:B//4]).square().mean()
    for j,v in enumerate(m.vars[:3]):
        def record(g,buf=count[j]):
            buf.lerp_(g.detach().square(),.009)
        v.register_hook(record)
    solve(m,step,it,lr,rate,mode,1000)
    if held:
        from rate import finalize
        finalize(m)
    m.save(name)
    np.savez('fit/'+name+'_s.npz',**dict(zip('xyz',[v.sqrt().cpu().numpy()for v in count])))
if __name__=='__main__':
    for option in sys.argv[1:]:
        k=int(option)
        train(k,'init'+option,'geom'+option,11000,{5:.00074,10:.00032,30:.000105}[k],.009,713)
