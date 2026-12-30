"""Generic 8-sample triangle layer buffer. Math specific to the scene lives in world.py.
Invoke from a study containing the public volume.cu, raster.cu and renderer.py.
"""
from pathlib import Path
import numpy as np
import cupy as cp
import time

# The renderer supplies three sorted fragment hits. The surface is not assumed
# watertight. First-to-second depth is a chord proxy, with no normal test.
READ=r"""
__device__ float3 shade(Hit key,const float* A,float f,const int3* faces,const float3* V,const float3* C,float x,float y){
 if((int)key<0)return make_float3(1.f,1.f,1.f);
 int3 F=faces[(int)key];
 float3 a=projected(A,V[F.x],f),b=projected(A,V[F.y],f),c=projected(A,V[F.z],f);
 float3 w=bary(a,b,c,x,y);
 w.x/=a.z;w.y/=b.z;w.z/=c.z;
 w=mul(w,1.f/(w.x+w.y+w.z));
 return plus(plus(mul(C[F.x],w.x),mul(C[F.y],w.y)),mul(C[F.z],w.z));
}
extern "C" __global__ void read_hits(const float* A,float f,const int3* faces,const float3* V,const Hit* hits,const float3* C,float3* a,float3* b,float* t,float dx,float dy){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=P)return;
 float x=i%800+dx,y=i/800+dy;
 a[i]=shade(hits[i],A,f,faces,V,C,x,y);
 b[i]=shade(hits[i+2*P],A,f,faces,V,C,x,y);
 float z=__uint_as_float(hits[i]>>32),zn=__uint_as_float(hits[i+P]>>32);
 t[i]=(int)hits[i+P]>=0?fmaxf(0.f,zn-z)*f/z:10000.f;
}
"""

def surface(w):
    s=(Path('renderer.py')).read_text()
    env={'np':np}
    exec('def net('+s.split('def net(',1)[1].split('def unpack_scene',1)[0],env)
    v,f=env['net'](w.grid())
    _,C,D=w.values(v)
    return w.pos(v),f,C,D

def engine(w):
    v,f,C,D=surface(w)
    print('mesh',len(v),len(f),flush=True)
    verts=cp.asarray(np.ascontiguousarray(v,dtype='f'))
    faces=cp.asarray(np.ascontiguousarray(f,dtype='i'))
    vector=Path('volume.cu').read_text().split('extern "C"')[0]
    raster=Path('raster.cu').read_text().split('__device__ void hist')[0]
    raster=raster.replace('a.z*w.x+b.z*w.y+c.z*w.z','1.f/(w.x/a.z+w.y/b.z+w.z/c.z)')
    key='atomicMin(&hits[y*800+x],(((Hit)__float_as_uint(z))<<32)|i);'
    assert raster.count(key)==1
    raster=raster.replace(key,"""Hit key=(((Hit)__float_as_uint(z))<<32)|i;
       for(int j=0;j<3;j++){ Hit old=atomicMin(&hits[y*800+x+j*P],key);
           if(old==0xffffffffffffffffULL)break;
           if(old>key)key=old;
       }""")
    m=cp.RawModule(code=vector+raster+READ)
    push,fetch=m.get_function('raster'),m.get_function('read_hits')
    hits=cp.empty((3,640000),'u8')
    A=cp.empty((8,800,800,3),'f')
    B=cp.empty_like(A)
    T=cp.empty((8,800,800,1),'f')
    def render(cam,focal):
        camera=cp.asarray(np.ascontiguousarray(cam[:3],dtype='f'))
        t=cam[:3,3].astype('d')
        color=cp.asarray(np.ascontiguousarray(w.color(C,D,-t/np.linalg.norm(t)),dtype='f'))
        params=(camera,np.float32(focal),faces,verts)
        for j in range(8):
            offset=(np.float32((j+.5)/8),np.float32(((3*j+1)%8+.5)/8))
            hits.fill(np.uint64(0xffffffffffffffff))
            push(((len(f)+255)//256,),(256,),params+(np.int32(len(f)),hits,*offset))
            fetch((2500,),(256,),params+(hits,color,A[j],B[j],T[j],*offset))
        return A,B,T
    return render
