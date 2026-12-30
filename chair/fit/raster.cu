typedef unsigned long long int Hit;
__device__ float3 projected(const float* a,float3 p,float f){
 float3 r=minus3(p,camera(a));
 float z=-r.x*a[2]-r.y*a[6]-r.z*a[10];
 return make_float3(400+f*(r.x*a[0]+r.y*a[4]+r.z*a[8])/z,400-f*(r.x*a[1]+r.y*a[5]+r.z*a[9])/z,z);
}
__device__ float3 bary(float3 a,float3 b,float3 c,float x,float y){
 float3 u=minus3(b,a),v=minus3(c,a);x-=a.x;y-=a.y;
 float r=1/(u.x*v.y-u.y*v.x);
 float beta=(x*v.y-y*v.x)*r,gamma=(y*u.x-x*u.y)*r;
 return make_float3(1-beta-gamma,beta,gamma);
}
extern "C" __global__ void raster(const float* A, float f,const int3* faces,const float3* V,int nf,Hit* hits,float dx,float dy){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nf)return;
 int3 F=faces[i];float3 a=projected(A,V[F.x],f),b=projected(A,V[F.y],f),c=projected(A,V[F.z],f);
 int x0=max(0,(int)ceilf(fminf(a.x,fminf(b.x,c.x))-dx)),x1=min(799,(int)floorf(fmaxf(a.x,fmaxf(b.x,c.x))-dx));
 int y0=max(0,(int)ceilf(fminf(a.y,fminf(b.y,c.y))-dy)),y1=min(799,(int)floorf(fmaxf(a.y,fmaxf(b.y,c.y))-dy));
 for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
    float3 w=bary(a,b,c,x+dx,y+dy);
    if(w.x>=-0.00001f&&w.y>=-0.00001f&&w.z>=-0.00001f){
       float z=a.z*w.x+b.z*w.y+c.z*w.z;
       atomicMin(&hits[y*800+x],(((Hit)__float_as_uint(z))<<32)|i);
    }
 }
}
__device__ void hist(float4* v,float3 d,float w){
 atomicAdd(&v->x,w*d.x);atomicAdd(&v->y,w*d.y);atomicAdd(&v->z,w*d.z);atomicAdd(&v->w,w);
}
extern "C" __global__ void bake(const float* A,float f,const int3* faces,const float3* V,const Hit* hits,const uchar4* img,const float3* C,float4* grad,float robust,int* visible,float dx,float dy){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=P)return;
 int k=(int)hits[i];if(k<0)return;visible[k]=1;
 int3 F=faces[k];float3 a=projected(A,V[F.x],f),b=projected(A,V[F.y],f),c=projected(A,V[F.z],f);
 float3 w=bary(a,b,c,i%800+dx,i/800+dy);
 float3 pred=plus(plus(mul(C[F.x],w.x),mul(C[F.y],w.y)),mul(C[F.z],w.z));
 uchar4 q=img[i];float3 d=minus3(original(q),pred);
 float t=q.w*(1.f/255);t*=t;
 if(robust>0)t*=rsqrtf(1.f+dot3(d,d)*robust);
 hist(&grad[F.x],d,t*w.x);hist(&grad[F.y],d,t*w.y);hist(&grad[F.z],d,t*w.z);
}
