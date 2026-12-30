#define W 800
#define P 640000
__device__ float clamp(float x,float a=0.f,float b=1.f){return fmaxf(a,fminf(x,b));}
__device__ float dot3(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ float3 mul(float3 a,float b){return make_float3(a.x*b,a.y*b,a.z*b);}
__device__ float3 plus(float3 a,float3 b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ float3 minus3(float3 a,float3 b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ float3 get3(float4 a){return make_float3(a.x,a.y,a.z);}
__device__ float3 original(uchar4 q){return make_float3(q.x*(1.f/255),q.y*(1.f/255),q.z*(1.f/255));}
__device__ float3 camera(const float* a){return make_float3(a[3],a[7],a[11]);}
__device__ float3 ray(const float* a,float x,float y,float f){
 x=(x-400)/f;y=(400-y)/f;
 float3 d=make_float3(a[0]*x+a[1]*y-a[2],a[4]*x+a[5]*y-a[6],a[8]*x+a[9]*y-a[10]);
 return mul(d,rsqrtf(dot3(d,d)));
}
__device__ int pix(const float* a,float3 p,float f){
 float3 r=minus3(p,camera(a));
 float h=-r.x*a[2]-r.y*a[6]-r.z*a[10];
 if(h<0.05f)return -1;
 int x=__float2int_rd(400+f*(r.x*a[0]+r.y*a[4]+r.z*a[8])/h);
 int y=__float2int_rd(400-f*(r.x*a[1]+r.y*a[5]+r.z*a[9])/h);
 return x>=0&&y>=0&&x<800&&y<800?y*800+x:-1;
}
__device__ int id(int x,int y,int z,int n){return (x*n+y)*n+z;}
__device__ int xyzid(float3 p,int n){return id(__float2int_rd(p.x),__float2int_rd(p.y),__float2int_rd(p.z),n);}
__device__ float3 pos(int i,int n){
 float r=.5f-n*.5f;
 return make_float3(i/(n*n)+r,(i/n)%n+r,i%n+r);
}
__device__ float3 offset(float3 p,float r){
 return make_float3(p.x+r,p.y+r,p.z+r);
}
extern "C" __global__ void carve(const uchar4* images,const float* A,int m,float f,float s,int n,int* idx,int tolerance){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n*n*n)return;
 float3 p=mul(pos(i,n),s);int zeros=0;
 for(int j=0;j<m;j++){
   int k=pix(A+12*j,p,f);
   if(k<0||images[P*j+k].w<20)zeros++;
   if(zeros>tolerance){idx[i]=-1;return;}
 }
 idx[i]=0;
}
extern "C" __global__ void init(const uchar4* images,const float* A,int m,float f,float s,int n,int* inds,int count,float4* values,int n0,int* prev,float4* old,float initA){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
 float3 p=mul(pos(inds[i],n),s);
 float3 c=make_float3(0,0,0);float tot=0;
 if(n0>0){
   float3 q=offset(mul(p,1.f/(n*s/n0)),.5f*n0-.5f);
   int x=floorf(q.x),y=floorf(q.y),z=floorf(q.z);
   float alpha=0;
   for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int d=0;d<2;d++){
      int j=prev[id(x+a,y+b,z+d,n0)];if(j<0)continue;
      float t=(1-fabsf(q.x-x-a))*(1-fabsf(q.y-y-b))*(1-fabsf(q.z-z-d));
      float4 val=old[j];alpha+=t*val.w;
      t*=val.w+.001f; c=plus(c,mul(get3(val),t));tot+=t;
   }
   if(tot>.00002f){c=mul(c,1/tot);values[i]=make_float4(c.x,c.y,c.z,clamp(alpha*n0/n+.001f,.0001f,.95f));return;}
 }
 c=make_float3(0,0,0);tot=0;
 for(int j=0;j<m;j++){
   int k=pix(A+12*j,p,f);if(k<0)continue;
   uchar4 q=images[P*j+k]; if(q.w<70)continue;
   float3 r=minus3(p,camera(A+12*j));float t=1.f/dot3(r,r);t=t*t*t*t;
   c=plus(c,mul(original(q),t));tot+=t;
 }
 c=mul(c,1/fmaxf(tot,1e-15));
 values[i]=make_float4(c.x,c.y,c.z,initA);
}
__device__ float2 box(float3 o,float3 d,int n){
 float3 a=make_float3(-o.x/d.x,-o.y/d.y,-o.z/d.z);
 float3 b=make_float3((n-o.x)/d.x,(n-o.y)/d.y,(n-o.z)/d.z);
 return make_float2(fmaxf(fmaxf(fminf(a.x,b.x),fminf(a.y,b.y)),fminf(a.z,b.z)),fminf(fminf(fmaxf(a.x,b.x),fmaxf(a.y,b.y)),fmaxf(a.z,b.z)));
}
extern "C" __global__ void integrate(const uchar4* img,const float* A,int m,float f,int n,float s,int* ind,float4* vals,const int* rays,const float4* jitter,int nr,float4* grad,float* loss,float alphaLoss,float prior,float step){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nr)return;
 int r=rays[i],j=r/P,k=r%P;const float* a=A+12*j;
 float4 noise=jitter[i]; float3 o=offset(mul(camera(a),1/s),.5f*n);
 float3 d=ray(a,k%800+.5f+noise.x,k/800+.5f+noise.y,f);float2 b=box(o,d,n);
 uchar4 tg=img[r];float3 target=offset(mul(original(tg),tg.w*(1.f/255)),1-tg.w*(1.f/255));
 float3 c=make_float3(0,0,0);
 float tr=1;float start=b.x+noise.z*step+.0001f;float end=b.y-.0001f;
 for(float u=start;u<end&&tr>.0002f;u+=step){
   int a=xyzid(plus(o,mul(d,u)),n);
   if((unsigned)a>=(unsigned)(n*n*n)) continue;
   int v=ind[a];if(v<0)continue;float4 q=vals[v];
   c=plus(c,mul(get3(q),tr*q.w));tr*=1-q.w;
 }
 c=offset(c,tr);float3 err=minus3(c,target);float ea=1-tr-tg.w*(1.f/255);
 loss[i]=dot3(err,err)/3;float3 rem=c;float t=1;
 for(float u=start;u<end&&t>.0002f;u+=step){
   int a=xyzid(plus(o,mul(d,u)),n);if((unsigned)a>=(unsigned)(n*n*n))continue;
   int v=ind[a];if(v<0)continue;float4 q=vals[v];float3 col=get3(q);
   float w=t*q.w;rem=minus3(rem,mul(col,w));
   float3 dc=minus3(col,target);float ga=dot3(err,minus3(mul(col,t),mul(rem,1/(1-q.w))))+alphaLoss*ea*tr/(1-q.w)+prior*dot3(dc,dc)*t;
   float3 g=mul(plus(err,mul(dc,prior*2)),w);
   t*=1-q.w;
   if(fabsf(ga)<.000001f&&w<1.e-5f)continue;
   atomicAdd(&grad[v].x,g.x);atomicAdd(&grad[v].y,g.y);atomicAdd(&grad[v].z,g.z);atomicAdd(&grad[v].w,ga);
 }
}
__device__ float adam(float value,float g,float* m,float* v,float lr){
 *m=.85f*(*m)+.15f*g;*v=.985f*(*v)+.015f*g*g;
 return value-lr*(*m)*rsqrtf(*v+1.e-9f);
}
extern "C" __global__ void update(float4* p,float4* grad,float4* m,float4* v,int count,float rate,float alphaRate,float reg,float bin,float decay){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
 float4 q=p[i],g=grad[i];
 float a=adam(q.w,g.w+reg+bin*(.5f-q.w),&m[i].w,&v[i].w,alphaRate);
 p[i]=make_float4(clamp(adam(q.x,g.x,&m[i].x,&v[i].x,rate)),clamp(adam(q.y,g.y,&m[i].y,&v[i].y,rate)),clamp(adam(q.z,g.z,&m[i].z,&v[i].z,rate)),clamp(a-decay,0,.998f));
 grad[i]=make_float4(0,0,0,0);
}
