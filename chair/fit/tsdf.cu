__device__ float trili(const float* d,float3 x,int n){
 x=offset(x,-.5f);int a=(int)floorf(x.x),b=(int)floorf(x.y),c=(int)floorf(x.z);
 if(a<0||a>=n-1||b<0||b>=n-1||c<0||c>=n-1)return 0;
 float tx=x.x-a,ty=x.y-b,tz=x.z-c;
 int L=id(a,b,c,n);float out=0;
 for(int u=0;u<2;u++)for(int v=0;v<2;v++){
   int i=L+u*n*n+v*n;
   out+=(u?tx:1-tx)*(v?ty:1-ty)*((1-tz)*d[i]+tz*d[i+1]);
 }
 return out;
}
extern "C" __global__ void depths(const float* A,float f,int n,float s,const float* d,const uchar4* img,int count,float2* z,float target){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
 z[i]=make_float2(-1,0);
 if(img[i].w<10)return;
 int j=i/P,k=i%P;const float* a=A+12*j;
 float3 o=offset(mul(camera(a),1/s),.5f*n),D=ray(a,k%800+.5f,k/800+.5f,f);
 float2 range=box(o,D,n);
 float t=1,best=0,peak=0,weighted=0,med=-1,tot=0;
 for(float u=range.x+.25f;u<range.y&&t>.005f;u+=.5f){
    float a=trili(d,plus(o,mul(D,u)),n);
    float w=t*(1-sqrtf(1-a));
    if(w>best)best=w,peak=u;
    weighted+=u*w;tot+=w;
    if(med<0&&tot>=target)med=u+.25f-(tot-target)*.5f/w;
    t-=w;
 }
 if(tot<.25f)return;
 if(med<0)med=weighted/tot;
 z[i]=make_float2(med,tot*clamp(best*12,.2f,1.f));
}
extern "C" __global__ void fuse(const float* A,float f,int m,int n,float s,const int* ids,int count,const float2* z,float* out,float trunc,float weight,float fat){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
 float3 p=mul(pos(ids[i],n),s);float score=0,tot=0;int hits=0;
 for(int j=0;j<m;j++){
   const float* a=A+12*j;int k=pix(a,p,f);if(k<0)continue;
   float2 d=z[P*j+k];if(d.x<0)continue;
   float3 r=minus3(p,camera(a));
   float delta=(sqrtf(dot3(r,r))/s-d.x+fat)/trunc;
   float w=d.y*(delta<=0?1:1/(1+delta*delta));
   score+=w*(clamp(.5f+delta*.5f)-.5f);
   tot+=w;
   hits+=delta>=-1;
 }
 out[i]=.5f+(score+weight*.5f)/(tot+weight+.00001f);
}
