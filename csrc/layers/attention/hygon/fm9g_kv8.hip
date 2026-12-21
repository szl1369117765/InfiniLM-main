// FM9G TP8 long-decode experiment. The original allocation and slot indices
// stay unchanged. Each slot stores eight INT8 heads and the K/V FP32 scales.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
namespace {
using U=uint16_t;
using Vec=U __attribute__((ext_vector_type(8)));
__device__ __forceinline__ float cvt(U a){return __uint_as_float(unsigned(a)<<16);}
__device__ __forceinline__ U tobf(float a){unsigned t=__float_as_uint(a);return U((t+0x7fff+((t>>16)&1u))>>16);}
template<typename Index>
__global__ __launch_bounds__(512) void pack_slots(U* key,U* val,const Index* slots,int cap){
 int s=slots ? int(slots[blockIdx.x]) : int(blockIdx.x);
 if(s<0 || s>=cap)return;
 int t=threadIdx.x,h=t>>6,l=t%64,j=s*1024+2*t;
 float a=cvt(key[j]),b=cvt(key[j+1]),u=cvt(val[j]),v=cvt(val[j+1]);
 float km=fmaxf(1.e-10f,fmaxf(fabsf(a),fabsf(b))),vm=fmaxf(1.e-10f,fmaxf(fabsf(u),fabsf(v)));
 #pragma unroll
 for(int d=32;d;d>>=1){
   km=fmaxf(km,__shfl_xor(km,d,64));vm=fmaxf(vm,__shfl_xor(vm,d,64));
 }
 float kf=127.f/km,vf=127.f/vm;
 unsigned ka=unsigned(__float2int_rn(a*kf))&255u,kb=unsigned(__float2int_rn(b*kf))&255u;
 unsigned va=unsigned(__float2int_rn(u*vf))&255u,vb=unsigned(__float2int_rn(v*vf))&255u;
 __syncthreads();
 key[s*1024+t]=U(ka|(kb<<8));
 val[s*1024+t]=U(va|(vb<<8));
 if(!l)*(float2*)(key+s*1024+512+4*h)=make_float2(km/127.f,vm/127.f);
 return;
}
}
extern "C" int fmkv_write(void* k,void* v,const void* ids,int count,int capacity,int wide,void* stream){
 if(!k||!v||count<1||count>capacity)return 1;
 auto st=static_cast<hipStream_t>(stream);
 if(wide)pack_slots<<<count,512,0,st>>>((U*)k,(U*)v,(const int64_t*)ids,capacity);
 else pack_slots<<<count,512,0,st>>>((U*)k,(U*)v,(const int32_t*)ids,capacity);
 return hipGetLastError();
}
// 16 requests, 8 independent MHA heads/rank. Splits never cross a physical page.
template<int S,int R,int Fast,int Map> __global__ __launch_bounds__(S*64)
void fmkv_split(const U* __restrict__ q,const U* __restrict__ k,const U* __restrict__ v,
 const int* len,const int* table,int qs,int ts,float scale,float* __restrict__ tmp){
 constexpr int N=S*4*R;
 const int h=Map==1?blockIdx.y%8:blockIdx.x,split=Map==1?(blockIdx.x+8*(blockIdx.y/8)):blockIdx.y,
 b=Map==2?((blockIdx.x+blockIdx.z)%16):blockIdx.z,t=threadIdx.x,l=t&63,c=t&15,g=t>>4;
 const int first=split*N,limit=len[b]-first;
 if(limit<=0)return;
 const int page=table[b*ts+first/256];
 const int at=page*256+(first&255);
 Vec a=*(const Vec*)(q+b*qs+h*128+c*8);
 using Byte8 = signed char __attribute__((ext_vector_type(8)));
 Byte8 ks[R],vs[R];
 float2 factors[R];
 #pragma unroll
 for(int i=0;i<R;i++){
   int slot=at+min(i*4*S+g,limit-1);
   const int j=slot*2048+h*128+c*8;
   ks[i]=*(const Byte8*)((const signed char*)k+j);
   vs[i]=*(const Byte8*)((const signed char*)v+j);
   factors[i]=*(const float2*)((const char*)k+slot*2048+1024+h*8);
 }
 float dot[R],mx=-INFINITY;
 #pragma unroll
 for(int i=0;i<R;i++){
    float d=0;
    #pragma unroll
    for(int j=0;j<8;j++)d=fmaf(cvt(a[j]),float(ks[i][j]),d);
    #pragma unroll
    for(int j=8;j>0;j/=2)d+=__shfl_xor(d,j,16);
    dot[i]=i*4*S+g<limit?d*scale*factors[i].x:-INFINITY;
    mx=fmaxf(mx,dot[i]);
 }
 __shared__ float M[S*4],L[S*4],Val[Fast==1?S:S*4][128];
 if(!c)M[g]=mx;
 __syncthreads();
 float top=M[l%(S*4)];
 #pragma unroll
 for(int i=S*2;i>0;i/=2)top=fmaxf(top,__shfl_xor(top,i,4*S));

 float z=0,acc[8]={};
 #pragma unroll
 for(int i=0;i<R;i++){
   float f=expf(dot[i]-top);
   z+=f;
   f*=factors[i].y;
   #pragma unroll
   for(int j=0;j<8;j++)acc[j]=fmaf(f,float(vs[i][j]),acc[j]);
 }
 if(!c)L[g]=z;
 if constexpr(Fast==1){
    #pragma unroll
    for(int j=0;j<8;j++){
       float y=acc[j];
       y+=__shfl_xor(y,16);
       y+=__shfl_xor(y,32);
       if(l<16)Val[t/64][j*16+c]=y;
    }
 }else{
    #pragma unroll
    for(int j=0;j<8;j++)Val[g][(j*16+c)^((g&1)*16)]=acc[j];
 }
 __syncthreads();
 if(t<128){
    float u=0;
    if constexpr(Fast==1){
       #pragma unroll
       for(int i=0;i<S;i++)u+=Val[i][t];
    }else{
       #pragma unroll
       for(int i=0;i<S*4;i++)u+=Val[i][t^((i&1)*16)];
    }
    const int row=(b*8+h)*gridDim.y+split;
    tmp[row*128+t]=u;
    if(!t){
      float den=0;
      #pragma unroll
      for(int i=0;i<S*4;i++)den+=L[i];
      tmp[16*8*gridDim.y*128+row*2]=top;
      tmp[16*8*gridDim.y*128+row*2+1]=den;
    }
 }
}
template<int N> __global__ __launch_bounds__(512)
void fmkv_merge(const float* __restrict__ tmp,U*y,const int *len,int parts){
 int row=blockIdx.x,t=threadIdx.x,l=t&63;
 int used=(len[row>>3]+N-1)/N;
 const float *md=tmp+16*8*parts*128+row*parts*2;
 __shared__ float w[256],s[4][128];
 float mx=-INFINITY;
 for(int i=l;i<used;i+=64)mx=fmaxf(mx,md[i*2]);
 #pragma unroll
 for(int j=32;j>0;j/=2)mx=fmaxf(mx,__shfl_xor(mx,j));
 float den=0;
 for(int i=l;i<used;i+=64){
   float f=expf(md[i*2]-mx);
   if(t<64)w[i]=f;
   den+=f*md[i*2+1];
 }
 #pragma unroll
 for(int j=32;j>0;j/=2)den+=__shfl_xor(den,j);
 __syncthreads();
 int c=t&127,g=t>>7;
 float acc=0;
 for(int i=g;i<used;i+=4)acc=fmaf(w[i],tmp[(row*parts+i)*128+c],acc);
 s[g][c]=acc;
 __syncthreads();
 if(t<128)y[row*128+(t&15)*8+(t>>4)]=tobf(((s[0][t]+s[1][t])+(s[2][t]+s[3][t]))/den);
}
// One shared workspace per rank. All layers are serialized on the model stream.
static float* scratch[8]={};
extern "C" int fmkv_init(int dev){
 if(dev<0||dev>=8)return 1;
 if(scratch[dev])return 0;
 return hipMalloc(&scratch[dev],128*256*130*sizeof(float));
}
extern "C" int fmkv_run(int dev,const void*q,const void*k,const void*v,void*y,const void*len,const void*table,int qs,int ts,float scale,void*stream,int rows){
 if(ts<1||ts>512||rows<1||rows>16||dev<0||dev>7||!scratch[dev])return 103;
 auto st=(hipStream_t)stream;
 #define SPLIT(S,R,F,A) {constexpr int N=S*4*R; int parts=(ts<32?ts:32)*256/N; \
 fmkv_split<S,R,F,A><<<dim3(8,parts,rows),64*S,0,st>>>((const U*)q,(const U*)k,(const U*)v,(const int*)len,(const int*)table,qs,ts,scale,scratch[dev]); \
 if(hipGetLastError())return 101; \
 fmkv_merge<N><<<rows*8,512,0,st>>>(scratch[dev],(U*)y,(const int*)len,parts);}
 // 64-token splits with interleaved heads for long sessions. The
 // transposed grid mapping requires the number of splits to be divisible by 8.
 if (ts>=20 && (ts%2)==0) { SPLIT(4,4,0,1); }
 else { SPLIT(8,4,1,0); }
 #undef SPLIT
 return hipGetLastError();
}
