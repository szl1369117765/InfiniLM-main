#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#undef rocblas_gemm_ex
static rocblas_handle handles[8]={};
extern "C" int fminit(int dev){
 if(dev<0||dev>=8)return 1;
 if(handles[dev])return 0;
 if(rocblas_create_handle(&handles[dev]))return 2;
 return rocblas_set_device_memory_size(handles[dev],32*1024*1024);
}
extern "C" int fmrun(int dev,const void *x,const void *w,void *y,int n,int k,int sol,void* stream){
 auto h=handles[dev]; float a=1,b=0;
 if(rocblas_set_stream(h,(hipStream_t)stream))return 3;
 auto tp=rocblas_datatype_bf16_r;
 return rocblas_gemm_ex(h,rocblas_operation_none,rocblas_operation_none,n,16,k,&a,w,tp,n,x,tp,k,&b,y,tp,n,y,tp,n,rocblas_datatype_f32_r,rocblas_gemm_algo_solution_index,sol,0);
}
using U=uint16_t;
using Vec=U __attribute__((ext_vector_type(8)));
__device__ __forceinline__ float cvt(U a){return __uint_as_float(unsigned(a)<<16);}
__device__ __forceinline__ U tobf(float a){unsigned t=__float_as_uint(a);return U((t+0x7fff+((t>>16)&1u))>>16);}
template<int S> __global__ __launch_bounds__(S*64) void fmatt(const U* q,const U*k,const U*v,U*y,const int* len,const int* table,int qs,int ts,float scale){
 int h=blockIdx.x,b=blockIdx.y, t=threadIdx.x,l=t%64,s=t/64,c=l%16,g=l/16;
 constexpr int R=256/(4*S);
 const int size=len[b], at=table[b*ts]*256*1024+h*128+c*8;
 Vec a=*(const Vec*)(q+b*qs+h*128+c*8);
 Vec ks[R],vs[R];
 #pragma unroll
 for(int i=0;i<R;i++){
    int p=i*S*4+s*4+g;
    // The input bound is checked before the batch is admitted.
    int j=at+min(p,size-1)*1024;
    ks[i]=*(const Vec*)(k+j);vs[i]=*(const Vec*)(v+j);
 }
 float dot[R],mx=-INFINITY;
 #pragma unroll
 for(int i=0;i<R;i++){
    float d=0;
    #pragma unroll
    for(int j=0;j<8;j++) d=fmaf(cvt(a[j]),cvt(ks[i][j]),d);
    #pragma unroll
    for(int j=8;j>0;j/=2)d+=__shfl_xor(d,j,16);
    dot[i]=i*S*4+s*4+g<size?d*scale:-INFINITY;
    mx=fmaxf(mx,dot[i]);
 }
 __shared__ float M[S*4],L[S*4],Val[S*4][128];
 if(!c)M[t/16]=mx;
 __syncthreads();
 float top=l<S*4?M[l]:-INFINITY;
 #pragma unroll
 for(int i=32;i>0;i/=2)top=fmaxf(top,__shfl_xor(top,i,64));
 float z=0,acc[8]={};
 #pragma unroll
 for(int i=0;i<R;i++){
   float f=expf(dot[i]-top);
   z+=f;
   #pragma unroll
   for(int j=0;j<8;j++)acc[j]=fmaf(f,cvt(vs[i][j]),acc[j]);
 }
 if(!c)L[t/16]=z;
 #pragma unroll
 for(int j=0;j<8;j++)Val[t/16][j*16+c]=acc[j];
 __syncthreads();
 if(t<128){
    float u=0,d=0;
    #pragma unroll
    for(int i=0;i<S*4;i++){u+=Val[i][t];d+=L[i];}
    y[b*1024+h*128+(t%16)*8+t/16]=tobf(u/d);
 }
}
extern "C" int fma16(const void* q,const void*k,const void*v,void*y,const void*len,const void*table,int qs,int ts,float scale,void* stream){
 fmatt<8><<<dim3(8,16),512,0,(hipStream_t)stream>>>((const U*)q,(const U*)k,(const U*)v,(U*)y,(const int*)len,(const int*)table,qs,ts,scale);
 return hipGetLastError();
}
// 16 requests, 8 independent MHA heads/rank. Splits never cross a physical page.
template<int S,int R,int Fast,int Map> __global__ __launch_bounds__(S*64)
void lsplit(const U* __restrict__ q,const U* __restrict__ k,const U* __restrict__ v,
 const int* len,const int* table,int qs,int ts,float scale,float* __restrict__ tmp){
 constexpr int N=S*4*R;
 const int h=Map==1?blockIdx.y%8:blockIdx.x,split=Map==1?(blockIdx.x+8*(blockIdx.y/8)):blockIdx.y,
 b=Map==2?((blockIdx.x+blockIdx.z)%16):blockIdx.z,t=threadIdx.x,l=t&63,c=t&15,g=t>>4;
 const int first=split*N,limit=len[b]-first;
 if(limit<=0)return;
 const int page=table[b*ts+first/256];
 const int at=(page*256+(first&255))*1024+h*128+c*8;
 Vec a=*(const Vec*)(q+b*qs+h*128+c*8);
 Vec ks[R],vs[R];
 #pragma unroll
 for(int i=0;i<R;i++){
   int j=at+min(i*4*S+g,limit-1)*1024;
   ks[i]=*(const Vec*)(k+j);vs[i]=*(const Vec*)(v+j);
 }
 float dot[R],mx=-INFINITY;
 #pragma unroll
 for(int i=0;i<R;i++){
    float d=0;
    #pragma unroll
    for(int j=0;j<8;j++)d=fmaf(cvt(a[j]),cvt(ks[i][j]),d);
    #pragma unroll
    for(int j=8;j>0;j/=2)d+=__shfl_xor(d,j,16);
    dot[i]=i*4*S+g<limit?d*scale:-INFINITY;
    mx=fmaxf(mx,dot[i]);
 }
 __shared__ float M[S*4],L[S*4],Val[Fast==1?S:S*4][128];
 if constexpr(Fast==2){
    // Only the maximum can be reordered. The FP32 numerator and denominator
    // retain the original order, including the partial final split.
    mx=fmaxf(mx,__shfl_xor(mx,16));
    mx=fmaxf(mx,__shfl_xor(mx,32));
    if(!l)M[t>>6]=mx;
 }else if(!c)M[g]=mx;
 __syncthreads();
 float top=M[l%(Fast==2?S:4*S)];
 #pragma unroll
 for(int i=(Fast==2?S/2:S*2);i>0;i/=2)top=fmaxf(top,__shfl_xor(top,i,4*S));

 float z=0,acc[8]={};
 #pragma unroll
 for(int i=0;i<R;i++){
   float f=expf(dot[i]-top);
   z+=f;
   #pragma unroll
   for(int j=0;j<8;j++)acc[j]=fmaf(f,cvt(vs[i][j]),acc[j]);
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
void lmerge(const float* __restrict__ tmp,U*y,const int *len,int parts){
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

__global__ __launch_bounds__(512)
void fm_merge_long(const float* __restrict__ tmp,U*y,const int* len,int parts){
 int row=blockIdx.x,t=threadIdx.x,l=t&63;
 int used=(len[row>>3]+63)/64;
 const float *md=tmp+16*8*parts*128+row*parts*2;
 __shared__ float w[128],s[4][128];
 float mx=-INFINITY;
 float2 a=l<used?*(const float2*)(md+2*l):make_float2(-INFINITY,0.f);
 float2 b=l+64<used?*(const float2*)(md+2*(l+64)):make_float2(-INFINITY,0.f);
 mx=fmaxf(a.x,b.x);
 #pragma unroll
 for(int j=32;j>0;j/=2)mx=fmaxf(mx,__shfl_xor(mx,j));
 float f=expf(a.x-mx),h=expf(b.x-mx);
 if(t<64){w[l]=f; w[l+64]=h;}
 float den=f*a.y;
 // Keep the single rounding of the original scalar reduction loop.
 if(l+64<used)den=fmaf(h,b.y,den);
 #pragma unroll
 for(int j=32;j>0;j/=2)den+=__shfl_xor(den,j);
 __syncthreads();
 int c=t&127,g=t>>7;
 float acc=0;
 #pragma unroll 8
 for(int i=g;i<used;i+=4)acc=fmaf(w[i],tmp[(row*parts+i)*128+c],acc);
 s[g][c]=acc;
 __syncthreads();
 if(t<128)y[row*128+(t&15)*8+(t>>4)]=tobf(((s[0][t]+s[1][t])+(s[2][t]+s[3][t]))/den);
 return;
}
// One shared workspace per rank. All layers are serialized on the model stream.
static float* scratch[8]={};
extern "C" int longinit(int dev){
 if(dev<0||dev>=8)return 1;
 if(scratch[dev])return 0;
 return hipMalloc(&scratch[dev],128*256*130*sizeof(float));
}
extern "C" int longatt(int dev,const void*q,const void*k,const void*v,void*y,const void*len,const void*table,int qs,int ts,float scale,void*stream,int mode){
 if(ts<1||ts>32||dev<0||dev>7||!scratch[dev])return 103;
 auto st=(hipStream_t)stream;
 #define SPLIT(S,R,F,A) {constexpr int N=S*4*R; int parts=(ts<32?ts:32)*256/N; \
 lsplit<S,R,F,A><<<dim3(8,parts,16),64*S,0,st>>>((const U*)q,(const U*)k,(const U*)v,(const int*)len,(const int*)table,qs,ts,scale,scratch[dev]); \
 if(hipGetLastError())return 101; \
 lmerge<N><<<128,512,0,st>>>(scratch[dev],(U*)y,(const int*)len,parts);}
 switch(mode){
 case 0:SPLIT(8,4,0,0);break;
 case 1:SPLIT(8,4,1,0);break;
 case 2:SPLIT(8,2,0,0);break;
 case 3:SPLIT(8,2,1,0);break;
 case 4:SPLIT(4,4,1,0);break;
 case 5:SPLIT(4,8,1,0);break;
 case 6:SPLIT(8,8,1,0);break;
 case 7:SPLIT(4,2,1,0);break;
 case 8:SPLIT(2,4,1,0);break;
 case 9:SPLIT(2,8,1,0);break;
 case 10:SPLIT(8,4,1,1);break;
 case 11:SPLIT(8,4,1,2);break;
 case 12:SPLIT(8,4,0,1);break;
 case 13:SPLIT(8,4,0,2);break;
 case 14:SPLIT(4,4,0,1);break;
 case 15:SPLIT(4,4,1,1);break;
 case 16:{
    if(ts<17)return 103;
    const int parts=ts*4;
    lsplit<8,2,2,0><<<dim3(8,parts,16),512,0,st>>>((const U*)q,(const U*)k,(const U*)v,
        (const int*)len,(const int*)table,qs,ts,scale,scratch[dev]);
    if(hipGetLastError())return 101;
    fm_merge_long<<<128,512,0,st>>>(scratch[dev],(U*)y,(const int*)len,parts);
    break;
 }
 default:return 102;}
 return hipGetLastError();
}

template<bool Half> __device__ __forceinline__ float fm_load(U bits) {
    if constexpr (Half) return __half2float(__ushort_as_half(bits));
    return cvt(bits);
}
template<bool Half> __device__ __forceinline__ U fm_store(float x) {
    if constexpr (Half) return __half_as_ushort(__float2half_rn(x));
    return tobf(x);
}
template<class C, class P,class J, bool Half=false, bool Bias=false> __global__ void qr_update(U* q,const U* k,const U* v,
 const C* co,const C* si,const P* ids,const J* slots,U* cache,long vs,int rs,int cs,const U* bias=nullptr){
 int r=blockIdx.y,h=blockIdx.x,t=threadIdx.x;
 int z=h*128+(t&63),i=r*rs+z,d=t>>6;
 if (d != 0 && (slots[r] < 0 || slots[r] >= vs / 1024)) return;
 int dst=slots[r]*1024+z;
 const U* source=d==0?q:d==1?k:v;
 float a=fm_load<Half>(source[i]);
 float b=fm_load<Half>(source[i+64]);
 if constexpr (Bias) {
    const int offset=d*1024+z;
    // Match the original lower-precision Add before rotating Q and K.
    a=fm_load<Half>(fm_store<Half>(a+fm_load<Half>(bias[offset])));
    b=fm_load<Half>(fm_store<Half>(b+fm_load<Half>(bias[offset+64])));
 }
 float u=a,w=b;
 if(d<2){
    const int j=ids[r]*cs+(t&63);
    float c,s;
    if constexpr(sizeof(C)==2){c=fm_load<Half>(co[j]);s=fm_load<Half>(si[j]);}
    else {c=co[j];s=si[j];}
    if constexpr (Half) {
        // Keep the FP32 multiplication and fused rounding of RotateHeads128.
        float ys,yc;
        asm("v_mul_f32 %0, %1, %2" : "=v"(ys) : "v"(b),"v"(s));
        asm("v_mul_f32 %0, %1, %2" : "=v"(yc) : "v"(b),"v"(c));
        asm("v_fma_f32 %0, %1, %2, %3" : "=v"(u) : "v"(a),"v"(c),"v"(-ys));
        asm("v_fma_f32 %0, %1, %2, %3" : "=v"(w) : "v"(a),"v"(s),"v"(yc));
    } else {
        u=a*c-b*s;w=b*c+a*s;
    }
 }
 U* target=d==0?q+i:cache+dst+(d==2?vs:0);
 target[0]=fm_store<Half>(u);target[64]=fm_store<Half>(w);
}
extern "C" int fm_rotary_cache(void*q,const void*k,const void*v,const void*co,const void*si,const void*pos,const void*slot,
 void*kv,long vs,int rs,int cs,int flags,void* stream){
 #define QR(T,P,J) qr_update<T,P,J><<<dim3(8,16),192,0,(hipStream_t)stream>>>((U*)q,(const U*)k,(const U*)v,(const T*)co,(const T*)si,(const P*)pos,(const J*)slot,(U*)kv,vs,rs,cs)
 switch(flags){
 case 0:QR(U,int,int);break;
 case 1:QR(float,int,int);break;
 case 2:QR(U,long,int);break;
 case 3:QR(float,long,int);break;
 case 4:QR(U,int,long);break;
 case 5:QR(float,int,long);break;
 case 6:QR(U,long,long);break;
 case 7:QR(float,long,long);break;
 default:return 1;
 }
 #undef QR
 return hipGetLastError();
}

extern "C" int fm4_rotary_cache(void*q,const void*k,const void*v,const void*co,const void*si,const void*pos,const void*slot,
 void*kv,long vs,int rs,int cs,int flags,void* stream){
 #define QR(T,P,J,H) qr_update<T,P,J,H><<<dim3(8,4),192,0,(hipStream_t)stream>>>((U*)q,(const U*)k,(const U*)v,(const T*)co,(const T*)si,(const P*)pos,(const J*)slot,(U*)kv,vs,rs,cs)
 switch(flags){
 case 0:QR(U,int,int,0);break;
 case 1:QR(float,int,int,0);break;
 case 2:QR(U,long,int,0);break;
 case 3:QR(float,long,int,0);break;
 case 4:QR(U,int,long,0);break;
 case 5:QR(float,int,long,0);break;
 case 6:QR(U,long,long,0);break;
 case 7:QR(float,long,long,0);break;
 case 8:QR(U,int,int,1);break;
 case 9:QR(float,int,int,1);break;
 case 10:QR(U,long,int,1);break;
 case 11:QR(float,long,int,1);break;
 case 12:QR(U,int,long,1);break;
 case 13:QR(float,int,long,1);break;
 case 14:QR(U,long,long,1);break;
 case 15:QR(float,long,long,1);break;
 default:return 1;
 }
 #undef QR
 return hipGetLastError();
}

extern "C" int fm4_bias_rotary(void*q,const void*k,const void*v,const void*co,const void*si,const void*pos,const void*slot,
 void*kv,long vs,int rs,int cs,int flags,void* stream,const void* bias){
 #define QR(T,P,J,H) qr_update<T,P,J,H,true><<<dim3(8,4),192,0,(hipStream_t)stream>>>((U*)q,(const U*)k,(const U*)v,(const T*)co,(const T*)si,(const P*)pos,(const J*)slot,(U*)kv,vs,rs,cs,(const U*)bias)
 switch(flags){
 case 0:QR(U,int,int,0);break;
 case 1:QR(float,int,int,0);break;
 case 2:QR(U,long,int,0);break;
 case 3:QR(float,long,int,0);break;
 case 4:QR(U,int,long,0);break;
 case 5:QR(float,int,long,0);break;
 case 6:QR(U,long,long,0);break;
 case 7:QR(float,long,long,0);break;
 case 8:QR(U,int,int,1);break;
 case 9:QR(float,int,int,1);break;
 case 10:QR(U,long,int,1);break;
 case 11:QR(float,long,int,1);break;
 case 12:QR(U,int,long,1);break;
 case 13:QR(float,int,long,1);break;
 case 14:QR(U,long,long,1);break;
 case 15:QR(float,long,long,1);break;
 default:return 1;
 }
 #undef QR
 return hipGetLastError();
}

// The tuning helper checks each selected NN algorithm against the local rocBLAS
// installation. No plan supplied, or an unsupported layout, uses normal GEMM.
extern "C" int fm4_solution(int dev,int n,int k,int half) {
    const char *config = std::getenv(half ? "INFINILM_FM4_FP16" : "INFINILM_FM4_BF16");
    int ids[4] = {};
    if (!config || std::sscanf(config,"%d,%d,%d,%d",ids,ids+1,ids+2,ids+3)!=4) return 0;
    int index = n==3072 && k==8192 ? 0 : n==8192 && k==1024 ? 1 :
                n==7392 && k==8192 ? 2 : n==8192 && k==3696 ? 3 : -1;
    if (index<0 || ids[index]<=0 || fminit(dev)) return 0;
    return ids[index];
}

extern "C" int fm4_run(int dev,const void *x,const void *w,void *y,
                        int n,int k,int sol,int half,void *stream) {
    auto h=handles[dev];
    if (rocblas_set_stream(h,static_cast<hipStream_t>(stream))) return 3;
    const float alpha=1, beta=0;
    auto tp=half?rocblas_datatype_f16_r:rocblas_datatype_bf16_r;
    return rocblas_gemm_ex(h,rocblas_operation_none,rocblas_operation_none,n,4,k,
        &alpha,w,tp,n,x,tp,k,&beta,y,tp,n,y,tp,n,rocblas_datatype_f32_r,
        rocblas_gemm_algo_solution_index,sol,0);
}
