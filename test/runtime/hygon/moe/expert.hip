#include <hip/hip_runtime.h>
// Validation-only W8A8 expert. Consume the source row from the dispatch
// index in the projection itself. One block per output channel.
__global__ void project(const signed char* x,const int* rows,int slot,
                         const signed char* w,int width,int* out){
    int r=rows ? rows[slot]:0;
    int c=blockIdx.x,t=threadIdx.x;
    int sum=0;
    for(int k=t;k<width;k+=256) sum+=int(x[r*width+k])*int(w[c*width+k]);
    __shared__ int tmp[256];
    tmp[t]=sum;
    __syncthreads();
    for(int s=128;s;s>>=1){
        if(t<s) tmp[t]+=tmp[t+s];
        __syncthreads();
    }
    if(!t) out[c]=tmp[0];
    return;
}
extern "C" int matvec(const signed char* x,const int* rows,int slot,
                      const signed char* w,int width,int height,int* out,hipStream_t stream){
    project<<<height,256,0,stream>>>(x,rows,slot,w,width,out);
    return hipGetLastError();
}
#include "route.hip"
extern "C" int gather_test(int m,const float* w,int* inv,const uint2* reply,uint2* out,hipStream_t stream){
    reduce6<64><<<16*m,64,0,stream>>>(reply,w,inv,out);
    return hipGetLastError();
}
