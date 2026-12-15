// Local expert exchange for the InfiniLM route adapter. One device, K=6, H=4096.
#include <hip/hip_runtime.h>
#include <cstdint>
using id_t64 = int64_t;

__global__ void rank_rows(int n,const id_t64* ids,int* counts,int* inv){
    __shared__ int bins[256];
    int t=threadIdx.x, i=blockIdx.x*256+t;
    bins[t]=0;
    __syncthreads();
    int e=i<n ? int(ids[i]):0;
    int rank=i<n ? atomicAdd(bins+e,1):0;
    __syncthreads();
    int size=bins[t];
    if(size) bins[t]=atomicAdd(counts+t,size);
    __syncthreads();
    if(i<n) inv[i]=bins[e]+rank;
    return;
}
__global__ void offsets(int* counts){
    __shared__ int scan[256];
    int i=threadIdx.x;
    scan[i]=i ? ((counts[i-1]+255)&~255):0;
    __syncthreads();
    #pragma unroll
    for(int step=1;step<256;step*=2){
        int a=i>=step ? scan[i-step]:0;
        __syncthreads();
        scan[i]+=a;
        __syncthreads();
    }
    counts[i]=scan[i];
    return;
}
// Tokens remain in the device-local quantized buffer. Publish one indexed
// expert view (row number + scale) per assignment instead of six H-wide copies.
__global__ void dispatch6(int n,const float* scale,const id_t64* ids,
        const int* start,int* inv,int* labels,int* rows,float* scales){
    int k=blockIdx.x*256+threadIdx.x;
    if(k<n){
        int e=ids[k],r=start[e]+inv[k];
        inv[k]=r;
        labels[r]=e;
        rows[r]=k/6;
        scales[r]=scale[k/6];
    }
    return;
}

template<int BLOCK>
__global__ void reduce6(const uint2* y,const float* weights,const int* inv,uint2* out){
    int m=blockIdx.x/(1024/BLOCK), d=(blockIdx.x%(1024/BLOCK))*BLOCK+threadIdx.x;
    float acc[4]={};
    union Pack {uint2 vec; uint16_t lane[4];} pack;
    #pragma unroll
    for(int k=0;k<6;k++){
        pack.vec=y[inv[m*6+k]*1024+d];
        float w=weights[m*6+k];
        #pragma unroll
        for(int j=0;j<4;j++) acc[j]+=w*__uint_as_float(unsigned(pack.lane[j])<<16);
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        unsigned x=__float_as_uint(acc[j]);
        pack.lane[j]=(x+0x7fff+((x>>16)&1))>>16;
    }
    out[m*1024+d]=pack.vec;
    return;
}

// Keep the graph entirely on the compute queue. Reset all workspace
// labels and (for the large-input path) counters with one native kernel.
__global__ void init_workspace(int* labels,int cap,int* counts){
    int k=blockIdx.x*256+threadIdx.x;
    if(k<cap) labels[k]=-1;
    if(k<256) counts[k]=0;
    return;
}

// For decode, count, scan and emit the entire routing table in one CTA.
__global__ void small6(int n,const float* scale,const id_t64* ids,
        int* inv,int* labels,int* rows,float* scales){
    __shared__ int bins[256];
    __shared__ unsigned live[8];
    int k=threadIdx.x;
    bins[k]=0;
    if(k<8) live[k]=0;
    __syncthreads();
    int e=k<n ? int(ids[k]):0;
    int rank=k<n ? atomicAdd(bins+e,1):0;
    if(k<n && rank==0) atomicOr(live+(e>>5),1u<<(e&31));
    __syncthreads();
    if(k<n){
        // Each nonempty expert fits a single 256-row tile.
        int tile=0;
        #pragma unroll
        for(int b=0;b<8;b++){
            unsigned mask=b<(e>>5) ? ~0u : b==(e>>5) ? ((1u<<(e&31))-1) : 0u;
            tile+=__popc(live[b]&mask);
        }
        int r=tile*256+rank;
        inv[k]=r;
        labels[r]=e;
        rows[r]=k/6;
        scales[r]=scale[k/6];
    }
    return;
}
extern "C" int exchange6(int m,int cap,const id_t64* ids,const float* w,
  const float* scale,int* counts,int* inv,int* labels,
  int* dest,float* scales,const uint2* reply,uint2* out, hipStream_t stream){
    init_workspace<<<(cap+255)/256,256,0,stream>>>(labels,cap,counts);
    if(m<=42){
        small6<<<1,256,0,stream>>>(6*m,scale,ids,inv,labels,dest,scales);
    } else {
    rank_rows<<<(m*6+255)/256,256,0,stream>>>(6*m,ids,counts,inv);
    offsets<<<1,256,0,stream>>>(counts);
    dispatch6<<<(m*6+255)/256,256,0,stream>>>(6*m,scale,ids,counts,inv,labels,dest,scales);
    }
    if(m<64) reduce6<64><<<16*m,64,0,stream>>>(reply,w,inv,out);
    else reduce6<256><<<4*m,256,0,stream>>>(reply,w,inv,out);
    return hipGetLastError();
}
