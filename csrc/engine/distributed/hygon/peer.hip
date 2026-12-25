// Single engine, TP8 on one fully connected gfx936 node.
// Each block owns one scratch stripe across launches, even as M changes.
// FP16/BF16 scatter, ordered FP32 sum and one rounding on multicast. Reusing
// either buffer requires receiving every peer's intervening barrier.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <hip/hip_fp16.h>
template<bool BF>
__device__ __forceinline__ float unpack09(uint16_t x) {
    if constexpr(BF) return __uint_as_float(uint32_t(x)<<16);
    else return __half2float(__ushort_as_half(x));
}
template<bool BF>
__device__ __forceinline__ uint32_t pack09(float x) {
    if constexpr(BF) {
        const auto bits=__float_as_uint(x);
        if ((bits&0x7fffffffu)>0x7f800000u) return (bits>>16)|0x40u;
        return (bits+0x7fffu+((bits>>16)&1u))>>16;
    } else return __half_as_ushort(__float2half_rn(x));
}
namespace {
constexpr int P=8, T=64, maxRows=32;
constexpr int stripes=maxRows*4096/(8*P*T), extra=16;
struct alignas(16) Pack { uint32_t v[4]; };
struct alignas(256) Stripe {
    uint32_t tick, fault;
    alignas(128) uint32_t ready[2][P];
    union {
        alignas(256) Pack data[2][P][T];
        alignas(256) Pack local[2][256];
    };
};
struct PeerTable { Stripe* p[P]; };
PeerTable peers{},small{};
bool active=false;
// Each 64-bit mailbox carries two 16-bit elements and the epoch in
// the high word. Use system-visible uncached storage. One wave owns a
// stripe throughout all graph launches. The return from the second
// exchange is the acknowledgement for the corresponding first send.
using Word09=unsigned long long;
constexpr int Threads=64;
constexpr int Tiles=maxRows*4096/(2*P*Threads);
struct alignas(256) Mail09 {
    uint32_t tick,fault;
    alignas(256) Word09 packet[2][P][Threads];
};
struct Routes09 { Mail09 *p[P]; };
Routes09 routes{};
#ifdef INFINILM_FM9G_TP8_STARTUP
// The first eager forward of each bucket can reach the ranks seconds apart
// (lazy device and model initialization). Rendezvous on the model streams
// before entering the bounded payload exchange. Never queue a host barrier:
// a single thread may issue all eight kernels in order.
constexpr int buckets09 = 8; // four sizes, two dtypes
struct Startup09 {
    uint32_t arrived[buckets09][P];
    uint32_t missing[buckets09];
};
struct StartupTable09 { Startup09 *p[P]; };
StartupTable09 startup09{};
// As with the epoch counters, each rank submits its own operations in order.
bool started09[P][buckets09]{};
__global__ void fm9gRendezvous09(StartupTable09 tab, unsigned me, int bucket) {
    const unsigned lane = threadIdx.x;
    if (lane >= P) return;
    auto &here = *tab.p[me];
    __atomic_store_n(&tab.p[lane]->arrived[bucket][me], 1u, __ATOMIC_RELEASE);
    const auto begin = wall_clock64();
    // Separate, finite cold-start budget. The data kernels retain the
    // original 75M tick deadline even on their first invocation.
    while (!__atomic_load_n(&here.arrived[bucket][lane], __ATOMIC_ACQUIRE)) {
        if (wall_clock64() - begin > 450000000ull) {
            __atomic_fetch_or(&here.missing[bucket], 1u << lane, __ATOMIC_RELAXED);
            break;
        }
    }
}
#endif
__device__ __forceinline__ void send09(Word09* ptr,Word09 v){
    __atomic_store_n(ptr,v,__ATOMIC_RELAXED);
    return;
}
template<int phase>
__device__ __forceinline__ void recv09(Mail09& m,int lane,unsigned epoch,uint32_t *ans){
    const auto start=wall_clock64();
    // The payload and epoch share one aligned 64-bit atomic. No flag
    // is used to make writes to a second address visible.
    while(true){
        unsigned ok=1;
        #pragma unroll
        for(int src=0;src<P;src++){
            Word09 x=__atomic_load_n(&m.packet[phase][src][lane],__ATOMIC_RELAXED);
            ok &= unsigned(x>>32)==epoch;
            ans[src]=uint32_t(x);
        }
        if(ok)break;
        if(wall_clock64()-start>75000000ull) {
            // Same hardware-clock deadline as the other TP8 paths.
            __atomic_store_n(&m.fault, (epoch<<2)|unsigned(phase+1), __ATOMIC_RELAXED);
            break;
        }
    }
    return;
}
template<bool BF>
__global__ void mailbox09(Routes09 table,unsigned me, const uint32_t* input,uint32_t* output,int slice){
    const int lane=threadIdx.x,b=blockIdx.x,idx=b*Threads+lane;
    Mail09& here=table.p[me][b];
    const uint32_t epoch=here.tick+1;
    const Word09 key=Word09(epoch)<<32;
    uint32_t tmp[P];
    #pragma unroll
    for(unsigned r=0;r<P;r++)tmp[r]=input[((r+me)&7)*slice+idx];
    #pragma unroll
    for(unsigned r=0;r<P;r++)send09(&table.p[(r+me)&7][b].packet[0][me][lane],key|tmp[r]);
    recv09<0>(here,lane,epoch,tmp);
    float x=0.f,y=0.f;
    #pragma unroll
    for(int r=0;r<P;r++) {
        x+=unpack09<BF>(uint16_t(tmp[r]));
        y+=unpack09<BF>(uint16_t(tmp[r]>>16));
    }
    const Word09 a=key|pack09<BF>(x)|(pack09<BF>(y)<<16);
    #pragma unroll
    for(int r=0;r<P;r++)send09(&table.p[(r+me)&7][b].packet[1][me][lane],a);
    recv09<1>(here,lane,epoch,tmp);
    #pragma unroll
    for(int r=0;r<P;r++)output[r*slice+idx]=tmp[r];
    if(lane==0)here.tick=epoch;
    return;
}

template<int phase>
__device__ __forceinline__ void exchange(PeerTable tab,Stripe& mine,unsigned me,uint32_t ticket){
    const int lane=threadIdx.x;
    __threadfence_system();
    // The uncached stripe is written before this CTA barrier. Each
    // signal is a system-wide release paired with an acquire on its owner.
    __syncthreads();
    if(lane<P){
        __atomic_store_n(&tab.p[lane][blockIdx.x].ready[phase][me],ticket,__ATOMIC_RELEASE);
        auto t=wall_clock64();
        while(__atomic_load_n(&mine.ready[phase][lane],__ATOMIC_ACQUIRE)!=ticket){
            if(wall_clock64()-t>75000000ull) {mine.fault=phase+1;break;}
        }
    }
    __syncthreads();
    return;
}
template<bool BF>
__device__ __forceinline__ Pack sum8(Stripe& local,int lane){
    float a[8]={};
    #pragma unroll
    for(int s=0;s<P;s++){
        auto x=local.data[0][s][lane];
        #pragma unroll
        for(int k=0;k<4;k++){
            a[2*k]+=unpack09<BF>(uint16_t(x.v[k]));
            a[2*k+1]+=unpack09<BF>(uint16_t(x.v[k]>>16));
        }
    }
    Pack ans;
    #pragma unroll
    for(int k=0;k<4;k++)
        ans.v[k]=pack09<BF>(a[2*k])|(pack09<BF>(a[2*k+1])<<16);
    return ans;
}
// Each stripe publishes a local snapshot before its epoch signal. The
// following epoch uses a different slot. A slot cannot be reused until
// every participant has signalled the intermediate epoch after its read.
template<bool BF,int N>
__global__ void q9_read_peers(PeerTable tab,unsigned me,const Pack* x,Pack* y) {
    const unsigned lane=threadIdx.x,b=blockIdx.x,j=b*N+lane;
    auto& here=tab.p[me][b];
    const uint32_t epoch=here.tick+1;
    const int slot=epoch&1u;
    here.local[slot][lane]=x[j];
    __syncthreads();
    if(lane<P) {
        __atomic_store_n(&tab.p[lane][b].ready[slot][me],epoch,__ATOMIC_RELEASE);
        const auto start=wall_clock64();
        while(__atomic_load_n(&here.ready[slot][lane],__ATOMIC_ACQUIRE)!=epoch) {
            if(wall_clock64()-start>75000000ull){here.fault=1;break;}
        }
    }
    __syncthreads();
    float acc[8]={};
    #pragma unroll
    for(int r=0;r<P;++r) {
        Pack a=tab.p[r][b].local[slot][lane];
        #pragma unroll
        for(int k=0;k<4;k++) {
            acc[2*k]+=unpack09<BF>(uint16_t(a.v[k]));
            acc[2*k+1]+=unpack09<BF>(uint16_t(a.v[k]>>16));
        }
    }
    Pack result;
    #pragma unroll
    for(int k=0;k<4;k++) result.v[k]=pack09<BF>(acc[2*k])|(pack09<BF>(acc[2*k+1])<<16);
    if(!lane) here.tick=epoch;
    y[j]=result;
    return;
}
template<bool BF>
__global__ void combine(PeerTable tab, unsigned me,
                        const Pack* x,Pack* y,int shard){
    const int lane=threadIdx.x,b=blockIdx.x,index=b*T+lane;
    auto& local=tab.p[me][b];
    const uint32_t ticket=local.tick+1;
    if(index<shard){
        // All independent local reads precede the remote stores. Do
        // not serialize a new load behind the preceding peer write.
        Pack values[P];
        #pragma unroll
        for(int j=0;j<P;j++) values[j]=x[((me+j)&7)*shard+index];
        #pragma unroll
        for(int j=0;j<P;j++) tab.p[(me+j)&7][b].data[0][me][lane]=values[j];
    }
    exchange<0>(tab,local,me,ticket);
    if(index<shard){
        const Pack s=sum8<BF>(local,lane);
        #pragma unroll
        for(int j=0;j<P;j++) tab.p[(me+j)&7][b].data[1][me][lane]=s;
    }
    exchange<1>(tab,local,me,ticket);
    if(index<shard){
        Pack answers[P];
        #pragma unroll
        for(int j=0;j<P;j++) answers[j]=local.data[1][j][lane];
        #pragma unroll
        for(int j=0;j<P;j++) y[j*shard+index]=answers[j];
    }
    if(lane==0)local.tick=ticket;
    return;
}
}
#define TRY(expr) do {hipError_t e=(expr);if(e!=hipSuccess){fprintf(stderr,"TP8 %d %s\n",__LINE__,hipGetErrorString(e));return -__LINE__;}}while(0)
extern "C" int q9tp_init(){
    if(active)return 0;
    int count,prev;
    TRY(hipGetDeviceCount(&count));if(count!=P)return -1;
    TRY(hipGetDevice(&prev));
    for(int r=0;r<P;r++){
        TRY(hipSetDevice(r));
        for(int j=0;j<P;j++) if(j!=r){
            int yes=0;TRY(hipDeviceCanAccessPeer(&yes,r,j));if(!yes)return -2;
            auto e=hipDeviceEnablePeerAccess(j,0);
            if(e==hipErrorPeerAccessAlreadyEnabled){(void)hipGetLastError();}
            else if(e!=hipSuccess)return -3;
        }
        TRY(hipExtMallocWithFlags((void**)&peers.p[r],(stripes+extra)*sizeof(Stripe),hipDeviceMallocUncached));
        TRY(hipExtMallocWithFlags((void**)&routes.p[r],Tiles*sizeof(Mail09),hipDeviceMallocUncached));
#ifdef INFINILM_FM9G_TP8_STARTUP
        TRY(hipExtMallocWithFlags((void**)&startup09.p[r], sizeof(Startup09), hipDeviceMallocUncached));
        TRY(hipMemset(startup09.p[r], 0, sizeof(Startup09)));
#endif
        TRY(hipMemset(routes.p[r],0,Tiles*sizeof(Mail09)));
        small.p[r]=peers.p[r]+stripes;
        TRY(hipMemset(peers.p[r],0,(stripes+extra)*sizeof(Stripe)));
        TRY(hipDeviceSynchronize());
    }
    TRY(hipSetDevice(prev));
    active=true;
    return 0;
}
extern "C" int q9tp_active(){return int(active);}
extern "C" int q9tp_ar(int rank,const void* input,void* output,int rows,int bf,void* stream){
    if(!active||unsigned(rank)>=P||(rows!=4&&rows!=8&&rows!=16&&rows!=32)||!input||!output||
       ((uintptr_t(input)|uintptr_t(output))&15u))return -1;
#ifdef INFINILM_FM9G_TP8_STARTUP
    const int bucket = (bf ? 4 : 0) + (rows == 4 ? 0 : rows == 8 ? 1 : rows == 16 ? 2 : 3);
    if (!started09[rank][bucket]) {
        auto st = static_cast<hipStream_t>(stream);
        hipStreamCaptureStatus capture;
        TRY(hipStreamIsCapturing(st, &capture));
        // FM9G warms each shape eagerly. Do not record a one-shot wait in
        // a replayable graph or mark a captured operation as already run.
        if (capture == hipStreamCaptureStatusNone) {
            fm9gRendezvous09<<<1,64,0,st>>>(startup09, rank, bucket);
            TRY(hipGetLastError());
            started09[rank][bucket] = true;
        }
    }
#endif
    // At eight rows the mailbox avoids two separate payload/flag barriers.
    // Both precisions accumulate in rank order in FP32 and round only once.
    if (rows == 8 || (bf && (rows == 16 || rows == 32))) {
        const int slice = rows * 256;
        const auto *src = static_cast<const uint32_t *>(input);
        auto *dst = static_cast<uint32_t *>(output);
        auto st = static_cast<hipStream_t>(stream);
        if (bf) {
            mailbox09<true><<<slice / Threads, Threads, 0, st>>>(routes, rank, src, dst, slice);
        } else {
            mailbox09<false><<<slice / Threads, Threads, 0, st>>>(routes, rank, src, dst, slice);
        }
        return int(hipGetLastError());
    }
    if (rows<=4) {
        constexpr int t=256;
        if(bf) q9_read_peers<true,t><<<rows*2,t,0,(hipStream_t)stream>>>(small,rank,(const Pack*)input,(Pack*)output);
        else q9_read_peers<false,t><<<rows*2,t,0,(hipStream_t)stream>>>(small,rank,(const Pack*)input,(Pack*)output);
        return int(hipGetLastError());
    }
    int n=rows*64;
    if(bf) combine<true><<<(n+T-1)/T,T,0,(hipStream_t)stream>>>(peers,rank,(const Pack*)input,(Pack*)output,n);
    else combine<false><<<(n+T-1)/T,T,0,(hipStream_t)stream>>>(peers,rank,(const Pack*)input,(Pack*)output,n);
    return int(hipGetLastError());
}
extern "C" int q9tp_check(){
    int prev;TRY(hipGetDevice(&prev));
    for(int r=0;r<8;r++){
        TRY(hipSetDevice(r));
#ifdef INFINILM_FM9G_TP8_STARTUP
        uint32_t missing[buckets09];
        TRY(hipMemcpy(missing, startup09.p[r]->missing, sizeof(missing), hipMemcpyDeviceToHost));
        for (int k=0; k<buckets09; ++k) {
            if (missing[k]) {
                fprintf(stderr, "FM9G TP8 startup timeout rank=%d rows=%d bf16=%d missing=0x%x\n",
                        r, 4 << (k%4), k/4, missing[k]);
                (void)hipSetDevice(prev);
                return -3;
            }
        }
#endif
        for(int b=0;b<Tiles;b++) {
            uint32_t error=0;
            TRY(hipMemcpy(&error,&routes.p[r][b].fault,sizeof(error),hipMemcpyDeviceToHost));
            if(error) {
                fprintf(stderr,"TP8 timeout rank=%d stripe=%d phase=%u epoch=%u\\n",r,b,error&3,error>>2);
                return -2;
            }
        }
        for(int b=0;b<stripes+extra;b++){
            uint32_t code=0;
            TRY(hipMemcpy(&code,&peers.p[r][b].fault,sizeof(code),hipMemcpyDeviceToHost));
            if(code){
                fprintf(stderr,"incomplete exchange rank=%d stripe=%d phase=%u\n",r,b,code);
                return -1;
            }
        }
    }
    TRY(hipSetDevice(prev));
    return 0;
}
extern "C" int q9tp_max_rows() { return maxRows; }
