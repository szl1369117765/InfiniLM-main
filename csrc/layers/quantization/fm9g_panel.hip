#include <hip/hip_runtime.h>
#include <cstdint>

// One block per 16-row tile and 16 consecutive groups of 16 bytes.
// Map [N/16,16,K/16,16] to [N/16,K/16,16,16] or invert it.
__global__ void fm9g_tiles(const uint4 *src, uint4 *dst, int groups, bool pack) {
    __shared__ uint4 tmp[16][17];
    int r=threadIdx.x/16, c=threadIdx.x%16;
    int base=blockIdx.y*16*groups, g=blockIdx.x*16;
    int plain=base+r*groups+g+c;
    int panel=base+(g+r)*16+c;
    if (pack ? g+c<groups : g+r<groups)
        tmp[r][c]=src[pack ? plain : panel];
    __syncthreads();
    if (pack ? g+r<groups : g+c<groups)
        dst[pack ? panel : plain]=tmp[c][r];
    return;
}
extern "C" int fm9g_transform_i8(const void *src, void *dst, int n, int k,
                                  bool pack, void *stream) {
    if (!src || !dst || src==dst || n%16 || k%16) return 1;
    fm9g_tiles<<<dim3((k+255)/256,n/16),256,0,static_cast<hipStream_t>(stream)>>>(
        static_cast<const uint4*>(src),static_cast<uint4*>(dst),k/16,pack);
    return hipGetLastError()!=hipSuccess;
}

// FM9G W8A8 long decode. Preserve BF16 residual rounding and the exact
// 256-thread, four-wave FP32 sum order of HygonPackedRms<...,8192>.
// Consume the rounded normalization results in registers instead of
// writing and rereading an entire 16 x 8192 BF16 activation.
namespace {
using Bf8 = unsigned short __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float fm_expand(unsigned short bits) {
    return __uint_as_float(unsigned(bits) << 16);
}
__device__ __forceinline__ unsigned short fm_round(float value) {
    const unsigned u = __float_as_uint(value);
    return (u & 0x7fffffffU) > 0x7f800000U ? 0x7fffU :
        (u + 0x7fffU + ((u >> 16) & 1U)) >> 16;
}
__device__ __forceinline__ float fm_scale(float a) {
    constexpr float reciprocal = 0x1.020408p-7f;
    float q = __fmul_rn(a, reciprocal);
    return fmaf(fmaf(-q,127.f,a),reciprocal,q);
}
template<int Threads>
__device__ __forceinline__ float fm_absmax(float v) {
    const unsigned t=threadIdx.x;
    __shared__ float peaks[Threads/64];
    #pragma unroll
    for(int i=32;i;i>>=1) v=fmaxf(v,__shfl_xor(v,i));
    if (!(t&63)) peaks[t>>6]=v;
    __syncthreads();
    v=peaks[t%(Threads/64)];
    #pragma unroll
    for(int i=Threads/128;i;i>>=1) v=fmaxf(v,__shfl_xor(v,i));
    return fmaxf(v,1.e-10f);
}
__device__ __forceinline__ void fm_pack8(const Bf8& a, float inv, int8_t* out, unsigned col) {
    unsigned p[2]={};
    #pragma unroll
    for (int j=0;j<8;++j) {
        int q = __float2int_rn(fm_expand(a[j])*inv);
        p[j>>2] |= (unsigned(min(127,max(-127,q))) & 255u) << ((j&3)*8);
    }
    *reinterpret_cast<uint2*>(out+col/16*256+blockIdx.x*16+col%16)=make_uint2(p[0],p[1]);
}
__global__ __launch_bounds__(256)
void fm_norm_pack(const Bf8* __restrict__ x, Bf8* __restrict__ residual,
                  const Bf8* __restrict__ weight, float eps, int8_t* out, float* scales) {
    const unsigned t=threadIdx.x, row=blockIdx.x, start=row*1024+t;
    Bf8 r[4], a[4], w[4];
    #pragma unroll
    for (int i=0;i<4;++i) {
        a[i]=x[start+i*256];
        r[i]=residual[start+i*256];
        w[i]=weight[t+i*256];
    }
    float sum=0;
    #pragma unroll
    for (int i=0;i<4;++i) {
        #pragma unroll
        for (int j=0;j<8;++j) {
            r[i][j]=fm_round(fm_expand(a[i][j])+fm_expand(r[i][j]));
            float f=fm_expand(r[i][j]);
            sum=fmaf(f,f,sum);
        }
        residual[start+i*256]=r[i];
    }
    #pragma unroll
    for(int i=32;i;i>>=1) sum+=__shfl_down(sum,i);
    __shared__ float partial[4];
    if(!(t&63)) partial[t>>6]=sum;
    __syncthreads();
    float total=0;
    #pragma unroll
    for(int i=0;i<4;++i)total+=partial[i];
    float inv=rsqrtf(total/8192.f+eps);
    float hi=0;
    #pragma unroll
    for (int i=0;i<4;++i) {
        #pragma unroll
        for (int j=0;j<8;++j) {
            float v=__fmul_rn(fm_expand(r[i][j]),inv);
            a[i][j]=fm_round(__fmul_rn(v,fm_expand(w[i][j])));
            hi=fmaxf(hi,fabsf(fm_expand(a[i][j])));
        }
    }
    hi=fm_absmax<256>(hi);
    if (!t) scales[row]=fm_scale(hi);
    inv=127.f/hi;
    #pragma unroll
    for(int i=0;i<4;++i)fm_pack8(a[i],inv,out,(t+i*256)*8);
    return;
}
// One 512-thread block covers 3696/8 = 462 valid vectors. All lanes
// participate in the reduction. The tail never reads the next request.
__global__ __launch_bounds__(512)
void fm_gate_pack(const Bf8* __restrict__ src, int8_t* out,float* scales) {
    const unsigned t=threadIdx.x, row=blockIdx.x;
    float hi=0;
    Bf8 a{};
    if (t<462) {
        const Bf8 g=src[row*924+t],u=src[row*924+462+t];
        #pragma unroll
        for(int j=0;j<8;++j) {
            float v=fm_expand(g[j]);
            float sig=__frcp_rn(__fadd_rn(1.f,__expf(-v)));
            a[j]=fm_round(__fmul_rn(__fmul_rn(v,sig),fm_expand(u[j])));
            hi=fmaxf(hi,fabsf(fm_expand(a[j])));
        }
    }
    hi=fm_absmax<512>(hi);
    if (!t) scales[row]=fm_scale(hi);
    if (t<462)fm_pack8(a,127.f/hi,out,t*8);
    return;
}
}
extern "C" int fm9g_pack16(const void* input, void* residual, const void* weight,
                           float eps, void* out, void* scales, void* stream) {
    if (!input || !out || !scales || (bool(residual)!=bool(weight)) ||
        ((uintptr_t(input)|uintptr_t(residual)|uintptr_t(weight)|uintptr_t(out)) & 15u))
        return 1;
    auto st=static_cast<hipStream_t>(stream);
    if (weight) {
        fm_norm_pack<<<16,256,0,st>>>(static_cast<const Bf8*>(input),
                static_cast<Bf8*>(residual),static_cast<const Bf8*>(weight),eps,
                static_cast<int8_t*>(out),static_cast<float*>(scales));
    } else {
        fm_gate_pack<<<16,512,0,st>>>(static_cast<const Bf8*>(input),static_cast<int8_t*>(out),
                                       static_cast<float*>(scales));
    }
    return int(hipGetLastError());
}
