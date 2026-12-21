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
