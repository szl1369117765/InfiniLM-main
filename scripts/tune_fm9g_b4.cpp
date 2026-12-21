// Offline tuning only. Use one idle HCU of the target TP8 node. The exported
// solution indices are specific to that rocBLAS release and device ISA.
#define ROCBLAS_BETA_FEATURES_API
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <utility>
#undef rocblas_gemm_ex

#define CHECK(x) do { if ((x) != 0) { std::fprintf(stderr, "Failed at %d: %s\n", __LINE__, #x); std::exit(2); } } while (0)

using Bits = unsigned short;
static int tune(rocblas_handle h, int n, int k, bool half) {
    constexpr int M=4, copies=6;
    auto type = half ? rocblas_datatype_f16_r : rocblas_datatype_bf16_r;
    Bits *w, *x, *y;
    const size_t weight_bytes = size_t(k)*n*sizeof(Bits);
    CHECK(hipMalloc(&w, copies*weight_bytes));
    CHECK(hipMalloc(&x, M*k*sizeof(Bits)));
    CHECK(hipMalloc(&y, M*n*sizeof(Bits)));
    // Dyadic values keep the FP32 sums exact. Sweep distinct weight buffers,
    // then check the complete output against the default algorithm.
    std::vector<Bits> sample(n*k);
    for (size_t i=0; i<sample.size(); ++i) {
        unsigned int z = (i+1)*2654435761u;
        z ^= z>>13;
        sample[i] = ((z>>11)&0x8000u) | ((half?0x2c00:0x3d80) + (z&7)*(half?128:16));
    }
    for(int i=0;i<copies;++i)
        CHECK(hipMemcpy(w+size_t(i)*n*k,sample.data(),weight_bytes,hipMemcpyHostToDevice));
    CHECK(hipMemcpy(x,sample.data()+19,M*k*sizeof(Bits),hipMemcpyHostToDevice));
    hipStream_t stream;
    CHECK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    CHECK(rocblas_set_stream(h,stream));
    hipEvent_t begin,end;
    CHECK(hipEventCreate(&begin));
    CHECK(hipEventCreate(&end));
    float alpha=1, beta=0;
    int count=0;
#define PARAMS(W) h,rocblas_operation_none,rocblas_operation_none,n,M,k,&alpha,W,type,n,x,type,k,&beta,y,type,n,y,type,n,rocblas_datatype_f32_r
    auto query=[&](int *ids) {
        return rocblas_gemm_ex_get_solutions(PARAMS(w),rocblas_gemm_algo_solution_index,0,ids,&count);
    };
    CHECK(query(nullptr));
    std::vector<int> ids(count);
    CHECK(query(ids.data()));
    auto run=[&](int id,int index) {
        return rocblas_gemm_ex(PARAMS(w+size_t(index%copies)*n*k),
            id?rocblas_gemm_algo_solution_index:rocblas_gemm_algo_standard,id,0);
    };
#undef PARAMS
    auto output=[&] {
        std::vector<Bits> out(M*n);
        CHECK(hipStreamSynchronize(stream));
        CHECK(hipMemcpy(out.data(),y,M*n*sizeof(Bits),hipMemcpyDeviceToHost));
        return out;
    };
    CHECK(run(0,0));
    const auto reference=output();
    auto bench=[&](int id,int reps) {
        if(run(id,0))return 1e9f;
        CHECK(hipEventRecord(begin,stream));
        for(int i=0;i<reps;++i)if(run(id,i+1))return 1e9f;
        CHECK(hipEventRecord(end,stream));
        CHECK(hipEventSynchronize(end));
        float ms;
        CHECK(hipEventElapsedTime(&ms,begin,end));
        return ms*1000/reps;
    };
    bench(0,36);
    std::vector<std::pair<float,int>> best;
    for(int id:ids) {
        const float us=bench(id,6);
        if(us<1e8f)best.emplace_back(us,id);
    }
    std::sort(best.begin(),best.end());
    if(best.size()>16)best.resize(16);
    best.emplace_back(0,0);
    for(auto &p:best) {
        std::vector<float> trials;
        for(int i=0;i<5;++i)trials.push_back(bench(p.second,36));
        std::sort(trials.begin(),trials.end());
        p.first=trials[2];
    }
    const float default_us=best.back().first;
    std::sort(best.begin(),best.end());
    int chosen=0;
    float latency=default_us;
    for(auto [us,id]:best) {
        if(!id || us>=default_us*0.99f)break;
        if(run(id,0) || output()!=reference)continue;
        // Also require a captured call to produce the same values on replay.
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        CHECK(hipMemsetAsync(y,0xff,M*n*sizeof(Bits),stream));
        CHECK(hipStreamSynchronize(stream));
        CHECK(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
        CHECK(run(id,0));
        CHECK(hipStreamEndCapture(stream,&graph));
        CHECK(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        CHECK(hipGraphLaunch(exec,stream));
        bool valid=output()==reference;
        CHECK(hipGraphExecDestroy(exec));
        CHECK(hipGraphDestroy(graph));
        if(valid) {chosen=id;latency=us;break;}
    }
    std::fprintf(stderr,"%s n=%d k=%d candidates=%d default=%.2f us selected=%d %.2f us\n",
                 half?"fp16":"bf16",n,k,count,default_us,chosen,latency);
    CHECK(rocblas_set_stream(h,nullptr));
    CHECK(hipEventDestroy(begin));
    CHECK(hipEventDestroy(end));
    CHECK(hipStreamDestroy(stream));
    CHECK(hipFree(w));
    CHECK(hipFree(x));
    CHECK(hipFree(y));
    return chosen;
}

int main() {
    rocblas_handle h;
    CHECK(rocblas_create_handle(&h));
    CHECK(rocblas_set_device_memory_size(h,32*1024*1024));
    for (bool half : {false,true}) {
        int ids[4], i=0;
        for(auto [n,k]:std::vector<std::pair<int,int>>{{3072,8192},{8192,1024},{7392,8192},{8192,3696}})
            ids[i++]=tune(h,n,k,half);
        std::printf("export INFINILM_FM4_%s=%d,%d,%d,%d\n",half?"FP16":"BF16",ids[0],ids[1],ids[2],ids[3]);
        std::fflush(stdout);
    }
    CHECK(rocblas_destroy_handle(h));
}
