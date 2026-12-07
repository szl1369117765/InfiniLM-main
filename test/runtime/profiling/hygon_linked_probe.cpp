#include <infini/ops.h>
#include <infini/rt.h>
#include <infini/rt/profiling.h>
#include <infiniccl/infiniccl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace rt = infini::rt::runtime;
namespace prof = infini::rt::profiling;
namespace ops = infini::ops;

constexpr auto kHygon = infini::rt::Device::Type::kHygon;
constexpr int kRanks = 2;
constexpr int kChunks = 4;
constexpr std::size_t kChunkSize = 1 << 18;

void require(bool ok, const char* detail) {
    if (!ok) {
        throw std::runtime_error(detail);
    }
}

void check(rt::Error status, const char* detail) { require(status == rt::kSuccess, detail); }
void check(infinicclResult_t status, const char* detail) { require(status == infinicclSuccess, detail); }
void check(prof::Result status, const char* detail) { require(status == prof::Result::kSuccess, detail); }

void select_device(int rank) {
    infini::rt::set_runtime_device_type(kHygon);
    check(rt::SetDevice(rank), "select rank device");
}

void begin_capture(const std::string& mode) {
    if (mode == "markers" || mode == "markers-wait") {
        check(prof::StartWithDeviceMarkers(1, 256), "start linked capture");
    } else if (mode == "full" || mode == "sample") {
        check(prof::Start(mode == "sample" ? 2 : 1, 256), "start native capture");
    } else {
        require(mode == "off", "invalid profiling mode");
    }
}

void relu_and_graph(const std::string& mode) {
    select_device(0);
    const std::array<float, 4> input{-2, 0, 1, 3};
    const std::array<float, 4> expected{0, 0, 1, 3};
    std::array<float, 4> output{};
    constexpr auto bytes = sizeof(input);

    void* src = nullptr;
    void* dst = nullptr;
    rt::Stream stream = nullptr;
    check(rt::Malloc(&src, bytes), "allocate ReLU input");
    check(rt::Malloc(&dst, bytes), "allocate ReLU output");
    check(rt::StreamCreate(&stream), "create ReLU stream");
    check(rt::Memcpy(src, input.data(), bytes, rt::kMemcpyHostToDevice), "upload ReLU input");
    const ops::Tensor::Shape shape{4};
    const ops::Tensor x(src, shape, infini::rt::Device(kHygon, 0));
    const ops::Tensor y(dst, shape, infini::rt::Device(kHygon, 0));
    auto prepared = ops::Relu::Make(ops::Relu::DefaultConfig(kHygon), x, y);
    require(static_cast<bool>(prepared), "prepare Hygon ReLU");
    prepared->set_stream(stream);
    (*prepared)(x, y);
    check(rt::StreamSynchronize(stream), "warm up ReLU");
    check(rt::Memcpy(output.data(), dst, bytes, rt::kMemcpyDeviceToHost), "read eager ReLU output");
    require(output == expected, "eager ReLU result mismatch");

    rt::Graph graph = nullptr;
    rt::GraphExec executable = nullptr;
    check(rt::StreamBeginCapture(stream, rt::StreamCaptureMode::kStreamCaptureModeRelaxed),
          "begin ReLU graph");
    (*prepared)(x, y);
    check(rt::StreamEndCapture(stream, &graph), "end ReLU graph");
    check(rt::GraphInstantiate(&executable, graph), "instantiate ReLU graph");
    begin_capture(mode);
    check(rt::MemsetAsync(dst, -1, bytes, stream), "overwrite warmed-up ReLU output");
    (*prepared)(x, y);
    check(rt::StreamSynchronize(stream), "wait for measured ReLU");
    check(rt::Memcpy(output.data(), dst, bytes, rt::kMemcpyDeviceToHost), "read measured ReLU");
    require(output == expected, "measured ReLU result mismatch");
    for (int i = 0; i < 4; ++i) {
        check(rt::MemsetAsync(dst, -1, bytes, stream), "overwrite previous graph output");
        check(rt::GraphLaunch(executable, stream), "launch ReLU graph");
    }
    check(rt::StreamSynchronize(stream), "wait for ReLU graph");
    check(rt::Memcpy(output.data(), dst, bytes, rt::kMemcpyDeviceToHost), "read ReLU graph output");
    require(output == expected, "ReLU graph result mismatch");
    check(rt::GraphExecDestroy(executable), "destroy ReLU graph executable");
    check(rt::GraphDestroy(graph), "destroy ReLU graph");
    prepared.reset();
    check(rt::StreamDestroy(stream), "destroy ReLU stream");
    check(rt::Free(src), "free ReLU input");
    check(rt::Free(dst), "free ReLU output");
}

void collectives(int rank, infinicclUniqueId id, bool with_dependent_wait) {
    select_device(rank);
    infinicclComm_t comm = nullptr;
    check(infinicclCommInitRank(&comm, kRanks, id, rank), "initialize InfiniCCL rank");
    constexpr std::size_t size = kChunks * kChunkSize;
    const auto bytes = size * sizeof(float);
    std::vector<float> input(size), output(size);
    for (std::size_t i = 0; i < size; ++i) {
        input[i] = static_cast<float>((rank + 1) * (i / kChunkSize + 1));
    }

    void* src = nullptr;
    void* dst = nullptr;
    rt::Stream stream = nullptr;
    check(rt::Malloc(&src, bytes), "allocate collective input");
    check(rt::Malloc(&dst, bytes), "allocate collective output");
    check(rt::Memcpy(src, input.data(), bytes, rt::kMemcpyHostToDevice), "upload collective input");
    check(rt::StreamCreate(&stream), "create collective stream");

    std::array<const void*, kChunks> sources{};
    std::array<void*, kChunks> destinations{};
    std::array<std::size_t, kChunks> counts{};
    for (int chunk = 0; chunk < kChunks; ++chunk) {
        const auto offset = chunk * kChunkSize;
        sources[chunk] = static_cast<float*>(src) + offset;
        destinations[chunk] = static_cast<float*>(dst) + offset;
        counts[chunk] = kChunkSize;
        rt::Event completion = nullptr;
        check(rt::EventCreate(&completion), "create chunk completion");
        check(infinicclAllReduce(sources[chunk], destinations[chunk], counts[chunk],
                                  infinicclFloat32, infinicclSum, comm, stream),
              "submit explicit chunk through InfiniCCL");
        check(rt::EventRecord(completion, stream), "record chunk completion");
        check(rt::EventSynchronize(completion), "observe chunk completion");
        check(rt::EventDestroy(completion), "destroy chunk completion");
    }
    const auto validate = [&]() {
        check(rt::Memcpy(output.data(), dst, bytes, rt::kMemcpyDeviceToHost), "read collective output");
        for (std::size_t i = 0; i < size; ++i) {
            require(output[i] == 3.0f * (i / kChunkSize + 1), "all-reduce result mismatch");
        }
    };
    validate();

    rt::Event completed_batch = nullptr;
    check(rt::EventCreate(&completed_batch), "create batch completion");
    check(rt::MemsetAsync(dst, 0, bytes, stream), "clear previous collective output");
    check(infinicclAllReduceBatch(sources.data(), destinations.data(), counts.data(), kChunks,
                                  infinicclFloat32, infinicclSum, comm, stream),
          "submit InfiniCCL native grouped batch");
    check(rt::EventRecord(completed_batch, stream), "record batch completion");
    if (with_dependent_wait) {
        rt::Stream consumer = nullptr;
        rt::Event consumed = nullptr;
        check(rt::StreamCreate(&consumer), "create collective consumer stream");
        check(rt::EventCreate(&consumed), "create collective consumer event");
        check(rt::StreamWaitEvent(consumer, completed_batch, 0), "wait for collective on consumer stream");
        const ops::Tensor data(dst, ops::Tensor::Shape{size}, infini::rt::Device(kHygon, rank));
        ops::Handle handle;
        handle.set_stream(consumer);
        ops::Relu::Call(handle, ops::Relu::DefaultConfig(kHygon), data, data);
        check(rt::EventRecord(consumed, consumer), "record dependent consumer completion");
        check(rt::EventSynchronize(consumed), "observe dependent consumer completion");
        check(rt::EventDestroy(consumed), "destroy consumer completion event");
        check(rt::StreamDestroy(consumer), "destroy consumer stream");
    }
    check(rt::EventSynchronize(completed_batch), "observe batch completion");
    validate();

    check(rt::EventDestroy(completed_batch), "destroy batch completion");
    check(infinicclCommDestroy(comm), "destroy rank communicator");
    check(rt::StreamDestroy(stream), "destroy collective stream");
    check(rt::Free(src), "free collective input");
    check(rt::Free(dst), "free collective output");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3, "usage: hygon_linked_probe OUTPUT.ndjson markers|markers-wait|full|sample|off");
        const std::string mode = argv[2];
        relu_and_graph(mode);
        infinicclUniqueId id{};
        check(infinicclGetUniqueId(&id), "get InfiniCCL unique ID");
        std::array<std::exception_ptr, kRanks> errors{};
        std::array<std::thread, kRanks> threads;
        for (int rank = 0; rank < kRanks; ++rank) {
            threads[rank] = std::thread([&, rank] {
                try {
                    collectives(rank, id, mode == "markers-wait");
                } catch (...) {
                    errors[rank] = std::current_exception();
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        for (const auto& error : errors) {
            if (error) {
                std::rethrow_exception(error);
            }
        }

        if (mode != "off") {
            check(prof::Stop(argv[1]), "write InfiniRT capture");
        }
        std::cout << "{\"mode\":\"" << mode
                  << "\",\"graph_replays\":4,\"chunks_per_rank\":4,\"ranks\":2,\"validated\":true}\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
