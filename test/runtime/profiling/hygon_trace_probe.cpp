#include <hip/hip_runtime.h>
#include <rccl/rccl.h>
#include <roctx.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kRanks = 2;
constexpr int kChunks = 4;
constexpr int kElementsPerChunk = 1 << 18;
constexpr int kBlock = 256;

void check(hipError_t status, const char *operation) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
    }
}

void check(ncclResult_t status, const char *operation) {
    if (status != ncclSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + ncclGetErrorString(status));
    }
}

__global__ void graph_first(int *value) {
    *value += 1;
}

__global__ void graph_second(int *value) {
    *value += 2;
}

void run_graph(int repeats) {
    check(hipSetDevice(0), "set device");
    hipStream_t stream;
    int *value;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create stream");
    check(hipMalloc(&value, sizeof(*value)), "allocate graph output");
    check(hipMemsetAsync(value, 0, sizeof(*value), stream), "zero graph output");
    check(hipStreamSynchronize(stream), "complete graph setup");
    roctxMarkA("probe.graph.capture");
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "begin graph capture");
    graph_first<<<1, 1, 0, stream>>>(value);
    graph_second<<<1, 1, 0, stream>>>(value);
    hipGraph_t graph;
    check(hipStreamEndCapture(stream, &graph), "end graph capture");
    hipGraphExec_t executable;
    check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate graph");

    check(hipGraphLaunch(executable, stream), "warm up graph");
    check(hipStreamSynchronize(stream), "complete graph warmup");
    roctxMarkA("probe.graph.replay.begin");
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) {
        check(hipGraphLaunch(executable, stream), "launch graph replay");
    }
    check(hipStreamSynchronize(stream), "complete graph replays");
    const auto end = std::chrono::steady_clock::now();
    roctxMarkA("probe.graph.replay.end");

    int actual = 0;
    check(hipMemcpy(&actual, value, sizeof(actual), hipMemcpyDeviceToHost), "read graph output");
    if (actual != 3 * (repeats + 1)) {
        throw std::runtime_error("unexpected graph output");
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin);
    std::cout << "{\"graph_replays\":" << repeats << ",\"elapsed_ns\":" << ns.count()
              << ",\"checked_output\":" << actual << "}\n";
    check(hipGraphExecDestroy(executable), "destroy graph executable");
    check(hipGraphDestroy(graph), "destroy graph");
    check(hipFree(value), "free graph output");
    check(hipStreamDestroy(stream), "destroy graph stream");
}

__global__ void initialize_chunks(float *input, int rank) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kChunks * kElementsPerChunk) {
        input[i] = static_cast<float>((rank + 1) * (i / kElementsPerChunk + 1));
    }
}

struct Rank {
    hipStream_t stream;
    float *input;
    float *output;
    std::array<hipEvent_t, kChunks> starts;
    std::array<hipEvent_t, kChunks> completions;
};

void run_chunks() {
    constexpr std::size_t elements = kChunks * kElementsPerChunk;
    constexpr std::size_t bytes = elements * sizeof(float);
    std::array<Rank, kRanks> ranks{};
    std::array<ncclComm_t, kRanks> communicators{};
    std::array<int, kRanks> devices{0, 1};
    check(ncclCommInitAll(communicators.data(), kRanks, devices.data()), "init two RCCL ranks");
    for (int rank = 0; rank < kRanks; ++rank) {
        auto &state = ranks[rank];
        check(hipSetDevice(rank), "set rank device");
        check(hipStreamCreateWithFlags(&state.stream, hipStreamNonBlocking), "create rank stream");
        check(hipMalloc(&state.input, bytes), "allocate collective input");
        check(hipMalloc(&state.output, bytes), "allocate collective output");
        initialize_chunks<<<(elements + kBlock - 1) / kBlock, kBlock, 0, state.stream>>>(
            state.input, rank);
        check(hipGetLastError(), "launch chunk initialization");
        for (int chunk = 0; chunk < kChunks; ++chunk) {
            check(hipEventCreate(&state.starts[chunk]), "create chunk start");
            check(hipEventCreate(&state.completions[chunk]), "create chunk completion");
        }
        check(hipStreamSynchronize(state.stream), "complete rank setup");
    }

    for (int chunk = 0; chunk < kChunks; ++chunk) {
        const std::string mark = "probe.chunk." + std::to_string(chunk);
        const int offset = chunk * kElementsPerChunk;
        roctxRangePushA(mark.c_str());
        for (int rank = 0; rank < kRanks; ++rank) {
            auto &state = ranks[rank];
            check(hipSetDevice(rank), "set chunk start device");
            check(hipEventRecord(state.starts[chunk], state.stream), "record chunk start");
        }
        check(ncclGroupStart(), "open group");
        for (int rank = 0; rank < kRanks; ++rank) {
            auto &state = ranks[rank];
            check(hipSetDevice(rank), "set collective device");
            check(ncclAllReduce(state.input + offset, state.output + offset, kElementsPerChunk,
                                ncclFloat, ncclSum, communicators[rank], state.stream),
                  "submit chunk all-reduce");
        }
        check(ncclGroupEnd(), "submit group");
        for (int rank = 0; rank < kRanks; ++rank) {
            auto &state = ranks[rank];
            check(hipSetDevice(rank), "set chunk completion device");
            check(hipEventRecord(state.completions[chunk], state.stream), "record chunk completion");
        }
        roctxRangePop();
    }

    std::vector<float> output(elements);
    for (int rank = 0; rank < kRanks; ++rank) {
        auto &state = ranks[rank];
        check(hipSetDevice(rank), "set result device");
        for (int chunk = 0; chunk < kChunks; ++chunk) {
            check(hipEventSynchronize(state.completions[chunk]), "wait for chunk completion");
            float milliseconds = 0;
            check(hipEventElapsedTime(&milliseconds, state.starts[chunk], state.completions[chunk]),
                  "measure chunk on stream");
            std::cout << "{\"rank\":" << rank << ",\"chunk\":" << chunk
                      << ",\"event_elapsed_ms\":" << milliseconds << "}\n";
        }
        check(hipMemcpy(output.data(), state.output, bytes, hipMemcpyDeviceToHost), "read rank output");
        for (std::size_t i = 0; i < elements; ++i) {
            const float expected = static_cast<float>(3 * (i / kElementsPerChunk + 1));
            if (output[i] != expected) {
                throw std::runtime_error("unexpected collective output for rank " + std::to_string(rank));
            }
        }
        for (int chunk = 0; chunk < kChunks; ++chunk) {
            check(hipEventDestroy(state.starts[chunk]), "destroy start event");
            check(hipEventDestroy(state.completions[chunk]), "destroy completion event");
        }
        check(ncclCommDestroy(communicators[rank]), "destroy communicator");
        check(hipFree(state.input), "free rank input");
        check(hipFree(state.output), "free rank output");
        check(hipStreamDestroy(state.stream), "destroy rank stream");
    }
    std::cout << "{\"checked_ranks\":" << kRanks << ",\"chunks_per_rank\":" << kChunks << "}\n";
}

} // namespace

int main(int argc, char **argv) {
    try {
        if ((argc == 2 || argc == 3) && std::string(argv[1]) == "graph") {
            const int repeats = argc == 3 ? std::stoi(argv[2]) : 32;
            if (repeats < 1 || repeats > 1000000) {
                throw std::invalid_argument("replays must be in [1, 1000000]");
            }
            run_graph(repeats);
        } else if (argc == 2 && std::string(argv[1]) == "chunks") {
            run_chunks();
        } else {
            std::cerr << "usage: hygon_trace_probe graph [replays] | chunks\n";
            return EXIT_FAILURE;
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
