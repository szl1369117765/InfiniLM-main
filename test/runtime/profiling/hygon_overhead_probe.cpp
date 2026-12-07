#include <infini/ops.h>
#include <infini/rt.h>
#include <infini/rt/profiling.h>
#include <infiniccl/infiniccl.h>

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>

namespace {
namespace rt = infini::rt::runtime;
namespace ops = infini::ops;
namespace prof = infini::rt::profiling;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr auto kDevice = infini::rt::Device::Type::kHygon;
constexpr int kRankCount = 2;
constexpr int kReplay = 16000;
constexpr int kCollectives = 1024;
constexpr std::size_t kElements = 1 << 18;
constexpr std::array<const char*, 3> kModes{"off", "full", "sample"};
constexpr std::array<std::array<int, 3>, 6> kOrders{{
    {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
}};

void require(bool condition, const char* detail) {
    if (!condition) {
        std::cerr << detail << '\n';
        std::abort();
    }
}

void check(rt::Error status, const char* detail) { require(status == rt::kSuccess, detail); }
void check(prof::Result status, const char* detail) { require(status == prof::Result::kSuccess, detail); }
void check(infinicclResult_t status, const char* detail) { require(status == infinicclSuccess, detail); }

void activate(int device) {
    infini::rt::set_runtime_device_type(kDevice);
    check(rt::SetDevice(device), "set device");
}

void pin_if_configured(const char* variable) {
    const char* value = std::getenv(variable);
    if (!value) return;
    char* end = nullptr;
    const long cpu = std::strtol(value, &end, 10);
    require(end != value && *end == '\0' && cpu >= 0 && cpu < CPU_SETSIZE, "invalid probe CPU");
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    require(sched_setaffinity(0, sizeof(mask), &mask) == 0, "set probe thread affinity");
}

struct HostStats {
    long involuntary_switches{};
    long major_faults{};
    long minor_faults{};
    long rss_peak_kib{};
};

HostStats host_stats() {
    rusage usage{};
    require(getrusage(RUSAGE_SELF, &usage) == 0, "read benchmark process usage");
    return {usage.ru_nivcsw, usage.ru_majflt, usage.ru_minflt, usage.ru_maxrss};
}

double seconds(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double>(end - begin).count();
}

template<class Work>
void measure(const std::string& name, int group, int mode, const fs::path& output, std::size_t capacity,
             Work work, int sample_period = 16) {
    auto file = (output / ".infini-stage4-micro-XXXXXX").string();
    int fd = mkstemp(file.data());
    require(fd >= 0, "create local output");
    close(fd);
    const auto stats_begin = host_stats();
    const auto begin = Clock::now();
    if (mode != 0) {
        check(prof::Start(mode == 1 ? 1 : sample_period, capacity), "start capture");
    }
    work();
    const auto executed = Clock::now();
    if (mode != 0) {
        check(prof::StopBinary(file.c_str()), "close compact capture");
    }
    const auto end = Clock::now();
    const auto stats_end = host_stats();
    if (group < 0) {
        fs::remove(file);
        return;
    }
    std::string trace = "-";
    if (mode != 0) {
        trace = name + "-g" + std::to_string(group) + "-" + kModes[mode] + ".infprof";
        fs::rename(file, output / trace);
    } else {
        fs::remove(file);
    }
    std::cout << "{\"case\":\"" << name << "\",\"group\":" << group << ",\"mode\":\"" << kModes[mode]
              << "\",\"total_s\":" << seconds(begin, end) << ",\"wave_s\":" << seconds(begin, executed)
              << ",\"dump_s\":" << seconds(executed, end)
              << ",\"host_involuntary_switches\":" << stats_end.involuntary_switches - stats_begin.involuntary_switches
              << ",\"host_major_faults\":" << stats_end.major_faults - stats_begin.major_faults
              << ",\"host_minor_faults\":" << stats_end.minor_faults - stats_begin.minor_faults
              << ",\"host_rss_peak_kib\":" << stats_end.rss_peak_kib
              << ",\"trace\":\"" << trace << "\"}\n" << std::flush;
}

struct Trials {
    int groups;
    int scale;
    int first_group;
    int warmup_groups;
    int warmup_scale;
};

const std::array<int, 3>& arm_order(int group) {
    constexpr int order_count = kOrders.size();
    return kOrders[(group % order_count + order_count) % order_count];
}

void graph(const Trials& trials, const fs::path& output, bool fenced) {
    activate(0);
    void* input = nullptr;
    void* buffer = nullptr;
    rt::Stream stream = nullptr;
    rt::Graph graph = nullptr;
    rt::GraphExec exec = nullptr;
    constexpr int elements = 1024;
    constexpr auto bytes = sizeof(float) * elements;
    check(rt::Malloc(&input, bytes), "allocate input");
    check(rt::Malloc(&buffer, bytes), "allocate graph buffer");
    std::vector<float> payload(elements, 2.0f);
    check(rt::Memcpy(input, payload.data(), bytes, rt::kMemcpyHostToDevice), "upload graph input");
    check(rt::StreamCreate(&stream), "create graph stream");
    const ops::Tensor x(input, ops::Tensor::Shape{elements}, infini::rt::Device(kDevice, 0));
    const ops::Tensor y(buffer, ops::Tensor::Shape{elements}, infini::rt::Device(kDevice, 0));
    auto relu = ops::Relu::Make(ops::Relu::DefaultConfig(kDevice), x, y);
    require(static_cast<bool>(relu), "prepare ReLU graph operation");
    relu->set_stream(stream);
    check(rt::StreamBeginCapture(stream, rt::StreamCaptureMode::kStreamCaptureModeRelaxed), "begin capture");
    if (fenced) {
        (*relu)(x, y);
    } else {
        check(rt::MemsetAsync(buffer, 0x2a, 4096, stream), "queue graph memory operation");
    }
    check(rt::StreamEndCapture(stream, &graph), "finish capture");
    check(rt::GraphInstantiate(&exec, graph), "instantiate graph");
    constexpr int batch = 125;
    auto run = [&](int n, int sample_window = -1) {
        bool active = true;
        for (int i = 0; i < n; ++i) {
            if (sample_window >= 0 && i % batch == 0) {
                const bool selected = (i / batch) % 16 == sample_window;
                if (selected != active) {
                    check(prof::SetEnabled(selected), "toggle profiling for a complete launch batch");
                    active = selected;
                }
            }
            check(rt::GraphLaunch(exec, stream), "launch graph");
            if (fenced && (i + 1) % batch == 0) {
                check(rt::StreamSynchronize(stream), "complete scheduled batch");
            }
        }
        check(rt::StreamSynchronize(stream), "complete graph replays");
    };
    const int replays = kReplay * trials.scale;
    const bool recycle_exec = std::getenv("PROBE_RECYCLE_GRAPH") != nullptr;
    run(fenced ? 32000 : 2048);
    pin_if_configured("PROBE_GRAPH_SUBMIT_CPU");
    for (int i = -trials.warmup_groups; i < trials.groups; ++i) {
        const int group = trials.first_group + i;
        const int replays_this_arm = i < 0 ? kReplay * trials.warmup_scale : replays;
        for (int mode : arm_order(group)) {
            if (recycle_exec) {
                // Reset driver-owned execution state outside the timed replay window.
                check(rt::GraphExecDestroy(exec), "recycle graph executable");
                check(rt::GraphInstantiate(&exec, graph), "rebuild graph executable");
                run(2000);
            }
            const int phase = (group % 16 + 16) % 16;
            const int whole_window = fenced && mode == 2 ? phase : -1;
            measure(fenced ? "launch-fenced" : "launch", i < 0 ? -1 : group, mode, output, replays,
                    [&]() { run(replays_this_arm, whole_window); }, fenced ? 1 : 16);
        }
        if (fenced) {
            check(rt::Memcpy(payload.data(), buffer, bytes, rt::kMemcpyDeviceToHost), "read full Graph output");
            require(std::all_of(payload.begin(), payload.end(), [](float v) { return v == 2.0f; }),
                    "Graph ReLU output mismatch");
        } else {
            int actual = 0;
            check(rt::Memcpy(&actual, buffer, sizeof(actual), rt::kMemcpyDeviceToHost), "read graph output");
            require(actual == 0x2a2a2a2a, "graph memory output mismatch");
        }
    }
    std::cerr << "Graph rounds and device output checks complete; destroying Graph resources\n";
    check(rt::GraphExecDestroy(exec), "destroy graph executable");
    check(rt::GraphDestroy(graph), "destroy graph");
    check(rt::StreamDestroy(stream), "destroy graph stream");
    check(rt::Free(buffer), "free graph output");
    check(rt::Free(input), "free graph input");
}

void collective(const Trials& trials, const fs::path& output) {
    const int collectives = kCollectives * trials.scale;
    infinicclUniqueId id{};
    check(infinicclGetUniqueId(&id), "get unique ID");
    std::barrier gate(kRankCount + 1);
    std::array<std::thread, kRankCount> ranks;
    for (int rank = 0; rank < kRankCount; ++rank) {
        ranks[rank] = std::thread([&, rank]() {
            activate(rank);
            infinicclComm_t comm = nullptr;
            check(infinicclCommInitRank(&comm, kRankCount, id, rank), "init RCCL rank");
            std::vector<float> host(kElements, static_cast<float>(rank+1));
            void* src = nullptr;
            void* dst = nullptr;
            rt::Stream stream = nullptr;
            rt::Event complete = nullptr;
            const auto bytes = host.size() * sizeof(float);
            check(rt::Malloc(&src, bytes), "allocate RCCL input");
            check(rt::Malloc(&dst, bytes), "allocate RCCL output");
            check(rt::Memcpy(src, host.data(), bytes, rt::kMemcpyHostToDevice), "upload rank data");
            check(rt::StreamCreate(&stream), "create collective stream");
            check(rt::EventCreate(&complete), "create completion event");
            auto run = [&](int n) {
                for (int i = 0; i < n; ++i) {
                    check(infinicclAllReduce(src, dst, kElements, infinicclFloat32,
                                             infinicclSum, comm, stream), "submit actual all-reduce");
                    check(rt::EventRecord(complete, stream), "record completion");
                    check(rt::EventSynchronize(complete), "wait for actual completion");
                }
            };
            run(128);
            pin_if_configured(rank == 0 ? "PROBE_RANK0_CPU" : "PROBE_RANK1_CPU");
            gate.arrive_and_wait();
            for (int i = -trials.warmup_groups; i < trials.groups; ++i) {
                const int collectives_this_arm = i < 0 ? kCollectives * trials.warmup_scale : collectives;
                for (int arm = 0; arm < 3; ++arm) {
                    gate.arrive_and_wait();
                    run(collectives_this_arm);
                    gate.arrive_and_wait();
                    check(rt::Memcpy(host.data(), dst, bytes, rt::kMemcpyDeviceToHost), "read RCCL output");
                    require(std::all_of(host.begin(), host.end(), [](float value) { return value == 3; }),
                            "collective output mismatch");
                    gate.arrive_and_wait();
                }
            }
            check(rt::EventDestroy(complete), "destroy completion event");
            check(rt::StreamDestroy(stream), "destroy collective stream");
            check(rt::Free(src), "free RCCL input");
            check(rt::Free(dst), "free RCCL output");
            check(infinicclCommDestroy(comm), "destroy RCCL rank");
        });
    }
    pin_if_configured("PROBE_COORDINATOR_CPU");
    gate.arrive_and_wait();
    for (int i = -trials.warmup_groups; i < trials.groups; ++i) {
        const int group = trials.first_group + i;
        for (int mode : arm_order(group)) {
            measure("collective", i < 0 ? -1 : group, mode, output, 3 * kRankCount * collectives, [&]() {
                gate.arrive_and_wait();
                gate.arrive_and_wait();
            });
            gate.arrive_and_wait();
        }
    }
    for (auto& rank : ranks) rank.join();
}
}  // namespace

int main(int argc, char** argv) {
    require(argc >= 4 && argc <= 8,
            "usage: hygon_overhead_probe CASE groups output-dir [scale [first-group [warmup-groups [warmup-scale]]]]");
    const std::string which = argv[1];
    const fs::path output = argv[3];
    const int scale = argc >= 5 ? std::stoi(argv[4]) : 1;
    const Trials trials{
        std::stoi(argv[2]),
        scale,
        argc >= 6 ? std::stoi(argv[5]) : 0,
        argc >= 7 ? std::stoi(argv[6]) : 6,
        argc >= 8 ? std::stoi(argv[7]) : scale,
    };
    require(trials.scale >= 1 && trials.scale <= 64, "invalid workload scale");
    require(trials.first_group >= 0 && trials.first_group <= 60 &&
                trials.warmup_groups >= 0 && trials.warmup_groups <= 6 &&
                trials.warmup_scale >= 1 && trials.warmup_scale <= trials.scale,
            "invalid trial offset or warmup");
    require(trials.groups >= 1 && trials.groups <= 60 && fs::is_directory(output), "invalid groups or output");
    require(which == "launch" || which == "launch-fenced" || which == "collective" || which == "both", "invalid case");
    if (which != "collective") graph(trials, output, which == "launch-fenced");
    if (which == "collective" || which == "both") collective(trials, output);
}
