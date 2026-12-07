#include <infini/ops.h>
#include <infini/rt.h>
#include <infini/rt/profiling.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <iostream>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ops = infini::ops;
namespace rt = infini::rt::runtime;
namespace prof = infini::rt::profiling;
using Type = infini::rt::DataType;
constexpr auto kHygon = infini::rt::Device::Type::kHygon;

void require(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

void check(rt::Error status, const char* reason) { require(status == rt::kSuccess, reason); }

template<class T>
class Buffer {
public:
    Buffer(Type type, ops::Tensor::Shape shape, T value = {})
        : shape_(std::move(shape)), type_(type), values_(count(shape_), value) {
        check(rt::Malloc(&ptr_, values_.size() * sizeof(T)), "allocate operator device buffer");
        upload();
    }
    ~Buffer() { if (ptr_) rt::Free(ptr_); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ops::Tensor tensor() const { return {ptr_, shape_, type_, infini::rt::Device(kHygon, 0)}; }
    std::vector<T>& values() { return values_; }
    void upload() {
        check(rt::Memcpy(ptr_, values_.data(), values_.size() * sizeof(T),
                         rt::kMemcpyHostToDevice), "initialize operator device buffer");
    }
    const std::vector<T>& download() {
        check(rt::Memcpy(values_.data(), ptr_, values_.size() * sizeof(T),
                         rt::kMemcpyDeviceToHost), "read operator output");
        return values_;
    }
private:
    static std::size_t count(const ops::Tensor::Shape& shape) {
        return std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>{});
    }
    ops::Tensor::Shape shape_;
    Type type_;
    std::vector<T> values_;
    void* ptr_ = nullptr;
};

template<class Op, class... Args>
void invoke(rt::Stream stream, const Args&... args) {
    auto prepared = Op::Make(Op::DefaultConfig(kHygon), args...);
    require(static_cast<bool>(prepared), "prepare operator");
    prepared->set_stream(stream);
    const auto bytes = prepared->workspace_size_in_bytes();
    if (bytes == 0) {
        (*prepared)(args...);
    } else {
        Buffer<std::uint8_t> workspace(Type::kUInt8, {bytes});
        prepared->set_workspace(workspace.tensor().data());
        prepared->set_workspace_size_in_bytes(bytes);
        (*prepared)(args...);
        check(rt::StreamSynchronize(stream), "finish operator before releasing workspace");
    }
}

void quantization(rt::Stream stream) {
    Buffer<float> input(Type::kFloat32, {5}), scale(Type::kFloat32, {1}), output(Type::kFloat32, {5});
    Buffer<std::int8_t> packed(Type::kInt8, {5});
    input.values() = {-7, -4, 0, 4, 7};
    input.upload();
    const std::optional<ops::Tensor> none;
    invoke<ops::PerTensorQuantI8>(stream, input.tensor(), packed.tensor(), scale.tensor(), none, false);
    invoke<ops::PerTensorDequantI8>(stream, output.tensor(), packed.tensor(), scale.tensor(), none);
    check(rt::StreamSynchronize(stream), "complete quantization round trip");
    const auto k = scale.download()[0];
    require(k > 0, "dynamic quantization produced an invalid scale");
    require(packed.download().front() == -127 && packed.values().back() == 127, "wrong INT8 extrema");
    const auto& values = output.download();
    for (std::size_t i = 0; i < values.size(); ++i) {
        require(std::abs(values[i] - input.values()[i]) <= k * 0.501f, "quantization roundtrip mismatch");
    }
}

void route(rt::Stream stream) {
    Buffer<float> input(Type::kFloat32, {1, 4}), weights(Type::kFloat32, {1, 2});
    Buffer<std::int64_t> ids(Type::kInt64, {1, 2});
    input.values() = {1, -3, 2, 0};
    input.upload();
    const std::optional<ops::Tensor> none;
    invoke<ops::DeepseekV4Route>(stream, input.tensor(), none, none, none, 1.0,
                                 weights.tensor(), ids.tensor());
    check(rt::StreamSynchronize(stream), "complete MoE routing");
    require(ids.download() == std::vector<std::int64_t>{2, 0}, "wrong MoE route indices");
    const auto w = weights.download();
    require(std::abs(w[0] + w[1] - 1) < 1e-5f && w[0] > w[1], "wrong normalized route weights");
}

void video_nsa(rt::Stream stream) {
    const ops::Tensor::Shape qshape{1, 4, 1, 128};
    Buffer<std::uint16_t> q(Type::kBFloat16, qshape), k(Type::kBFloat16, qshape),
        v(Type::kBFloat16, qshape, 0x3f80), gc(Type::kBFloat16, {1, 4, 1}),
        gs(Type::kBFloat16, {1, 4, 1}), gw(Type::kBFloat16, {1, 4, 1}, 0x3f80),
        out(Type::kBFloat16, qshape);
    invoke<ops::NsaVideonsaPrefill>(stream, q.tensor(), k.tensor(), v.tensor(),
        gc.tensor(), gs.tensor(), gw.tensor(), 1, 2, 4, out.tensor());
    check(rt::StreamSynchronize(stream), "complete VideoNSA prefill");
    const auto& values = out.download();
    require(std::all_of(values.begin(), values.end(), [](auto value) { return value == 0x3f80; }),
            "VideoNSA constant-value attention mismatch");
}

template<class T>
void mamba(rt::Stream stream, Type dtype, T one, bool strided = false) {
    const ops::Tensor::Shape seq{1, 2, 4};
    Buffer<T> x(dtype, seq, one), dt(dtype, seq), gate(dtype, seq, one), out(dtype, seq),
        b(dtype, {1, 2, 1}, one), c(dtype, {1, 2, 1}, one),
        a(dtype, {4, 1}), d(dtype, {4}, one), bias(dtype, {4});
    Buffer<float> state(Type::kFloat32, {1, 4, 1});
    Buffer<T> backing(dtype, {16}, one);
    const ops::Tensor input = strided
        ? ops::Tensor(backing.tensor().data(), seq, dtype, infini::rt::Device(kHygon, 0),
                      ops::Tensor::Strides{16, 8, 2})
        : x.tensor();
    invoke<ops::MambaSelectiveScan>(stream, out.tensor(), input, dt.tensor(), b.tensor(), c.tensor(),
        a.tensor(), d.tensor(), gate.tensor(), bias.tensor(), state.tensor());
    check(rt::StreamSynchronize(stream), "complete Mamba recurrence");
    const auto expected = 1.5f * std::log(2.0f);
    for (float value : state.download())
        require(std::abs(value - expected) < 1e-4f, "Mamba final state differs from analytic result");
}

void cache_write(rt::Stream stream) {
    constexpr std::int64_t page_tokens = 256;
    const ops::Tensor::Shape page_shape{1, 256 * 584};
    Buffer<float> kv(Type::kFloat32, {2, 512}, 1.0f);
    Buffer<std::int32_t> slots(Type::kInt32, {2});
    Buffer<std::uint8_t> pages(Type::kUInt8, page_shape);
    slots.values() = {0, -1};
    slots.upload();
    invoke<ops::DeepseekV4StoreMla>(stream, kv.tensor(), slots.tensor(), page_tokens, pages.tensor());
    check(rt::StreamSynchronize(stream), "complete native KV cache store");
    auto values = pages.download();
    require(std::any_of(values.begin(), values.end(), [](auto value) { return value != 0; }),
            "packed cache store did not change device data");
    Buffer<std::uint16_t> q(Type::kBFloat16, {1, 8, 512}), out(Type::kBFloat16, {1, 8, 512});
    Buffer<float> sink(Type::kFloat32, {8}, -100);
    Buffer<std::int32_t> indices(Type::kInt32, {1, 256}, -1), lengths(Type::kInt32, {1}, 1);
    indices.values()[0] = 0;
    indices.upload();
    const std::optional<ops::Tensor> none;
    invoke<ops::DeepseekV4SparseMla>(stream, q.tensor(), pages.tensor(), indices.tensor(),
        lengths.tensor(), sink.tensor(), none, none, none, std::int64_t{0}, 0.0441941738, out.tensor());
    check(rt::StreamSynchronize(stream), "complete FlashMLA probe");
    for (auto value : out.download())
        require(value == 0x3f80, "FlashMLA one-value attention mismatch");
    slots.values() = {-1, -1};
    slots.upload();
    invoke<ops::DeepseekV4StoreMla>(stream, kv.tensor(), slots.tensor(), page_tokens, pages.tensor());
    check(rt::StreamSynchronize(stream), "complete skipped KV cache store");
    require(pages.download() == values, "invalid slot modified the cache");
    constexpr std::size_t row_bytes = 576;
    const auto no_change = [&](std::size_t first, std::size_t last) {
        return std::all_of(values.begin() + first, values.begin() + last,
                           [](auto value) { return value == 0; });
    };
    require(no_change(row_bytes, page_tokens * row_bytes) &&
                no_change(page_tokens * row_bytes + 8, values.size()),
            "cache writes escaped the single selected value or scale row");
    std::cout << "CACHE_WRITES verified_rows=1 skipped_rows=3 launches=2\n";
}

void fused_cache_write(rt::Stream stream, bool compressed) {
    const std::int64_t page_tokens = compressed ? 64 : 256;
    constexpr std::size_t rows = 4;
    constexpr std::size_t value_bytes = 576;
    constexpr std::size_t scale_bytes = 8;
    const std::size_t scale_base = page_tokens * value_bytes;
    Buffer<std::uint8_t> pages(Type::kUInt8, {1, static_cast<std::size_t>(page_tokens) * (value_bytes + scale_bytes)});
    Buffer<float> weight(Type::kFloat32, {512}, 1.0f), frequencies(Type::kFloat32, {1, 64});
    std::fill_n(frequencies.values().begin(), 32, 1.0f);
    frequencies.upload();
    Buffer<std::int32_t> slots(Type::kInt32, {rows}), positions(Type::kInt32, {rows});
    slots.values() = {0, -1, static_cast<std::int32_t>(page_tokens), 1};
    positions.values() = {0, 0, 0, 1};
    slots.upload();
    positions.upload();
    Buffer<float> pooled(Type::kFloat32, {rows, 512}, 1.0f);
    Buffer<std::uint16_t> key(Type::kBFloat16, {rows, 512}, 0x3f80);
    const auto submit = [&] {
        if (compressed) {
            invoke<ops::DeepseekV4StoreCompressed>(stream, pooled.tensor(), weight.tensor(),
                positions.tensor(), frequencies.tensor(), slots.tensor(), 1e-5f, page_tokens, pages.tensor());
        } else {
            invoke<ops::DeepseekV4StoreSwa>(stream, key.tensor(), weight.tensor(), positions.tensor(),
                frequencies.tensor(), slots.tensor(), 1e-5f, pages.tensor());
        }
        check(rt::StreamSynchronize(stream), "complete fused cache store");
    };
    submit();
    const auto values = pages.download();
    const auto nonzero = [&](std::size_t first, std::size_t last) {
        return std::any_of(values.begin() + first, values.begin() + last,
                           [](std::uint8_t value) { return value != 0; });
    };
    require(nonzero(0, value_bytes) && nonzero(scale_base, scale_base + scale_bytes),
            "fused cache store failed to write value or scale bytes");
    require(!nonzero(value_bytes, scale_base) && !nonzero(scale_base + scale_bytes, values.size()),
            "fused cache store modified a skipped or out-of-bounds row");
    std::fill(slots.values().begin(), slots.values().end(), -1);
    slots.upload();
    submit();
    require(pages.download() == values, "all-invalid fused store modified cache");
    std::cout << "CACHE_WRITES variant=" << (compressed ? "compressed" : "swa")
              << " verified_rows=1 skipped_rows=7 launches=2\n";
}

void asynchronous_dependency(rt::Stream producer, rt::Stream consumer) {
    Buffer<float> input(Type::kFloat32, {4096}, 2), output(Type::kFloat32, {4096});
    rt::Event event = nullptr, consumed = nullptr;
    check(rt::EventCreate(&event), "create asynchronous producer event");
    check(rt::EventCreate(&consumed), "create asynchronous consumer event");
    invoke<ops::Relu>(producer, input.tensor(), output.tensor());
    check(rt::EventRecord(event, producer), "publish producer completion");
    check(rt::StreamWaitEvent(consumer, event, 0), "enqueue dependent wait");
    invoke<ops::Relu>(consumer, output.tensor(), input.tensor());
    check(rt::EventRecord(consumed, consumer), "publish consumer completion");
    const auto observed = rt::EventQuery(consumed);
    require(observed == rt::kSuccess || rt::IsEventNotReady(observed), "unexpected event query error");
    check(rt::EventSynchronize(consumed), "observe asynchronous completion");
    const auto& values = input.download();
    require(std::all_of(values.begin(), values.end(), [](auto value) { return value == 2; }),
            "cross-stream dependent output mismatch");
    check(rt::EventDestroy(event), "destroy producer event");
    check(rt::EventDestroy(consumed), "destroy consumer event");
}

void dynamic_graph(rt::Stream stream, std::size_t elements) {
    Buffer<float> x(Type::kFloat32, {elements}, 2), y(Type::kFloat32, {elements});
    auto op = ops::Relu::Make(ops::Relu::DefaultConfig(kHygon), x.tensor(), y.tensor());
    require(static_cast<bool>(op), "prepare dynamic Graph operator");
    op->set_stream(stream);
    rt::Graph graph = nullptr;
    rt::GraphExec executable = nullptr;
    {
        prof::Span shape(prof::Operation::kDynamicShape, nullptr, stream, elements);
        shape.SetVariant(5);
        check(rt::StreamBeginCapture(stream, rt::StreamCaptureMode::kStreamCaptureModeRelaxed),
              "begin capture for unseen shape");
        (*op)(x.tensor(), y.tensor());
        check(rt::StreamEndCapture(stream, &graph), "finish capture for unseen shape");
        check(rt::GraphInstantiate(&executable, graph), "instantiate the shape-specific Graph");
        shape.SetStatus(0);
    }
    for (int trial = 0; trial < 2; ++trial) {
        prof::Span shape(prof::Operation::kDynamicShape, nullptr, stream, elements);
        shape.SetVariant(1);
        check(rt::GraphLaunch(executable, stream), "replay the shape-specific Graph");
        check(rt::StreamSynchronize(stream), "complete shape-specific Graph replay");
        shape.SetStatus(0);
    }
    const auto& values = y.download();
    require(std::all_of(values.begin(), values.end(), [](auto value) { return value == 2; }),
            "shape-specific Graph output mismatch");
    check(rt::GraphExecDestroy(executable), "destroy shape-specific executable");
    check(rt::GraphDestroy(graph), "destroy shape-specific Graph");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc == 3 ? argv[2] : "";
        require(argc == 2 || (argc == 3 && (mode == "shapes" || mode == "cache-audit")),
                "usage: hygon_operator_probe output.ndjson [shapes|cache-audit]");
        infini::rt::set_runtime_device_type(kHygon);
        check(rt::SetDevice(0), "select Hygon device");
        using RegisterAudit = int (*)(int, unsigned long long*);
        RegisterAudit register_audit = nullptr;
        std::optional<Buffer<unsigned long long>> audit_counts;
        if (mode == "cache-audit") {
            register_audit = reinterpret_cast<RegisterAudit>(
                dlsym(RTLD_DEFAULT, "infini_hygon_cache_audit_register"));
            require(register_audit != nullptr, "load cache audit support from the InfiniOps SDK");
            audit_counts.emplace(Type::kInt64, ops::Tensor::Shape{6});
            require(register_audit(0, static_cast<unsigned long long*>(audit_counts->tensor().data())) == 0,
                    "register device cache audit counters");
        }
        rt::Stream primary = nullptr, secondary = nullptr;
        check(rt::StreamCreate(&primary), "create primary stream");
        check(rt::StreamCreate(&secondary), "create dependent stream");
        require(prof::StartWithDeviceMarkers(1, 1024) == prof::Result::kSuccess, "start capture");
        if (mode == "shapes") {
            dynamic_graph(primary, 16);
            dynamic_graph(primary, 32);
            std::cout << "validated two cold Graph builds and four steady Graph replays\n";
        } else {
            quantization(primary);
            route(primary);
            video_nsa(primary);
            mamba<float>(primary, Type::kFloat32, 1.0f);
            mamba<std::uint16_t>(primary, Type::kBFloat16, 0x3f80);
            mamba<std::uint16_t>(primary, Type::kBFloat16, 0x3f80, true);
            cache_write(primary);
            fused_cache_write(primary, false);
            fused_cache_write(primary, true);
            asynchronous_dependency(primary, secondary);
            std::cout << "validated quant/dequant, MoE route, VideoNSA, Mamba F32/BF16, cache skip, FlashMLA and cross-stream wait\n";
        }
        if (audit_counts) {
            const std::vector<unsigned long long> expected{1, 3, 1, 7, 1, 7};
            const auto& counts = audit_counts->download();
            require(register_audit(0, nullptr) == 0, "clear device cache audit counters");
            require(counts == expected, "device counters disagree with physical cache writes");
            for (auto count : counts) std::cout << count << ' ';
            std::cout << "device cache audit counts\n";
        }
        require(prof::Stop(argv[1]) == prof::Result::kSuccess, "export capture");
        check(rt::StreamDestroy(primary), "destroy primary stream");
        check(rt::StreamDestroy(secondary), "destroy dependent stream");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
