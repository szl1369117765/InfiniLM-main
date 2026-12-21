#include "event_transaction.hpp"
#include "runtime/owner_drain_fail_stop.hpp"
#include <infini/rt/device_guard.h>
#include <exception>
#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>
#include "hygon_signal.hpp"

namespace infinilm::runtime {
namespace rt = infini::rt::runtime;
namespace {
void check(rt::Error status, const char *operation) {
    if (status != rt::kSuccess)
        throw std::runtime_error(std::string(operation)+" error="+std::to_string(static_cast<long long>(status)));
}
} // namespace

EventTransaction::EventTransaction(std::shared_ptr<Runtime> runtime,
                                   rt::Stream producer, rt::Stream consumer,
                                   unsigned int event_flags, Reuse reuse)
    : runtime_(std::move(runtime)), producer_(producer), consumer_(consumer),
      flags_(event_flags), reuse_(reuse) {
    if (!runtime_) throw std::invalid_argument("EventTransaction requires a Runtime");
    check_context();
    if (reuse_ != Reuse::PerTransaction && reuse_ != Reuse::Persistent)
        throw std::invalid_argument("invalid EventTransaction reuse policy");
    infini::rt::DeviceGuard guard{runtime_->device().type(), runtime_->device().index(), true};
    if (reuse_ == Reuse::Persistent) create_event();
}

EventTransaction::~EventTransaction() noexcept {
    try { close(); } catch (...) { std::terminate(); }
}

void EventTransaction::check_context() const {
    runtime_->assertOwnerThread();
    if (runtime_->isGraphRecording() || !runtime_->ownerDrainFailStopEnabled())
        throw std::logic_error("EventTransaction requires Eager owner drain fail-stop Runtime");
}

void EventTransaction::create_event() {
    rt::Event created = nullptr;
    check(rt::EventCreateWithFlags(&created, flags_), "EventCreateWithFlags");
    event_ = created;
}

void EventTransaction::destroy_event(rt::Event &event) {
    if (event) {
        // A failed native destroy does not prove that the handle is reusable.
        const auto old = std::exchange(event, nullptr);
        check(rt::EventDestroy(old), "EventDestroy");
    }
}

bool EventTransaction::submit() {
    check_context();
    if (state_ != State::Ready)
        throw std::logic_error("EventTransaction must complete before reuse; failed/closed transactions cannot retry");
    infini::rt::DeviceGuard guard{runtime_->device().type(), runtime_->device().index(), true};
    return submit_impl();
}

bool EventTransaction::submit_on_current_device() {
    check_context();
    if (state_ != State::Ready)
        throw std::logic_error("EventTransaction must complete before reuse; failed/closed transactions cannot retry");
    return submit_impl();
}

void EventTransaction::submit_wait(bool fixed_context) {
    check_context();
    if (state_ != State::Ready)
        throw std::logic_error("EventTransaction must complete before reuse");
    if (fixed_context) {
        submit_impl(false);
    } else {
        infini::rt::DeviceGuard guard{runtime_->device().type(), runtime_->device().index(), true};
        submit_impl(false);
    }
}

bool EventTransaction::enable_signal(DeviceSignal &signal) {
    check_context();
    if (state_ != State::Ready || signal.address)
        throw std::logic_error("signal setup requires a fresh, drained binding");
#ifdef INFINILM_DTK_STREAM_SIGNAL
    if (runtime_->device().type() != Device::Type::kHygon ||
        reuse_ != Reuse::Persistent || !producer_ || !consumer_ || producer_ == consumer_)
        return false;
    infini::rt::DeviceGuard guard{runtime_->device().type(), runtime_->device().index(), true};
    void *address = nullptr;
    if (!hygon::allocate_signal(&address)) return false;
    signal.address = address;
    // Initialize before the first wait. Never rely on the allocator's contents.
    try {
        hygon::reset_signal(producer_, address);
        synchronize(producer_);
    } catch (...) { state_ = State::Failed; throw; }
    signal.generation = 0;
    return true;
#else
    return false;
#endif
}

void EventTransaction::submit_signal_wait(DeviceSignal &signal) {
    check_context();
    if (state_ != State::Ready || !signal.address)
        throw std::logic_error("signal wait requires a ready transaction");
#ifdef INFINILM_DTK_STREAM_SIGNAL
    // One outstanding submission per binding. A full consumer drain before
    // reuse makes equality unambiguous even across uint32_t wraparound.
    consumer_ready_.store(false, std::memory_order_relaxed);
    completed_at_ns_.store(0, std::memory_order_relaxed);
    completion_recorded_ = false;
    state_ = State::InFlight;
    try {
        hygon::submit_signal(producer_, consumer_, signal.address, ++signal.generation);
    } catch (...) { state_ = State::Failed; throw; }
#else
    throw std::logic_error("DTK stream signals are not available");
#endif
}

void EventTransaction::release_signal(DeviceSignal &signal) {
    if (!signal.address) return;
    if (state_ != State::Closed) throw std::logic_error("drain before releasing signal");
#ifdef INFINILM_DTK_STREAM_SIGNAL
    infini::rt::DeviceGuard guard{runtime_->device().type(), runtime_->device().index(), true};
    hygon::free_signal(signal.address);
    signal.address = nullptr;
#endif
}

bool EventTransaction::submit_impl(bool observe_ready) {
    consumer_ready_.store(false, std::memory_order_relaxed);
    completed_at_ns_.store(0, std::memory_order_relaxed);
    completion_recorded_ = false;
    state_ = State::InFlight;
    try {
        if (reuse_ == Reuse::PerTransaction) create_event();
        check(rt::EventRecord(event_, producer_), "EventRecord");
        bool ready = false;
        if (observe_ready) {
            const auto status = rt::EventQuery(event_);
            ready = status == rt::kSuccess;
            if (!ready && !rt::IsEventNotReady(status)) check(status, "EventQuery");
        }
        check(rt::StreamWaitEvent(consumer_, event_, 0), "StreamWaitEvent");
        if (reuse_ == Reuse::PerTransaction) destroy_event(event_);
        return ready;
    } catch (...) { state_ = State::Failed; throw; }
}

void EventTransaction::synchronize(rt::Stream stream) {
    try {
        const auto status = rt::StreamSynchronize(stream);
        detail::require_proven_owner_drain(true, status == rt::kSuccess);
        check(status, "StreamSynchronize");
    } catch (...) {
        detail::require_proven_owner_drain(true, false);
        throw;
    }
}

void EventTransaction::publish_consumer_completion(void *opaque) noexcept {
    auto *self = static_cast<EventTransaction *>(opaque);
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    self->completed_at_ns_.store(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count(), std::memory_order_release);
    // An observer that sees ready must also see this generation's timestamp.
    self->consumer_ready_.store(true, std::memory_order_release);
}

void EventTransaction::reset_consumer_completion() {
    check_context();
    if (state_ != State::Ready) throw std::logic_error("completion reset requires a drained transaction");
    consumer_ready_.store(false, std::memory_order_relaxed);
    completed_at_ns_.store(0, std::memory_order_relaxed);
}

void EventTransaction::refresh_consumer_completion() {
    if (!completion_event_ || !completion_recorded_ || state_ != State::InFlight
        || consumer_ready_.load(std::memory_order_acquire)) return;

    check_context();
    infini::rt::DeviceGuard guard{runtime_->device().type(), runtime_->device().index(), true};
    try {
        const auto status = rt::EventQuery(completion_event_);
        if (status == rt::kSuccess) {
            publish_consumer_completion(this);
        } else if (!rt::IsEventNotReady(status)) {
            check(status, "EventQuery consumer completion");
        }
    } catch (...) { state_ = State::Failed; throw; }
}

bool EventTransaction::consumer_ready() {
    refresh_consumer_completion();
    return consumer_ready_.load(std::memory_order_acquire);
}

uint64_t EventTransaction::completion_timestamp_ns() {
    refresh_consumer_completion();
    return completed_at_ns_.load(std::memory_order_acquire);
}

void EventTransaction::record_consumer_completion() {
    check_context();
    if (state_ != State::InFlight || completion_recorded_)
        throw std::logic_error("consumer completion requires one in-flight unmarked transaction");
    infini::rt::DeviceGuard guard{runtime_->device().type(), runtime_->device().index(), true};
    completion_recorded_ = true;
    try {
        if (runtime_->device().type() == Device::Type::kHygon) {
            // HIP host callbacks can remain queued behind unrelated GPU work
            // after this stream has completed its consumer kernel.
            if (!completion_event_) {
                rt::Event created = nullptr;
                check(rt::EventCreateWithFlags(&created, flags_), "EventCreate consumer completion");
                completion_event_ = created;
            }
            check(rt::EventRecord(completion_event_, consumer_), "EventRecord consumer completion");
        } else {
            check(rt::LaunchHostFunc(consumer_, &publish_consumer_completion, this), "LaunchHostFunc");
        }
    } catch (...) { state_ = State::Failed; throw; }
}

void EventTransaction::complete() {
    check_context();
    if (state_ == State::Ready) return;
    if (state_ != State::InFlight) throw std::logic_error("failed/closed EventTransaction cannot complete");
    infini::rt::DeviceGuard guard{runtime_->device().type(), runtime_->device().index(), true};
    if (completion_event_ && completion_recorded_
        && !consumer_ready_.load(std::memory_order_acquire)) {
        try {
            check(rt::EventSynchronize(completion_event_), "EventSynchronize consumer completion");
            publish_consumer_completion(this);
        } catch (...) { state_ = State::Failed; throw; }
    }
    synchronize(consumer_);
    state_ = State::Ready;
}

void EventTransaction::close() {
    if (state_ == State::Closed) return;
    check_context();
    infini::rt::DeviceGuard guard{runtime_->device().type(), runtime_->device().index(), true};
    if (state_ == State::Failed) {
        synchronize(producer_);
        if (consumer_ != producer_) synchronize(consumer_);
    } else if (state_ == State::InFlight) {
        synchronize(consumer_);
    }
    try {
        destroy_event(completion_event_);
        destroy_event(event_);
        state_ = State::Closed;
    } catch (...) { state_ = State::Failed; throw; }
}

} // namespace infinilm::runtime
