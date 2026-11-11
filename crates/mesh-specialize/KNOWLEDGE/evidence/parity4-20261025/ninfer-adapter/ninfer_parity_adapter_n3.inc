// N3 probes for ninfer_parity_adapter.cpp. DEVELOPMENT-ONLY parity harness tooling that uses NInfer
// internals read-only (user decisions 2026-11-08: "use the C++ for development only, while we are
// testing ... remove before we ship and package the changes"; "C3 internals: Use NInfer internals").
// NInfer source is never modified. Remove this file and its #include before shipping/packaging.
// Pin: 2c94555b8a74c3feff25df8a50b767c22961e559. Designs: n3-{fairness,drain,lifetime,retirement,
// target-distribution}.md. Included once, at file scope, after the adapter's anonymous namespace.
// Every report addition lives under report["n3"]; without an N3 flag nothing here changes output.
#include "runtime/engine/engine_core.h"
#include "runtime/engine/causal_score_core.h"
#include "runtime/engine/startup.h"
#include "models/qwen3_5/session/session.h"
#include "models/common/qwen/frontend/digest.h"
#include "core/device.h"
#include "core/buffer.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_accept.h"
#include "ops/sampling/acceptance/greedy_drafts/plan.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <deque>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <variant>

namespace n3 {

// ---------------------------------------------------------------------------------------------
// Shared private-member access (the one place it is defined). Access checking does not apply to
// names in an explicit-instantiation argument list (C++20 [temp.spec.general]/6), so Steal<Tag,
// &Class::private_member> may name a private member; the friend injected into Tag returns it.
// `auto` deduces the member-pointer type, so private nested types (Engine::Impl) are never spelled.
// Read-only use: callers only read through the returned member pointers.
// ---------------------------------------------------------------------------------------------
namespace access {
template <class Tag, auto Member> struct Steal {
    friend constexpr auto member_of(Tag) { return Member; }
};

// Engine::impl_ (include/ninfer/engine.h:113-114): std::shared_ptr<Engine::Impl>.
struct EngineImpl { friend constexpr auto member_of(EngineImpl); };
template struct Steal<EngineImpl, &ninfer::Engine::impl_>;

// shared_ptr<Impl> -> weak_ptr<void> needs only Impl* -> void*, valid on the incomplete type.
inline std::weak_ptr<void> engine_owner(const ninfer::Engine& e) { return e.*member_of(EngineImpl{}); }
inline void* engine_impl(const ninfer::Engine& e) { return (e.*member_of(EngineImpl{})).get(); }

// EngineCore<Qwen35> private members (src/runtime/engine/engine_core.h:587-593).
using Qwen35 = ninfer::runtime::InferenceInstance<ninfer::models::qwen3_5::RuntimeTypes>;
using Qwen4  = ninfer::runtime::InferenceInstance<ninfer::models::qwen4_exp::RuntimeTypes>;
using Core35 = ninfer::runtime::EngineCore<Qwen35>;
struct CoreResources { friend constexpr auto member_of(CoreResources); };
struct CoreExecutionMutex { friend constexpr auto member_of(CoreExecutionMutex); };
struct CoreQueueMutex { friend constexpr auto member_of(CoreQueueMutex); };
struct CorePending { friend constexpr auto member_of(CorePending); };
template struct Steal<CoreResources, &Core35::resources_>;
template struct Steal<CoreExecutionMutex, &Core35::execution_mutex_>;
template struct Steal<CoreQueueMutex, &Core35::queue_mutex_>;
template struct Steal<CorePending, &Core35::pending_>;

// Layout mirror of class Engine::Impl data members (src/runtime/engine/engine.cpp:144-151,186-191):
// no base, no virtuals, all data members public. Formally aliasing UB; acceptable only because
// this is dev-only, and engine_impl_mirror() checks three member addresses against the public
// accessors (engine.cpp:396-408) before any use.
struct ImplMirror {
    ninfer::EngineOptions options;
    ninfer::runtime::ActiveModel active;
    ninfer::EngineDescription description;
    ninfer::StartupReport startup;
    ninfer::ModelSamplingDefaults sampling_defaults;
    std::variant<std::monostate, std::unique_ptr<Core35>,
                 std::unique_ptr<ninfer::runtime::CausalScoreCore<Qwen35>>,
                 std::unique_ptr<ninfer::runtime::EngineCore<Qwen4>>,
                 std::unique_ptr<ninfer::runtime::CausalScoreCore<Qwen4>>>
        core;
};

inline ImplMirror& engine_impl_mirror(const ninfer::Engine& e) {
    auto* impl = static_cast<ImplMirror*>(engine_impl(e));
    if (!impl || &impl->options != &e.options() || &impl->description != &e.description() ||
        &impl->startup != &e.startup_report())
        die("n3: Engine::Impl layout mirror does not match pin 2c94555b");
    return *impl;
}
} // namespace access

// ---------------------------------------------------------------------------------------------
// --observe-prefill-schedule (fairness). Link-time -Wl,--wrap of the out-of-line
// qwen3_5::Session::start_prefill (session.h:387-388, session.cpp:285-287). EngineCore::start_prefill
// (engine_execution.inl:315-332) advances the round-robin cursor (scheduler.h:141-143) only on an
// engaged ticket, so engaged tickets are exactly the committed prefill chunks.
// ---------------------------------------------------------------------------------------------
namespace prefill_observe {
struct Event { std::uint64_t sequence, generation; std::int64_t steady_ns; };
std::mutex mutex;
std::vector<Event> events;
std::atomic<bool> enabled{false};

void begin() {
    { std::lock_guard lock(mutex); events.clear(); }
    enabled.store(true, std::memory_order_release);
}

json take() {
    enabled.store(false, std::memory_order_release);
    std::vector<Event> ev;
    { std::lock_guard lock(mutex); ev.swap(events); }
    std::vector<std::uint64_t> owners_by_seq;
    for (const auto& e : ev) owners_by_seq.push_back(e.sequence);
    std::sort(owners_by_seq.begin(), owners_by_seq.end());
    owners_by_seq.erase(std::unique(owners_by_seq.begin(), owners_by_seq.end()), owners_by_seq.end());
    json events_json = json::array(), order = json::array(), first6 = json::array();
    for (const auto& e : ev) {
        const auto owner = std::lower_bound(owners_by_seq.begin(), owners_by_seq.end(), e.sequence) -
                           owners_by_seq.begin();
        events_json.push_back({{"owner", owner}, {"sequence_id", e.sequence},
            {"sequence_generation", e.generation}, {"steady_ns", e.steady_ns}});
        order.push_back(owner);
    }
    for (std::size_t i = 0; i < order.size() && i < 6; ++i) first6.push_back(order[i]);
    return {{"source", "link-wrap qwen3_5::Session::start_prefill, engaged tickets only "
                       "(engine_execution.inl:315-332)"},
        {"owner_rule", "owner = rank of SequenceId.value; ids follow admission order (binding.cpp:269-270)"},
        {"sequence_ids", owners_by_seq}, {"events", events_json},
        {"prefill_order", order}, {"prefill_rotation", first6}};
}
} // namespace prefill_observe
} // namespace n3

using N3PrefillTicket = std::optional<ninfer::runtime::ExecutionTicket>;
// x86-64 SysV/Itanium: the member function takes (sret, this, SequenceId{2 regs}, bool); this free
// function has the same argument sequence because the 40-byte trivially-copyable optional is
// returned in memory. build-adapter.sh links with the matching -Wl,--wrap=<mangled>.
// asm labels give the exact ELF symbol names (__real_/__wrap_ + mangled) without extern "C".
N3PrefillTicket n3_real_start_prefill(ninfer::models::qwen3_5::Session*, ninfer::runtime::SequenceId, bool)
    __asm__("__real__ZN6ninfer6models7qwen3_57Session13start_prefillENS_7runtime10SequenceIdEb");
N3PrefillTicket n3_wrap_start_prefill(ninfer::models::qwen3_5::Session*, ninfer::runtime::SequenceId, bool)
    __asm__("__wrap__ZN6ninfer6models7qwen3_57Session13start_prefillENS_7runtime10SequenceIdEb");
N3PrefillTicket n3_wrap_start_prefill(ninfer::models::qwen3_5::Session* self, ninfer::runtime::SequenceId seq,
                                      bool constrained) {
    N3PrefillTicket ticket = n3_real_start_prefill(self, seq, constrained);
    if (ticket && n3::prefill_observe::enabled.load(std::memory_order_acquire)) {
        const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        std::lock_guard lock(n3::prefill_observe::mutex);
        n3::prefill_observe::events.push_back({seq.value, seq.generation, now});
    }
    return ticket;
}

// ---------------------------------------------------------------------------------------------
// --lifetime-probe, part A: interposed CUDA runtime resource ledger. NInfer links cudart shared
// (CMakeLists.txt:44) from SHARED ninfer_core (src/core/CMakeLists.txt), so these executable
// definitions take precedence and forward through dlsym(RTLD_NEXT). They always forward; counting
// runs only after --lifetime-probe sets `enabled`, so default runs and reports are unchanged.
// The call set is every resource-creating/releasing cuda* call in the pinned src/ (buffer.cu,
// device.cu, decode_graph.cpp, materializer.cpp).
// ---------------------------------------------------------------------------------------------
namespace n3::lifetime {
#define N3_LT_STR2(x) #x
#define N3_LT_STR(x) N3_LT_STR2(x)  // two levels: follows a header macro rename (e.g. _ptsz)
template <class F> F next(const char* name) {
    void* p = dlsym(RTLD_NEXT, name);
    if (!p) { std::fprintf(stderr, "n3 lifetime: missing %s\n", name); std::abort(); }
    return reinterpret_cast<F>(p);
}
std::atomic<bool> enabled{false};
struct Ledger {
    std::mutex m;
    std::unordered_map<void*, std::size_t> device, pinned, registered;
    std::unordered_map<void*, int> streams, events, graphs, execs;
    std::uint64_t device_allocs = 0, device_bytes = 0, peak_device_bytes = 0, live_device_bytes = 0;
    std::uint64_t pinned_allocs = 0, pinned_bytes = 0, live_pinned_bytes = 0;
    std::uint64_t streams_created = 0, events_created = 0, graphs_created = 0, execs_created = 0;
    std::uint64_t untracked_releases = 0;
};
Ledger ledger;
template <class Map, class V> void add(Map& m, void* k, V v) { if (k) m[k] = v; }
template <class Map> bool drop(Map& m, void* k) {
    if (!k) return true;
    auto it = m.find(k);
    if (it == m.end()) { ++ledger.untracked_releases; return false; }
    m.erase(it);
    return true;
}
std::size_t size_of(std::unordered_map<void*, std::size_t>& m, void* p) {
    if (!p || !enabled.load(std::memory_order_relaxed)) return 0;
    std::lock_guard g(ledger.m);
    const auto it = m.find(p);
    return it == m.end() ? 0 : it->second;
}
} // namespace n3::lifetime

extern "C" {
#define N3_LT_GUARD                                                                              \
    if (r != cudaSuccess || !n3::lifetime::enabled.load(std::memory_order_relaxed)) return r;   \
    std::lock_guard n3_guard(n3::lifetime::ledger.m)

cudaError_t cudaMalloc(void** p, size_t n) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(void**, size_t)>(N3_LT_STR(cudaMalloc));
    const auto r = f(p, n);
    N3_LT_GUARD;
    if (*p) {
        add(ledger.device, *p, n); ++ledger.device_allocs; ledger.device_bytes += n;
        ledger.live_device_bytes += n;
        ledger.peak_device_bytes = std::max(ledger.peak_device_bytes, ledger.live_device_bytes);
    }
    return r;
}
cudaError_t cudaFree(void* p) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(void*)>(N3_LT_STR(cudaFree));
    const std::size_t n = size_of(ledger.device, p);
    const auto r = f(p);
    N3_LT_GUARD;
    if (drop(ledger.device, p)) ledger.live_device_bytes -= n;
    return r;
}
cudaError_t cudaMallocHost(void** p, size_t n) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(void**, size_t)>(N3_LT_STR(cudaMallocHost));
    const auto r = f(p, n);
    N3_LT_GUARD;
    if (*p) { add(ledger.pinned, *p, n); ++ledger.pinned_allocs; ledger.pinned_bytes += n; ledger.live_pinned_bytes += n; }
    return r;
}
cudaError_t cudaFreeHost(void* p) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(void*)>(N3_LT_STR(cudaFreeHost));
    const std::size_t n = size_of(ledger.pinned, p);
    const auto r = f(p);
    N3_LT_GUARD;
    if (drop(ledger.pinned, p)) ledger.live_pinned_bytes -= n;
    return r;
}
cudaError_t cudaHostRegister(void* p, size_t n, unsigned int flags) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(void*, size_t, unsigned int)>(N3_LT_STR(cudaHostRegister));
    const auto r = f(p, n, flags);
    N3_LT_GUARD;
    add(ledger.registered, p, n);
    return r;
}
cudaError_t cudaHostUnregister(void* p) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(void*)>(N3_LT_STR(cudaHostUnregister));
    const auto r = f(p);
    N3_LT_GUARD;
    drop(ledger.registered, p);
    return r;
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int flags) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(cudaStream_t*, unsigned int)>(N3_LT_STR(cudaStreamCreateWithFlags));
    const auto r = f(s, flags);
    N3_LT_GUARD;
    add(ledger.streams, *s, 1); ++ledger.streams_created;
    return r;
}
cudaError_t cudaStreamDestroy(cudaStream_t s) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(cudaStream_t)>(N3_LT_STR(cudaStreamDestroy));
    const auto r = f(s);
    N3_LT_GUARD;
    drop(ledger.streams, s);
    return r;
}
cudaError_t cudaEventCreate(cudaEvent_t* e) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(cudaEvent_t*)>(N3_LT_STR(cudaEventCreate));
    const auto r = f(e);
    N3_LT_GUARD;
    add(ledger.events, *e, 1); ++ledger.events_created;
    return r;
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int flags) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(cudaEvent_t*, unsigned int)>(N3_LT_STR(cudaEventCreateWithFlags));
    const auto r = f(e, flags);
    N3_LT_GUARD;
    add(ledger.events, *e, 1); ++ledger.events_created;
    return r;
}
cudaError_t cudaEventDestroy(cudaEvent_t e) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(cudaEvent_t)>(N3_LT_STR(cudaEventDestroy));
    const auto r = f(e);
    N3_LT_GUARD;
    drop(ledger.events, e);
    return r;
}
cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(cudaStream_t, cudaGraph_t*)>(N3_LT_STR(cudaStreamEndCapture));
    const auto r = f(s, g);
    N3_LT_GUARD;
    add(ledger.graphs, *g, 1); ++ledger.graphs_created;
    return r;
}
cudaError_t cudaGraphDestroy(cudaGraph_t g) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(cudaGraph_t)>(N3_LT_STR(cudaGraphDestroy));
    const auto r = f(g);
    N3_LT_GUARD;
    drop(ledger.graphs, g);
    return r;
}
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* x, cudaGraph_t g, unsigned long long flags) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long)>(
        N3_LT_STR(cudaGraphInstantiate));
    const auto r = f(x, g, flags);
    N3_LT_GUARD;
    add(ledger.execs, *x, 1); ++ledger.execs_created;
    return r;
}
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t x) {
    using namespace n3::lifetime;
    static auto f = next<cudaError_t (*)(cudaGraphExec_t)>(N3_LT_STR(cudaGraphExecDestroy));
    const auto r = f(x);
    N3_LT_GUARD;
    drop(ledger.execs, x);
    return r;
}
#undef N3_LT_GUARD
} // extern "C"

namespace n3 {

// --lifetime-probe, part B + report. Called after the `final` snapshot with every handle released.
// engine_owner.reset() runs ~Engine -> ~Impl (engine.cpp:176) -> ~EngineCore join -> ~InferenceInstance
// (instance.h:36-43: drain, session.reset, executor.reset). The caller must not touch the Engine after.
json lifetime_teardown(std::unique_ptr<ninfer::Engine>& engine_owner) {
    const std::uint64_t context_capacity_bytes = engine_owner->startup_report().ranks.at(0).context_capacity_bytes;
    const std::weak_ptr<void> impl = access::engine_owner(*engine_owner);
    const long use_count_before = impl.use_count();
    engine_owner.reset();
    const bool expired = impl.expired();
    auto& L = lifetime::ledger;
    std::lock_guard g(L.m);
    const json after = {{"device_allocations", L.device.size()}, {"device_bytes", L.live_device_bytes},
        {"pinned_allocations", L.pinned.size()}, {"pinned_bytes", L.live_pinned_bytes},
        {"host_registrations", L.registered.size()}, {"streams", L.streams.size()},
        {"events", L.events.size()}, {"graphs", L.graphs.size()}, {"graph_execs", L.execs.size()}};
    bool all_zero = true;
    for (const auto& item : after.items()) all_zero = all_zero && item.value().get<std::uint64_t>() == 0;
    const bool non_vacuous = L.device_allocs > 0 && L.device_bytes >= context_capacity_bytes;
    return {{"development_only", true},
        {"engine_impl", {{"use_count_before_teardown", use_count_before}, {"expired_after_teardown", expired}}},
        {"cuda_ledger", {{"interposed", true}, {"after_teardown", after},
            {"cumulative", {{"device_allocations", L.device_allocs}, {"device_bytes", L.device_bytes},
                {"peak_live_device_bytes", L.peak_device_bytes}, {"pinned_allocations", L.pinned_allocs},
                {"pinned_bytes", L.pinned_bytes}, {"streams", L.streams_created}, {"events", L.events_created},
                {"graphs", L.graphs_created}, {"graph_execs", L.execs_created}}},
            {"untracked_releases", L.untracked_releases},
            {"context_capacity_bytes", context_capacity_bytes}, {"non_vacuous", non_vacuous}}},
        {"teardown_released", expired && use_count_before == 1 && all_zero &&
                                  L.untracked_releases == 0 && non_vacuous}};
}

// ---------------------------------------------------------------------------------------------
// --drain-probe wait|abandon. Each GenerationHandle keeps Engine::Impl alive (engine.cpp:89-101,
// 365-366, 381-382), so ~Engine() (engine.cpp:231) leaves the core running. The scheduler closes
// (~EngineCore, engine_core.h:101-108: stopping_, worker join -> fail_all_locked(Unavailable),
// engine_schedule.inl:907-922) only when the last handle is released.
// ---------------------------------------------------------------------------------------------
json drain_probe_run(std::unique_ptr<ninfer::Engine>& engine, const std::vector<TokenId>& ids,
                     const RequestConfig& c, const std::string& mode) {
    using clock = std::chrono::steady_clock;
    const std::weak_ptr<void> owner = access::engine_owner(*engine);
    auto pending = submit_request(*engine, ids, c);
    // Bounded state wait (no event hook exists): reset once admitted to a lane, or at 30 s.
    RuntimeStats at_reset{};
    const auto ceiling = clock::now() + std::chrono::seconds(30);
    for (;;) {
        at_reset = engine->snapshot().runtime;
        if (at_reset.running_requests > 0 || clock::now() >= ceiling) break;
        std::this_thread::yield();
    }
    json probe = {{"mode", mode}, {"requested_output_tokens", c.outputs},
        {"at_engine_destroy", {{"running_requests", at_reset.running_requests},
            {"waiting_requests", at_reset.waiting_requests},
            {"decode_ready_requests", at_reset.decode_ready_requests},
            {"terminal_pending_requests", at_reset.terminal_pending_requests}}}};
    const auto t0 = clock::now();
    engine.reset();  // ~Engine() with the request in flight
    const auto t1 = clock::now();
    probe["engine_destroy_seconds"] = std::chrono::duration<double>(t1 - t0).count();
    probe["core_alive_after_engine_destroyed"] = !owner.expired();
    if (mode == "wait") {
        try {
            json r = finish_request(*pending);  // GenerationHandle::wait()
            probe["wait_returned"] = true;
            probe["wait_error_kind"] = nullptr;
            probe["finish_reason"] = r.at("finish_reason");
            probe["generated_count"] = r.at("generated_count");
            probe["generated_token_ids"] = r.at("generated_token_ids");
            probe["engine_request_id"] = r.at("engine_request_id");
            probe["scheduling_observations"] = r.at("scheduling_observations");
        } catch (const RequestError& e) {
            probe["wait_returned"] = false;
            probe["wait_error_kind"] = request_error_kind_name(e.kind());
            probe["wait_error_message"] = e.what();
        } catch (const std::exception& e) {
            probe["wait_returned"] = false;
            probe["wait_error_kind"] = "non-RequestError";
            probe["wait_error_message"] = e.what();
        }
        // wait() moved out and destroyed the handle Impl (engine.cpp:136-140): expected false.
        probe["core_alive_after_wait"] = !owner.expired();
    }
    const auto t2 = clock::now();
    pending.reset();  // abandon: last reference -> ~Impl -> ~EngineCore (stopping_, join) -> ~InferenceInstance
    const auto t3 = clock::now();
    probe["handle_release_returned"] = true;
    probe["handle_release_seconds"] = std::chrono::duration<double>(t3 - t2).count();
    probe["scheduler_closed"] = owner.expired();
    probe["unobservable"] = {
        "per-request terminal state of an abandoned/pending request at ~EngineCore "
        "(fail_all_locked -> RequestError Unavailable 'inference engine is shutting down'; no consumer)",
        "post-teardown RuntimeStats (snapshot() needs a live Engine)"};
    const bool drained = probe.value("core_alive_after_engine_destroyed", false) &&
        probe.value("scheduler_closed", false) &&
        (mode == "abandon" || (probe.value("wait_returned", false) && probe.value("generated_count", 0) > 0));
    probe["drained"] = drained;
    probe["charged_after_drain"] = (mode == "wait" && !probe.value("wait_returned", false)) ? 1 : 0;
    return probe;
}

// ---------------------------------------------------------------------------------------------
// --retire-prefix-probe retire|control. ResourceManager::erase (context_cache/resource_manager.h:
// 577-586) through EngineCore::resources_, while waiter B holds a retained source (retain_source
// :224-240 via retain_admission_source, engine_schedule.inl:369-378,474-477). Lock order matches the
// worker: execution_mutex_ then queue_mutex_ (engine_schedule.inl:404,579,924).
// ---------------------------------------------------------------------------------------------
const char* fallback_reason_name(AdmissionFallbackReason r) {
    switch (r) {
    case AdmissionFallbackReason::None: return "None";
    case AdmissionFallbackReason::SourceInvalid: return "SourceInvalid";
    case AdmissionFallbackReason::SourceRevoked: return "SourceRevoked";
    case AdmissionFallbackReason::CostChanged: return "CostChanged";
    case AdmissionFallbackReason::CapacityLimit: return "CapacityLimit";
    case AdmissionFallbackReason::IsolatedCapacity: return "IsolatedCapacity";
    }
    return "unknown";
}

json retire_window(ninfer::Engine& engine, bool retire, std::chrono::milliseconds deadline) {
    using namespace access;
    auto& impl = engine_impl_mirror(engine);
    auto* core_ptr = std::get_if<std::unique_ptr<Core35>>(&impl.core);
    if (!core_ptr || !*core_ptr || impl.active.index() != 0)
        return {{"erase", {{"window", "unsupported"}, {"reason", "probe covers qwen3_5 generation engines only"}}}};
    auto& core = **core_ptr;
    auto& session = *std::get<0>(impl.active)->session;  // ActiveModel index 0 = qwen3_5 (startup.h:17-19)
    auto& res = core.*member_of(CoreResources{});
    const auto until = std::chrono::steady_clock::now() + deadline;
    for (;;) {
        {
            std::scoped_lock lk(core.*member_of(CoreExecutionMutex{}), core.*member_of(CoreQueueMutex{}));
            auto& pending = core.*member_of(CorePending{});
            if (!pending.empty()) {
                const auto b = (*std::max_element(pending.begin(), pending.end(),
                                   [](const auto& l, const auto& r) { return l->id < r->id; }))->id;
                if (auto held = res.retained_source(b); held && held->source.checkpoint) {
                    const auto h = *held->source.checkpoint;
                    json out;
                    out["waiter"] = {{"engine_request_id", b},
                        {"retained_checkpoint", {{"index", h.index}, {"generation", h.generation}}},
                        {"retained_reused_tokens", held->source.reused_tokens},
                        {"revocations_before", res.source_revocations(b)}};
                    bool erased = false;
                    if (retire)
                        erased = res.erase(session, h, ninfer::runtime::ReclaimRights{
                                                           ninfer::runtime::ReclaimPurpose::Execution, 0});
                    out["erase"] = {{"window", "waiting"}, {"attempted", retire}, {"returned", erased},
                        {"rights", "Execution"}, {"checkpoint_valid_after", session.valid_checkpoint(h)}};
                    out["waiter"]["revocations_after"] = res.source_revocations(b);
                    out["waiter"]["retained_after"] = res.retained_source(b).has_value();
                    return out;
                }
            }
        }
        if (std::chrono::steady_clock::now() >= until) return {{"erase", {{"window", "missed"}}}};
        std::this_thread::yield();
    }
}

// Flow: warm W (prompt P) publishes P's checkpoint; blocker K (unrelated, >=256 outputs, no reuse)
// holds the single lane; waiter B (P + y) queues with P's checkpoint retained; retire or not; wait.
json retire_prefix_probe(ninfer::Engine& engine, const std::vector<TokenId>& p,
                         const std::vector<TokenId>& blocker_prompt, const RequestConfig& base,
                         std::uint32_t max_context, const std::string& mode) {
    RequestConfig warm = base, blocker = base, waiter = base;
    warm.reuse = waiter.reuse = true;
    blocker.reuse = false;
    blocker.outputs = std::max<std::uint32_t>(base.outputs, 256);
    std::vector<TokenId> b_prompt = p;
    for (std::size_t i = 0; i < std::min<std::size_t>(16, p.size()); ++i) b_prompt.push_back(p[i]);
    if (blocker_prompt.size() + blocker.outputs > max_context || b_prompt.size() + waiter.outputs > max_context)
        die("--retire-prefix-probe prompts plus outputs exceed max-context");
    json out = {{"mode", mode}, {"waiter_prompt_rule", "P + first min(16,|P|) tokens of P"},
        {"blocker_prompt_tokens", blocker_prompt.size()}, {"waiter_prompt_tokens", b_prompt.size()}};
    const json w = run_once(engine, p, warm);
    out["warm"] = {{"engine_request_id", w.at("engine_request_id")},
        {"reused_prompt_tokens", w.at("reused_prompt_tokens")}};
    auto k = submit_request(engine, blocker_prompt, blocker);
    auto b = submit_request(engine, b_prompt, waiter);
    json snaps = json::object();
    snaps["before_retire"] = snapshot_json(engine, "before_retire");
    json window = retire_window(engine, mode == "retire", std::chrono::seconds(30));
    for (auto& [key, value] : window.items()) out[key] = value;
    const json kr = finish_request(*k);
    out["blocker"] = {{"engine_request_id", kr.at("engine_request_id")},
        {"generated_token_ids", kr.at("generated_token_ids")}};
    const GenerationResult br = b->handle.wait();
    const auto& s = br.stats;
    out["result"] = {{"engine_request_id", s.engine_request_id},
        {"generated_token_ids", br.generated_token_ids},
        {"reused_prompt_tokens", s.reused_prompt_tokens},
        {"prefix_reuse_path", static_cast<int>(s.prefix_reuse_path)},
        {"admission", {{"preferred_reused_tokens", s.admission.preferred_reused_tokens},
            {"source_wait_seconds", s.admission.source_wait_seconds},
            {"revoked_checkpoints", s.admission.revoked_checkpoints},
            {"fallback_reason", fallback_reason_name(s.admission.fallback_reason)}}}};
    if (out.contains("waiter") && out["waiter"].at("engine_request_id") != s.engine_request_id)
        out["waiter_id_mismatch"] = true;
    snaps["after_wait"] = snapshot_json(engine, "after_wait");
    out["snapshots"] = snaps;
    return out;
}

// ---------------------------------------------------------------------------------------------
// Run-mode wiring used by main().
// ---------------------------------------------------------------------------------------------
struct Flags {
    bool prefill_schedule = false, lifetime = false;
    std::string drain = "none", retire = "none";
    [[nodiscard]] bool any() const { return prefill_schedule || lifetime || drain != "none" || retire != "none"; }
};

Flags parse_run_flags(const std::map<std::string, std::string>& f, bool concurrent, std::uint32_t max_concurrency,
                      bool reuse) {
    Flags n;
    if (f.count("--observe-prefill-schedule"))
        n.prefill_schedule = to_bool(f.at("--observe-prefill-schedule"), "--observe-prefill-schedule");
    if (f.count("--lifetime-probe")) n.lifetime = to_bool(f.at("--lifetime-probe"), "--lifetime-probe");
    if (f.count("--drain-probe")) n.drain = f.at("--drain-probe");
    if (f.count("--retire-prefix-probe")) n.retire = f.at("--retire-prefix-probe");
    if (n.prefill_schedule && !concurrent) die("--observe-prefill-schedule requires --max-concurrency with --sequence");
    if (n.drain != "none" && n.drain != "wait" && n.drain != "abandon") die("--drain-probe must be none, wait or abandon");
    if (n.retire != "none" && n.retire != "retire" && n.retire != "control")
        die("--retire-prefix-probe must be none, retire or control");
    if (n.lifetime && n.drain != "none") die("--lifetime-probe and --drain-probe both destroy the Engine; run them separately");
    if (n.retire != "none" && (max_concurrency != 1 || !reuse))
        die("--retire-prefix-probe requires max-concurrency 1 and --allow-prefix-reuse true");
    return n;
}

struct Results {
    json prefill_schedule = json::array(), retire = nullptr, drain = nullptr, lifetime = nullptr;
};

// Adds report["n3"] and removes the incomplete entries the probes now cover. Called only when
// flags.any(); the report is otherwise untouched.
void attach(json& report, const Flags& n, const Results& r) {
    json out = {{"development_only", true}, {"uses_ninfer_internals", true},
        {"reference_head", "2c94555b8a74c3feff25df8a50b767c22961e559"},
        {"flags", {{"observe_prefill_schedule", n.prefill_schedule}, {"drain_probe", n.drain},
            {"lifetime_probe", n.lifetime}, {"retire_prefix_probe", n.retire}}}};
    std::vector<std::string> covered;
    if (n.prefill_schedule) { out["prefill_schedule"] = r.prefill_schedule; covered.push_back("fairness"); }
    if (n.retire != "none") { out["retire_prefix_probe"] = r.retire; covered.push_back("in flight retirement"); }
    if (n.drain != "none") { out["drain_probe"] = r.drain; covered.push_back("drain completion"); }
    if (n.lifetime) out["lifetime_probe"] = r.lifetime;
    report["n3"] = out;
    json kept = json::array();
    for (const auto& item : report["incomplete"])
        if (std::find(covered.begin(), covered.end(), item.get<std::string>()) == covered.end()) kept.push_back(item);
    report["incomplete"] = kept;
}

} // namespace n3

#include "ninfer_parity_adapter_n3_distribution.inc"
