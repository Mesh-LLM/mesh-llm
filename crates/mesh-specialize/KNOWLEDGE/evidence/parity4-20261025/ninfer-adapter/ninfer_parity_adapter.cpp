// Reference-only adapter: feeds frozen raw token IDs to the pinned NInfer Engine and reports
// the IDs it consumed and produced plus its own clocks. It emits no verdict.
// --clock-lead-us is DEVELOPMENT-ONLY parity harness tooling (equal untimed GPU clock warm-up,
// findings/parity-equal-warmup-20261107.md); remove it before shipping.
// N2 flags (--cuda-graph, --fail-at, --max-concurrency, --snapshots, --host-cache-bytes, --top-k,
// --top-p, --min-p, --presence-penalty, --frequency-penalty): DEVELOPMENT-ONLY parity harness
// tooling (user-approved 2026-11-07). Not product code; remove before shipping/packaging.
// All are default-off; without them the report keys and values are unchanged.
// See findings/ninfer-adapter-n2-20261107.md.
// N3 flags (--observe-prefill-schedule, --drain-probe, --lifetime-probe, --retire-prefix-probe,
// --dump-target-distribution): DEVELOPMENT-ONLY, use NInfer internals read-only (user decisions
// 2026-11-08). Implemented in ninfer_parity_adapter_n3.inc; output only under report["n3"].
// Remove them before shipping/packaging.
#include <ninfer/engine.h>
#include <ninfer/observability/snapshot.h>

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>
#include <dlfcn.h>

using namespace ninfer;
using nlohmann::json;

namespace {

[[noreturn]] void die(const std::string& message) { throw std::runtime_error(message); }

const char* const kFlags[] = {"--artifact", "--tokens", "--device", "--max-context",
    "--prefill-chunk", "--kv", "--speculation", "--proposal-head", "--output-tokens",
    "--temperature", "--seed", "--allow-prefix-reuse", "--stop", "--warmup-output-tokens", "--warmup", "--repetitions", "--output"};

// Optional flags. Everything after --clock-lead-us is N2 (DEVELOPMENT-ONLY, default-off).
const char* const kOptionalFlags[] = {"--sequence", "--clock-lead-us", "--cuda-graph", "--fail-at",
    "--max-concurrency", "--snapshots", "--host-cache-bytes", "--top-k", "--top-p", "--min-p",
    "--presence-penalty", "--frequency-penalty",
    // N3 (DEVELOPMENT-ONLY, NInfer internals, default-off).
    "--observe-prefill-schedule", "--drain-probe", "--lifetime-probe", "--retire-prefix-probe"};

std::map<std::string, std::string> parse_flags(int argc, char** argv) {
    std::map<std::string, std::string> flags;
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        bool ok = false;
        for (const char* name : kOptionalFlags) ok = ok || key == name;
        for (const char* name : kFlags) ok = ok || key == name;
        if (!ok) die("unknown flag " + key);
        if (i + 1 >= argc) die("missing value for " + key);
        if (!flags.emplace(key, argv[i + 1]).second) die("duplicate flag " + key);
    }
    for (const char* name : kFlags)
        if (!flags.count(name)) die(std::string("missing required flag ") + name);
    return flags;
}

std::uint64_t to_u64(const std::string& text, const char* name) {
    std::size_t used = 0;
    const auto value = std::stoull(text, &used);
    if (used != text.size()) die(std::string("bad integer for ") + name);
    return value;
}

std::int32_t to_i32(const std::string& text, const char* name) {
    std::size_t used = 0;
    const long long value = std::stoll(text, &used);
    if (used != text.size() || value < std::numeric_limits<std::int32_t>::min() ||
        value > std::numeric_limits<std::int32_t>::max())
        die(std::string("bad integer for ") + name);
    return static_cast<std::int32_t>(value);
}

float to_f32(const std::string& text, const char* name) {
    std::size_t used = 0;
    const float value = std::stof(text, &used);
    if (used != text.size()) die(std::string("bad number for ") + name);
    return value;
}

bool to_bool(const std::string& text, const char* name) {
    if (text != "true" && text != "false") die(std::string(name) + " must be true or false");
    return text == "true";
}

// RequestErrorKind enumerators, types.h:530-548.
const char* request_error_kind_name(RequestErrorKind kind) {
    switch (kind) {
    case RequestErrorKind::InvalidToolConstraint: return "InvalidToolConstraint";
    case RequestErrorKind::InvalidToolOutput: return "InvalidToolOutput";
    case RequestErrorKind::InvalidGrammar: return "InvalidGrammar";
    case RequestErrorKind::InvalidChoice: return "InvalidChoice";
    case RequestErrorKind::InvalidRegex: return "InvalidRegex";
    case RequestErrorKind::InvalidJsonSchema: return "InvalidJsonSchema";
    case RequestErrorKind::UnsupportedJsonSchema: return "UnsupportedJsonSchema";
    case RequestErrorKind::UnsatisfiableJsonSchema: return "UnsatisfiableJsonSchema";
    case RequestErrorKind::ConstraintDeadEnd: return "ConstraintDeadEnd";
    case RequestErrorKind::ContextLengthExceeded: return "ContextLengthExceeded";
    case RequestErrorKind::ThinkingBudgetCapacityInsufficient: return "ThinkingBudgetCapacityInsufficient";
    case RequestErrorKind::MediaBudgetExceeded: return "MediaBudgetExceeded";
    case RequestErrorKind::InvalidMedia: return "InvalidMedia";
    case RequestErrorKind::Overloaded: return "Overloaded";
    case RequestErrorKind::QueueTimeout: return "QueueTimeout";
    case RequestErrorKind::Cancelled: return "Cancelled";
    case RequestErrorKind::Unavailable: return "Unavailable";
    }
    return "unknown";
}

// GenerationHandle::resolved_sampling() (engine.h:47) -> ResolvedSamplingParameters (types.h:212-220).
json resolved_sampling_json(const ResolvedSamplingParameters& s) {
    return {{"temperature", s.temperature}, {"top_k", s.top_k}, {"top_p", s.top_p}, {"min_p", s.min_p},
        {"presence_penalty", s.presence_penalty}, {"frequency_penalty", s.frequency_penalty},
        {"seed", s.seed}};
}

// Engine::snapshot() (engine.h:107) -> EngineSnapshot{stamp, runtime} (observability/snapshot.h:187-194);
// RuntimeStats fields at observability/snapshot.h:38-94; pool usage at observability/resources.h:149-167
// and observability/execution.h:196-201.
json snapshot_json(const Engine& engine, const std::string& label) {
    const EngineSnapshot snap = engine.snapshot();
    const RuntimeStats& r = snap.runtime;
    json kv_pools = json::array(), context_pools = json::array();
    for (const auto& p : r.kv_pools)
        kv_pools.push_back({{"id", p.id}, {"label", p.label}, {"occupied_page_groups", p.occupied_page_groups}});
    for (const auto& p : r.context_pools)
        context_pools.push_back({{"rank", p.rank},
            {"domain", p.domain == ContextMemoryDomain::Device ? "device" : "host"},
            {"capacity_bytes", p.capacity_bytes}, {"block_bytes", p.block_bytes},
            {"live_bytes", p.live_bytes}, {"reserved_bytes", p.reserved_bytes},
            {"pending_retirement_bytes", p.pending_retirement_bytes},
            {"peak_occupied_bytes", p.peak_occupied_bytes}});
    return {{"label", label}, {"stamp_sequence", snap.stamp.sequence}, {"sampled_ns", snap.stamp.sampled_ns},
        {"runtime", {{"prompt_tokens", r.prompt_tokens}, {"generated_tokens", r.generated_tokens},
            {"computed_prefill_tokens", r.computed_prefill_tokens},
            {"committed_decode_tokens", r.committed_decode_tokens}, {"decode_rounds", r.decode_rounds},
            {"running_requests", r.running_requests}, {"prefilling_requests", r.prefilling_requests},
            {"decode_ready_requests", r.decode_ready_requests}, {"waiting_requests", r.waiting_requests},
            {"paused_requests", r.paused_requests}, {"replaying_requests", r.replaying_requests},
            {"materializing_requests", r.materializing_requests},
            {"capture_pending_requests", r.capture_pending_requests},
            {"terminal_pending_requests", r.terminal_pending_requests},
            {"preemptions", r.preemptions}, {"snapshot_restores", r.snapshot_restores},
            {"replay_restores", r.replay_restores}, {"replayed_tokens", r.replayed_tokens},
            {"root_selections", r.root_selections}, {"checkpoint_selections", r.checkpoint_selections},
            {"reused_prompt_tokens", r.reused_prompt_tokens},
            {"last_selected_frontier_tokens", r.last_selected_frontier_tokens},
            {"state_moves", r.state_moves}, {"state_forks", r.state_forks},
            {"state_restores", r.state_restores}, {"state_objects", r.state_objects},
            {"history_objects", r.history_objects}, {"pressure_spill_pages", r.pressure_spill_pages},
            {"partial_tail_cow_pages", r.partial_tail_cow_pages}, {"kv_pools", kv_pools},
            {"context_pools", context_pools}}}};
}

std::vector<TokenId> read_tokens(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) die("cannot open tokens file");
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (bytes.empty() || bytes.size() % 4 != 0) die("tokens file is not a non-empty u32 array");
    std::vector<TokenId> ids(bytes.size() / 4);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto* b = reinterpret_cast<const unsigned char*>(bytes.data()) + i * 4;
        ids[i] = static_cast<TokenId>(b[0] | (b[1] << 8) | (b[2] << 16) |
                                      (static_cast<std::uint32_t>(b[3]) << 24));
    }
    return ids;
}

json timings_json(const GenerationTimings& t) {
    return {{"prepare_seconds", t.prepare_seconds}, {"first_token_seconds", t.first_token_seconds},
        {"vision_seconds", t.vision_seconds}, {"prefill_seconds", t.prefill_seconds},
        {"decode_seconds", t.decode_seconds}, {"replay_seconds", t.replay_seconds},
        {"control_seconds", t.control_seconds}, {"prompt_wall_seconds", t.prompt_wall_seconds},
        {"generation_wall_seconds", t.generation_wall_seconds}, {"total_seconds", t.total_seconds}};
}

json engine_timing_json(const GenerationEngineTiming& t) {
    return {{"queue_wait_seconds", t.queue_wait_seconds}, {"prefill_units", t.prefill_units},
        {"decode_rounds", t.decode_rounds}, {"control_units", t.control_units}};
}

json speculative_json(const SpeculativeStats& s) {
    return {{"backend", static_cast<int>(s.backend)}, {"enabled", s.enabled},
        {"draft_window", s.draft_window}, {"rounds", s.rounds},
        {"drafted_tokens", s.drafted_tokens}, {"accepted_tokens", s.accepted_tokens}};
}

// DEVELOPMENT-ONLY: equal untimed clock warm-up. One 256-thread CTA per SM spins on
// %globaltimer in NInfer's primary context, synchronized before the measured `begin`.
const char kClockLeadPtx[] = R"(.version 8.0
.target sm_80
.address_size 64
.visible .entry clock_lead_spin(.param .u64 duration_ns)
{
 .reg .pred %p;
 .reg .b64 %rd<4>;
 ld.param.u64 %rd0, [duration_ns];
 mov.u64 %rd1, %globaltimer;
SPIN:
 mov.u64 %rd2, %globaltimer;
 sub.u64 %rd3, %rd2, %rd1;
 setp.lt.u64 %p, %rd3, %rd0;
 @%p bra SPIN;
 ret;
}
)";

class ClockLead {
    void* lib_ = nullptr;
    void* ctx_ = nullptr;
    void* module_ = nullptr;
    void* function_ = nullptr;
    int device_ = 0, sms_ = 0;
    template <class T> T sym(const char* name) {
        void* p = dlsym(lib_, name);
        if (!p) die(std::string("libcuda missing ") + name);
        return reinterpret_cast<T>(p);
    }
    static void check(int status, const char* what) {
        if (status != 0) die(std::string("clock lead ") + what + " failed: " + std::to_string(status));
    }

public:
    explicit ClockLead(int ordinal) {
        lib_ = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) die("clock lead cannot load libcuda.so.1");
        check(sym<int (*)(unsigned)>("cuInit")(0), "cuInit");
        check(sym<int (*)(int*, int)>("cuDeviceGet")(&device_, ordinal), "cuDeviceGet");
        check(sym<int (*)(int*, int, int)>("cuDeviceGetAttribute")(&sms_, 16, device_),
            "multiprocessor count");  // 16 = CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        check(sym<int (*)(void**, int)>("cuDevicePrimaryCtxRetain")(&ctx_, device_), "cuDevicePrimaryCtxRetain");
        check(sym<int (*)(void*)>("cuCtxPushCurrent_v2")(ctx_), "cuCtxPushCurrent");
        check(sym<int (*)(void**, const void*)>("cuModuleLoadData")(&module_, kClockLeadPtx), "cuModuleLoadData");
        check(sym<int (*)(void**, void*, const char*)>("cuModuleGetFunction")(&function_, module_, "clock_lead_spin"),
            "cuModuleGetFunction");
        void* popped = nullptr;
        check(sym<int (*)(void**)>("cuCtxPopCurrent_v2")(&popped), "cuCtxPopCurrent");
    }
    void spin(std::uint64_t microseconds) {
        std::uint64_t duration_ns = microseconds * 1000;
        void* params[] = {&duration_ns};
        check(sym<int (*)(void*)>("cuCtxPushCurrent_v2")(ctx_), "cuCtxPushCurrent");
        check(sym<int (*)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*,
                  void**, void**)>("cuLaunchKernel")(function_, static_cast<unsigned>(sms_), 1, 1, 256, 1, 1, 0,
                  nullptr, params, nullptr),
            "cuLaunchKernel");
        check(sym<int (*)()>("cuCtxSynchronize")(), "cuCtxSynchronize");
        void* popped = nullptr;
        check(sym<int (*)(void**)>("cuCtxPopCurrent_v2")(&popped), "cuCtxPopCurrent");
    }
};

struct CapacityProbe {
    std::uint64_t minimum_bytes = 0, automatic_bytes = 0, block_bytes = 0;
    pid_t process_id = 0;
};

// NInfer exposes the minimum Context backing for a max_context only after startup. Resolve it
// with an automatic-policy engine in a child process so that fill-the-card probe allocation is
// never attributed to the measured adapter process; the child exits before the real engine.
CapacityProbe probe_context_capacity(const EngineOptions& options) {
    int fds[2];
    if (pipe(fds) != 0) die("pipe failed");
    const pid_t child = fork();
    if (child < 0) die("fork failed");
    if (child == 0) {
        close(fds[0]);
        int code = 1;
        try {
            CapacityProbe probe;
            {
                Engine engine(options);
                const auto& ranks = engine.startup_report().ranks;
                for (const auto& pool : engine.description().context_pools)
                    if (pool.rank == 0 && pool.domain == ContextMemoryDomain::Device)
                        probe.block_bytes = pool.block_bytes;
                if (ranks.size() != 1 || !probe.block_bytes) die("probe expects one device rank");
                probe.minimum_bytes   = ranks[0].minimum_context_capacity_bytes;
                probe.automatic_bytes = ranks[0].context_capacity_bytes;
            }
            probe.process_id = getpid();
            if (write(fds[1], &probe, sizeof probe) == sizeof probe) code = 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ninfer_parity_adapter probe: %s\n", e.what());
        }
        _exit(code);
    }
    close(fds[1]);
    CapacityProbe probe;
    const auto got = read(fds[0], &probe, sizeof probe);
    close(fds[0]);
    int status = 0;
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0 ||
        got != sizeof probe || !probe.minimum_bytes || probe.minimum_bytes % probe.block_bytes)
        die("context capacity probe failed");
    return probe;
}

struct RequestConfig {
    std::uint32_t outputs = 0;
    float temperature     = 0.0F;
    std::uint64_t seed    = 0;
    bool reuse = false, stop_at_eos = false;
    // N2 (DEVELOPMENT-ONLY): SamplingOverrides top_k/top_p/min_p/penalties (types.h:201-209).
    // temperature and seed above are always applied, as before N2.
    SamplingOverrides extra;
    bool record_sampling     = false;  // N2: add per-request resolved_sampling
    bool extended_scheduling = false;  // N2: add route/request id/global counters per observation
};

// One submitted request. Heap-owned so the observer callbacks (delivered by wait() on this
// thread, types.h:682-684) can hold a stable pointer while several requests are in flight.
struct PendingRequest {
    std::vector<TokenId> ids;
    std::uint32_t outputs = 0;
    json observations = json::array(), first_token = nullptr, resolved_sampling = nullptr;
    std::chrono::steady_clock::time_point begin;
    std::chrono::nanoseconds::rep enter_ns = 0;
    GenerationHandle handle;
};

std::unique_ptr<PendingRequest> submit_request(Engine& engine, const std::vector<TokenId>& ids,
                                               const RequestConfig& c) {
    auto p = std::make_unique<PendingRequest>();
    p->ids = ids;
    p->outputs = c.outputs;
    auto prompt = engine.prepare_tokens(ids, c.reuse);
    RequestOptions request;
    request.execution.requested_output_tokens = c.outputs;
    request.execution.allow_prefix_reuse = c.reuse;
    request.execution.sampling = c.extra;
    request.execution.sampling.temperature = c.temperature;
    request.execution.sampling.seed = c.seed;
    request.stop.include_model_defaults = c.stop_at_eos;
    p->begin = std::chrono::steady_clock::now();
    p->enter_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(p->begin.time_since_epoch()).count();
    PendingRequest* raw = p.get();
    const bool extended = c.extended_scheduling;
    GenerationObservationOptions observation;
    // GenerationSchedulingObservation fields: types.h:685-698.
    observation.scheduling = [raw, extended](const GenerationSchedulingObservation& o) {
        json entry = {{"transition", static_cast<int>(o.transition)},
            {"steady_ns", o.steady_ns}, {"elapsed_ns", o.elapsed_ns},
            {"request_prefill_tokens", o.request_prefill_tokens},
            {"request_decode_tokens", o.request_decode_tokens}};
        if (extended) {
            entry["route"] = static_cast<int>(o.route);
            entry["engine_request_id"] = o.engine_request_id;
            entry["preemption_index"] = o.preemption_index;
            entry["global_prefill_tokens"] = o.global_prefill_tokens;
            entry["global_decode_tokens"] = o.global_decode_tokens;
            entry["global_replayed_tokens"] = o.global_replayed_tokens;
            entry["request_replayed_tokens"] = o.request_replayed_tokens;
        }
        raw->observations.push_back(std::move(entry));
    };
    observation.first_token = [raw](const GenerationFirstTokenObservation& o) {
        raw->first_token = {{"elapsed_since_submit_seconds", o.elapsed_since_submit_seconds},
            {"queue_wait_seconds", o.queue_wait_seconds}};
    };
    p->handle = engine.submit(std::move(prompt), std::move(request), OutputConsumerMode::Aggregate, std::move(observation));
    if (c.record_sampling) p->resolved_sampling = resolved_sampling_json(p->handle.resolved_sampling());
    return p;
}

json finish_request(PendingRequest& p) {
    const GenerationResult result = p.handle.wait();
    const auto end = std::chrono::steady_clock::now();
    const auto return_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count();
    const double wall = std::chrono::duration<double>(end - p.begin).count();
    if (result.generated_token_ids.empty()) die("engine returned no generated tokens");
    const auto& s = result.stats;
    const auto& ids = p.ids;
    const auto outputs = p.outputs;
    const auto enter_ns = p.enter_ns;
    json out = {{"prompt_token_ids", ids}, {"first_kernel", nullptr},
        {"scheduling_observations", p.observations}, {"first_token_observation", p.first_token},
        {"identity_check", "incomplete: public Engine exposes reuse counts, not identity comparison outcome"},
        {"request_enter_ns", enter_ns}, {"result_return_ns", return_ns},
        {"request_wall_ns", return_ns - enter_ns}, {"requested_output_tokens", outputs},
        {"finish_reason_name", result.finish_reason == FinishReason::OutputLimit ? "length" : "other"},
        {"request_wall_seconds", wall}, {"prompt_tokens_reported", result.prompt.prompt_tokens},
        {"generated_token_ids", result.generated_token_ids},
        {"generated_count", result.generated_token_ids.size()},
        {"finish_reason", static_cast<int>(result.finish_reason)},
        {"engine_request_id", s.engine_request_id}, {"reused_prompt_tokens", s.reused_prompt_tokens},
        {"computed_prefill_tokens", s.computed_prefill_tokens},
        {"prefix_reuse_path", static_cast<int>(s.prefix_reuse_path)},
        {"timings", timings_json(s.timings)}, {"engine_timing", engine_timing_json(s.engine_timing)},
        {"speculative", speculative_json(s.speculative)}};
    if (!p.resolved_sampling.is_null()) out["resolved_sampling"] = p.resolved_sampling;
    return out;
}

json run_once(Engine& engine, const std::vector<TokenId>& ids, const RequestConfig& c) {
    return finish_request(*submit_request(engine, ids, c));
}

// N2 --fail-at capacity: a prompt of max_context+1 tokens (cycled from `ids`) must be rejected.
// RequestError (types.h:552-563) with RequestErrorKind (types.h:530-548) is recorded together with
// the stage that threw; a normal request then runs and its success is recorded.
json capacity_failure_probe(Engine& engine, const std::vector<TokenId>& ids, std::uint32_t max_context,
                            const RequestConfig& normal) {
    std::vector<TokenId> over;
    over.reserve(static_cast<std::size_t>(max_context) + 1);
    while (over.size() < static_cast<std::size_t>(max_context) + 1) over.push_back(ids[over.size() % ids.size()]);
    json probe = {{"mode", "capacity"}, {"prompt_tokens", over.size()}, {"max_context", max_context},
        {"requested_output_tokens", normal.outputs}};
    std::string stage = "prepare";
    try {
        auto prompt = engine.prepare_tokens(over, false);
        stage = "submit";
        RequestOptions request;
        request.execution.requested_output_tokens = normal.outputs;
        request.execution.allow_prefix_reuse = false;
        auto handle = engine.submit(std::move(prompt), std::move(request), OutputConsumerMode::Aggregate);
        stage = "wait";
        const auto result = handle.wait();
        probe["rejected"] = false;
        probe["request_error"] = false;
        probe["error_kind"] = nullptr;
        probe["finish_reason"] = static_cast<int>(result.finish_reason);
        probe["generated_count"] = result.generated_token_ids.size();
    } catch (const RequestError& e) {
        probe["rejected"] = true;
        probe["request_error"] = true;
        probe["error_kind"] = request_error_kind_name(e.kind());
        probe["error_kind_value"] = static_cast<int>(e.kind());
        probe["error_message"] = e.what();
        probe["error_stage"] = stage;
    } catch (const std::exception& e) {
        probe["rejected"] = true;
        probe["request_error"] = false;
        probe["error_kind"] = "non-RequestError";
        probe["error_message"] = e.what();
        probe["error_stage"] = stage;
    }
    try {
        const json next = run_once(engine, ids, normal);
        probe["next_request_succeeded"] = true;
        probe["next_request"] = {{"generated_token_ids", next.at("generated_token_ids")},
            {"generated_count", next.at("generated_count")}, {"finish_reason", next.at("finish_reason")}};
    } catch (const std::exception& e) {
        probe["next_request_succeeded"] = false;
        probe["next_request_error"] = e.what();
    }
    return probe;
}

}

#include "ninfer_parity_adapter_n3.inc"

int main(int argc, char** argv) {
    try {
        // N3 standalone op-level mode; needs no artifact or Engine.
        if (argc > 1 && std::string(argv[1]) == "--dump-target-distribution")
            return n3::distribution::main_mode(argc, argv);
        const auto f = parse_flags(argc, argv);
        auto ids = f.count("--sequence") ? std::vector<TokenId>{} : read_tokens(f.at("--tokens"));
        std::vector<std::vector<TokenId>> sequence;
        if (f.count("--sequence")) {
            std::ifstream input(f.at("--sequence"));
            if (!input) die("cannot open sequence file");
            json document;
            input >> document;
            sequence = document.at("prompts").get<std::vector<std::vector<TokenId>>>();
            if (sequence.size() < 2 || sequence.size() > 32) die("sequence requires 2..32 prompts");
            ids = sequence.front();
        }
        const auto outputs = static_cast<std::uint32_t>(to_u64(f.at("--output-tokens"), "--output-tokens"));
        const auto warmup_outputs = static_cast<std::uint32_t>(to_u64(f.at("--warmup-output-tokens"), "--warmup-output-tokens"));
        if (warmup_outputs == 0) die("--warmup-output-tokens must be positive");
        const auto max_context = static_cast<std::uint32_t>(to_u64(f.at("--max-context"), "--max-context"));
        if (outputs == 0 || ids.size() + outputs > max_context) die("tokens plus outputs exceed max-context");
        for (const auto& prompt : sequence) {
            if (prompt.empty() || prompt.size() + outputs > max_context) die("sequence exceeds max-context");
            for (const auto token : prompt) if (token < 0 || token >= 248320) die("sequence token outside vocabulary");
        }
        const auto depth = static_cast<std::uint32_t>(to_u64(f.at("--speculation"), "--speculation"));
        const std::string kv = f.at("--kv"), head = f.at("--proposal-head"), reuse_text = f.at("--allow-prefix-reuse");
        if (kv != "bf16" && kv != "fp8") die("--kv must be bf16 or fp8");
        if (head != "full" && head != "optimized") die("--proposal-head must be full or optimized");
        if (reuse_text != "true" && reuse_text != "false") die("--allow-prefix-reuse must be true or false");
        const bool reuse = reuse_text == "true";
        const std::string stop = f.at("--stop");
        if (stop != "none" && stop != "eos") die("--stop must be none or eos");
        const bool stop_at_eos = stop == "eos";

        // N2 (DEVELOPMENT-ONLY) flags; every default reproduces the pre-N2 behavior.
        const bool cuda_graph = f.count("--cuda-graph") ? to_bool(f.at("--cuda-graph"), "--cuda-graph") : true;
        const std::string fail_at = f.count("--fail-at") ? f.at("--fail-at") : "none";
        if (fail_at != "none" && fail_at != "capacity") die("--fail-at must be none or capacity");
        const auto max_concurrency = static_cast<std::uint32_t>(
            f.count("--max-concurrency") ? to_u64(f.at("--max-concurrency"), "--max-concurrency") : 1);
        if (max_concurrency < 1 || max_concurrency > 32) die("--max-concurrency must be in 1..=32");
        const bool concurrent = f.count("--max-concurrency") > 0;
        if (concurrent && sequence.empty()) die("--max-concurrency requires --sequence");
        const bool snapshots = f.count("--snapshots") ? to_bool(f.at("--snapshots"), "--snapshots") : false;
        const bool host_cache = f.count("--host-cache-bytes") > 0;
        const std::uint64_t host_cache_bytes = host_cache ? to_u64(f.at("--host-cache-bytes"), "--host-cache-bytes") : 0;
        RequestConfig config;
        json sampling_flags = json::object();
        if (f.count("--top-k")) sampling_flags["top_k"] = *(config.extra.top_k = to_i32(f.at("--top-k"), "--top-k"));
        if (f.count("--top-p")) sampling_flags["top_p"] = *(config.extra.top_p = to_f32(f.at("--top-p"), "--top-p"));
        if (f.count("--min-p")) sampling_flags["min_p"] = *(config.extra.min_p = to_f32(f.at("--min-p"), "--min-p"));
        if (f.count("--presence-penalty"))
            sampling_flags["presence_penalty"] =
                *(config.extra.presence_penalty = to_f32(f.at("--presence-penalty"), "--presence-penalty"));
        if (f.count("--frequency-penalty"))
            sampling_flags["frequency_penalty"] =
                *(config.extra.frequency_penalty = to_f32(f.at("--frequency-penalty"), "--frequency-penalty"));
        config.record_sampling = !sampling_flags.empty();
        config.extended_scheduling = concurrent;
        const bool n2_active = f.count("--cuda-graph") || fail_at != "none" || concurrent || snapshots ||
                               host_cache || config.record_sampling;
        const n3::Flags n3_flags = n3::parse_run_flags(f, concurrent, max_concurrency, reuse);
        if (n3_flags.retire != "none" && sequence.empty())
            die("--retire-prefix-probe requires --sequence (prompt 0 = shared prefix P, prompt 1 = blocker)");
        n3::Results n3_results;

        EngineOptions options;
        options.artifact_path = f.at("--artifact");
        options.device = static_cast<int>(to_u64(f.at("--device"), "--device"));
        options.max_context = max_context;
        options.prefill_chunk = static_cast<std::uint32_t>(to_u64(f.at("--prefill-chunk"), "--prefill-chunk"));
        options.max_concurrency = max_concurrency;   // EngineOptions::max_concurrency, types.h:155
        options.use_cuda_graph = cuda_graph;         // EngineOptions::use_cuda_graph, types.h:168
        // ContextCacheOptions::host_capacity_bytes, types.h:112-120 (shared Host quota).
        if (host_cache) options.context_cache.host_capacity_bytes = static_cast<std::size_t>(host_cache_bytes);
        options.kv_cache = kv == "bf16" ? KvCacheStorage::BFloat16 : KvCacheStorage::Fp8E4M3Row256;
        if (depth > 0) {
            options.speculative.backend = SpeculativeBackend::Mtp;
            options.speculative.draft_tokens = depth;
            options.speculative.proposal_head = head == "full" ? ProposalHead::Full : ProposalHead::Optimized;
        }

        const auto probe_capacity = probe_context_capacity(options);
        options.context_capacity =
            ContextCapacityPolicy::explicit_capacity(probe_capacity.minimum_bytes);
        if (n3_flags.lifetime) n3::lifetime::enabled = true;  // N3: ledger counts the measured Engine only
        auto engine_owner = std::make_unique<Engine>(std::move(options));
        Engine& engine = *engine_owner;
        // Engine::options() returns the resolved Host capacity after construction (types.h:119).
        const auto resolved_host_cache = engine.options().context_cache.host_capacity_bytes;
        const auto& budget = engine.startup_report().ranks.at(0);
        if (budget.context_capacity_bytes != probe_capacity.minimum_bytes ||
            budget.minimum_context_capacity_bytes != probe_capacity.minimum_bytes)
            die("engine did not resolve the explicit minimum Context capacity");
        const json context_capacity = {{"mode", "explicit"}, {"tokens", max_context},
            {"rule", "minimum startup working-set bytes for max_context"},
            {"explicit_bytes", probe_capacity.minimum_bytes},
            {"resolved_bytes", budget.context_capacity_bytes},
            {"minimum_bytes", budget.minimum_context_capacity_bytes},
            {"block_bytes", probe_capacity.block_bytes},
            {"runtime_reservation_bytes", budget.runtime_reservation_bytes},
            {"probe_automatic_bytes", probe_capacity.automatic_bytes},
            {"probe_process_id", probe_capacity.process_id}};
        const auto probe = engine.tokenize_text("The quick brown fox jumps over the lazy dog.");
        const float temperature = std::stof(f.at("--temperature"));
        const auto seed = to_u64(f.at("--seed"), "--seed");
        config.temperature = temperature;
        config.seed = seed;
        config.reuse = reuse;
        config.stop_at_eos = stop_at_eos;
        RequestConfig warmup_config = config;
        warmup_config.outputs = warmup_outputs;
        config.outputs = outputs;
        json snapshot_list = json::array();
        auto take_snapshot = [&](const std::string& label) {
            if (snapshots) snapshot_list.push_back(snapshot_json(engine, label));
        };
        json warmups = json::array(), reps = json::array();
        take_snapshot("before_warmup");
        for (std::uint64_t i = 0, n = to_u64(f.at("--warmup"), "--warmup"); i < n; ++i)
            warmups.push_back(run_once(engine, ids, warmup_config));
        take_snapshot("after_warmup");
        const std::uint64_t clock_lead_us =
            f.count("--clock-lead-us") ? to_u64(f.at("--clock-lead-us"), "--clock-lead-us") : 0;
        if (clock_lead_us > 20000) die("--clock-lead-us must be in 0..=20000");
        if (clock_lead_us && !sequence.empty()) die("--clock-lead-us does not cover --sequence");
        std::unique_ptr<ClockLead> clock_lead;
        if (clock_lead_us) clock_lead = std::make_unique<ClockLead>(static_cast<int>(to_u64(f.at("--device"), "--device")));
        for (std::uint64_t i = 0, n = to_u64(f.at("--repetitions"), "--repetitions"); i < n; ++i) {
            if (sequence.empty()) {
                if (clock_lead) clock_lead->spin(clock_lead_us);
                reps.push_back(run_once(engine, ids, config));
                take_snapshot("after_repetition_" + std::to_string(i));
            } else if (concurrent) {
                // N2: submit every prompt, then wait each in submission order (engine.h:88-98:
                // submit establishes queue membership synchronously; wait() consumes the result).
                std::vector<std::unique_ptr<PendingRequest>> pending;
                if (n3_flags.prefill_schedule) n3::prefill_observe::begin();
                for (const auto& prompt : sequence) pending.push_back(submit_request(engine, prompt, config));
                take_snapshot("repetition_" + std::to_string(i) + "_all_submitted");
                for (std::size_t k = 0; k < pending.size(); ++k) {
                    reps.push_back(finish_request(*pending[k]));
                    take_snapshot("repetition_" + std::to_string(i) + "_after_wait_" + std::to_string(k));
                }
                if (n3_flags.prefill_schedule) n3_results.prefill_schedule.push_back(n3::prefill_observe::take());
            } else {
                for (std::size_t k = 0; k < sequence.size(); ++k) {
                    reps.push_back(run_once(engine, sequence[k], config));
                    take_snapshot("repetition_" + std::to_string(i) + "_after_request_" + std::to_string(k));
                }
            }
        }
        if (reps.empty()) die("--repetitions must be positive");

        json failure_probe = nullptr;
        if (fail_at == "capacity") {
            take_snapshot("before_failure_probe");
            failure_probe = capacity_failure_probe(engine, ids, max_context, config);
            take_snapshot("after_failure_probe");
        }

        if (n3_flags.retire != "none") {
            take_snapshot("before_retire_prefix_probe");
            n3_results.retire = n3::retire_prefix_probe(engine, sequence.at(0), sequence.at(1), config, max_context,
                                                        n3_flags.retire);
            take_snapshot("after_retire_prefix_probe");
        }

        json cancellation = nullptr;
        if (!sequence.empty()) {
            const auto cancel_start = std::chrono::steady_clock::now();
            auto prompt = engine.prepare_tokens(sequence.front(), reuse);
            RequestOptions request;
            request.execution.requested_output_tokens = outputs;
            request.execution.allow_prefix_reuse = reuse;
            auto handle = engine.submit(std::move(prompt), std::move(request), OutputConsumerMode::Aggregate);
            const auto result = handle.wait(nullptr, CancellationView([] { return true; }));
            cancellation = {{"finish_reason", static_cast<int>(result.finish_reason)},
                {"cancelled", result.finish_reason == FinishReason::Cancelled},
                {"cancelled_requests", result.finish_reason == FinishReason::Cancelled ? 1 : 0},
                {"wall_seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - cancel_start).count()},
                {"generated_count", result.generated_token_ids.size()}};
            take_snapshot("after_cancellation");
        }
        take_snapshot("final");
        // N3 teardown probes run last; `engine` dangles afterwards and the report below does not use it.
        if (n3_flags.drain != "none") n3_results.drain = n3::drain_probe_run(engine_owner, ids, config, n3_flags.drain);
        if (n3_flags.lifetime) n3_results.lifetime = n3::lifetime_teardown(engine_owner);
        json report = {{"schema", "ninfer-parity-adapter-v1"},
            {"completed", true}, {"exit_code", 0}, {"process_id", getpid()},
            {"dispatch_count", warmups.size() + reps.size()}, {"observed_cases", reps.size()},
            {"sequence_mode", !sequence.empty()},
            {"cancellation", cancellation},
            {"incomplete", {"first-kernel CUDA event", "capacity rejection", "fairness", "drain completion", "identity-check outcome", "eviction", "in-flight retirement"}},
            {"reference_head", "2c94555b8a74c3feff25df8a50b767c22961e559"},
            {"options", {{"artifact", f.at("--artifact")}, {"device", f.at("--device")},
                {"max_context", max_context}, {"prefill_chunk", f.at("--prefill-chunk")},
                {"kv", kv}, {"speculation", depth}, {"proposal_head", head},
                {"output_tokens", outputs}, {"warmup_output_tokens", warmup_outputs}, {"temperature", temperature}, {"seed", seed},
                {"allow_prefix_reuse", reuse}, {"stop", stop}, {"clock_lead_us", clock_lead_us}, {"cuda_graph", true}, {"max_concurrency", 1}}},
            {"context_capacity", context_capacity},
            {"prompt_token_ids", ids}, {"prompt_token_count", ids.size()},
            {"tokenizer_probe", {{"text", "The quick brown fox jumps over the lazy dog."}, {"ids", probe}}},
            {"warmups", warmups}, {"repetitions", reps}};
        if (n2_active) {
            // N2 keys exist only when an N2 flag is passed, so default reports stay byte-identical.
            // options.cuda_graph / options.max_concurrency above already carry the effective values.
            report["n2"] = {{"development_only", true},
                {"cuda_graph", cuda_graph}, {"fail_at", fail_at}, {"max_concurrency", max_concurrency},
                {"concurrent_sequence", concurrent}, {"snapshots", snapshots},
                {"host_cache_bytes", host_cache ? json(host_cache_bytes) : json(nullptr)},
                {"resolved_host_cache_bytes", resolved_host_cache ? json(*resolved_host_cache) : json(nullptr)},
                {"sampling_overrides", sampling_flags}};
            report["options"]["cuda_graph"] = cuda_graph;
            report["options"]["max_concurrency"] = max_concurrency;
            if (fail_at != "none") report["failure_probe"] = failure_probe;
            if (snapshots) report["snapshots"] = snapshot_list;
        }
        if (n3_flags.any()) n3::attach(report, n3_flags, n3_results);
        const std::filesystem::path out = f.at("--output");
        const auto tmp = out.string() + ".tmp";
        {
            std::ofstream o(tmp);
            o << report.dump(1) << '\n';
            if (!o) die("write failed");
        }
        std::filesystem::rename(tmp, out);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ninfer_parity_adapter: %s\n", e.what());
        return 1;
    }
}
