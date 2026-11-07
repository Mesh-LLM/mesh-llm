// Reference-only adapter: feeds frozen raw token IDs to the pinned NInfer Engine and reports
// the IDs it consumed and produced plus its own clocks. It emits no verdict.
// --clock-lead-us is DEVELOPMENT-ONLY parity harness tooling (equal untimed GPU clock warm-up,
// findings/parity-equal-warmup-20261107.md); remove it before shipping.
#include <ninfer/engine.h>

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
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

std::map<std::string, std::string> parse_flags(int argc, char** argv) {
    std::map<std::string, std::string> flags;
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        bool ok = key == "--sequence" || key == "--clock-lead-us";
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

json run_once(Engine& engine, const std::vector<TokenId>& ids, std::uint32_t outputs,
              float temperature, std::uint64_t seed, bool reuse, bool stop_at_eos) {
    auto prompt = engine.prepare_tokens(ids, reuse);
    RequestOptions request;
    request.execution.requested_output_tokens = outputs;
    request.execution.allow_prefix_reuse = reuse;
    request.execution.sampling.temperature = temperature;
    request.execution.sampling.seed = seed;
    request.stop.include_model_defaults = stop_at_eos;
    const auto begin = std::chrono::steady_clock::now();
    const auto enter_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(begin.time_since_epoch()).count();
    json observations = json::array(), first_token = nullptr;
    GenerationObservationOptions observation;
    observation.scheduling = [&](const GenerationSchedulingObservation& o) {
        observations.push_back({{"transition", static_cast<int>(o.transition)},
            {"steady_ns", o.steady_ns}, {"elapsed_ns", o.elapsed_ns},
            {"request_prefill_tokens", o.request_prefill_tokens},
            {"request_decode_tokens", o.request_decode_tokens}});
    };
    observation.first_token = [&](const GenerationFirstTokenObservation& o) {
        first_token = {{"elapsed_since_submit_seconds", o.elapsed_since_submit_seconds},
            {"queue_wait_seconds", o.queue_wait_seconds}};
    };
    auto handle = engine.submit(std::move(prompt), std::move(request), OutputConsumerMode::Aggregate, std::move(observation));
    const GenerationResult result = handle.wait();
    const auto end = std::chrono::steady_clock::now();
    const auto return_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count();
    const double wall = std::chrono::duration<double>(end - begin).count();
    if (result.generated_token_ids.empty()) die("engine returned no generated tokens");
    const auto& s = result.stats;
    return {{"prompt_token_ids", ids}, {"first_kernel", nullptr},
        {"scheduling_observations", observations}, {"first_token_observation", first_token},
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
}

}

int main(int argc, char** argv) {
    try {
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

        EngineOptions options;
        options.artifact_path = f.at("--artifact");
        options.device = static_cast<int>(to_u64(f.at("--device"), "--device"));
        options.max_context = max_context;
        options.prefill_chunk = static_cast<std::uint32_t>(to_u64(f.at("--prefill-chunk"), "--prefill-chunk"));
        options.max_concurrency = 1;
        options.use_cuda_graph = true;
        options.kv_cache = kv == "bf16" ? KvCacheStorage::BFloat16 : KvCacheStorage::Fp8E4M3Row256;
        if (depth > 0) {
            options.speculative.backend = SpeculativeBackend::Mtp;
            options.speculative.draft_tokens = depth;
            options.speculative.proposal_head = head == "full" ? ProposalHead::Full : ProposalHead::Optimized;
        }

        const auto probe_capacity = probe_context_capacity(options);
        options.context_capacity =
            ContextCapacityPolicy::explicit_capacity(probe_capacity.minimum_bytes);
        Engine engine(std::move(options));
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
        json warmups = json::array(), reps = json::array();
        for (std::uint64_t i = 0, n = to_u64(f.at("--warmup"), "--warmup"); i < n; ++i)
            warmups.push_back(run_once(engine, ids, warmup_outputs, temperature, seed, reuse, stop_at_eos));
        const std::uint64_t clock_lead_us =
            f.count("--clock-lead-us") ? to_u64(f.at("--clock-lead-us"), "--clock-lead-us") : 0;
        if (clock_lead_us > 20000) die("--clock-lead-us must be in 0..=20000");
        if (clock_lead_us && !sequence.empty()) die("--clock-lead-us does not cover --sequence");
        std::unique_ptr<ClockLead> clock_lead;
        if (clock_lead_us) clock_lead = std::make_unique<ClockLead>(static_cast<int>(to_u64(f.at("--device"), "--device")));
        for (std::uint64_t i = 0, n = to_u64(f.at("--repetitions"), "--repetitions"); i < n; ++i) {
            if (sequence.empty()) {
                if (clock_lead) clock_lead->spin(clock_lead_us);
                reps.push_back(run_once(engine, ids, outputs, temperature, seed, reuse, stop_at_eos));
            } else {
                for (const auto& prompt : sequence)
                    reps.push_back(run_once(engine, prompt, outputs, temperature, seed, reuse, stop_at_eos));
            }
        }
        if (reps.empty()) die("--repetitions must be positive");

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
        }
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
