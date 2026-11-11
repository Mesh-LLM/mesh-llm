// N3/N5 --dump-target-distribution: DEVELOPMENT-ONLY, uses NInfer internals read-only (pin 2c94555b).
// Remove before shipping/packaging. Included from ninfer_parity_adapter_n3.inc. Design:
// n3-target-distribution.md. The production decode distribution lives only in shared memory
// (src/ops/sampling/sample/kernel.cuh:187-190,316). ops::speculative_accept_greedy_drafts
// (include/ninfer/ops/speculative_accept.h:64) runs the same sampling_normalize_support
// (src/ops/sampling/kernels/distribution.cuh:232-272) and writes column support/ids/probabilities
// into the caller-owned workspace (acceptance/kernel.cuh:436-443). With K=1 and extent=0 only
// column 0 runs, with an empty penalty overlay, so it equals ops::sample's distribution for the row.
// Each row is cross-checked: ops::sample's pick must equal the inverse-CDF pick over the dump.
namespace n3::distribution {

constexpr int kCap = ninfer::ops::sampling_detail::kSamplerCandidateCap;  // 20

// Host replica of sampling_uniform (src/ops/sampling/kernels/random.cuh:5-25) with sub = 0.
unsigned long long splitmix(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
float uniform(unsigned long long seed, int position, int purpose) {
    unsigned long long k =
        splitmix(seed ^ (static_cast<unsigned long long>(static_cast<unsigned>(position)) * 0xD1B54A32D192ED03ull));
    k = splitmix(k ^ (static_cast<unsigned long long>(static_cast<unsigned>(purpose)) << 21));
    return static_cast<float>(static_cast<unsigned>(k >> 40)) * (1.0f / 16777216.0f);
}

struct Row {
    json source;
    std::vector<std::uint16_t> logits;  // BF16 LE, physical_rows entries
    std::vector<std::int32_t> counts;   // token_domain entries
    ninfer::ops::SamplingConfig cfg;
    int position = 0;
};

ninfer::DeviceBuffer upload(ninfer::Device dev, const void* p, std::size_t n) {
    ninfer::DeviceBuffer b(dev, n);
    b.copy_from_host(p, n);
    return b;
}

std::int32_t read_i32(const ninfer::DeviceBuffer& b, std::size_t offset = 0) {
    std::int32_t v = 0;
    b.copy_to_host(&v, sizeof v, offset);
    return v;
}

json dump_row(ninfer::DeviceContext& ctx, const Row& r, int physical_rows, int token_domain) {
    using namespace ninfer;
    const auto dev = ctx.device();
    const auto exec = ctx.execution_view();
    const std::size_t row_bytes = std::size_t(physical_rows) * 2;
    // logits [physical_rows, K+1=2, B=1]; column 1 is never read with extent 0.
    std::vector<std::uint16_t> two(r.logits);
    two.resize(std::size_t(physical_rows) * 2, 0);
    auto logits2 = upload(dev, two.data(), two.size() * 2);
    auto logits1 = upload(dev, r.logits.data(), row_bytes);
    // Separate count copies: both ops atomically bump token_counts for their pick.
    auto counts_a = upload(dev, r.counts.data(), r.counts.size() * 4);
    auto counts_b = upload(dev, r.counts.data(), r.counts.size() * 4);
    const bool penalised = r.cfg.presence_penalty != 0.0f || r.cfg.frequency_penalty != 0.0f;
    ops::SamplingConfig ca = r.cfg, cb = r.cfg;
    ca.token_counts = penalised ? static_cast<std::int32_t*>(counts_a.data()) : nullptr;
    cb.token_counts = penalised ? static_cast<std::int32_t*>(counts_b.data()) : nullptr;
    auto cfg_a = upload(dev, &ca, sizeof ca), cfg_b = upload(dev, &cb, sizeof cb);
    const std::array<std::int32_t, 2> zero2{0, 0};
    const std::int32_t zero = 0, length = r.position;  // lengths = old length; only bonus RNG uses it
    auto targets = upload(dev, zero2.data(), 8), licensed = upload(dev, zero2.data(), 8);
    auto drafts = upload(dev, &zero, 4), extents = upload(dev, &zero, 4), lengths = upload(dev, &length, 4),
         anchors = upload(dev, &zero, 4), lcounts = upload(dev, &zero, 4), accepted = upload(dev, &zero, 4);

    // Fresh arena: the op's scope + alloc_bytes(256-aligned) is the first allocation, so workspace
    // offsets from select_plan are offsets into `backing` (greedy_drafts/entry.cpp:73-76).
    const auto plan = ops::greedy_drafts_detail::select_plan(token_domain, /*columns=*/2);
    if (plan.workspace.bytes == 0 || !plan.workspace.acceptance)
        die("dump-target-distribution: single-CTA route has no global dist_* for this token_domain");
    DeviceBuffer backing(dev, ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, 1, 1, 1, 1));
    MemoryArena arena(backing.span());
    Tensor tT(targets.span(), DType::I32, {2, 1}), tL(logits2.span(), DType::BF16, {physical_rows, 2, 1}),
        tD(drafts.span(), DType::I32, {1, 1}), tE(extents.span(), DType::I32, {1}),
        tLen(lengths.span(), DType::I32, {1}), tA(anchors.span(), DType::I32, {1}),
        tLic(licensed.span(), DType::I32, {2, 1}), tLc(lcounts.span(), DType::I32, {1}),
        tAcc(accepted.span(), DType::I32, {1});
    ops::speculative_accept_greedy_drafts(tT, tL, tD, tE, tLen, tA, tLic, tLc, tAcc, token_domain,
        static_cast<const ops::SamplingConfig*>(cfg_a.data()), arena, exec);
    ctx.synchronize();
    const bool greedy = !(r.cfg.temperature > 0.0f);
    std::int32_t support = 1;
    std::array<std::int32_t, kCap> ids{};
    std::array<float, kCap> probs{};
    backing.copy_to_host(ids.data(), kCap * 4, plan.workspace.dist_idx.region.offset);  // column 0 = first 20
    if (greedy) {
        probs[0] = 1.0f;  // greedy finalize writes only dist_idx[col*20] (acceptance/kernel.cuh:409-412)
    } else {
        support = read_i32(backing, plan.workspace.dist_support.region.offset);
        backing.copy_to_host(probs.data(), kCap * 4, plan.workspace.dist_prob.region.offset);
    }
    if (support < 1 || support > kCap) die("dump-target-distribution: invalid support");

    // Cross-check with production ops::sample (decode purpose) on the same row and config.
    const std::int32_t minus_one = -1;
    auto out = upload(dev, &minus_one, 4), pos = upload(dev, &length, 4);
    Tensor tL1(logits1.span(), DType::BF16, {physical_rows, 1}), tO(out.span(), DType::I32, {1}),
        tP(pos.span(), DType::I32, {1});
    DeviceBuffer sback(dev, std::max<std::size_t>(256, ops::sampling_workspace_capacity_bytes(token_domain, 1, 1)));
    MemoryArena sarena(sback.span());
    cudaEvent_t start = nullptr, stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, ctx.stream()));
    ops::sample(tL1, tO, token_domain, static_cast<const ops::SamplingConfig*>(cfg_b.data()), tP,
                ops::kSamplePurposeDecode, sarena, exec);
    CUDA_CHECK(cudaEventRecord(stop, ctx.stream()));
    ctx.synchronize();
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    const std::int32_t picked = read_i32(out);
    const float u = uniform(r.cfg.seed, r.position, ops::kSamplePurposeDecode);
    float acc = 0.0f;
    int expect = ids[support - 1];
    for (int j = 0; j < support; ++j) {
        acc += probs[j];
        if (u < acc) { expect = ids[j]; break; }
    }
    json row = r.source;
    row["greedy"] = greedy;
    row["support"] = support;
    row["ids"] = json::array();
    row["probabilities_f32"] = json::array();
    for (int j = 0; j < support; ++j) { row["ids"].push_back(ids[j]); row["probabilities_f32"].push_back(probs[j]); }
    row["sample_pick"] = picked;
    row["dumped_cdf_pick"] = expect;
    row["sample_pick_matches"] = picked == expect;
    row["sample_kernel_ns"] = static_cast<std::int64_t>(static_cast<double>(ms) * 1e6);
    return row;
}

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) die("cannot open " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Standalone mode: --dump-target-distribution <manifest.json> --device N --output <report.json>.
// Manifest schema "n5-target-distribution-input-v1" (n3-target-distribution.md, "Input and JSON shape");
// each row's logits file is verified against logits_sha256_le_bf16 before any GPU work, and
// counts[v] is built from penalty_history_token_ids.
int main_mode(int argc, char** argv) {
    std::map<std::string, std::string> f;
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        if (key != "--dump-target-distribution" && key != "--device" && key != "--output")
            die("--dump-target-distribution accepts only --device and --output, got " + key);
        if (i + 1 >= argc) die("missing value for " + key);
        if (!f.emplace(key, argv[i + 1]).second) die("duplicate flag " + key);
    }
    if (!f.count("--device") || !f.count("--output")) die("--dump-target-distribution requires --device and --output");
    const std::filesystem::path manifest_path = f.at("--dump-target-distribution");
    json manifest;
    {
        std::ifstream in(manifest_path);
        if (!in) die("cannot open distribution manifest");
        in >> manifest;
    }
    if (manifest.at("schema") != "n5-target-distribution-input-v1") die("unexpected manifest schema");
    const int physical_rows = manifest.at("physical_rows").get<int>();
    const int token_domain = manifest.at("token_domain").get<int>();
    if (token_domain < 1 || token_domain > physical_rows) die("token_domain must be in [1, physical_rows]");
    const json& c = manifest.at("config");
    ninfer::ops::SamplingConfig base;
    base.temperature = c.at("temperature").get<float>();
    base.top_k = c.at("top_k").get<std::int32_t>();
    base.top_p = c.at("top_p").get<float>();
    base.min_p = c.at("min_p").get<float>();
    base.presence_penalty = c.at("presence_penalty").get<float>();
    base.frequency_penalty = c.at("frequency_penalty").get<float>();

    // Load and verify every row before touching the GPU.
    std::vector<Row> rows;
    for (const auto& entry : manifest.at("rows")) {
        Row r;
        const auto path = manifest_path.parent_path() / entry.at("logits_file").get<std::string>();
        const auto bytes = read_bytes(path);
        if (bytes.size() != std::size_t(physical_rows) * 2) die("logits file size != physical_rows*2: " + path.string());
        const auto hex = ninfer::models::qwen::frontend::sha256_hex(ninfer::models::qwen::frontend::sha256(
            std::span<const std::uint8_t>(bytes.data(), bytes.size())));
        if (hex != entry.at("logits_sha256_le_bf16").get<std::string>()) die("logits sha256 mismatch: " + path.string());
        r.logits.resize(std::size_t(physical_rows));
        std::memcpy(r.logits.data(), bytes.data(), bytes.size());  // LE host (x86-64)
        r.counts.assign(std::size_t(token_domain), 0);
        const auto history = entry.at("penalty_history_token_ids").get<std::vector<std::int64_t>>();
        for (const auto id : history) {
            if (id < 0 || id >= token_domain) die("penalty history id outside token_domain");
            ++r.counts[std::size_t(id)];
        }
        r.cfg = base;
        r.cfg.seed = entry.at("seed").get<unsigned long long>();
        r.position = entry.at("logical_position").get<int>();
        r.source = {{"row", entry.at("row")}, {"kv", entry.value("kv", "")}, {"seed", r.cfg.seed},
            {"logical_position", r.position}, {"logits_sha256_le_bf16", hex}, {"history_tokens", history.size()}};
        rows.push_back(std::move(r));
    }

    ninfer::DeviceContext ctx(static_cast<int>(to_u64(f.at("--device"), "--device")));
    ctx.bind_to_current_thread();
    json out_rows = json::array();
    bool all_match = true;
    std::int64_t kernel_ns_total = 0;
    for (const auto& r : rows) {
        json row = dump_row(ctx, r, physical_rows, token_domain);
        all_match = all_match && row.at("sample_pick_matches").get<bool>();
        kernel_ns_total += row.at("sample_kernel_ns").get<std::int64_t>();
        out_rows.push_back(std::move(row));
    }
    const json report = {{"schema", "ninfer-n5-target-distribution-v1"},
        {"n3", {{"development_only", true}, {"uses_ninfer_internals", true},
            {"ninfer_head", "2c94555b8a74c3feff25df8a50b767c22961e559"},
            {"op", "speculative_accept_greedy_drafts[K=1,extent=0] column0"},
            {"token_domain", token_domain}, {"physical_rows", physical_rows}, {"config", c},
            {"manifest", manifest_path.string()}, {"rows", out_rows},
            {"derived", {{"rows", out_rows.size()}, {"all_sample_picks_match", all_match},
                {"sample_kernel_ns_total", kernel_ns_total}}}}}};
    const std::filesystem::path out = f.at("--output");
    const auto tmp = out.string() + ".tmp";
    {
        std::ofstream o(tmp);
        o << report.dump(1) << '\n';
        if (!o) die("write failed");
    }
    std::filesystem::rename(tmp, out);
    return 0;
}

} // namespace n3::distribution
