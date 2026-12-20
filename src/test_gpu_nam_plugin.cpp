// GPU NAM plugin processor tests: the inline CPU engine produces finite,
// non-trivial amped audio and bypass passes the dry signal; the opt-in GPU engine
// activates (with a device), produces blocks, populates gpu_status, and reproduces
// the CPU engine within tolerance; the Engine switch is live and stays finite at a
// fixed latency; and load_model() rebuilds the engines without NaNs. GPU cases
// permit absent devices on the legacy compatibility lane; explicit stamped
// validation requires a functioning GPU provider.

#include <catch2/catch_test_macros.hpp>

#include <pulp/audio/audio_file.hpp>
#include <pulp/format/headless.hpp>
#include <pulp/render/gpu_compute.hpp>
#include <pulp/midi/buffer.hpp>
#include <pulp/state/store.hpp>

#include <filesystem>

#include "gpu_nam_processor.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <new>
#include <chrono>
#include <cmath>
#include <fstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace pulp::examples;

// Allocation probe for the reset tests: counts operator new on the arming thread
// only, so the processor's worker thread cannot trip it.
namespace {
thread_local bool g_plugin_count_allocs = false;
std::atomic<long> g_plugin_allocs{0};

std::string slim_container_nam(float lo, float hi);
}  // namespace
void* operator new(std::size_t n) {
    if (g_plugin_count_allocs)
        g_plugin_allocs.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

// Render nblocks of `block` samples through the host, with the FIRST block's
// channel 0/1 supplied by `first_block` (rest zero), and collect channel 0.
std::vector<float> render(pulp::format::HeadlessHost& host, std::size_t block,
                          int nblocks, const std::vector<float>& first_block) {
    std::vector<float> out_all;
    std::vector<float> in_l(block, 0.0f), in_r(block, 0.0f), out_l(block), out_r(block);
    for (int b = 0; b < nblocks; ++b) {
        std::fill(in_l.begin(), in_l.end(), 0.0f);
        std::fill(in_r.begin(), in_r.end(), 0.0f);
        if (b == 0)
            for (std::size_t i = 0; i < block && i < first_block.size(); ++i)
                in_l[i] = in_r[i] = first_block[i];
        const float* ip[2] = {in_l.data(), in_r.data()};
        float* op[2] = {out_l.data(), out_r.data()};
        pulp::audio::BufferView<const float> iv(ip, 2, block);
        pulp::audio::BufferView<float> ov(op, 2, block);
        host.process(ov, iv);
        out_all.insert(out_all.end(), out_l.begin(), out_l.end());
    }
    return out_all;
}

std::vector<float> sine(std::size_t n, float freq = 0.06f, float amp = 0.5f) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = amp * std::sin(freq * static_cast<float>(i));
    return v;
}

std::size_t find_dry_lag(const std::vector<float>& out, const std::vector<float>& probe) {
    std::size_t best_d = 0;
    double best_err = 1e300;
    for (std::size_t d = 0; d + probe.size() <= out.size(); ++d) {
        double e = 0;
        for (std::size_t i = 0; i < probe.size(); ++i) {
            const double diff = static_cast<double>(out[d + i]) - probe[i];
            e += diff * diff;
        }
        if (e < best_err) { best_err = e; best_d = d; }
    }
    return best_d;
}

// Best normalized cross-correlation of `a` against `b` over a steady-state window
// [skip, skip+len), searching b's offset across ±max_lag samples. A startup
// transport miss can globally shift one stream by a whole block relative to the
// other; the lag search finds that uniform shift so a genuine per-sample match
// scores high regardless of the constant offset.
double best_lag_xcorr(const std::vector<float>& a, const std::vector<float>& b,
                      std::size_t skip, std::size_t len, int max_lag) {
    double best = -1.0;
    for (int d = -max_lag; d <= max_lag; ++d) {
        double sxy = 0, sxx = 0, syy = 0;
        std::size_t scored = 0;
        for (std::size_t i = 0; i < len; ++i) {
            const long ia = static_cast<long>(skip + i);
            const long ib = ia + d;
            if (ia < 0 || ib < 0 || ia >= static_cast<long>(a.size())
                || ib >= static_cast<long>(b.size()))
                continue;
            const double x = a[static_cast<std::size_t>(ia)], y = b[static_cast<std::size_t>(ib)];
            sxy += x * y; sxx += x * x; syy += y * y; ++scored;
        }
        if (scored > 0) best = std::max(best, sxy / std::sqrt(sxx * syy + 1e-30));
    }
    return best;
}

// Drive the processor directly (so we can read gpu_engine_active()).
struct Driver {
    GpuNamProcessor& proc;
    std::size_t block;
    pulp::midi::MidiBuffer mi, mo;
    pulp::format::ProcessContext pctx;
    std::vector<float> in_l, in_r, out_l, out_r;
    Driver(GpuNamProcessor& p, std::size_t b, double sr)
        : proc(p), block(b), in_l(b, 0.0f), in_r(b, 0.0f), out_l(b), out_r(b) {
        pctx.sample_rate = sr;
        pctx.num_samples = static_cast<int>(b);
    }
    // Runs one block in place: out_l/out_r hold the result. Allocation-free, so
    // a test can count the processor's own allocations around it.
    void process_block(const std::vector<float>& in) {
        for (std::size_t i = 0; i < block; ++i) in_l[i] = in_r[i] = i < in.size() ? in[i] : 0.0f;
        const float* ip[2] = {in_l.data(), in_r.data()};
        float* op[2] = {out_l.data(), out_r.data()};
        pulp::audio::BufferView<const float> iv(ip, 2, block);
        pulp::audio::BufferView<float> ov(op, 2, block);
        proc.process(ov, iv, mi, mo, pctx);
    }
    std::vector<float> block_io(const std::vector<float>& in, int sleep_ms) {
        process_block(in);
        if (sleep_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
        return {out_l.begin(), out_l.end()};
    }
    void pump(int nblocks, int sleep_ms) {
        static const std::vector<float> z;
        for (int b = 0; b < nblocks; ++b) block_io(z, sleep_ms);
    }
};

template <class F>
bool pump_until(Driver& d, int max_iter, int sleep_ms, F pred) {
    for (int i = 0; i < max_iter && !pred(); ++i) d.pump(1, sleep_ms);
    return pred();
}

// True when this machine has a GPU device the engine can use. The GPU tests
// below skip only when there is none; with a device present, an engine that
// fails to come up is a failure, not a skip.
bool gpu_device_present() {
    static const bool present = [] {
        auto g = pulp::render::GpuCompute::create();
        return g && g->initialize_standalone();
    }();
    return present;
}

void prepare_proc(GpuNamProcessor& proc, pulp::state::StateStore& store, double sr,
                  std::size_t block, float engine) {
    proc.set_state_store(&store);
    proc.define_parameters(store);
    store.set_value(kInputGain, 0.0f);
    store.set_value(kOutputGain, 0.0f);
    store.set_value(kMix, 100.0f);
    store.set_value(kBypass, 0.0f);
    store.set_value(kEngine, engine);
    pulp::format::PrepareContext ctx;
    ctx.sample_rate = sr;
    ctx.max_buffer_size = static_cast<int>(block);
    ctx.input_channels = 2;
    ctx.output_channels = 2;
    proc.prepare(ctx);
}

// Run `nblocks` of the per-block signal `sig` through a fresh CPU-engine
// processor, applying `setup(store)` on top of the neutral defaults, and return
// the concatenated channel-0 output. Isolates a single DSP stage under test.
template <class Setup>
std::vector<float> run_cpu(double sr, std::size_t block, int nblocks,
                           const std::vector<float>& sig, Setup setup) {
    GpuNamProcessor proc;
    pulp::state::StateStore store;
    proc.set_state_store(&store);
    proc.define_parameters(store);
    store.set_value(kInputGain, 0.0f);
    store.set_value(kOutputGain, 0.0f);
    store.set_value(kMix, 100.0f);
    store.set_value(kBypass, 0.0f);
    store.set_value(kEngine, 0.0f);
    setup(store);
    pulp::format::PrepareContext ctx;
    ctx.sample_rate = sr;
    ctx.max_buffer_size = static_cast<int>(block);
    ctx.input_channels = 2;
    ctx.output_channels = 2;
    proc.prepare(ctx);
    Driver d(proc, block, sr);
    std::vector<float> out;
    for (int b = 0; b < nblocks; ++b) {
        const auto o = d.block_io(sig, 0);
        out.insert(out.end(), o.begin(), o.end());
    }
    proc.release();
    return out;
}

// Stream a continuous signal through a fresh CPU-engine processor in host blocks
// of `hblock` samples (final chunk = remainder), each process() call using the
// chunk's real width, and return channel-0 output with the processor's reported
// latency trimmed so different host-block schedules line up sample-for-sample.
// The point: exercise the re-block FIFO with host blocks that are NOT the
// internal block size, the case a 512-aligned test never hits.
std::vector<float> run_stream_cpu(double sr, std::size_t hblock,
                                  const std::vector<float>& sig) {
    GpuNamProcessor proc;
    pulp::state::StateStore store;
    prepare_proc(proc, store, sr, hblock, /*engine=*/0.0f);
    std::vector<float> out;
    out.reserve(sig.size());
    std::vector<float> in_l(hblock), in_r(hblock), out_l(hblock), out_r(hblock);
    pulp::midi::MidiBuffer mi, mo;
    pulp::format::ProcessContext pctx;
    pctx.sample_rate = sr;
    for (std::size_t off = 0; off < sig.size(); off += hblock) {
        const std::size_t n = std::min(hblock, sig.size() - off);
        for (std::size_t i = 0; i < n; ++i) in_l[i] = in_r[i] = sig[off + i];
        const float* ip[2] = {in_l.data(), in_r.data()};
        float* op[2] = {out_l.data(), out_r.data()};
        pulp::audio::BufferView<const float> iv(ip, 2, n);
        pulp::audio::BufferView<float> ov(op, 2, n);
        pctx.num_samples = static_cast<int>(n);
        proc.process(ov, iv, mi, mo, pctx);
        for (std::size_t i = 0; i < n; ++i) out.push_back(out_l[i]);
    }
    const int lat = proc.latency_samples();
    proc.release();
    if (lat > 0 && static_cast<std::size_t>(lat) < out.size())
        out.erase(out.begin(), out.begin() + lat);
    return out;
}

// Write a mono IR WAV so load_ir() has a real file to decode.
void write_ir_wav(const std::string& path, const std::vector<float>& samples,
                  std::uint32_t sr = 48000) {
    pulp::audio::AudioFileData d;
    d.sample_rate = sr;
    d.channels = {samples};
    REQUIRE(pulp::audio::write_wav_file(path, d));
}

// Like run_stream_cpu but loads `ir_path` before prepare() (so the IR is built
// synchronously and the first block has it). Empty path = no IR.
std::vector<float> run_stream_cpu_ir(double sr, std::size_t hblock,
                                     const std::vector<float>& sig,
                                     const std::string& ir_path) {
    GpuNamProcessor proc;
    pulp::state::StateStore store;
    proc.set_state_store(&store);
    proc.define_parameters(store);
    store.set_value(kInputGain, 0.0f);
    store.set_value(kOutputGain, 0.0f);
    store.set_value(kMix, 100.0f);
    store.set_value(kBypass, 0.0f);
    store.set_value(kEngine, 0.0f);
    if (!ir_path.empty()) proc.load_ir(ir_path);
    pulp::format::PrepareContext ctx;
    ctx.sample_rate = sr;
    ctx.max_buffer_size = static_cast<int>(hblock);
    ctx.input_channels = 2;
    ctx.output_channels = 2;
    proc.prepare(ctx);
    std::vector<float> out;
    out.reserve(sig.size());
    std::vector<float> in_l(hblock), in_r(hblock), out_l(hblock), out_r(hblock);
    pulp::midi::MidiBuffer mi, mo;
    pulp::format::ProcessContext pctx;
    pctx.sample_rate = sr;
    for (std::size_t off = 0; off < sig.size(); off += hblock) {
        const std::size_t n = std::min(hblock, sig.size() - off);
        for (std::size_t i = 0; i < n; ++i) in_l[i] = in_r[i] = sig[off + i];
        const float* ip[2] = {in_l.data(), in_r.data()};
        float* op[2] = {out_l.data(), out_r.data()};
        pulp::audio::BufferView<const float> iv(ip, 2, n);
        pulp::audio::BufferView<float> ov(op, 2, n);
        pctx.num_samples = static_cast<int>(n);
        proc.process(ov, iv, mi, mo, pctx);
        for (std::size_t i = 0; i < n; ++i) out.push_back(out_l[i]);
    }
    const int lat = proc.latency_samples();
    proc.release();
    if (lat > 0 && static_cast<std::size_t>(lat) < out.size())
        out.erase(out.begin(), out.begin() + lat);
    return out;
}

// Load `model_path` (and optionally `ir_path`) BEFORE prepare() so both are built
// synchronously and active on the first block, then stream `sig` through the full
// CPU-engine processor with the noise gate OFF (so the check measures the model +
// IR path, not gating). Returns channel-0 output with reported latency trimmed.
std::vector<float> run_stream_cpu_model_ir(double sr, std::size_t hblock,
                                           const std::vector<float>& sig,
                                           const std::string& model_path,
                                           const std::string& ir_path) {
    GpuNamProcessor proc;
    pulp::state::StateStore store;
    proc.set_state_store(&store);
    proc.define_parameters(store);
    store.set_value(kInputGain, 0.0f);
    store.set_value(kOutputGain, 0.0f);
    store.set_value(kMix, 100.0f);
    store.set_value(kBypass, 0.0f);
    store.set_value(kEngine, 0.0f);
    store.set_value(kNoiseGateActive, 0.0f);
    if (!model_path.empty()) proc.load_model(model_path);
    if (!ir_path.empty()) proc.load_ir(ir_path);
    pulp::format::PrepareContext ctx;
    ctx.sample_rate = sr;
    ctx.max_buffer_size = static_cast<int>(hblock);
    ctx.input_channels = 2;
    ctx.output_channels = 2;
    proc.prepare(ctx);
    std::vector<float> out;
    out.reserve(sig.size());
    std::vector<float> in_l(hblock), in_r(hblock), out_l(hblock), out_r(hblock);
    pulp::midi::MidiBuffer mi, mo;
    pulp::format::ProcessContext pctx;
    pctx.sample_rate = sr;
    for (std::size_t off = 0; off < sig.size(); off += hblock) {
        const std::size_t n = std::min(hblock, sig.size() - off);
        for (std::size_t i = 0; i < n; ++i) in_l[i] = in_r[i] = sig[off + i];
        const float* ip[2] = {in_l.data(), in_r.data()};
        float* op[2] = {out_l.data(), out_r.data()};
        pulp::audio::BufferView<const float> iv(ip, 2, n);
        pulp::audio::BufferView<float> ov(op, 2, n);
        pctx.num_samples = static_cast<int>(n);
        proc.process(ov, iv, mi, mo, pctx);
        for (std::size_t i = 0; i < n; ++i) out.push_back(out_l[i]);
    }
    const int lat = proc.latency_samples();
    proc.release();
    if (lat > 0 && static_cast<std::size_t>(lat) < out.size())
        out.erase(out.begin(), out.begin() + lat);
    return out;
}

double signal_rms(const std::vector<float>& v) {
    if (v.empty()) return 0.0;
    double acc = 0.0;
    for (float x : v) acc += static_cast<double>(x) * static_cast<double>(x);
    return std::sqrt(acc / static_cast<double>(v.size()));
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

// A guitar-like drive: a 220 Hz tone with light 2nd/3rd harmonics at ~0.4 peak, so
// a real amp model has something to shape and the (disabled) gate is irrelevant.
std::vector<float> drive_signal(double sr, std::size_t n) {
    std::vector<float> s(n);
    const double w = 2.0 * 3.14159265358979323846 * 220.0 / sr;
    for (std::size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i);
        s[i] = static_cast<float>(0.4 * (std::sin(w * t)
                                         + 0.2 * std::sin(2.0 * w * t)
                                         + 0.1 * std::sin(3.0 * w * t)));
    }
    return s;
}

}  // namespace

TEST_CASE("GPU NAM CPU engine produces finite non-trivial amped output", "[nam]") {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    constexpr double SR = 48000.0;

    pulp::format::HeadlessHost host(create_gpu_nam);
    host.state().set_value(kInputGain, 6.0f);   // drive the amp
    host.state().set_value(kMix, 100.0f);
    host.state().set_value(kEngine, 0.0f);      // inline CPU engine
    host.state().set_value(kBypass, 0.0f);
    host.prepare(SR, static_cast<int>(BLOCK));

    const auto probe = sine(BLOCK);
    const auto out = render(host, BLOCK, 8, probe);

    double energy = 0.0;
    for (float v : out) { REQUIRE(std::isfinite(v)); energy += static_cast<double>(v) * v; }
    REQUIRE(energy > 1e-4);   // the amp produced real output
}

TEST_CASE("GPU NAM CPU engine evaluates the NAM-compatible rational tanh", "[nam]") {
    // The live CPU engine uses the same tanh mode after prepare and reload.
    GpuNamProcessor proc;
    pulp::state::StateStore store;
    prepare_proc(proc, store, 48000.0, GpuNamProcessor::kInternalBlock, /*engine=*/0.0f);
    REQUIRE(GpuNamProcessor::kCpuTanhMode == nam::TanhMode::NamRational);
    REQUIRE(proc.cpu_engine_tanh_mode() == nam::TanhMode::NamRational);
    {
        Driver d(proc, GpuNamProcessor::kInternalBlock, 48000.0);
        proc.load_model("");   // rebuilds the CPU engine on the worker
        d.pump(20, 5);
    }
    REQUIRE(proc.cpu_engine_tanh_mode() == nam::TanhMode::NamRational);

    proc.release();
}

TEST_CASE("GPU NAM bypass passes the dry signal", "[nam]") {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    constexpr double SR = 48000.0;

    pulp::format::HeadlessHost host(create_gpu_nam);
    host.state().set_value(kBypass, 1.0f);
    host.state().set_value(kMix, 100.0f);
    host.state().set_value(kInputGain, 6.0f);   // ignored on the dry path
    host.state().set_value(kEngine, 0.0f);
    host.prepare(SR, static_cast<int>(BLOCK));

    const auto probe = sine(BLOCK);
    const auto out = render(host, BLOCK, 8, probe);
    const std::size_t lag = find_dry_lag(out, probe);
    for (std::size_t i = 0; i < BLOCK; ++i)
        REQUIRE(std::abs(out[lag + i] - probe[i]) < 1e-6f);
}

TEST_CASE("GPU NAM GPU engine reproduces the CPU engine", "[nam][gpu]") {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    constexpr double SR = 48000.0;
    const int nblocks = 32;

    std::vector<float> in;
    for (int b = 0; b < nblocks; ++b) {
        for (std::size_t i = 0; i < BLOCK; ++i)
            in.push_back(0.5f * std::sin(0.06f * static_cast<float>(b * BLOCK + i)));
    }

    // Reference: the inline CPU engine.
    std::vector<float> cpu_out;
    {
        GpuNamProcessor proc;
        pulp::state::StateStore store;
        prepare_proc(proc, store, SR, BLOCK, /*engine=*/0.0f);
        Driver d(proc, BLOCK, SR);
        for (int b = 0; b < nblocks; ++b) {
            std::vector<float> blk(in.begin() + b * BLOCK, in.begin() + (b + 1) * BLOCK);
            const auto o = d.block_io(blk, 0);
            cpu_out.insert(cpu_out.end(), o.begin(), o.end());
        }
        proc.release();
    }

    GpuNamProcessor proc;
    pulp::state::StateStore store;
    prepare_proc(proc, store, SR, BLOCK, /*engine=*/1.0f);
#if defined(GPU_NAM_EXPERIMENTAL_STAMPED_WAVENET)
    // Explicit stamped validation must not turn unavailable hardware/provider
    // into a green GPU test.
    REQUIRE(proc.gpu_engine_active());
#endif
    if (!proc.gpu_engine_active()) {
        REQUIRE_FALSE(gpu_device_present());
        WARN("GPU engine unavailable — skipping GPU-vs-CPU test (CPU path still covered).");
        proc.release();
        return;
    }
    REQUIRE(proc.latency_samples() > static_cast<int>(BLOCK));  // re-block + transport delay

    std::vector<float> gpu_out;
    Driver d(proc, BLOCK, SR);
    for (int b = 0; b < nblocks; ++b) {
        std::vector<float> blk(in.begin() + b * BLOCK, in.begin() + (b + 1) * BLOCK);
        const auto o = d.block_io(blk, 12);  // let the worker produce the delayed block
        gpu_out.insert(gpu_out.end(), o.begin(), o.end());
    }

    const auto status = proc.gpu_status();
    const auto stats = proc.gpu_block_stats();
    const auto us = proc.gpu_block_us();
    INFO("worker_produced=" << stats.first << " transport_misses=" << stats.second
         << " worker_service_us=" << us.second);
    REQUIRE(status.active);
    REQUIRE(stats.first > 0);
    REQUIRE(us.second > 0.0);
    REQUIRE(status.worker_produced == stats.first);
    REQUIRE(status.worker_service_avg_us > 0.0);
#if GPU_NAM_HAS_GPU_AUDIO_CAPABILITY_REPORT
    // The plugin observes the public capability snapshot only after its
    // off-thread stack preparation. A generic NAM node is staged today; this
    // assertion deliberately does not infer or claim shared-memory execution.
    REQUIRE(status.capability_report_available);
    REQUIRE(status.capability_ready);
    REQUIRE(status.fallback_available);
    REQUIRE(status.prepared_lead_blocks == 1);
#else
    // Older SDK pins retain the existing transport path and simply have no
    // capability-report surface.
    CHECK_FALSE(status.capability_report_available);
#endif

    for (float v : gpu_out) REQUIRE(std::isfinite(v));
    double energy = 0.0;
    for (float v : gpu_out) energy += static_cast<double>(v) * v;
    REQUIRE(energy > 1e-4);

    // Both engines run the same model on the same input → the GPU reproduces the
    // CPU output. Score a steady-state window past the priming transient with a
    // ±4-block lag search (a startup miss can globally shift one stream by a
    // block); the bar is the GPU f32 path's 0.99.
    const double xc = best_lag_xcorr(gpu_out, cpu_out,
                                     /*skip=*/12 * BLOCK, /*len=*/14 * BLOCK,
                                     /*max_lag=*/4 * static_cast<int>(BLOCK));
    INFO("GPU-vs-CPU xcorr=" << xc);
    REQUIRE(xc > 0.99);
    proc.release();
}

#if defined(__APPLE__)
bool gpu_nam_test_system_has_gpu();

// The plug-in with its editor never opened: a host rendering offline, or a
// plug-in whose window is closed. Its GPU engine must still come up whenever
// the Mac has a GPU. The skip is decided by the OS's own GPU query, not by
// Pulp's GPU stack, so a stack that fails to bootstrap (no editor to register
// the device, for instance) is a failure here rather than a quiet skip.
TEST_CASE("GPU NAM with no editor open renders offline on the GPU engine", "[nam][gpu][no-editor]") {
    if (!gpu_nam_test_system_has_gpu()) {
        WARN("SKIPPED: this Mac reports no Metal device");
        return;
    }
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    constexpr double SR = 48000.0;
    GpuNamProcessor proc;
    pulp::state::StateStore store;
    prepare_proc(proc, store, SR, BLOCK, /*engine=*/1.0f);
    REQUIRE(proc.gpu_engine_active());

    Driver d(proc, BLOCK, SR);
    double energy = 0.0;
    for (int b = 0; b < 24; ++b) {
        std::vector<float> blk(BLOCK);
        for (std::size_t i = 0; i < BLOCK; ++i)
            blk[i] = 0.5f * std::sin(0.06f * static_cast<float>(b * BLOCK + i));
        for (float v : d.block_io(blk, 12)) energy += static_cast<double>(v) * v;
    }
    const auto status = proc.gpu_status();
    INFO("backend=" << status.backend << " worker_produced=" << status.worker_produced);
    REQUIRE(status.active);
    REQUIRE(status.worker_produced > 0);
    REQUIRE(energy > 1e-4);
    proc.release();
}
#endif

TEST_CASE("GPU NAM GPU engine keeps stereo channels independent on the shared device",
          "[nam][gpu]") {
    // Both channels' WaveNet forwards run on ONE shared Dawn device, each on its own
    // (block_size, instance) plan slot. Drive DISTINCT left/right signals so a plan
    // collision (e.g. both channels defaulting to instance 0) is visible: each GPU
    // channel must reproduce its OWN channel's CPU reference, not the other's. The
    // mono-in dual-mono tests can't catch this — they feed identical L/R.
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    constexpr double SR = 48000.0;
    const int nblocks = 32;

    // Distinct L/R: different frequency + phase, so cross-channel leakage decorrelates.
    std::vector<float> inL, inR;
    for (int b = 0; b < nblocks; ++b) {
        for (std::size_t i = 0; i < BLOCK; ++i) {
            const float t = static_cast<float>(b * BLOCK + i);
            inL.push_back(0.50f * std::sin(0.060f * t));
            inR.push_back(0.45f * std::sin(0.130f * t + 0.7f));
        }
    }

    long blocks = 0, misses = 0;
    auto drive = [&](float engine, std::vector<float>& oL, std::vector<float>& oR,
                     int settle_ms) -> bool {
        GpuNamProcessor proc;
        pulp::state::StateStore store;
        prepare_proc(proc, store, SR, BLOCK, engine);
        if (engine == 1.0f && !proc.gpu_engine_active()) { proc.release(); return false; }
        pulp::midi::MidiBuffer mi, mo;
        pulp::format::ProcessContext pctx;
        pctx.sample_rate = SR; pctx.num_samples = static_cast<int>(BLOCK);
        std::vector<float> l(BLOCK), r(BLOCK), ol(BLOCK), orr(BLOCK);
        for (int b = 0; b < nblocks; ++b) {
            for (std::size_t i = 0; i < BLOCK; ++i) {
                l[i] = inL[b * BLOCK + i];
                r[i] = inR[b * BLOCK + i];
            }
            const float* ip[2] = {l.data(), r.data()};
            float* op[2] = {ol.data(), orr.data()};
            pulp::audio::BufferView<const float> iv(ip, 2, BLOCK);
            pulp::audio::BufferView<float> ov(op, 2, BLOCK);
            proc.process(ov, iv, mi, mo, pctx);
            if (settle_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(settle_ms));
            oL.insert(oL.end(), ol.begin(), ol.end());
            oR.insert(oR.end(), orr.begin(), orr.end());
        }
        if (engine == 1.0f) {
            const auto s = proc.gpu_block_stats();
            blocks = static_cast<long>(s.first);
            misses = static_cast<long>(s.second);
        }
        proc.release();
        return true;
    };

    std::vector<float> cpuL, cpuR, gpuL, gpuR;
    drive(0.0f, cpuL, cpuR, 0);  // per-channel CPU reference (independent by construction)
    const bool gpu_ready = drive(1.0f, gpuL, gpuR, 12);
#if defined(GPU_NAM_EXPERIMENTAL_STAMPED_WAVENET)
    REQUIRE(gpu_ready);
#endif
    if (!gpu_ready) {
        REQUIRE_FALSE(gpu_device_present());
        WARN("GPU engine unavailable — skipping stereo-independence test (CPU path covered).");
        return;
    }
    // The compared output must be genuinely GPU-produced: a missed block is filled
    // by the per-channel INDEPENDENT CPU oracle, which would mask a GPU-side channel
    // collision (the outputs would look independent because they came from the CPU
    // fallback, not the shared device). Require the GPU produced the majority of
    // blocks so the independence claim is about the shared-device path.
    INFO("GPU blocks=" << blocks << " misses=" << misses);
    REQUIRE(blocks > 0);
    REQUIRE(misses * 2 < blocks);

    const int skip = 12 * static_cast<int>(BLOCK);
    const int len = 14 * static_cast<int>(BLOCK);
    const int maxlag = 4 * static_cast<int>(BLOCK);
    const double ll = best_lag_xcorr(gpuL, cpuL, skip, len, maxlag);  // ch0 GPU vs ch0 CPU
    const double rr = best_lag_xcorr(gpuR, cpuR, skip, len, maxlag);  // ch1 GPU vs ch1 CPU
    const double rl = best_lag_xcorr(gpuR, cpuL, skip, len, maxlag);  // ch1 GPU vs ch0 CPU (collision)
    INFO("L->L=" << ll << " R->R=" << rr << " R->L(cross)=" << rl);
    REQUIRE(ll > 0.99);   // channel 0 reproduces its own reference
    REQUIRE(rr > 0.99);   // channel 1 reproduces ITS OWN reference (the earlier defect was here)
    REQUIRE(rr > rl);     // channel 1 is not running channel 0's stream (plan-slot isolation)
}

#if !defined(GPU_NAM_EXPERIMENTAL_STAMPED_WAVENET)
TEST_CASE("GPU NAM switches Engine CPU->GPU->CPU live at fixed latency", "[nam][gpu]") {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    constexpr double SR = 48000.0;

    GpuNamProcessor proc;
    pulp::state::StateStore store;
    prepare_proc(proc, store, SR, BLOCK, /*engine=*/0.0f);
    REQUIRE_FALSE(proc.gpu_engine_active());
    const int latency = proc.latency_samples();

    Driver d(proc, BLOCK, SR);
    auto drive = [&](int nblocks, int sleep_ms) {
        double energy = 0.0;
        for (int b = 0; b < nblocks; ++b) {
            std::vector<float> in(BLOCK);
            for (std::size_t i = 0; i < BLOCK; ++i)
                in[i] = 0.5f * std::sin(0.06f * static_cast<float>(b * BLOCK + i));
            const auto o = d.block_io(in, sleep_ms);
            for (float v : o) { REQUIRE(std::isfinite(v)); energy += static_cast<double>(v) * v; }
        }
        return energy;
    };
    REQUIRE(drive(8, 0) > 1e-4);   // CPU produces audio

    store.set_value(kEngine, 1.0f);
    if (!pump_until(d, 150, 8, [&] { return proc.gpu_engine_active(); })) {
        REQUIRE_FALSE(gpu_device_present());
        WARN("GPU engine unavailable — skipping live-switch test.");
        proc.release();
        return;
    }
    REQUIRE(proc.latency_samples() == latency);   // FIXED across the switch
    REQUIRE(drive(24, 8) > 1e-4);                 // GPU produces audio, stays finite
    REQUIRE(proc.gpu_block_stats().first > 0);

    store.set_value(kEngine, 0.0f);
    REQUIRE(pump_until(d, 100, 5, [&] { return !proc.gpu_engine_active(); }));
    REQUIRE(proc.latency_samples() == latency);   // still fixed
    REQUIRE(drive(8, 0) > 1e-4);                  // CPU resumed, stays finite
    proc.release();
}

// Invalidating the host surface must fail closed: the worker may not treat the
// revoked lease as "never handed a surface" and rebuild a GPU stack on the
// node's own device. Audio keeps flowing on the CPU engine.
TEST_CASE("GPU NAM surface invalidation routes the CPU engine and builds no GPU stack",
          "[nam][gpu][surface-lease]") {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    constexpr double SR = 48000.0;

    GpuNamProcessor proc;
    pulp::state::StateStore store;
    prepare_proc(proc, store, SR, BLOCK, /*engine=*/1.0f);
    Driver d(proc, BLOCK, SR);
    if (!pump_until(d, 150, 8, [&] { return proc.gpu_engine_active(); })) {
        REQUIRE_FALSE(gpu_device_present());
        WARN("GPU engine unavailable — skipping surface invalidation test.");
        proc.release();
        return;
    }

    proc.invalidate_gpu_surface();
    REQUIRE_FALSE(proc.gpu_engine_active());
    // Give the worker ample time to observe the lease change and act on it.
    REQUIRE_FALSE(pump_until(d, 80, 8, [&] { return proc.gpu_engine_active(); }));
    CHECK(proc.gpu_backend().empty());

    double energy = 0.0;
    for (int b = 0; b < 8; ++b) {
        std::vector<float> in(BLOCK);
        for (std::size_t i = 0; i < BLOCK; ++i)
            in[i] = 0.5f * std::sin(0.06f * static_cast<float>(b * BLOCK + i));
        const auto o = d.block_io(in, 0);
        for (float v : o) { REQUIRE(std::isfinite(v)); energy += static_cast<double>(v) * v; }
    }
    REQUIRE(energy > 1e-4);   // CPU engine carries the audio
    REQUIRE_FALSE(proc.gpu_engine_active());
    proc.release();
}

#endif

TEST_CASE("GPU NAM Engine=Auto resolves once at prepare and the choice takes effect",
          "[nam][engine]") {
    // Auto (Engine==2) benchmarks the CPU at prepare and picks CPU or GPU. The
    // resolved engine must actually drive the live path — gpu_engine_active() has
    // to agree with the resolution, which proves the selection wired through.
    {
        GpuNamProcessor proc;
        pulp::state::StateStore store;
        prepare_proc(proc, store, 48000.0, 128, /*engine=*/2.0f);
        const int resolved = proc.auto_resolved_engine();
        CHECK((resolved == 0 || resolved == 1));
        CHECK(proc.gpu_engine_active() == (resolved == 1));
        proc.release();
    }
    // Manual CPU (Engine==0) always stays on the CPU, independent of any device.
    {
        GpuNamProcessor proc;
        pulp::state::StateStore store;
        prepare_proc(proc, store, 48000.0, 128, /*engine=*/0.0f);
        CHECK_FALSE(proc.gpu_engine_active());
        proc.release();
    }
}

TEST_CASE("GPU NAM dual-mono fast path stays bit-exact through channel divergence",
          "[nam]") {
    // When both channels carry identical drive (mono panned to stereo) the CPU
    // engine runs ONE NAM inference and feeds both channels. The moment the drives
    // differ it resyncs channel 1's NAM state from channel 0 and runs both. This
    // proves the whole channel-1 path — fast phase, the divergence resync, and the
    // diverged phase — is bit-identical to always inferring channel 1 independently.
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    constexpr double SR = 48000.0;
    const int mono_blocks = 6;
    const int div_blocks  = 6;
    const int nblocks = mono_blocks + div_blocks;

    std::vector<float> Lseq(nblocks * BLOCK), Rseq(nblocks * BLOCK);
    for (int b = 0; b < nblocks; ++b) {
        for (std::size_t i = 0; i < BLOCK; ++i) {
            const int n = b * static_cast<int>(BLOCK) + static_cast<int>(i);
            const float fn = static_cast<float>(n);
            if (b < mono_blocks) {                       // identical drive → fast path
                Lseq[n] = Rseq[n] = 0.4f * std::sin(0.05f * fn);
            } else {                                     // channels diverge
                Lseq[n] = 0.3f * std::cos(0.07f * fn);
                Rseq[n] = 0.35f * std::sin(0.031f * fn) + 0.1f;
            }
        }
    }

    // Feed distinct L/R through a fresh CPU-engine processor, concatenating both
    // output channels.
    auto run_stereo = [&](const std::vector<float>& L, const std::vector<float>& R,
                          std::vector<float>& outL, std::vector<float>& outR) {
        GpuNamProcessor proc;
        pulp::state::StateStore store;
        prepare_proc(proc, store, SR, BLOCK, /*engine=*/0.0f);
        REQUIRE_FALSE(proc.gpu_engine_active());
        std::vector<float> il(BLOCK), ir(BLOCK), ol(BLOCK), orr(BLOCK);
        pulp::midi::MidiBuffer mi, mo;
        pulp::format::ProcessContext pctx;
        pctx.sample_rate = SR;
        pctx.num_samples = static_cast<int>(BLOCK);
        const int nb = static_cast<int>(L.size() / BLOCK);
        for (int b = 0; b < nb; ++b) {
            for (std::size_t i = 0; i < BLOCK; ++i) {
                il[i] = L[b * BLOCK + i];
                ir[i] = R[b * BLOCK + i];
            }
            const float* ip[2] = {il.data(), ir.data()};
            float* op[2] = {ol.data(), orr.data()};
            pulp::audio::BufferView<const float> iv(ip, 2, BLOCK);
            pulp::audio::BufferView<float> ov(op, 2, BLOCK);
            proc.process(ov, iv, mi, mo, pctx);
            outL.insert(outL.end(), ol.begin(), ol.end());
            outR.insert(outR.end(), orr.begin(), orr.end());
        }
        proc.release();
    };

    std::vector<float> realL, realR;
    run_stereo(Lseq, Rseq, realL, realR);

    // Reference: feed channel 1's full input as mono. Channel 0 always infers, so
    // its output is the ground truth for what channel 1 must produce.
    std::vector<float> refL, refR;
    run_stereo(Rseq, Rseq, refL, refR);

    REQUIRE(realR.size() == refL.size());
    REQUIRE(realR.size() == static_cast<std::size_t>(nblocks) * BLOCK);

    // Channel 1 (fast path + resync + diverged inference) is bit-identical to the
    // always-inferred reference.
    for (std::size_t i = 0; i < realR.size(); ++i) {
        INFO("sample " << i);
        REQUIRE(realR[i] == refL[i]);
    }

    // Sanity: in the mono phase both output channels agree (one shared inference);
    // after divergence they genuinely differ.
    for (std::size_t i = 0; i < static_cast<std::size_t>(mono_blocks) * BLOCK; ++i)
        REQUIRE(realL[i] == realR[i]);
    double diverged = 0.0;
    for (std::size_t i = realR.size() - 2 * BLOCK; i < realR.size(); ++i)
        diverged += std::abs(realL[i] - realR[i]);
    REQUIRE(diverged > 1e-3);
}

TEST_CASE("GPU NAM CPU-only path reports zero latency and matches the re-block path",
          "[nam]") {
    // A CPU-only model (LSTM is not GPU-eligible) at matched rates with no IR has no
    // possible CPU↔GPU switch, so the re-block FIFO buys nothing — the host block
    // runs straight through the per-sample engine at ZERO added latency.
    namespace fs = std::filesystem;
    const std::string lstm = (fs::path(GPU_NAM_MODELS_DIR) / "lstm.nam").string();
    if (!fs::exists(lstm)) { WARN("missing lstm.nam fixture; skipping"); return; }

    constexpr double SR = 48000.0;

    // The direct path reports zero latency and never engages the GPU.
    {
        GpuNamProcessor proc;
        pulp::state::StateStore store;
        proc.set_state_store(&store);
        proc.define_parameters(store);
        store.set_value(kMix, 100.0f);
        store.set_value(kBypass, 0.0f);
        store.set_value(kEngine, 0.0f);
        proc.load_model(lstm);
        pulp::format::PrepareContext ctx;
        ctx.sample_rate = SR; ctx.max_buffer_size = 128;
        ctx.input_channels = 2; ctx.output_channels = 2;
        proc.prepare(ctx);
        if (proc.latency_samples() != 0) {
            WARN("lstm.nam is not " << SR << " Hz (resampling forces the FIFO); skipping");
            proc.release();
            return;
        }
        CHECK(proc.latency_samples() == 0);
        CHECK_FALSE(proc.gpu_engine_active());
        proc.release();
    }

    // Equivalence: the direct (no-IR, zero-latency) output equals the re-block path
    // running the SAME model behind an identity IR — which forces the FIFO and its
    // kInternalBlock latency — once each is trimmed by its own reported latency. The
    // NAM+tone+DC math is identical per sample; the only difference is the identity
    // convolver's FFT round-trip, so a tight tolerance rather than bit-exact.
    const auto sig = drive_signal(SR, 4096);
    const std::string id_ir =
        (fs::temp_directory_path() / "gpu_nam_f15_identity.wav").string();
    write_ir_wav(id_ir, {1.0f}, static_cast<std::uint32_t>(SR));

    // A host block that is NOT a multiple of kInternalBlock exercises the direct
    // path's variable-width handling.
    const auto direct = run_stream_cpu_model_ir(SR, 100, sig, lstm, "");
    const auto reblock = run_stream_cpu_model_ir(SR, 100, sig, lstm, id_ir);
    std::filesystem::remove(id_ir);

    REQUIRE(all_finite(direct));
    REQUIRE(signal_rms(direct) > 1e-4);                 // the amp produced real output
    const std::size_t cmp = std::min(direct.size(), reblock.size());
    REQUIRE(cmp > 2048);
    double max_abs = 0.0;
    for (std::size_t i = 0; i < cmp; ++i)
        max_abs = std::max(max_abs,
                           std::abs(static_cast<double>(direct[i]) - reblock[i]));
    INFO("max |direct - reblock| = " << max_abs);
    REQUIRE(max_abs < 1e-4);
}

TEST_CASE("GPU NAM direct path shares one inference and stays bit-exact on divergence",
          "[nam]") {
    // The zero-latency CPU path (LSTM = not GPU-eligible) runs ONE NAM inference
    // when both channels' drive is identical and resyncs channel 1 when they
    // diverge — exactly like the re-block path. Channel 1's whole path (shared
    // phase, resync, diverged inference) must be bit-identical to always inferring
    // it independently.
    namespace fs = std::filesystem;
    const std::string lstm = (fs::path(GPU_NAM_MODELS_DIR) / "lstm.nam").string();
    if (!fs::exists(lstm)) { WARN("missing lstm.nam fixture; skipping"); return; }

    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    constexpr double SR = 48000.0;
    const int mono_blocks = 6, div_blocks = 6, nblocks = mono_blocks + div_blocks;

    std::vector<float> Lseq(nblocks * BLOCK), Rseq(nblocks * BLOCK);
    for (int b = 0; b < nblocks; ++b)
        for (std::size_t i = 0; i < BLOCK; ++i) {
            const int n = b * static_cast<int>(BLOCK) + static_cast<int>(i);
            const float fn = static_cast<float>(n);
            if (b < mono_blocks) {
                Lseq[n] = Rseq[n] = 0.4f * std::sin(0.05f * fn);
            } else {
                Lseq[n] = 0.3f * std::cos(0.07f * fn);
                Rseq[n] = 0.35f * std::sin(0.031f * fn) + 0.1f;
            }
        }

    bool skipped = false;
    auto run_stereo = [&](const std::vector<float>& L, const std::vector<float>& R,
                          std::vector<float>& outL, std::vector<float>& outR) {
        GpuNamProcessor proc;
        pulp::state::StateStore store;
        proc.set_state_store(&store);
        proc.define_parameters(store);
        store.set_value(kInputGain, 0.0f);
        store.set_value(kOutputGain, 0.0f);
        store.set_value(kMix, 100.0f);
        store.set_value(kBypass, 0.0f);
        store.set_value(kEngine, 0.0f);
        proc.load_model(lstm);
        pulp::format::PrepareContext ctx;
        ctx.sample_rate = SR; ctx.max_buffer_size = static_cast<int>(BLOCK);
        ctx.input_channels = 2; ctx.output_channels = 2;
        proc.prepare(ctx);
        if (proc.latency_samples() != 0) { skipped = true; proc.release(); return; }
        std::vector<float> il(BLOCK), ir(BLOCK), ol(BLOCK), orr(BLOCK);
        pulp::midi::MidiBuffer mi, mo;
        pulp::format::ProcessContext pctx;
        pctx.sample_rate = SR; pctx.num_samples = static_cast<int>(BLOCK);
        const int nb = static_cast<int>(L.size() / BLOCK);
        for (int b = 0; b < nb; ++b) {
            for (std::size_t i = 0; i < BLOCK; ++i) { il[i] = L[b * BLOCK + i]; ir[i] = R[b * BLOCK + i]; }
            const float* ip[2] = {il.data(), ir.data()};
            float* op[2] = {ol.data(), orr.data()};
            pulp::audio::BufferView<const float> iv(ip, 2, BLOCK);
            pulp::audio::BufferView<float> ov(op, 2, BLOCK);
            proc.process(ov, iv, mi, mo, pctx);
            outL.insert(outL.end(), ol.begin(), ol.end());
            outR.insert(outR.end(), orr.begin(), orr.end());
        }
        proc.release();
    };

    std::vector<float> realL, realR;
    run_stereo(Lseq, Rseq, realL, realR);
    if (skipped) { WARN("lstm.nam is not " << SR << " Hz (direct path inactive); skipping"); return; }
    // Reference: channel 1's full input as mono — its channel 0 always infers.
    std::vector<float> refL, refR;
    run_stereo(Rseq, Rseq, refL, refR);

    REQUIRE(realR.size() == refL.size());
    for (std::size_t i = 0; i < realR.size(); ++i) { INFO("sample " << i); REQUIRE(realR[i] == refL[i]); }
    for (std::size_t i = 0; i < static_cast<std::size_t>(mono_blocks) * BLOCK; ++i)
        REQUIRE(realL[i] == realR[i]);
    double diverged = 0.0;
    for (std::size_t i = realR.size() - 2 * BLOCK; i < realR.size(); ++i)
        diverged += std::abs(realL[i] - realR[i]);
    REQUIRE(diverged > 1e-3);
}

TEST_CASE("GPU NAM bypass delay wraps and resets at an off-model sample rate",
          "[nam][reset]") {
    constexpr std::size_t block = 97;
    constexpr double sample_rate = 44100.0;
    GpuNamProcessor proc;
    pulp::state::StateStore store;
    prepare_proc(proc, store, sample_rate, block, /*engine=*/0.0f);
    store.set_value(kBypass, 1.0f);
    Driver driver(proc, block, sample_rate);
    REQUIRE(proc.latency_samples() > 0);
    const auto latency = static_cast<std::size_t>(proc.latency_samples());
    REQUIRE(latency % block != 0);

    const auto input = sine(4 * latency + block);
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t offset = 0; offset + block <= input.size(); offset += block) {
            driver.pctx.reset_requested = pass == 1 && offset == 0;
            driver.process_block({input.begin() + offset, input.begin() + offset + block});
            for (std::size_t i = 0; i < block; ++i) {
                const auto frame = offset + i;
                const float expected = frame < latency ? 0.0f : input[frame - latency];
                REQUIRE(driver.out_l[i] == expected);
                REQUIRE(driver.out_r[i] == expected);
            }
        }
    }
    proc.release();
}

TEST_CASE("GPU NAM mono output drains both internal wet lanes",
          "[nam][mono][ir]") {
    namespace fs = std::filesystem;
    constexpr std::size_t frames = 24 * 512;
    const auto left = sine(frames, 0.057f, 0.4f);
    const auto right = sine(frames, 0.089f, 0.3f);
    const auto cabinet = fs::path(GPU_NAM_MODELS_DIR) / "cabinet.wav";
    REQUIRE(fs::exists(cabinet));

    for (const double rate : {44100.0, 48000.0}) {
        for (const std::size_t block : {97u, 512u}) {
            for (const int input_channels : {1, 2}) {
                CAPTURE(rate, block, input_channels);
                auto render = [&](int output_channels) {
                    pulp::state::StateStore store;
                    GpuNamProcessor proc;
                    proc.set_state_store(&store);
                    proc.define_parameters(store);
                    proc.load_ir(cabinet.string());
                    pulp::format::PrepareContext ctx;
                    ctx.sample_rate = rate;
                    ctx.max_buffer_size = static_cast<int>(block);
                    ctx.input_channels = input_channels;
                    ctx.output_channels = output_channels;
                    proc.prepare(ctx);
                    REQUIRE(proc.latency_samples() > 0);

                    std::vector<float> output(frames), second_channel(block);
                    pulp::midi::MidiBuffer midi_in, midi_out;
                    pulp::format::ProcessContext process_ctx;
                    process_ctx.sample_rate = rate;
                    for (std::size_t offset = 0; offset < frames; offset += block) {
                        const auto count = std::min(block, frames - offset);
                        const float* in[] = {left.data() + offset, right.data() + offset};
                        float* out[] = {output.data() + offset, second_channel.data()};
                        pulp::audio::BufferView<const float> input(in, input_channels, count);
                        pulp::audio::BufferView<float> wet(out, output_channels, count);
                        process_ctx.num_samples = static_cast<int>(count);
                        proc.process(wet, input, midi_in, midi_out, process_ctx);
                    }
                    proc.release();
                    return output;
                };
                const auto mono = render(1);
                const auto stereo_left = render(2);
                REQUIRE(all_finite(mono));
                REQUIRE(signal_rms(mono) > 0.01f);
                REQUIRE(mono == stereo_left);
            }
        }
    }
}

TEST_CASE("GPU NAM noise gate attenuates a sub-threshold signal", "[nam]") {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    constexpr double SR = 48000.0;
    // ~ -29 dBFS sustained tone — well below a -12 dB gate threshold.
    const auto quiet = sine(BLOCK, 0.06f, 0.05f);

    const auto open = run_cpu(SR, BLOCK, 24, quiet,
                              [](auto& s) { s.set_value(kNoiseGateActive, 0.0f); });
    const auto gated = run_cpu(SR, BLOCK, 24, quiet, [](auto& s) {
        s.set_value(kNoiseGateActive, 1.0f);
        s.set_value(kNoiseGateThreshold, -12.0f);
    });

    double e_open = 0.0, e_gated = 0.0;
    for (float v : open)  { REQUIRE(std::isfinite(v)); e_open  += static_cast<double>(v) * v; }
    for (float v : gated) { REQUIRE(std::isfinite(v)); e_gated += static_cast<double>(v) * v; }
    INFO("open=" << e_open << " gated=" << e_gated);
    REQUIRE(e_open > 1e-8);               // the ungated amp produced real output
    REQUIRE(e_gated < e_open * 0.05);     // the gate cut the sub-threshold signal hard
}

namespace {

// One render of a CPU-engine processor with default gate/tone/output settings:
// `pre_blocks` of `pre` input, then `x_blocks` of `x`. The first block of `x`
// carries `reset_requested`; block `jump_at` of `x` carries `transport_jump`.
// Returns channel 0 of the `x` section and the reported latency.
struct ResetRender {
    std::vector<float> out;
    std::size_t latency = 0;
    long reset_block_allocs = 0;
    std::string arch;   // the architecture actually prepared ("none" if the load failed)
};
ResetRender render_reset_case(double sr, const std::vector<float>& pre, int pre_blocks, bool reset,
                              const std::vector<float>& x, int x_blocks, int jump_at = -1,
                              const std::string& model_path = {}) {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    GpuNamProcessor proc;
    pulp::state::StateStore store;
    proc.set_state_store(&store);
    proc.define_parameters(store);
    store.set_value(kEngine, 0.0f);
    if (!model_path.empty()) proc.load_model(model_path);
    pulp::format::PrepareContext ctx;
    ctx.sample_rate = sr;
    ctx.max_buffer_size = static_cast<int>(BLOCK);
    ctx.input_channels = 2;
    ctx.output_channels = 2;
    proc.prepare(ctx);
    Driver d(proc, BLOCK, sr);
    for (int b = 0; b < pre_blocks; ++b) d.block_io(pre, 0);
    ResetRender r;
    r.latency = static_cast<std::size_t>(proc.latency_samples());
    r.arch = proc.model_arch();
    for (int b = 0; b < x_blocks; ++b) {
        d.pctx.reset_requested = reset && b == 0;
        d.pctx.transport_jump = b == jump_at;
        if (b == 0) {
            g_plugin_allocs = 0;
            g_plugin_count_allocs = true;
            d.process_block(x);
            g_plugin_count_allocs = false;
            r.reset_block_allocs = g_plugin_allocs.load();
        } else {
            d.process_block(x);
        }
        r.out.insert(r.out.end(), d.out_l.begin(), d.out_l.end());
    }
    d.pctx.reset_requested = d.pctx.transport_jump = false;
    proc.release();
    return r;
}

double energy_from(const std::vector<float>& v, std::size_t from, std::size_t n) {
    double e = 0.0;
    for (std::size_t i = from; i < from + n && i < v.size(); ++i) e += static_cast<double>(v[i]) * v[i];
    return e;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i)
        m = std::max(m, std::abs(static_cast<double>(a[i]) - b[i]));
    return m;
}

}  // namespace

// A host that keeps processing silence while stopped and then resets (rather than
// reactivates) at the start of a render must get the same output as a freshly
// prepared processor, with the default gate on.
TEST_CASE("GPU NAM host reset restarts the gate from open after silence", "[nam][gate][reset]") {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    const std::vector<float> silence;
    const auto tone = sine(BLOCK, 0.06f, 0.25f);   // -12 dBFS, far above the -80 dB gate
    const auto fresh = render_reset_case(48000.0, silence, 0, false, tone, 8);
    const auto stale = render_reset_case(48000.0, silence, 100, false, tone, 8);
    const auto reset = render_reset_case(48000.0, silence, 100, true, tone, 8);
    const std::size_t lat = fresh.latency;
    REQUIRE(fresh.out.size() > lat + BLOCK);
    INFO("latency " << lat << ", first wet block energy fresh=" << energy_from(fresh.out, lat, BLOCK)
                    << " stale=" << energy_from(stale.out, lat, BLOCK));
    REQUIRE(energy_from(fresh.out, lat, BLOCK) > 1e-4);
    // Control: without the reset the silence closed the gate.
    REQUIRE(energy_from(stale.out, lat, BLOCK) < energy_from(fresh.out, lat, BLOCK) * 0.01);
    INFO("max |reset - fresh| = " << max_abs_diff(reset.out, fresh.out));
    REQUIRE(reset.out == fresh.out);
    REQUIRE(reset.reset_block_allocs == 0);
}

// A host reset means "start fresh": after real audio, a reset followed by X must
// give exactly what a fresh prepare followed by X gives, model history included.
TEST_CASE("GPU NAM host reset after audio bit-matches a fresh prepare", "[nam][reset]") {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    const auto loud = sine(BLOCK, 0.013f, 0.7f);
    const auto x = sine(BLOCK, 0.041f, 0.3f);
    // Control: the allocation probe sees an allocation on this thread.
    g_plugin_allocs = 0;
    g_plugin_count_allocs = true;
    { std::vector<float> probe(16); (void)probe; }
    g_plugin_count_allocs = false;
    REQUIRE(g_plugin_allocs.load() == 1);
    for (double sr : {48000.0, 44100.0}) {   // matched rate, and resampling around the model
        INFO("host rate " << sr);
        const auto fresh = render_reset_case(sr, loud, 0, false, x, 12);
        const auto stale = render_reset_case(sr, loud, 40, false, x, 12);
        const auto reset = render_reset_case(sr, loud, 40, true, x, 12);
        // Control: without the reset the earlier audio changes the output.
        REQUIRE(max_abs_diff(stale.out, fresh.out) > 1e-4);
        INFO("max |reset - fresh| = " << max_abs_diff(reset.out, fresh.out));
        REQUIRE(reset.out == fresh.out);
        REQUIRE(reset.reset_block_allocs == 0);
    }
}

// A transport jump with continuous input (live monitoring) is not a reset: the
// output must stay identical to an uninterrupted render, with no step.
TEST_CASE("GPU NAM transport jump leaves the stream continuous", "[nam][reset]") {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    const auto x = sine(BLOCK, 0.041f, 0.3f);
    const std::vector<float> none;
    const auto plain = render_reset_case(48000.0, none, 0, false, x, 24);
    const auto jumped = render_reset_case(48000.0, none, 0, false, x, 24, 12);
    INFO("max |jumped - plain| = " << max_abs_diff(jumped.out, plain.out));
    REQUIRE(jumped.out == plain.out);
}

TEST_CASE("GPU NAM EQ is transparent when flat and shapes tone when boosted", "[nam]") {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    constexpr double SR = 48000.0;
    // Two-tone drive: a low (~150 Hz) and a high (~6.9 kHz) partial.
    std::vector<float> sig(BLOCK);
    for (std::size_t i = 0; i < BLOCK; ++i)
        sig[i] = 0.3f * std::sin(0.02f * static_cast<float>(i))
               + 0.3f * std::sin(0.90f * static_cast<float>(i));

    const auto eq_off = run_cpu(SR, BLOCK, 24, sig,
                                [](auto& s) { s.set_value(kEQActive, 0.0f); });
    const auto eq_flat = run_cpu(SR, BLOCK, 24, sig, [](auto& s) {
        s.set_value(kEQActive, 1.0f);
        s.set_value(kToneBass, 5.0f); s.set_value(kToneMiddle, 5.0f);
        s.set_value(kToneTreble, 5.0f);
    });
    const auto eq_treble = run_cpu(SR, BLOCK, 24, sig, [](auto& s) {
        s.set_value(kEQActive, 1.0f);
        s.set_value(kToneBass, 5.0f); s.set_value(kToneMiddle, 5.0f);
        s.set_value(kToneTreble, 10.0f);
    });

    // A flat tone stack (5/5/5) is unity gain — the output matches EQ-off.
    REQUIRE(eq_off.size() == eq_flat.size());
    double num = 0, da = 0, db = 0;
    for (std::size_t i = 0; i < eq_off.size(); ++i) {
        num += static_cast<double>(eq_off[i]) * eq_flat[i];
        da  += static_cast<double>(eq_off[i]) * eq_off[i];
        db  += static_cast<double>(eq_flat[i]) * eq_flat[i];
    }
    const double xc = num / std::sqrt(da * db + 1e-30);
    INFO("flat-vs-off xcorr=" << xc);
    REQUIRE(xc > 0.999);

    // A +12 dB treble (high-shelf) boost lifts the high partial's energy.
    double e_flat = 0.0, e_treble = 0.0;
    for (float v : eq_flat)   { REQUIRE(std::isfinite(v)); e_flat   += static_cast<double>(v) * v; }
    for (float v : eq_treble) { REQUIRE(std::isfinite(v)); e_treble += static_cast<double>(v) * v; }
    INFO("flat_energy=" << e_flat << " treble_energy=" << e_treble);
    REQUIRE(e_treble > e_flat * 1.05);
}

TEST_CASE("GPU NAM Normalize retargets output to the model loudness", "[nam][normalize]") {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    constexpr double SR = 48000.0;

    // The make-up gain Normalize should apply is derived from the bundled model's
    // loudness metadata, retargeted to kNormalizeTargetDb and clamped.
    nam::NamRuntime ref;
    std::string err;
    REQUIRE(nam::load_nam_runtime(GPU_NAM_DEFAULT_MODEL_PATH, ref, &err));
    REQUIRE(ref.has_loudness());
    float exp_db = kNormalizeTargetDb - static_cast<float>(ref.loudness_db());
    exp_db = std::clamp(exp_db, -kNormalizeMaxAbsDb, kNormalizeMaxAbsDb);
    const double exp_ratio = std::pow(10.0f, exp_db / 20.0f);

    std::vector<float> sig(BLOCK);
    for (std::size_t i = 0; i < BLOCK; ++i)
        sig[i] = 0.4f * std::sin(0.05f * static_cast<float>(i));

    // Everything else identical — only Normalize toggles — so the per-sample
    // output ratio is exactly the make-up gain and the RMS ratio matches it.
    const auto off = run_cpu(SR, BLOCK, 24, sig,
                             [](auto& s) { s.set_value(kOutputMode, 0.0f); });
    const auto on = run_cpu(SR, BLOCK, 24, sig,
                            [](auto& s) { s.set_value(kOutputMode, 1.0f); });
    REQUIRE(off.size() == on.size());

    double e_on = 0.0, e_off = 0.0;
    for (std::size_t i = 0; i < off.size(); ++i) {
        e_on  += static_cast<double>(on[i]) * on[i];
        e_off += static_cast<double>(off[i]) * off[i];
    }
    REQUIRE(e_off > 1e-9);
    const double ratio = std::sqrt(e_on / e_off);
    INFO("ratio=" << ratio << " expected=" << exp_ratio);
    CHECK(std::abs(ratio - exp_ratio) < 0.01 * exp_ratio);
    CHECK(exp_ratio > 1.0);  // this capture is quieter than the target, so it boosts
}

TEST_CASE("GPU NAM Calibrated retargets to the user reference level", "[nam][normalize][calibrated]") {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    constexpr double SR = 48000.0;

    // Calibrated mode retargets the model's loudness to the USER's Cal Level
    // (kCalibrationLevel), not the fixed Normalized reference. Pick a hotter
    // reference than kNormalizeTargetDb and prove the end-to-end make-up matches
    // it — and is louder than Normalized would have been.
    constexpr float kCalLevel = -12.0f;  // hotter than the -18 Normalized target
    nam::NamRuntime ref;
    std::string err;
    REQUIRE(nam::load_nam_runtime(GPU_NAM_DEFAULT_MODEL_PATH, ref, &err));
    REQUIRE(ref.has_loudness());
    float exp_db = kCalLevel - static_cast<float>(ref.loudness_db());
    exp_db = std::clamp(exp_db, -kNormalizeMaxAbsDb, kNormalizeMaxAbsDb);
    const double exp_ratio = std::pow(10.0f, exp_db / 20.0f);

    std::vector<float> sig(BLOCK);
    for (std::size_t i = 0; i < BLOCK; ++i)
        sig[i] = 0.4f * std::sin(0.05f * static_cast<float>(i));

    // Raw baseline vs Calibrated (mode 2) at the user Cal Level.
    const auto off = run_cpu(SR, BLOCK, 24, sig,
                             [](auto& s) { s.set_value(kOutputMode, 0.0f); });
    const auto cal = run_cpu(SR, BLOCK, 24, sig, [](auto& s) {
        s.set_value(kOutputMode, 2.0f);
        s.set_value(kCalibrationLevel, kCalLevel);
    });
    REQUIRE(off.size() == cal.size());

    double e_cal = 0.0, e_off = 0.0;
    for (std::size_t i = 0; i < off.size(); ++i) {
        e_cal += static_cast<double>(cal[i]) * cal[i];
        e_off += static_cast<double>(off[i]) * off[i];
    }
    REQUIRE(e_off > 1e-9);
    const double ratio = std::sqrt(e_cal / e_off);
    INFO("cal ratio=" << ratio << " expected=" << exp_ratio);
    CHECK(std::abs(ratio - exp_ratio) < 0.01 * exp_ratio);
    // A -12 dBFS reference boosts more than the -18 Normalized target would.
    const double norm_ratio =
        std::pow(10.0f, std::clamp(kNormalizeTargetDb - static_cast<float>(ref.loudness_db()),
                                   -kNormalizeMaxAbsDb, kNormalizeMaxAbsDb) / 20.0f);
    CHECK(ratio > norm_ratio);
}

TEST_CASE("GPU NAM resamples around an off-rate host", "[nam][resample]") {
    // The bundled model is captured at some rate MSR. Driving it at MSR (matched,
    // no resampling) vs 2*MSR (resampling engaged around the model) with the same
    // tone must yield the same model response — proving the host<->model rate
    // conversion is wired correctly, not pitch-shifting or diverging.
    nam::NamRuntime probe;
    std::string err;
    REQUIRE(nam::load_nam_runtime(GPU_NAM_DEFAULT_MODEL_PATH, probe, &err));
    const double MSR = probe.sample_rate();
    REQUIRE(MSR > 0.0);

    const double freq = 300.0, dur = 0.25;
    auto sine = [&](double sr, std::size_t n) {
        std::vector<float> s(n);
        for (std::size_t i = 0; i < n; ++i)
            s[i] = 0.3f * std::sin(2.0 * M_PI * freq * static_cast<double>(i) / sr);
        return s;
    };

    // Reference: host == model rate (matched path, no resampling).
    const auto out_ref = run_stream_cpu(MSR, 512, sine(MSR, static_cast<std::size_t>(MSR * dur)));

    // Off-rate: host = 2x model rate — resampling engages around the model.
    const double host2 = 2.0 * MSR;
    const auto out2 = run_stream_cpu(host2, 512, sine(host2, static_cast<std::size_t>(host2 * dur)));

    for (float v : out2) REQUIRE(std::isfinite(v));
    for (float v : out2) REQUIRE(std::abs(v) < 10.0f);   // no resampler blow-up

    // Downsample the 2x output back to MSR to compare like-for-like.
    pulp::signal::Resampler down;
    down.prepare(host2, MSR, 1, out2.size());
    std::vector<float> out2d(down.max_output_for(out2.size()), 0.0f);
    out2d.resize(down.process_block_mono(out2.data(), out2.size(), out2d.data(), out2d.size()));

    REQUIRE(out_ref.size() > 3000);
    REQUIRE(out2d.size() > 3000);

    // Best-lag normalized cross-correlation over a mid window (skips warm-up and
    // the tail so the two latency-trimmed streams line up).
    auto mid = [](const std::vector<float>& v) {
        return std::vector<float>(v.begin() + v.size() / 4, v.begin() + 3 * v.size() / 4);
    };
    const auto a = mid(out_ref);
    const auto b = mid(out2d);
    const std::size_t len = std::min(a.size(), b.size());
    double best = -1.0;
    const int max_lag = 400;
    for (int lag = -max_lag; lag <= max_lag; ++lag) {
        double num = 0, ea = 0, eb = 0;
        for (std::size_t i = max_lag; i + max_lag < len; ++i) {
            const float av = a[i];
            const float bv = b[static_cast<std::size_t>(static_cast<int>(i) + lag)];
            num += av * bv; ea += av * av; eb += bv * bv;
        }
        best = std::max(best, num / std::sqrt(ea * eb + 1e-20));
    }
    INFO("resample round-trip best xcorr = " << best);
    CHECK(best > 0.9);
}

TEST_CASE("GPU NAM cabinet swap is click-free", "[nam][ir]") {
    // Swapping cabinets while audio flows must not step-discontinuity the output:
    // the processor crossfades the outgoing cabinet's output into the incoming one
    // over a short window. A hard swap (the new IR's response beginning mid-signal)
    // would spike the sample-to-sample delta at the change.
    constexpr double SR = 48000.0;
    constexpr std::size_t BLOCK = 512;
    const auto dir = std::filesystem::temp_directory_path();
    const std::string irA = (dir / "gpu_nam_cab_a.wav").string();
    const std::string irB = (dir / "gpu_nam_cab_b.wav").string();
    // Two distinct cabinets: different early reflections + decay.
    std::vector<float> a(400, 0.0f), b(400, 0.0f);
    a[0] = 1.0f; a[37] = 0.6f; for (std::size_t i = 0; i < a.size(); ++i) a[i] += 0.3f * std::exp(-0.01f * i) * std::sin(0.2f * i);
    b[0] = 0.8f; b[91] = -0.7f; for (std::size_t i = 0; i < b.size(); ++i) b[i] += 0.4f * std::exp(-0.004f * i) * std::sin(0.05f * i);
    write_ir_wav(irA, a);
    write_ir_wav(irB, b);

    GpuNamProcessor proc;
    pulp::state::StateStore store;
    proc.set_state_store(&store);
    proc.define_parameters(store);
    store.set_value(kInputGain, 3.0f);
    store.set_value(kMix, 100.0f);
    store.set_value(kBypass, 0.0f);
    store.set_value(kEngine, 0.0f);
    proc.load_ir(irA);
    pulp::format::PrepareContext ctx;
    ctx.sample_rate = SR; ctx.max_buffer_size = static_cast<int>(BLOCK);
    ctx.input_channels = 2; ctx.output_channels = 2;
    proc.prepare(ctx);

    pulp::midi::MidiBuffer mi, mo;
    pulp::format::ProcessContext pctx; pctx.sample_rate = SR; pctx.num_samples = static_cast<int>(BLOCK);
    std::vector<float> l(BLOCK), r(BLOCK), ol(BLOCK), orr(BLOCK);
    std::vector<float> out;
    const int nblocks = 60;
    std::size_t swap_at = 0;
    double phase = 0.0;
    const double dp = 2.0 * M_PI * 330.0 / SR;
    for (int blk = 0; blk < nblocks; ++blk) {
        for (std::size_t i = 0; i < BLOCK; ++i) { l[i] = r[i] = 0.3f * std::sin(phase); phase += dp; }
        if (blk == nblocks / 2) {
            proc.load_ir(irB);                                   // audition a new cabinet
            std::this_thread::sleep_for(std::chrono::milliseconds(60));  // worker stages it
            swap_at = out.size();
        }
        const float* ip[2] = {l.data(), r.data()};
        float* op[2] = {ol.data(), orr.data()};
        pulp::audio::BufferView<const float> iv(ip, 2, BLOCK);
        pulp::audio::BufferView<float> ov(op, 2, BLOCK);
        proc.process(ov, iv, mi, mo, pctx);
        for (std::size_t i = 0; i < BLOCK; ++i) out.push_back(ol[i]);
    }
    proc.release();

    // Steady max |Δ| before the swap (cabinet A) and after the crossfade settles
    // (cabinet B, which is brighter and louder here). The transition window must
    // stay within a small multiple of the larger of the two: a hard-reset click
    // spikes far above both. Skip the initial warm-up.
    auto max_delta = [&](std::size_t lo, std::size_t hi) {
        double m = 0.0;
        for (std::size_t i = lo + 1; i < hi && i < out.size(); ++i)
            m = std::max(m, std::abs(static_cast<double>(out[i]) - out[i - 1]));
        return m;
    };
    REQUIRE(swap_at > BLOCK * 4);
    const double steady_a = max_delta(BLOCK * 2, swap_at - BLOCK);
    const double steady_b = max_delta(out.size() - BLOCK * 10, out.size());
    const double transition = max_delta(swap_at, swap_at + BLOCK * 6);
    for (float v : out) REQUIRE(std::isfinite(v));
    INFO("steady A maxΔ=" << steady_a << " steady B maxΔ=" << steady_b
         << " transition maxΔ=" << transition);
    REQUIRE(steady_a > 0.0);
    REQUIRE(steady_b > 0.0);
    CHECK(transition < 1.25 * std::max(steady_a, steady_b));   // no step at the swap

    std::filesystem::remove(irA);
    std::filesystem::remove(irB);
}

TEST_CASE("GPU NAM survives rapid consecutive cabinet swaps", "[nam][ir]") {
    // Swapping cabinets twice inside one crossfade window exercises the 2-engine
    // invariant: the worker must serialize the second swap behind the first fade
    // rather than start a second (which would leak or dangle the outgoing engine).
    // The stream must stay finite and click-free across both changes, and end on
    // the last-requested cabinet (not wedged mid-fade).
    constexpr double SR = 48000.0;
    constexpr std::size_t BLOCK = 512;
    const auto dir = std::filesystem::temp_directory_path();
    const std::string irA = (dir / "gpu_nam_rap_a.wav").string();
    const std::string irB = (dir / "gpu_nam_rap_b.wav").string();
    const std::string irC = (dir / "gpu_nam_rap_c.wav").string();
    std::vector<float> a(300, 0.0f), b(300, 0.0f), c(300, 0.0f);
    a[0] = 1.0f;  a[29] = 0.5f;  for (std::size_t i = 0; i < a.size(); ++i) a[i] += 0.3f * std::exp(-0.012f * i) * std::sin(0.18f * i);
    b[0] = 0.8f;  b[71] = -0.6f; for (std::size_t i = 0; i < b.size(); ++i) b[i] += 0.4f * std::exp(-0.005f * i) * std::sin(0.06f * i);
    c[0] = -0.9f; c[53] = 0.55f; for (std::size_t i = 0; i < c.size(); ++i) c[i] += 0.35f * std::exp(-0.008f * i) * std::cos(0.11f * i);
    write_ir_wav(irA, a);
    write_ir_wav(irB, b);
    write_ir_wav(irC, c);

    GpuNamProcessor proc;
    pulp::state::StateStore store;
    proc.set_state_store(&store);
    proc.define_parameters(store);
    store.set_value(kInputGain, 3.0f);
    store.set_value(kMix, 100.0f);
    store.set_value(kBypass, 0.0f);
    store.set_value(kEngine, 0.0f);
    proc.load_ir(irA);
    pulp::format::PrepareContext ctx;
    ctx.sample_rate = SR; ctx.max_buffer_size = static_cast<int>(BLOCK);
    ctx.input_channels = 2; ctx.output_channels = 2;
    proc.prepare(ctx);

    pulp::midi::MidiBuffer mi, mo;
    pulp::format::ProcessContext pctx; pctx.sample_rate = SR; pctx.num_samples = static_cast<int>(BLOCK);
    std::vector<float> l(BLOCK), r(BLOCK), ol(BLOCK), orr(BLOCK);
    std::vector<float> out;
    const int nblocks = 120;
    std::size_t swap_at = 0;
    double phase = 0.0;
    const double dp = 2.0 * M_PI * 330.0 / SR;
    for (int blk = 0; blk < nblocks; ++blk) {
        for (std::size_t i = 0; i < BLOCK; ++i) { l[i] = r[i] = 0.3f * std::sin(phase); phase += dp; }
        if (blk == nblocks / 3) {
            proc.load_ir(irB);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));  // worker stages B
            swap_at = out.size();
        }
        if (blk == nblocks / 3 + 2) {
            proc.load_ir(irC);   // second swap arrives while A→B is still fading
        }
        const float* ip[2] = {l.data(), r.data()};
        float* op[2] = {ol.data(), orr.data()};
        pulp::audio::BufferView<const float> iv(ip, 2, BLOCK);
        pulp::audio::BufferView<float> ov(op, 2, BLOCK);
        proc.process(ov, iv, mi, mo, pctx);
        // Give the worker time to drain B's fade and pick up the deferred C swap.
        if (blk >= nblocks / 3 + 2 && blk < nblocks / 3 + 8)
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        for (std::size_t i = 0; i < BLOCK; ++i) out.push_back(ol[i]);
    }
    proc.release();

    auto max_delta = [&](std::size_t lo, std::size_t hi) {
        double m = 0.0;
        for (std::size_t i = lo + 1; i < hi && i < out.size(); ++i)
            m = std::max(m, std::abs(static_cast<double>(out[i]) - out[i - 1]));
        return m;
    };
    REQUIRE(swap_at > BLOCK * 4);
    for (float v : out) REQUIRE(std::isfinite(v));
    const double baseline = max_delta(BLOCK * 2, swap_at - BLOCK);
    const double post = max_delta(swap_at, out.size());
    REQUIRE(baseline > 0.0);
    INFO("baseline maxΔ=" << baseline << " post-swaps maxΔ=" << post);
    CHECK(post < 4.0 * baseline);   // neither swap steps the output

    // The plugin didn't wedge mid-fade: the tail is still a live, non-silent amp.
    double tail_energy = 0.0;
    for (std::size_t i = out.size() - BLOCK; i < out.size(); ++i) tail_energy += out[i] * out[i];
    CHECK(tail_energy > 0.0);

    std::filesystem::remove(irA);
    std::filesystem::remove(irB);
    std::filesystem::remove(irC);
}

TEST_CASE("GPU NAM crossfade never blends an IR engine against itself", "[nam][ir]") {
    // The worker publishes the outgoing engine (ir_prev_) then the incoming one
    // (ir_active_), so for one instant both atomics hold the SAME outgoing engine.
    // If apply_ir crossfaded there, it would blend that engine against itself (a
    // no-op) while advancing the fade counter against the old cabinet — and if the
    // worker stalled through the whole fade window, the new cabinet would later
    // publish with no crossfade left: the click the feature exists to remove.
    // should_crossfade() gates that: it only fades between two DISTINCT non-null
    // engines. This pins the predicate deterministically (the live race is a
    // sub-microsecond window the threaded swap tests cannot reliably hit).
    int e0 = 0, e1 = 0;  // stand-ins for two distinct engine addresses
    const void* engA = &e0;
    const void* engB = &e1;
    // No swap in flight: prev is null → run active at full gain, no fade.
    REQUIRE_FALSE(GpuNamProcessor::should_crossfade(engA, nullptr));
    REQUIRE_FALSE(GpuNamProcessor::should_crossfade(nullptr, nullptr));
    // Mid-publish transient: both slots hold the outgoing engine → NO fade.
    REQUIRE_FALSE(GpuNamProcessor::should_crossfade(engA, engA));
    // Fully published: incoming ≠ outgoing → crossfade proceeds.
    REQUIRE(GpuNamProcessor::should_crossfade(engB, engA));
}

TEST_CASE("GPU NAM amps identically under any host block size", "[nam]") {
    // A real host feeds variable, often-smaller-than-internal blocks. The re-block
    // FIFO must make the amped output independent of that chunking; a fixed-block
    // processor that silently dry-passes or desyncs on an unaligned block would
    // pass every 512-aligned test yet be wrong in a DAW. Prove it: the same signal
    // streamed at awkward block sizes matches the internal-block reference
    // sample-for-sample, and is genuinely amped (not silently the dry signal).
    constexpr double SR = 48000.0;
    const std::size_t IB = GpuNamProcessor::kInternalBlock;
    const auto sig = sine(IB * 12);  // long enough for a steady window past latency

    const auto ref = run_stream_cpu(SR, IB, sig);       // internal-block schedule
    REQUIRE(ref.size() > IB * 3);

    // The reference is a real amped signal, not a dry/silent pass-through.
    double e_ref = 0.0;
    for (float v : ref) { REQUIRE(std::isfinite(v)); e_ref += static_cast<double>(v) * v; }
    REQUIRE(e_ref > 1e-3);

    for (std::size_t hb : {std::size_t{1}, std::size_t{32}, std::size_t{96},
                           std::size_t{300}, std::size_t{480}, std::size_t{777}}) {
        const auto got = run_stream_cpu(SR, hb, sig);
        const std::size_t len = std::min(ref.size(), got.size());
        REQUIRE(len > IB * 2);
        // Compare a steady window past the FIFO priming region.
        double max_abs = 0.0;
        for (std::size_t i = IB; i < len; ++i)
            max_abs = std::max(max_abs,
                               std::abs(static_cast<double>(got[i]) - ref[i]));
        INFO("host_block=" << hb << " max_abs_diff=" << max_abs);
        REQUIRE(max_abs < 1e-4);   // chunk-schedule-independent to the sample
    }
}

TEST_CASE("GPU NAM A2 cabinet output is independent of 96 and 128 frame callbacks",
          "[nam][a2][ir]") {
    constexpr double SR = 48000.0;
    constexpr std::size_t REFERENCE_BLOCK = 128;
    namespace fs = std::filesystem;

    const auto model_path = fs::temp_directory_path() / "gpu_nam_a2_callback_parity.nam";
    const auto ir_path = fs::temp_directory_path() / "gpu_nam_a2_callback_parity.wav";
    std::ofstream(model_path, std::ios::binary) << slim_container_nam(2.0f, 3.0f);
    write_ir_wav(ir_path.string(), {0.75f, 0.25f, 0.1f, 0.05f});

    const auto sig = sine(4096, 0.041f, 0.3f);
    const auto reference = run_stream_cpu_model_ir(
        SR, REFERENCE_BLOCK, sig, model_path.string(), ir_path.string());
    const auto candidate = run_stream_cpu_model_ir(
        SR, 96, sig, model_path.string(), ir_path.string());
    REQUIRE(reference.size() == candidate.size());

    double max_abs = 0.0;
    for (std::size_t i = REFERENCE_BLOCK; i < reference.size(); ++i)
        max_abs = std::max(max_abs, std::abs(static_cast<double>(candidate[i]) - reference[i]));
    INFO("max |96-frame - 128-frame| = " << max_abs);
    REQUIRE(max_abs < 1e-4);

    fs::remove(model_path);
    fs::remove(ir_path);
}

TEST_CASE("GPU NAM applies a loaded cabinet IR", "[nam]") {
    constexpr double SR = 48000.0;
    const std::size_t IB = GpuNamProcessor::kInternalBlock;
    const auto sig = sine(IB * 8);

    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path();
    const auto id_path = (dir / "gpu_nam_ir_identity.wav").string();
    const auto lp_path = (dir / "gpu_nam_ir_decay.wav").string();
    write_ir_wav(id_path, {1.0f});                          // identity (stays [1] after norm)
    write_ir_wav(lp_path, {0.5f, 0.5f, 0.25f, 0.12f});      // short decaying kernel

    // Each stream has its own latency already trimmed. Without an IR the CPU engine
    // may run directly on host blocks (zero latency) while an IR forces the
    // re-block path, so compare over the length all three share.
    const auto no_ir = run_stream_cpu_ir(SR, IB, sig, "");
    const auto ident = run_stream_cpu_ir(SR, IB, sig, id_path);
    const auto decay = run_stream_cpu_ir(SR, IB, sig, lp_path);
    const std::size_t n = std::min({no_ir.size(), ident.size(), decay.size()});
    REQUIRE(n > IB * 2);

    // A unit-impulse IR is transparent (0-latency overlap-save): the wet chain is
    // unchanged. Proves the convolver is wired correctly, not just "does something".
    double max_id = 0.0;
    for (std::size_t i = IB; i < n; ++i)
        max_id = std::max(max_id, std::abs(static_cast<double>(ident[i]) - no_ir[i]));
    INFO("identity-IR max_abs_diff=" << max_id);
    REQUIRE(max_id < 1e-3);

    // A real (multi-tap) IR is actually convolved in: the output changes and
    // stays finite.
    double diff_e = 0.0, ref_e = 0.0;
    for (std::size_t i = IB; i < n; ++i) {
        REQUIRE(std::isfinite(decay[i]));
        const double d = static_cast<double>(decay[i]) - no_ir[i];
        diff_e += d * d;
        ref_e += static_cast<double>(no_ir[i]) * no_ir[i];
    }
    INFO("decay-IR diff/ref energy=" << diff_e / (ref_e + 1e-30));
    REQUIRE(diff_e > ref_e * 1e-4);

    // A bad / missing IR path fails gracefully: no crash, the IR is simply not
    // applied, so the output matches the no-IR path. (Guards the worker/prepare
    // exception firewall around the decode.)
    const auto bad = run_stream_cpu_ir(SR, IB, sig, "/nonexistent/pulp/no_such_ir.wav");
    REQUIRE(bad.size() >= n);
    double max_bad = 0.0;
    for (std::size_t i = IB; i < n; ++i)
        max_bad = std::max(max_bad, std::abs(static_cast<double>(bad[i]) - no_ir[i]));
    INFO("bad-IR-path max_abs_diff=" << max_bad);
    REQUIRE(max_bad < 1e-3);
}

TEST_CASE("GPU NAM load_model rebuilds without NaNs", "[nam]") {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    constexpr double SR = 48000.0;

    GpuNamProcessor proc;
    pulp::state::StateStore store;
    prepare_proc(proc, store, SR, BLOCK, /*engine=*/0.0f);

    Driver d(proc, BLOCK, SR);
    // Reload the same default model and let the worker rebuild the engines.
    proc.load_model("");   // empty → default model path
    d.pump(20, 5);

    double energy = 0.0;
    for (int b = 0; b < 8; ++b) {
        std::vector<float> in(BLOCK);
        for (std::size_t i = 0; i < BLOCK; ++i)
            in[i] = 0.5f * std::sin(0.06f * static_cast<float>(b * BLOCK + i));
        const auto o = d.block_io(in, 0);
        for (float v : o) { REQUIRE(std::isfinite(v)); energy += static_cast<double>(v) * v; }
    }
    REQUIRE(energy > 1e-4);
    proc.release();
}

// The wet path carries the model's DC (a capture's steady response to any input is
// a nonzero DC from its biases/asymmetry). The processor's output DC blocker must
// remove it. Premise (measured from the engine) + outcome (measured at the output).
TEST_CASE("Wet output DC offset is removed", "[gpu-nam][plugin][dc]") {
    constexpr double SR = 48000.0;
    constexpr std::size_t BLOCK = 512;
    constexpr float kDcIn = 0.3f;

    // Premise: the model's steady response to a constant input is itself a nonzero DC.
    nam::NamRuntime rt;
    std::string err;
    REQUIRE(nam::load_nam_runtime(gpu_nam_default_model_path(), rt, &err));
    rt.prewarm();
    for (int i = 0; i < 8000; ++i) rt.process_sample(kDcIn);   // reach steady state
    double raw = 0.0;
    const int meas = 4000;
    for (int i = 0; i < meas; ++i) raw += rt.process_sample(kDcIn);
    raw /= meas;
    REQUIRE(std::abs(raw) > 1e-3);   // the model genuinely carries DC to remove

    // Outcome: full wet, gate off, constant input -> the output settles to ~0 mean.
    const std::vector<float> dc(BLOCK, kDcIn);
    const auto out = run_cpu(SR, BLOCK, 40, dc,
                             [](auto& s) { s.set_value(kNoiseGateActive, 0.0f); });
    double mean = 0.0;
    const std::size_t tail = out.size() / 4;                   // past prewarm + HP settle
    for (std::size_t i = out.size() - tail; i < out.size(); ++i) mean += out[i];
    mean /= static_cast<double>(tail);
    CHECK(std::abs(mean) < 1e-3);                              // DC removed
    CHECK(std::abs(mean) < 0.2 * std::abs(raw));               // << the raw model DC
}

// The file-slot prev/next browse controls (and the clear glyph) are backed by the
// pure path helpers in gpu_nam_paths.hpp. Exercise them directly with a temp
// directory so the model/IR cycling UX is proven without a live window.
TEST_CASE("GPU NAM file browse: list_files filters by extension, sorted", "[nam][browse]") {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / "gpu-nam-browse-list";
    fs::remove_all(dir);
    fs::create_directories(dir);
    for (const char* n : {"b.nam", "a.nam", "c.NAM", "note.txt", "cab.wav"})
        std::ofstream(dir / n) << "x";

    const auto nams = gpu_nam_list_files(dir.string(), {"nam"});
    REQUIRE(nams.size() == 3);                                  // .txt/.wav excluded
    CHECK(gpu_nam_basename(nams[0]) == "a.nam");                // sorted by name
    CHECK(gpu_nam_basename(nams[1]) == "b.nam");
    CHECK(gpu_nam_basename(nams[2]) == "c.NAM");                // case-insensitive ext

    CHECK(gpu_nam_list_files(dir.string(), {"wav", "aiff"}).size() == 1);
    CHECK(gpu_nam_list_files((dir / "does-not-exist").string(), {"nam"}).empty());
    fs::remove_all(dir);
}

TEST_CASE("GPU NAM file browse: neighbor cycles and wraps", "[nam][browse]") {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / "gpu-nam-browse-neighbor";
    fs::remove_all(dir);
    fs::create_directories(dir);
    for (const char* n : {"a.nam", "b.nam", "c.nam"})
        std::ofstream(dir / n) << "x";
    const std::string a = (dir / "a.nam").string();
    const std::string b = (dir / "b.nam").string();
    const std::string c = (dir / "c.nam").string();

    CHECK(gpu_nam_neighbor_file(a, {"nam"}, +1) == b);          // next
    CHECK(gpu_nam_neighbor_file(b, {"nam"}, +1) == c);
    CHECK(gpu_nam_neighbor_file(c, {"nam"}, +1) == a);          // wraps forward
    CHECK(gpu_nam_neighbor_file(a, {"nam"}, -1) == c);          // wraps backward
    CHECK(gpu_nam_neighbor_file(b, {"nam"}, -1) == a);          // prev

    // A path not in the listing (stale selection) snaps to the first match.
    CHECK(gpu_nam_neighbor_file((dir / "gone.nam").string(), {"nam"}, +1) == a);

    // Single-file directory returns the same file; empty directory returns "".
    const auto solo = fs::temp_directory_path() / "gpu-nam-browse-solo";
    fs::remove_all(solo);
    fs::create_directories(solo);
    const std::string only = (solo / "only.nam").string();
    std::ofstream(only) << "x";
    CHECK(gpu_nam_neighbor_file(only, {"nam"}, +1) == only);
    CHECK(gpu_nam_neighbor_file(only, {"wav"}, +1).empty());    // no match at all

    fs::remove_all(dir);
    fs::remove_all(solo);
}

// clear_model()/clear_ir() are thin wrappers that reset the slot to its
// no-user-selection state; verify the observable UI-facing flags flip without a
// live audio thread (load_* only latches the request; no prepare() needed here).
TEST_CASE("GPU NAM clear resets the model + IR slots", "[nam][browse]") {
    GpuNamProcessor proc;
    // Model: a user selection marks user_model_loaded(); clear reverts it.
    proc.load_model("/nonexistent/custom.nam");
    CHECK(proc.user_model_loaded());
    proc.clear_model();
    CHECK_FALSE(proc.user_model_loaded());                      // back to bundled default

    // IR: user_ir_loaded() only becomes true once an IR is actually built on the
    // audio path, so with no prepare()/process() it stays false; clear_ir() must
    // still leave it false and not crash.
    proc.clear_ir();
    CHECK_FALSE(proc.user_ir_loaded());
}

// End-to-end proof that each real model capture in src/models/ loads through the
// full processor and passes audio: finite, non-silent, and materially reshaped vs
// the dry input. This is the regression guard that a loader-hardening change never
// silently rejects (or mis-loads) a legitimate real .nam file.
TEST_CASE("GPU NAM streams real model captures end-to-end", "[nam][e2e]") {
    namespace fs = std::filesystem;
    constexpr double SR = 48000.0;
    const std::size_t N = 4096;
    const auto dry = drive_signal(SR, N);
    const double dry_rms = signal_rms(dry);

    struct Fixture { const char* file; nam::NamRuntime::Arch arch; const char* name; };
    const Fixture fixtures[] = {
        {"example.nam", nam::NamRuntime::Arch::WaveNet, "WaveNet"},
        {"wavenet_a1_standard.nam", nam::NamRuntime::Arch::WaveNet, "WaveNet"},
        {"lstm.nam", nam::NamRuntime::Arch::Lstm, "LSTM"},
    };

    for (const auto& fx : fixtures) {
        const std::string path = (fs::path(GPU_NAM_MODELS_DIR) / fx.file).string();
        if (!fs::exists(path)) {
            WARN("missing real fixture " << path << "; skipping");
            continue;
        }
        INFO("model = " << fx.file);

        // The loader must accept it and classify the architecture we expect.
        nam::NamRuntime probe;
        std::string err;
        REQUIRE(nam::load_nam_runtime(path, probe, &err));
        CHECK(probe.arch() == fx.arch);

        // Full-processor audio must come out finite, audible, and changed by the amp.
        const auto wet = run_stream_cpu_model_ir(SR, 512, dry, path, /*ir=*/std::string());
        REQUIRE(all_finite(wet));
        REQUIRE(wet.size() > N / 2);
        const double wet_rms = signal_rms(wet);
        CHECK(wet_rms > 1e-4);                                  // not silent
        // The amp reshapes the tone: the trimmed output is not a bit-copy of the dry
        // input over the overlapping region.
        bool differs = false;
        const std::size_t cmp = std::min(wet.size(), dry.size());
        for (std::size_t i = 0; i < cmp; ++i)
            if (std::abs(wet[i] - dry[i]) > 1e-5f) { differs = true; break; }
        CHECK(differs);
        INFO("dry_rms=" << dry_rms << " wet_rms=" << wet_rms);
    }
}

// End-to-end proof that a real impulse response (src/models/cabinet.wav) loads via
// the plugin's IR reader and colors the amped signal: with the cab engaged the
// output stays finite and non-silent and differs from the no-IR amped tone.
TEST_CASE("GPU NAM streams a real IR end-to-end", "[nam][e2e][ir]") {
    namespace fs = std::filesystem;
    constexpr double SR = 48000.0;
    const std::size_t N = 4096;

    const std::string model = (fs::path(GPU_NAM_MODELS_DIR) / "example.nam").string();
    const std::string ir = (fs::path(GPU_NAM_MODELS_DIR) / "cabinet.wav").string();
    if (!fs::exists(model) || !fs::exists(ir)) {
        WARN("missing real model/IR fixture; skipping");
        return;
    }

    const auto dry = drive_signal(SR, N);
    const auto no_ir = run_stream_cpu_model_ir(SR, 512, dry, model, std::string());
    const auto with_ir = run_stream_cpu_model_ir(SR, 512, dry, model, ir);

    REQUIRE(all_finite(with_ir));
    REQUIRE(with_ir.size() > N / 2);
    CHECK(signal_rms(with_ir) > 1e-4);                         // cab output is audible

    // The cabinet must actually change the tone relative to the amp-only signal.
    const std::size_t cmp = std::min(no_ir.size(), with_ir.size());
    REQUIRE(cmp > 0);
    double diff = 0.0;
    for (std::size_t i = 0; i < cmp; ++i)
        diff += std::abs(static_cast<double>(with_ir[i]) - static_cast<double>(no_ir[i]));
    CHECK(diff / static_cast<double>(cmp) > 1e-4);             // IR colors the signal
}

// The processor's CPU engine handles every supported architecture, not just the
// two we ship real captures for. Build a valid ConvNet and a valid Linear capture,
// stream them through the full processor, and require finite, non-silent, reshaped
// audio — so a loader change to any arch is caught end-to-end, not just in a unit.
TEST_CASE("GPU NAM streams ConvNet and Linear captures end-to-end", "[nam][e2e]") {
    namespace fs = std::filesystem;
    constexpr double SR = 48000.0;
    const std::size_t N = 4096;
    const auto dry = drive_signal(SR, N);

    auto stream_and_check = [&](const std::string& json, const char* tag,
                                nam::NamRuntime::Arch arch) {
        INFO("arch = " << tag);
        const auto path = (fs::temp_directory_path() / (std::string("gpu_nam_e2e_") + tag + ".nam")).string();
        std::ofstream(path, std::ios::binary) << json;
        nam::NamRuntime probe;
        std::string err;
        REQUIRE(nam::load_nam_runtime(path, probe, &err));
        CHECK(probe.arch() == arch);
        const auto wet = run_stream_cpu_model_ir(SR, 512, dry, path, std::string());
        REQUIRE(all_finite(wet));
        CHECK(signal_rms(wet) > 1e-4);
        bool differs = false;
        const std::size_t cmp = std::min(wet.size(), dry.size());
        for (std::size_t i = 0; i < cmp; ++i)
            if (std::abs(wet[i] - dry[i]) > 1e-5f) { differs = true; break; }
        CHECK(differs);
        fs::remove(path);
    };

    // ConvNet: 1 channel, one dilation-1 block (ReLU), 1x1 head. Weights are
    // conv(1*1*2 + bias) then head(1*1 + bias) = 5 floats.
    const std::string convnet =
        "{\"architecture\":\"ConvNet\",\"sample_rate\":48000,\"config\":{"
        "\"channels\":1,\"dilations\":[1],\"batchnorm\":false,\"activation\":\"ReLU\","
        "\"in_channels\":1,\"out_channels\":1},\"weights\":[1.0,2.0,0.5,1.0,0.0]}";
    stream_and_check(convnet, "convnet", nam::NamRuntime::Arch::ConvNet);

    // Linear: a 1-tap FIR with bias — output = 0.1 + 0.5*x. Weights are rf(1)+bias(1).
    const std::string linear =
        "{\"architecture\":\"Linear\",\"sample_rate\":48000,\"config\":{"
        "\"receptive_field\":1,\"bias\":true,\"in_channels\":1,\"out_channels\":1},"
        "\"weights\":[0.5,0.1]}";
    stream_and_check(linear, "linear", nam::NamRuntime::Arch::Linear);
}

namespace {
// A packed SlimmableContainer with two memoryless identity variants (Lite = gain
// `lo`, Full = gain `hi`) so a size selection is a pure output-gain change the
// test can assert on without prewarm / latency bookkeeping. No loudness metadata,
// so the default Normalized output mode is a no-op (= Raw) and the model gain is
// the only thing scaling the signal.
std::string slim_container_nam(float lo, float hi) {
    auto variant = [](float g) {
        char b[32]; std::snprintf(b, sizeof(b), "%.8g", g);
        return std::string(
            "{\"architecture\":\"WaveNet\",\"sample_rate\":48000,\"config\":{\"layers\":[{"
            "\"input_size\":1,\"condition_size\":1,\"channels\":1,\"bottleneck\":1,"
            "\"kernel_sizes\":[1],\"dilations\":[1],"
            "\"activation\":[{\"type\":\"LeakyReLU\",\"negative_slope\":1.0}],"
            "\"head\":{\"out_channels\":1,\"kernel_size\":1,\"bias\":true}}],\"head_scale\":1.0},"
            "\"weights\":[1,") + b + ",0,0,1,0,1,0,1]}";
    };
    return std::string("{\"architecture\":\"SlimmableContainer\",\"sample_rate\":48000,\"config\":{"
        "\"submodels\":[{\"max_value\":0.5,\"model\":") + variant(lo) +
        "},{\"max_value\":1.0,\"model\":" + variant(hi) + "}]},\"weights\":[]}";
}

// Render `nblocks` of a 300 Hz tone through a fresh CPU-engine processor with the
// given initial Slim size (applied synchronously by prepare()), returning the
// channel-0 output RMS.
double slim_rms(const std::string& path, float size, double sr, std::size_t block, int nblocks) {
    GpuNamProcessor proc;
    pulp::state::StateStore store;
    proc.set_state_store(&store);
    proc.define_parameters(store);
    store.set_value(kInputGain, 0.0f);
    store.set_value(kOutputGain, 0.0f);
    store.set_value(kMix, 100.0f);
    store.set_value(kBypass, 0.0f);
    store.set_value(kEngine, 0.0f);
    store.set_value(kSize, size);           // BEFORE prepare -> synchronous variant select
    proc.load_model(path);                  // BEFORE prepare -> synchronous load
    pulp::format::PrepareContext ctx;
    ctx.sample_rate = sr; ctx.max_buffer_size = (int)block;
    ctx.input_channels = 2; ctx.output_channels = 2;
    proc.prepare(ctx);
    CHECK(proc.model_variant_count() == 2);
    Driver d(proc, block, sr);
    std::vector<float> sig(block);
    double acc = 0; std::size_t cnt = 0;
    for (int b = 0; b < nblocks; ++b) {
        for (std::size_t i = 0; i < block; ++i)
            sig[i] = 0.3f * std::sin(2.0 * M_PI * 300.0 * (b * block + i) / sr);
        const auto o = d.block_io(sig, 0);
        // Skip the first block (priming latency) so the RMS reflects settled output.
        if (b > 0) for (float v : o) { acc += (double)v * v; ++cnt; }
    }
    proc.release();
    return std::sqrt(acc / std::max<std::size_t>(1, cnt));
}
}  // namespace

TEST_CASE("GPU NAM Slim size selects a SlimmableContainer variant end to end", "[gpu-nam][a2][slim]") {
    // Lite = 2x, Full = 3x (memoryless). Selecting Full vs Lite at load time must
    // scale the settled output by ~3/2. This is the plugin-level proof that the
    // Slim knob reaches the CPU engine, not just the NamA2 container in isolation.
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    const auto path = (std::filesystem::temp_directory_path() / "gpu_nam_slim_plugin.nam").string();
    std::ofstream(path, std::ios::binary) << slim_container_nam(2.0f, 3.0f);

    const double full = slim_rms(path, 1.0f, 48000.0, BLOCK, 6);
    const double lite = slim_rms(path, 0.0f, 48000.0, BLOCK, 6);
    REQUIRE(full > 1e-4);
    REQUIRE(lite > 1e-4);
    // Full/Lite output-gain ratio is the model gain ratio 3/2, independent of the
    // (identical) surrounding chain.
    CHECK(std::abs(full / lite - 1.5) < 0.03);

    // The Slim param DEFAULTS to Lite (0.0) — matching NeuralAmpModelerPlugin — so a
    // freshly loaded slimmable model runs the smaller variant unless the user opts
    // up to Full. Render at the param's own default and confirm it tracks Lite.
    float default_size = 0.0f;
    {
        GpuNamProcessor probe;
        pulp::state::StateStore ps;
        probe.set_state_store(&ps);
        probe.define_parameters(ps);
        default_size = ps.get_value(kSize);
    }
    const double def = slim_rms(path, default_size, 48000.0, BLOCK, 6);
    CHECK(std::abs(def - lite) < 1e-4);
    std::filesystem::remove(path);
}

TEST_CASE("GPU NAM defaults Output Mode to Normalized and Slim to Lite (parity with NAM)", "[gpu-nam]") {
    // NeuralAmpModelerPlugin defaults OutputMode to Normalized (a Raw default left a
    // quiet capture sounding weak) and the Slim knob to 0.0 = the smallest variant.
    GpuNamProcessor proc;
    pulp::state::StateStore store;
    proc.set_state_store(&store);
    proc.define_parameters(store);
    CHECK(store.get_value(kOutputMode) == 1.0f);
    CHECK(store.get_value(kSize) == 0.0f);
}

#if defined(GPU_NAM_EXPERIMENTAL_STAMPED_WAVENET)
TEST_CASE("GPU NAM stamped engine requests preserve active history until reprepare",
          "[nam][gpu][stamped-selection]") {
    constexpr std::size_t frames = GpuNamProcessor::kInternalBlock;
    constexpr double rate = 48000.0;
    for (const int initial : {0, 1}) {
        for (const bool restore : {false, true}) {
            CAPTURE(initial, restore);
            GpuNamProcessor subject, control;
            pulp::state::StateStore subject_state, control_state;
            prepare_proc(subject, subject_state, rate, frames, float(initial));
            prepare_proc(control, control_state, rate, frames, float(initial));
            REQUIRE(subject.effective_engine() == initial);
            REQUIRE(control.effective_engine() == initial);
            REQUIRE_FALSE(subject_state.info(kEngine)->automatable);
            REQUIRE_FALSE(subject.engine_change_pending());
            const int latency = subject.latency_samples();
            REQUIRE(control.latency_samples() == latency);
            const int requested = 1 - initial;
            // Restore exercises the host's listener-silent state path as well as
            // direct edits. Neither is permission to swap an inactive history.
            subject_state.set_value(kEngine, float(requested));
            const auto restored_state = subject_state.serialize();
            subject_state.set_value(kEngine, float(initial));
            std::array<std::vector<float>, 2> input, output, reference;
            for (unsigned ch = 0; ch < 2; ++ch) {
                input[ch].resize(frames); output[ch].resize(frames); reference[ch].resize(frames);
            }
            pulp::midi::MidiBuffer mi, mo;
            pulp::format::ProcessContext context;
            context.sample_rate = rate; context.num_samples = frames;
            double output_energy = 0;
            auto process_pair = [&](GpuNamProcessor& expected, unsigned block) {
                for (unsigned ch = 0; ch < 2; ++ch)
                    for (unsigned i = 0; i < frames; ++i)
                        input[ch][i] = .25f * std::sin(float(block * frames + i) * (.011f + ch * .008f));
                const float* ip[]{input[0].data(), input[1].data()};
                float* op[]{output[0].data(), output[1].data()};
                float* rp[]{reference[0].data(), reference[1].data()};
                pulp::audio::BufferView<const float> iv(ip, 2, frames);
                pulp::audio::BufferView<float> ov(op, 2, frames), rv(rp, 2, frames);
                subject.process(ov, iv, mi, mo, context);
                expected.process(rv, iv, mi, mo, context);
                double maximum = 0;
                for (unsigned ch = 0; ch < 2; ++ch)
                    for (unsigned i = 0; i < frames; ++i) {
                        REQUIRE(std::isfinite(output[ch][i]));
                        output_energy += double(output[ch][i]) * output[ch][i];
                        maximum = std::max(maximum, std::abs(double(output[ch][i]) - reference[ch][i]));
                    }
                REQUIRE(maximum < 1e-4);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            };
            for (unsigned block = 0; block < 64; ++block) {
                if (block == 32) {
                    if (restore) REQUIRE(subject_state.deserialize(restored_state));
                    else subject_state.set_value(kEngine, float(requested));
                }
                process_pair(control, block);
                REQUIRE(subject.effective_engine() == initial);
                REQUIRE(subject.prepared_engine() == initial);
                REQUIRE(subject.latency_samples() == latency);
                if (block >= 32) {
                    REQUIRE(subject.requested_engine() == requested);
                    REQUIRE(subject.engine_change_pending());
                    REQUIRE(std::string(subject.engine_selection_status_text()).find("next activation") != std::string::npos);
                }
            }
            REQUIRE(output_energy > 1e-6);
            if (initial == 1) {
                const auto [produced, misses] = subject.gpu_block_stats();
                REQUIRE(produced > 0);
                REQUIRE(misses < 63); // At least one eligible callback selected GPU output.
            }
            control.release(); subject.release();
            // Compare stopped reprepare against a brand-new processor, not two
            // equally stale instances. Both start a documented fresh warm epoch.
            pulp::format::PrepareContext prepare;
            prepare.sample_rate = rate; prepare.max_buffer_size = frames;
            prepare.input_channels = 2; prepare.output_channels = 2;
            subject.prepare(prepare);
            GpuNamProcessor fresh;
            pulp::state::StateStore fresh_state;
            prepare_proc(fresh, fresh_state, rate, frames, float(requested));
            REQUIRE(subject.prepared_engine() == requested);
            REQUIRE(subject.effective_engine() == requested);
            REQUIRE_FALSE(subject.engine_change_pending());
            REQUIRE(subject.latency_samples() == latency);
            for (unsigned block = 0; block < 12; ++block) process_pair(fresh, block + 1000);
            fresh.release(); subject.release();
        }
    }
}
#endif

// The host reset copies the prewarmed CPU models back; every architecture's
// state must copy without allocating and restore the model exactly.
TEST_CASE("GPU NAM host reset is exact and allocation-free for LSTM and A2 models", "[nam][reset]") {
    constexpr std::size_t BLOCK = GpuNamProcessor::kInternalBlock;
    const auto loud = sine(BLOCK, 0.013f, 0.7f);
    const auto x = sine(BLOCK, 0.041f, 0.3f);
    const auto a2 = (std::filesystem::temp_directory_path() / "gpu_nam_reset_a2.nam").string();
    std::ofstream(a2, std::ios::binary) << slim_container_nam(2.0f, 3.0f);
    const std::string lstm = std::string(GPU_NAM_MODELS_DIR) + "/lstm.nam";
    // load_model() reports nothing, and a failed load runs dry, so check that the
    // intended architecture is the one actually prepared.
    const std::pair<std::string, const char*> models[] = {{lstm, "LSTM"}, {a2, "WaveNet-A2"}};
    for (const auto& [model, arch] : models) {
        INFO("model " << model);
        const auto fresh = render_reset_case(48000.0, loud, 0, false, x, 12, -1, model);
        REQUIRE(fresh.arch == arch);
        const auto stale = render_reset_case(48000.0, loud, 40, false, x, 12, -1, model);
        const auto reset = render_reset_case(48000.0, loud, 40, true, x, 12, -1, model);
        REQUIRE(energy_from(fresh.out, fresh.latency, BLOCK) > 1e-6);
        // Control: without the reset the earlier audio changes the output.
        REQUIRE(max_abs_diff(stale.out, fresh.out) > 1e-6);
        INFO("max |reset - fresh| = " << max_abs_diff(reset.out, fresh.out));
        REQUIRE(reset.out == fresh.out);
        REQUIRE(reset.reset_block_allocs == 0);
    }
    std::filesystem::remove(a2);
}

#if !defined(GPU_NAM_EXPERIMENTAL_STAMPED_WAVENET) && !defined(GPU_NAM_EXPERIMENTAL_SHARED_WAVENET_SESSION)
TEST_CASE("Cloud worker failure leaves callback fallback history intact", "[nam][gpu][surface-lease]") {
    constexpr unsigned block = 128;
    auto surface = pulp::render::GpuSurface::create_dawn();
    pulp::render::GpuSurface::Config config;
    config.width = config.height = 1;
    if (!surface || !surface->initialize(config)) {
        WARN("No GPU surface available for the Cloud ownership test");
        return;
    }

    nam::NamModel model;
    std::string error;
    REQUIRE(nam::load_nam(GPU_NAM_DEFAULT_MODEL_PATH, model, &error));
    GpuNamSurfaceLeaseSource source;
    source.publish(surface.get());
    GpuNamCloudNode subject(1, block, 48000, &model, nullptr, source.lease());
    GpuNamCloudNode reference(1, block, 48000, &model, nullptr, source.lease());
    if (!subject.prepare()) {
        WARN("No GPU compute device available on the test surface");
        return;
    }
    REQUIRE(reference.prepare());
    source.invalidate();

    std::array<float, block> input{}, older{}, failed{}, expected{}, actual{};
    const float* in[] = {input.data()};
    const float* earlier[] = {older.data()};
    pulp::audio::BufferView<const float> earlier_view(earlier, 1, block);
    float* failed_ptr[] = {failed.data()};
    float* expected_ptr[] = {expected.data()};
    float* actual_ptr[] = {actual.data()};
    pulp::audio::BufferView<const float> input_view(in, 1, block);
    pulp::audio::BufferView<float> failure_view(failed_ptr, 1, block);
    pulp::audio::BufferView<float> expected_view(expected_ptr, 1, block);
    pulp::audio::BufferView<float> actual_view(actual_ptr, 1, block);
    for (unsigned i = 0; i < 10; ++i) {
        for (unsigned j = 0; j < block; ++j)
            input[j] = 0.3f * std::sin((i * block + j) * 0.07f);
        subject.prime_fallback(input_view, block);
        reference.prime_fallback(input_view, block);
        subject.process_block(earlier_view, failure_view, block);
        REQUIRE(subject.worker_failed());
        older = input;
        subject.process_cpu_fallback(input_view, actual_view, block);
        reference.process_cpu_fallback(input_view, expected_view, block);
        REQUIRE(actual == expected);
    }
}
TEST_CASE("GPU NAM resets to fresh CPU audio after its Cloud worker fails",
          "[nam][gpu][surface-lease][reset]") {
    constexpr std::size_t block = GpuNamProcessor::kInternalBlock;
    constexpr double sample_rate = 48000.0;
    auto surface = pulp::render::GpuSurface::create_dawn();
    pulp::render::GpuSurface::Config config;
    config.width = config.height = 1;
    if (!surface || !surface->initialize(config)) {
        WARN("No GPU surface available for the Cloud processor test");
        return;
    }
    GpuNamSurfaceLeaseSource source;
    source.publish(surface.get());

    pulp::state::StateStore store;
    GpuNamProcessor proc;
    proc.set_gpu_surface_lease(source.lease());
    prepare_proc(proc, store, sample_rate, block, /*engine=*/1.0f);
    if (!proc.gpu_engine_active()) {
        REQUIRE_FALSE(gpu_device_present());
        proc.release();
        return;
    }
    const auto latency = proc.latency_samples();
    Driver driver(proc, block, sample_rate);
    const auto input = sine(block, 0.043f, 0.4f);
    driver.block_io(input, 12);

    // Revoke without notifying the processor, so only the worker observes
    // revocation and the callback must substitute the primed shadow.
    source.invalidate();
    bool fell_back = false;
    for (int attempt = 0; attempt < 50 && !fell_back; ++attempt) {
        driver.block_io(input, 4);
        fell_back = !proc.gpu_engine_active();
    }
    REQUIRE(fell_back);
    REQUIRE(proc.latency_samples() == latency);
    float energy = 0.0f;
    for (int i = 0; i < 5; ++i) {
        for (float sample : driver.block_io(input, 0)) energy += sample * sample;
    }
    REQUIRE(energy > 0.01f);

    pulp::state::StateStore reference_store;
    GpuNamProcessor reference;
    prepare_proc(reference, reference_store, sample_rate, block, /*engine=*/0.0f);
    REQUIRE(reference.latency_samples() == latency);
    Driver reference_driver(reference, block, sample_rate);
    for (int i = 0; i < 8; ++i) {
        driver.pctx.reset_requested = i == 0;
        REQUIRE(driver.block_io(input, 0) == reference_driver.block_io(input, 0));
    }
    store.set_value(kEngine, 0.0f);
    for (int i = 0; i < 4; ++i)
        REQUIRE(driver.block_io(input, 5) == reference_driver.block_io(input, 0));
    store.set_value(kEngine, 1.0f);
    for (int i = 0; i < 20; ++i)
        REQUIRE(driver.block_io(input, 5) == reference_driver.block_io(input, 0));
    REQUIRE_FALSE(proc.gpu_engine_active());
    REQUIRE(proc.latency_samples() == latency);
    reference.release();
    proc.release();
}
#endif
