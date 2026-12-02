// Headless screenshot capture for the GPU NAM editor.
// Builds the processor, loads the default model, pushes a short noise burst so
// the live spectrum display has content, builds the editor via create_view(), and
// renders to a PNG with no GPU window and no audio device.
//
//   gpu-nam-shot [out.png] [--raster|--gpu]
//
//   GN_GPU=1   route the AUDIO through the GPU engine (kEngine=1); blocks are
//              paced at real-time so the non-RT GPU worker gets the wall-clock gap
//              it has in a live host.

#include "gpu_nam_processor.hpp"  // pulls in BufferView + MidiBuffer via processor.hpp
#include "gpu_nam_ui.hpp"
#if defined(GPU_NAM_VELLUM_EDITOR)
#include <vellum/view/screenshot.hpp>
#else
#include <pulp/view/screenshot.hpp>
#endif

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    using namespace pulp;
    namespace vw = pulp::examples::vw;
    using vw::ScreenshotBackend;

    const char* out = "/tmp/gpu_nam_ui.png";
    bool want_gpu = false;
    bool want_settings = false;
    bool want_slim_info = false;
    std::string model_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--gpu") want_gpu = true;
        else if (arg == "--raster") want_gpu = false;
        else if (arg == "--settings") want_settings = true;
        else if (arg == "--slim-info") want_slim_info = true;
        else if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (!arg.empty() && arg[0] != '-') out = argv[i];
    }

    state::StateStore store;
    examples::GpuNamProcessor proc;
    proc.set_state_store(&store);
    proc.define_parameters(store);
    store.set_value(examples::kInputGain, 0.0f);
    store.set_value(examples::kOutputGain, 0.0f);
    store.set_value(examples::kMix, 100.0f);
    store.set_value(examples::kBypass, 0.0f);
    const bool gpu_engine = std::getenv("GN_GPU") != nullptr;
    store.set_value(examples::kEngine, gpu_engine ? 1.0f : 0.0f);
    // Optional explicit model (e.g. a SlimmableContainer to exercise the Slim row).
    // Requested BEFORE prepare() so it loads synchronously.
    if (!model_path.empty()) proc.load_model(model_path);

    constexpr int BLOCK = 512;
    constexpr double SR = 48000.0;
    format::PrepareContext ctx;
    ctx.sample_rate = SR;
    ctx.max_buffer_size = BLOCK;
    ctx.input_channels = 2;
    ctx.output_channels = 2;
    proc.prepare(ctx);

    std::uint32_t s = 0xC0FFEE11u;
    std::vector<float> l(BLOCK), r(BLOCK), ol(BLOCK), orr(BLOCK);
    midi::MidiBuffer min, mout;
    format::ProcessContext pctx;
    pctx.sample_rate = SR;
    pctx.num_samples = BLOCK;
    const int nblocks = gpu_engine ? 64 : 48;
    for (int b = 0; b < nblocks; ++b) {
        for (int i = 0; i < BLOCK; ++i) {
            s = s * 1664525u + 1013904223u;
            const float white = static_cast<float>(s >> 8) / 8388608.0f - 1.0f;
            // Idle editor for the faithful comparison: silence keeps the edge
            // meters dark like NAM at rest. (GN_GPU still exercises the worker.)
            l[i] = r[i] = gpu_engine ? 0.4f * white : 0.0f;
        }
        const float* inp[2] = {l.data(), r.data()};
        float* outp[2] = {ol.data(), orr.data()};
        audio::BufferView<const float> in(inp, 2, BLOCK);
        audio::BufferView<float> ob(outp, 2, BLOCK);
        proc.process(ob, in, min, mout, pctx);
        if (gpu_engine) std::this_thread::sleep_for(
            std::chrono::microseconds(static_cast<long>(BLOCK / SR * 1e6)));
    }
    const auto status = proc.gpu_status();
    const auto delivery_label = gpu_nam_delivery_label(status.active, status.delivery);
    std::printf("GPU NAM: engine=%s backend=%s worker_produced=%llu worker_service_us=%.0f delivery=%s model=%s\n",
                status.active ? "GPU" : "CPU", status.backend.c_str(),
                static_cast<unsigned long long>(status.worker_produced), status.worker_service_avg_us,
                delivery_label.c_str(), proc.model_name().c_str());

    ScreenshotBackend backend = ScreenshotBackend::skia;
    if (want_gpu) {
        if (vw::has_gpu_capture()) backend = ScreenshotBackend::gpu;
        else std::printf("GPU NAM: --gpu requested but no GPU capture backend; "
                         "falling back to CPU raster.\n");
    }

    auto v = proc.create_view();
    if (want_settings)
        if (auto* ui = dynamic_cast<examples::GpuNamUi*>(v.get())) {
            ui->show_settings(true);
            if (want_slim_info) ui->show_slim_info(true);
        }
    const bool ok = vw::render_to_file(*v, 600, 400, out, 2.0f, backend);
    std::printf("GPU NAM editor screenshot [%s]: %s -> %s\n",
                backend == ScreenshotBackend::gpu ? "gpu" : "raster",
                ok ? "OK" : "FAILED", out);
    proc.release();
    return ok ? 0 : 1;
}
