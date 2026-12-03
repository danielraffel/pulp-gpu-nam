// GpuNamUi against a fake GpuNamEditorModel: the editor with no processor and no
// GPU audio engine behind it. The fake counts every call, so a detached editor
// can be shown to leave its model alone, which is what keeps a host that paints
// a closed editor away from a destroyed processor.

#include <catch2/catch_test_macros.hpp>

#include "gpu_nam_editor_model.hpp"
#include "gpu_nam_ui.hpp"

#include <pulp/state/store.hpp>
#if defined(GPU_NAM_VELLUM_EDITOR)
#include <vellum/view/screenshot.hpp>
#else
#include <pulp/view/screenshot.hpp>
#endif

#include <atomic>
#include <string>
#include <vector>

using namespace pulp;
using namespace pulp::examples;

namespace {

class CountingModel final : public GpuNamEditorModel {
public:
    mutable std::atomic<int> calls{0};
    std::vector<int> model_cycles;
    std::vector<int> ir_cycles;
    int model_clears = 0;

    bool user_model_loaded() const override { ++calls; return true; }
    std::string model_name() const override { ++calls; return "Fake.nam"; }
    std::string model_arch() const override { ++calls; return "WaveNet"; }
    int model_variant_count() const override { ++calls; return 2; }
    void cycle_model(int delta) override { ++calls; model_cycles.push_back(delta); }
    void clear_model() override { ++calls; ++model_clears; }
    bool user_ir_loaded() const override { ++calls; return true; }
    std::string ir_name() const override { ++calls; return "Fake.wav"; }
    void cycle_ir(int delta) override { ++calls; ir_cycles.push_back(delta); }
    void clear_ir() override { ++calls; }
    std::function<void(std::vector<std::string>)> editor_file_completion(
        bool, std::weak_ptr<void>) override {
        ++calls;
        return [](std::vector<std::string>) {};
    }
    std::pair<float, float> meter_levels_db() const override { ++calls; return {-12.0f, -6.0f}; }
    bool engine_bound_at_preparation() const override { ++calls; return true; }
    int requested_engine() const override { ++calls; return 1; }
    const char* engine_selection_status_text() const override { ++calls; return "GPU active"; }
    GpuNamGpuStatus gpu_status() const override {
        ++calls;
        GpuNamGpuStatus s;
        s.active = true;
        s.backend = "fake";
        return s;
    }
};

void paint_once(GpuNamUi& ui) {
    auto res = vw::capture_view(ui, 600, 400, 1.0f, vw::ScreenshotBackend::skia);
    INFO("capture reason: " << res.reason);
    REQUIRE(res.ok);
}

void drive_input(GpuNamUi& ui) {
    ui.show_settings(false);
    const auto c = ui.knob_center_for_test(0);
    ui.on_mouse_down(c);
    ui.on_mouse_drag({c.x, c.y - 120.0f});
    ui.on_mouse_up({c.x, c.y - 120.0f});
    ui.on_mouse_event({.position = c, .is_down = true, .phase = vw::MousePhase::press});
    ui.on_mouse_event({.position = c, .phase = vw::MousePhase::release});
    ui.show_settings(true);
    (void)ui.on_key_event({vw::KeyCode::enter, 0, true, false});
    (void)ui.on_key_event({vw::KeyCode::space, 0, true, false});
}

}  // namespace

TEST_CASE("GPU NAM file completions reach only an attached editor model",
          "[nam][ui][model][lifetime][chooser]") {
    state::StateStore store;
    CountingModel model;
    GpuNamUi ui(store, model);

    // Positive control: both chooser kinds request a callback from the model.
    for (bool is_model : {true, false}) {
        auto completion = ui.file_completion(is_model);
        REQUIRE(completion);
        completion({"selected-file"});
    }
    REQUIRE(model.calls.load() == 2);

    SECTION("explicit detach") {
        ui.detach_from_processor();
    }
#if GPU_NAM_HAS_EDITOR_OWNER_OBSERVER
    SECTION("owner release") {
        ui.on_owner_released();
    }
#endif
    REQUIRE(ui.detached_from_processor());
    model.calls = 0;
    for (bool is_model : {true, false}) {
        auto completion = ui.file_completion(is_model);
        REQUIRE(completion);  // late callers can still safely invoke it
        completion({"selected-file"});
        completion({});
    }
    CHECK(model.calls.load() == 0);
}

TEST_CASE("GPU NAM editor reads its readouts through the editor model", "[nam][ui][model]") {
    state::StateStore store;
    CountingModel model;
    GpuNamUi ui(store, model);
    ui.set_bounds({0.0f, 0.0f, 600.0f, 400.0f});

    paint_once(ui);
    const int face = model.calls.load();
    CHECK(face > 0);  // meters and the model/IR slots

    ui.show_settings(true);
    model.calls = 0;
    paint_once(ui);
    CHECK(model.calls.load() > 0);  // engine status, model details, GPU status
}

TEST_CASE("a detached GPU NAM editor never calls its model again", "[nam][ui][model][lifetime]") {
    state::StateStore store;
    CountingModel model;
    GpuNamUi ui(store, model);
    ui.set_bounds({0.0f, 0.0f, 600.0f, 400.0f});
    ui.show_settings(true);
    paint_once(ui);
    REQUIRE(model.calls.load() > 0);  // the instrument sees calls while attached

    ui.detach_from_processor();
    REQUIRE(ui.detached_from_processor());
    model.calls = 0;

    paint_once(ui);
    drive_input(ui);
    paint_once(ui);
    CHECK(model.calls.load() == 0);
    CHECK(model.model_cycles.empty());
    CHECK(model.ir_cycles.empty());
    CHECK(model.model_clears == 0);
}

#if GPU_NAM_HAS_EDITOR_OWNER_OBSERVER
TEST_CASE("a GPU NAM editor whose owner is released never calls its model again",
          "[nam][ui][model][lifetime]") {
    state::StateStore store;
    CountingModel model;
    GpuNamUi ui(store, model);
    ui.set_bounds({0.0f, 0.0f, 600.0f, 400.0f});
    paint_once(ui);
    REQUIRE(model.calls.load() > 0);

    ui.on_owner_released();
    REQUIRE(ui.detached_from_processor());
    model.calls = 0;

    paint_once(ui);
    drive_input(ui);
    CHECK(model.calls.load() == 0);
}
#endif
