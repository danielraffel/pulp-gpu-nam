// GPU NAM editor tests: the faithful editor renders a non-blank, asset-composited
// frame through the Skia backend, and pointer input drives real parameters (knob
// drag, Noise-Gate / EQ toggles). Headless — no window, no audio device.

#include <catch2/catch_test_macros.hpp>

#include <pulp/state/store.hpp>
#if defined(GPU_NAM_VELLUM_EDITOR)
#include <vellum/view/screenshot.hpp>
#else
#include <pulp/view/screenshot.hpp>
#endif

#include "gpu_nam_processor.hpp"
#include "gpu_nam_ui.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <string>

// The owner-release test retires its store into a PROT_NONE page, which needs
// POSIX memory protection. Other platforms skip that one test.
#if GPU_NAM_HAS_EDITOR_OWNER_OBSERVER && !defined(_WIN32)
#define GPU_NAM_TEST_PROTECTED_STORE 1
#include <sys/mman.h>
#include <unistd.h>
#else
#define GPU_NAM_TEST_PROTECTED_STORE 0
#endif

using namespace pulp;
using namespace pulp::examples;

namespace {

std::unique_ptr<GpuNamProcessor> make_prepared(state::StateStore& store) {
    auto proc = std::make_unique<GpuNamProcessor>();
    proc->set_state_store(&store);
    proc->define_parameters(store);
    format::PrepareContext ctx;
    ctx.sample_rate = 48000.0;
    ctx.max_buffer_size = 512;
    ctx.input_channels = 2;
    ctx.output_channels = 2;
    proc->prepare(ctx);
    return proc;
}

GpuNamUi& as_ui(vw::View& v) { return dynamic_cast<GpuNamUi&>(v); }

// Retain zeroed storage after destruction so a stale mutex read fails
// deterministically. Both allocation and object lifetime unwind on REQUIRE.
struct PlacementProcessor {
    struct FreeStorage {
        void operator()(void* p) const {
            ::operator delete(p, std::align_val_t{alignof(GpuNamProcessor)});
        }
    };
    struct DestroyProcessor {
        void operator()(GpuNamProcessor* p) const {
            p->release();
            p->~GpuNamProcessor();
        }
    };
    std::unique_ptr<void, FreeStorage> storage{
        ::operator new(sizeof(GpuNamProcessor), std::align_val_t{alignof(GpuNamProcessor)})};
    std::unique_ptr<GpuNamProcessor, DestroyProcessor> proc{
        new (storage.get()) GpuNamProcessor()};

    void destroy() {
        proc.reset();
        std::memset(storage.get(), 0, sizeof(GpuNamProcessor));
    }
};

#if GPU_NAM_TEST_PROTECTED_STORE
// The SDK itself need not be ASan-instrumented: make a retired store unreadable
// so even an out-of-line SDK call from an editor destructor exposes a stale use.
struct ProtectedStore {
    struct Unmap {
        std::size_t size;
        void operator()(void* p) const { munmap(p, size); }
    };
    struct Destroy {
        void operator()(state::StateStore* p) const { p->~StateStore(); }
    };
    static std::size_t mapping_size() {
        const auto page = static_cast<std::size_t>(getpagesize());
        return ((sizeof(state::StateStore) + page - 1) / page) * page;
    }
    static void* allocate() {
        void* p = mmap(nullptr, mapping_size(), PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        return p;
    }
    std::unique_ptr<void, Unmap> storage{allocate(), Unmap{mapping_size()}};
    std::unique_ptr<state::StateStore, Destroy> store{
        new (storage.get()) state::StateStore()};
    void retire() {
        store.reset();
        REQUIRE(mprotect(storage.get(), mapping_size(), PROT_NONE) == 0);
    }
};
#endif

void detached_input(GpuNamUi& ui) {
    ui.show_settings(false);  // Do not let the settings overlay swallow the drag.
    const auto c = ui.knob_center_for_test(0);
    ui.on_mouse_down(c);
    ui.on_mouse_drag({c.x, c.y - 120.0f});
    ui.on_mouse_up({c.x, c.y - 120.0f});
    ui.on_mouse_event({.position = c, .is_down = true, .phase = vw::MousePhase::press});
    ui.on_mouse_event({.position = {c.x, c.y - 120.0f}, .is_down = true,
                       .phase = vw::MousePhase::drag});
    ui.on_mouse_event({.position = c, .phase = vw::MousePhase::release});
    ui.show_settings(true);
    CHECK_FALSE(ui.on_key_event({vw::KeyCode::enter, 0, true, false}));
    CHECK_FALSE(ui.on_key_event({vw::KeyCode::space, 0, true, false}));
}

}  // namespace

TEST_CASE("GPU NAM editor renders a non-blank, asset-composited frame", "[nam][ui]") {
    state::StateStore store;
    auto proc = make_prepared(store);
    auto v = proc->create_view();
    REQUIRE(v);

    // Skia backend composites the reused bitmap/SVG chrome (CoreGraphics can't).
    auto res = vw::capture_view(*v, 600, 400, 2.0f, vw::ScreenshotBackend::skia);
    INFO("capture reason: " << res.reason);
    REQUIRE(res.ok);                 // passes the content floor — not a blank fill
    REQUIRE(res.png.size() > 5000);  // textured, composited chrome (not a flat rect)
    proc->release();
}

TEST_CASE("GPU NAM editor toggles drive Noise-Gate / EQ parameters", "[nam][ui]") {
    state::StateStore store;
    auto proc = make_prepared(store);
    auto v = proc->create_view();
    auto& ui = as_ui(*v);
    ui.set_bounds({0.0f, 0.0f, 600.0f, 400.0f});

    auto click = [&](vw::Point p) { ui.on_mouse_down(p); ui.on_mouse_up(p); };

    const bool ng0 = store.get_value(kNoiseGateActive) >= 0.5f;
    click(ui.toggle_center_for_test(0));
    REQUIRE((store.get_value(kNoiseGateActive) >= 0.5f) != ng0);

    const bool eq0 = store.get_value(kEQActive) >= 0.5f;
    click(ui.toggle_center_for_test(1));
    REQUIRE((store.get_value(kEQActive) >= 0.5f) != eq0);
    proc->release();
}

TEST_CASE("GPU NAM editor knob drag changes the parameter", "[nam][ui]") {
    state::StateStore store;
    auto proc = make_prepared(store);
    auto v = proc->create_view();
    auto& ui = as_ui(*v);
    ui.set_bounds({0.0f, 0.0f, 600.0f, 400.0f});

    // Drag the Input knob (index 0) upward → value increases (up = louder).
    const vw::Point c = ui.knob_center_for_test(0);
    const float v0 = store.get_value(kInputGain);
    ui.on_mouse_down(c);
    ui.on_mouse_drag({c.x, c.y - 120.0f});
    ui.on_mouse_up({c.x, c.y - 120.0f});
    REQUIRE(store.get_value(kInputGain) > v0);
    proc->release();
}

// A packed SlimmableContainer with two memoryless variants — enough for the UI to
// show the Slim row and for a variant click to move the size param.
static std::string ui_slim_container() {
    auto v = [](float g) {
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
        "\"submodels\":[{\"max_value\":0.5,\"model\":") + v(2.0f) +
        "},{\"max_value\":1.0,\"model\":" + v(3.0f) + "}]},\"weights\":[]}";
}

TEST_CASE("GPU NAM settings Output Mode selector picks each mode", "[nam][ui]") {
    state::StateStore store;
    auto proc = make_prepared(store);
    auto v = proc->create_view();
    auto& ui = as_ui(*v);
    ui.set_bounds({0.0f, 0.0f, 600.0f, 400.0f});
    ui.show_settings(true);
    // Paint once so the settings-page hit rects are computed.
    auto res = vw::capture_view(*v, 600, 400, 2.0f, vw::ScreenshotBackend::skia);
    if (!res.ok) { WARN("settings render unavailable: " << res.reason); proc->release(); return; }
    auto click = [&](vw::Point p) { ui.on_mouse_down(p); ui.on_mouse_up(p); };

    // Default is Normalized (parity with NAM).
    CHECK(store.get_value(kOutputMode) == 1.0f);
    click(ui.output_mode_center_for_test(0));  // Raw
    CHECK(store.get_value(kOutputMode) == 0.0f);
    click(ui.output_mode_center_for_test(2));  // Calibrated
    CHECK(store.get_value(kOutputMode) == 2.0f);
    click(ui.output_mode_center_for_test(1));  // Normalized
    CHECK(store.get_value(kOutputMode) == 1.0f);
    proc->release();
}

TEST_CASE("GPU NAM settings keyboard traversal and activation", "[nam][ui][keyboard]") {
    state::StateStore store;
    auto proc = make_prepared(store);
    auto v = proc->create_view();
    auto& ui = as_ui(*v);
    ui.set_bounds({0.0f, 0.0f, 600.0f, 400.0f});
    ui.show_settings(true);

    // The first focusable setting is CPU. Tab advances to GPU, and Enter
    // activates the focused choice without requiring a pointer event.
    REQUIRE(ui.settings_focus_index_for_test() == 1);
    CHECK(ui.on_key_event({vw::KeyCode::tab, 0, true, false}));
    CHECK(ui.settings_focus_index_for_test() == 2);
    CHECK(ui.on_key_event({vw::KeyCode::enter, 0, true, false}));
    CHECK(store.get_value(kEngine) == 1.0f);

    // Shift-Tab reverses the traversal and Space activates the CPU choice.
    CHECK(ui.on_key_event({vw::KeyCode::tab, vw::kModShift, true, false}));
    CHECK(ui.settings_focus_index_for_test() == 1);
    CHECK(ui.on_key_event({vw::KeyCode::space, 0, true, false}));
    CHECK(store.get_value(kEngine) == 0.0f);

    // Horizontal arrows change a segmented choice while retaining focus.
    CHECK(ui.on_key_event({vw::KeyCode::right, 0, true, false}));
    CHECK(ui.settings_focus_index_for_test() == 2);
    CHECK(store.get_value(kEngine) == 1.0f);

    // Escape closes the overlay and consumes the key.
    CHECK(ui.on_key_event({vw::KeyCode::escape, 0, true, false}));
    CHECK_FALSE(ui.settings_focus_index_for_test() >= 0);
    proc->release();
}

TEST_CASE("GPU NAM settings shows a Slim selector only for a multi-variant model", "[nam][ui][a2]") {
    const auto path = (std::filesystem::temp_directory_path() / "gpu_nam_ui_slim.nam").string();
    std::ofstream(path, std::ios::binary) << ui_slim_container();

    state::StateStore store;
    auto proc = std::make_unique<GpuNamProcessor>();
    proc->set_state_store(&store);
    proc->define_parameters(store);
    proc->load_model(path);            // before prepare -> synchronous load
    format::PrepareContext ctx;
    ctx.sample_rate = 48000.0; ctx.max_buffer_size = 512;
    ctx.input_channels = 2; ctx.output_channels = 2;
    proc->prepare(ctx);
    REQUIRE(proc->model_variant_count() == 2);

    auto v = proc->create_view();
    auto& ui = as_ui(*v);
    ui.set_bounds({0.0f, 0.0f, 600.0f, 400.0f});
    ui.show_settings(true);
    auto res = vw::capture_view(*v, 600, 400, 2.0f, vw::ScreenshotBackend::skia);
    if (!res.ok) { WARN("settings render unavailable: " << res.reason); proc->release();
                   std::filesystem::remove(path); return; }
    REQUIRE(ui.slim_count_for_test() == 2);

    // Default selects Full (size 1.0); clicking Lite drops the size below the 0.5
    // boundary so set_size will pick the smaller variant.
    ui.on_mouse_down(ui.slim_center_for_test(0));  // Lite
    ui.on_mouse_up(ui.slim_center_for_test(0));
    CHECK(store.get_value(kSize) < 0.5f);
    ui.on_mouse_down(ui.slim_center_for_test(1));  // Full
    ui.on_mouse_up(ui.slim_center_for_test(1));
    CHECK(store.get_value(kSize) == 1.0f);

    // The ⓘ next to SLIM SIZE toggles a purely informational popover; it must not
    // touch the size parameter, and closing settings must dismiss it.
    const float size_before = store.get_value(kSize);
    CHECK_FALSE(ui.slim_info_open_for_test());
    ui.on_mouse_down(ui.slim_info_center_for_test());
    ui.on_mouse_up(ui.slim_info_center_for_test());
    CHECK(ui.slim_info_open_for_test());
    CHECK(store.get_value(kSize) == size_before);
    ui.on_mouse_down(ui.slim_info_center_for_test());  // toggle closed
    ui.on_mouse_up(ui.slim_info_center_for_test());
    CHECK_FALSE(ui.slim_info_open_for_test());
    ui.show_slim_info(true);
    ui.show_settings(false);                            // closing settings dismisses it
    CHECK_FALSE(ui.slim_info_open_for_test());
    proc->release();
    std::filesystem::remove(path);
}

// A standalone window destroys its processor from the close callback, while
// its host may retain the editor and deliver another display-link frame.
TEST_CASE("GPU NAM editor paints safely after its processor is destroyed",
          "[nam][ui][lifetime]") {
    int begins = 0;
    int ends = 0;
    auto store = std::make_unique<state::StateStore>();
    PlacementProcessor holder;
    auto* proc = holder.proc.get();
    proc->set_state_store(store.get());
    proc->define_parameters(*store);
    format::PrepareContext ctx;
    ctx.sample_rate = 48000.0;
    ctx.max_buffer_size = 512;
    ctx.input_channels = 2;
    ctx.output_channels = 2;
    proc->prepare(ctx);
    auto v = proc->create_view();
    auto& ui = as_ui(*v);
    ui.set_bounds({0.0f, 0.0f, 600.0f, 400.0f});
    ui.show_settings(true);
    const auto before = vw::capture_view(*v, 600, 400, 1.0f, vw::ScreenshotBackend::skia);
    INFO("capture reason: " << before.reason);
    REQUIRE(before.ok);
    ui.show_settings(false);
    store->set_gesture_callbacks([&](state::ParamID) { ++begins; },
                                 [&](state::ParamID) { ++ends; });
    const auto c = ui.knob_center_for_test(0);
    ui.on_mouse_down(c);
    REQUIRE(store->open_gesture_count() == 1);
    ui.on_mouse_drag({c.x, c.y - 40.0f});
    proc->on_view_closed(*v);
    CHECK(ui.detached_from_processor());
    CHECK_FALSE(ui.wants_continuous_repaint());
    CHECK(begins == 1);
    CHECK(ends == 1);
    CHECK(store->open_gesture_count() == 0);
    proc->on_view_closed(*v);  // repeated close and release must not end twice
    ui.on_mouse_up(c);
    CHECK(ends == 1);
    const float gain = store->get_value(kInputGain);
    store->set_value(kEngine, 1.0f);  // focused CPU activation would change it
    holder.destroy();
    detached_input(ui);
    CHECK(store->get_value(kInputGain) == gain);
    CHECK(store->get_value(kEngine) == 1.0f);
    CHECK(begins == 1);
    CHECK(ends == 1);
    vw::CaptureResult after;
    REQUIRE_NOTHROW(after = vw::capture_view(*v, 600, 400, 1.0f, vw::ScreenshotBackend::skia));
    CHECK(after.ok);
    store.reset();
    detached_input(ui);
    REQUIRE_NOTHROW(after = vw::capture_view(*v, 600, 400, 1.0f, vw::ScreenshotBackend::skia));
    CHECK(after.ok);
    v.reset();
    CHECK(ends == 1);
}

#if GPU_NAM_TEST_PROTECTED_STORE
TEST_CASE("GPU NAM editor owner release detaches without a close callback",
          "[nam][ui][lifetime][owner-observer]") {
    int ends = 0;
    ProtectedStore guarded_store;
    auto* store = guarded_store.store.get();
    PlacementProcessor holder;
    auto* proc = holder.proc.get();
    proc->set_state_store(store);
    proc->define_parameters(*store);
    auto v = proc->create_view();
    auto& ui = as_ui(*v);
    ui.set_bounds({0.0f, 0.0f, 600.0f, 400.0f});
    ui.show_settings(true);
    REQUIRE(vw::capture_view(*v, 600, 400, 1.0f, vw::ScreenshotBackend::skia).ok);
    ui.show_settings(false);
    store->set_gesture_callbacks({}, [&](state::ParamID) { ++ends; });
    ui.on_mouse_down(ui.knob_center_for_test(0));
    REQUIRE(store->open_gesture_count() == 1);
    auto* observer = dynamic_cast<format::EditorOwnerObserver*>(v.get());
    REQUIRE(observer);
    // The SDK delivers this notification AFTER the instance is gone. No close
    // callback and no gesture end can run against the retired store.
    holder.destroy();
    guarded_store.retire();
    observer->on_owner_released();
    CHECK(ui.detached_from_processor());
    CHECK_FALSE(ui.wants_continuous_repaint());
    detached_input(ui);
    vw::CaptureResult after;
    REQUIRE_NOTHROW(after = vw::capture_view(*v, 600, 400, 1.0f, vw::ScreenshotBackend::skia));
    CHECK(after.ok);
    observer->on_owner_released();
    v.reset();
    CHECK(ends == 0);
}
#endif

TEST_CASE("GPU NAM file completions respect editor and processor lifetime",
          "[nam][ui][lifetime][chooser]") {
    struct TempModel {
        std::filesystem::path path = std::filesystem::temp_directory_path() / "gpu_nam_chooser_lifetime.nam";
        ~TempModel() { std::error_code ec; std::filesystem::remove(path, ec); }
    } model;
    std::ofstream(model.path) << ui_slim_container();
    state::StateStore store;
    PlacementProcessor holder;
    auto* proc = holder.proc.get();
    proc->set_state_store(&store);
    proc->define_parameters(store);
    auto v = proc->create_view();
    auto& ui = as_ui(*v);
    auto load_model = ui.file_completion(true);
    auto load_ir = ui.file_completion(false);
    // Positive control: this is the actual completion used by the native picker.
    load_model({model.path.string()});
    REQUIRE(proc->user_model_loaded());
    proc->clear_model();
    REQUIRE_FALSE(proc->user_model_loaded());
    SECTION("closed editor suppresses completion while its processor lives") {
        proc->on_view_closed(*v);
        load_model({model.path.string()});
        CHECK_FALSE(proc->user_model_loaded());
    }
    SECTION("destroyed editor suppresses completion while its processor lives") {
        v.reset();
        load_model({model.path.string()});
        CHECK_FALSE(proc->user_model_loaded());
    }
    SECTION("processor can retire before the owner-release notification") {
        holder.destroy();
        REQUIRE_NOTHROW(load_model({model.path.string()}));
        REQUIRE_NOTHROW(load_ir({model.path.string()}));
    }
    // Completion objects can also outlive both parties, for either file slot.
    v.reset();
    holder.destroy();
    REQUIRE_NOTHROW(load_model({model.path.string()}));
    REQUIRE_NOTHROW(load_ir({model.path.string()}));
}
