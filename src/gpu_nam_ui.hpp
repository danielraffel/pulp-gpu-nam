#pragma once

// Native GPU UI for the GPU NAM example, a faithful recreation of
// NeuralAmpModelerPlugin's editor built entirely in Pulp's view/canvas stack and
// rendered through Skia/Dawn. The image + font assets are reused from the plugin
// under their own licenses (see assets/nam/ATTRIBUTION.md); none of the plugin's
// iPlug2/IGraphics UI code is used — the layout, painting, and interaction here
// are an independent Pulp implementation.
//
// Layout mirrors NeuralAmpModeler.cpp's mLayoutFunc in a 600×400 design space
// (its Background art size): a title band, a six-knob row (Input · Gate · Bass ·
// Middle · Treble · Output), Noise-Gate and EQ slide switches under their knobs,
// input/output edge meters, and Model + IR file slots. A settings gear reveals
// this demo's GPU-specific controls (audio Engine CPU/GPU + Bypass + live GPU
// selections), keeping them off the faithful face panel. In the experimental
// stamped build Engine is preparation-bound rather than live-switchable. Pointer input drives real
// parameters through host gestures (begin/set/finish) so edits stick and record.

#include "gpu_nam_editor_model.hpp"
#include "gpu_nam_paths.hpp"
#include "output_calibration.hpp"  // nam::OutputMode / output_mode_from_param
#include <pulp/state/parameter_edit.hpp>
#include <pulp/state/store.hpp>
// The editor is written against one view layer at a time: Pulp's own on an SDK
// that keeps it, Vellum's on an SDK whose UI comes from Vellum
// (GPU_NAM_VELLUM_EDITOR, set by the build). The two expose the same calls.
#if defined(GPU_NAM_VELLUM_EDITOR)
#include <vellum/view/view.hpp>
#include <vellum/view/file_chooser.hpp>
#include <vellum/canvas/canvas.hpp>
#include <vellum/canvas/bundled_fonts.hpp>
#else
#include <pulp/view/view.hpp>
#include <pulp/view/file_chooser.hpp>
#include <pulp/canvas/canvas.hpp>
#include <pulp/canvas/bundled_fonts.hpp>
#endif
#if __has_include(<pulp/format/editor_owner.hpp>)
#include <pulp/format/editor_owner.hpp>
#define GPU_NAM_HAS_EDITOR_OWNER_OBSERVER 1
#else
#define GPU_NAM_HAS_EDITOR_OWNER_OBSERVER 0
#endif
// The editor animates (meters, GPU status), so it asks for a frame after every
// paint. Vellum's plug-in view host paints synchronously inside
// request_repaint(), so under Vellum a request made from paint() re-enters
// paint() until the stack runs out. There the editor's idle tick asks for the
// next frame instead, outside any paint.
#if defined(GPU_NAM_VELLUM_EDITOR) && __has_include(<pulp/vellum/editor_idle.hpp>)
#include <pulp/vellum/editor_idle.hpp>
#define GPU_NAM_REPAINT_FROM_EDITOR_IDLE 1
#else
#define GPU_NAM_REPAINT_FROM_EDITOR_IDLE 0
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef GPU_NAM_VERSION_STRING
#define GPU_NAM_VERSION_STRING "1.3.1"
#endif

namespace pulp::examples {

#if defined(GPU_NAM_VELLUM_EDITOR)
namespace cv = ::vellum::canvas;
namespace vw = ::vellum::view;
#else
namespace cv = pulp::canvas;
namespace vw = pulp::view;
#endif

// NAM's mLayoutFunc geometry, in its 600×400 design space (all values in design
// units; the view scales uniformly to the host window). Derived independently
// from the documented IRECT math, not copied from iPlug2 code.
namespace nam_geom {
inline constexpr float kW = 600.0f, kH = 400.0f;
inline constexpr float kContentL = 30.0f, kContentT = 30.0f;
inline constexpr float kContentR = 570.0f, kContentB = 370.0f;
inline constexpr float kTitleH = 50.0f;
inline constexpr int   kNumKnobs = 6;
inline constexpr float kKnobAreaL = 50.0f, kKnobAreaR = 550.0f;
inline constexpr float kKnobCy = 152.0f, kKnobR = 33.0f;
inline constexpr float kKnobLabelY = 110.0f, kKnobValueY = 202.0f;
inline constexpr float kToggleY = 232.0f, kToggleW = 38.0f, kToggleH = 17.0f;
inline constexpr float kToggleLabelY = 268.0f;
// File rows span most of the content width like NAM: a type icon sits to the
// LEFT of a wide FileBackground field; the field carries a left-aligned
// folder + ‹ › browse cluster, centered path text, and a right-edge globe.
inline constexpr float kFileIconL = 32.0f;   // type icon (model / IR), left of field
inline constexpr float kFileFieldL = 58.0f;  // FileBackground left edge
inline constexpr float kFileR = 560.0f;      // FileBackground right edge
inline constexpr float kModelT = 312.0f, kFileH = 30.0f, kIrDy = 38.0f;
inline constexpr float kMeterInL = 10.0f, kMeterOutL = 560.0f;
inline constexpr float kMeterT = 86.0f, kMeterW = 30.0f, kMeterH = 178.0f;
// Settings gear: inside the panel on the title line, right of the title (NAM
// places it there, not in the window corner).
inline constexpr float kGearX = 534.0f, kGearY = 46.0f, kGearSz = 20.0f;
inline float knob_cx(int i) {
    const float cw = (kKnobAreaR - kKnobAreaL) / kNumKnobs;
    return kKnobAreaL + (static_cast<float>(i) + 0.5f) * cw;
}
}  // namespace nam_geom

// NAM's palette, sampled from the reference editor.
struct GnColors {
    cv::Color panel      = cv::Color::rgba8(25, 25, 25);     // #191919 letterbox
    cv::Color accent     = cv::Color::rgba8(93, 131, 226);   // #5D83E2 cornflower blue
    cv::Color accent_dim = cv::Color::rgba8(74, 104, 190);
    cv::Color text       = cv::Color::rgba8(214, 214, 218);
    cv::Color text_dim   = cv::Color::rgba8(150, 150, 156);
    cv::Color arc_track  = cv::Color::rgba8(52, 52, 60);
    cv::Color toggle_off = cv::Color::rgba8(72, 72, 80);
    cv::Color overlay    = cv::Color::rgba8(12, 12, 14);
};

// The editor borrows its processor and parameter store. A host may keep the
// view, and keep painting it, after the instance is gone: a standalone window
// destroys its processor from the close callback while the display link can
// still deliver a frame, and some plug-in hosts dispose the instance before the
// editor. Once detached, the editor draws only its static face and ignores
// input, so nothing reaches the processor's mutexes or the store again.
class GpuNamUi : public vw::View
#if GPU_NAM_HAS_EDITOR_OWNER_OBSERVER
    , public pulp::format::EditorOwnerObserver
#endif
#if GPU_NAM_REPAINT_FROM_EDITOR_IDLE
    , public pulp::vellum::EditorIdleTarget
#endif
{
public:
    GpuNamUi(pulp::state::StateStore& store,
             pulp::examples::GpuNamEditorModel& model)
        : store_(store), model_(model) {
        asset_dir_ = gpu_nam_asset_dir();
        ensure_fonts();
        // This editor is a custom-painted surface, so it has no child View
        // controls for the host's normal focus traversal to discover. Claim
        // focus on pointer entry and expose the settings controls through the
        // small keyboard focus ring below.
        set_focusable(true);
        set_continuous_repaint(true);
        set_requires_gpu_host(true);
    }

    ~GpuNamUi() override {
        invalidate_chooser_callbacks();
        if (!detached_) finish_knob_gesture();
    }

    // Stop borrowing the processor and store. Called by
    // GpuNamProcessor::on_view_closed while both are still alive, so an
    // in-flight knob gesture is closed cleanly. Idempotent.
    void detach_from_processor() {
        if (detached_) return;
        finish_knob_gesture();
        pointer_down_ = false;
        show_settings(false);
        set_continuous_repaint(false);
        invalidate_chooser_callbacks();
        detached_ = true;
    }
    bool detached_from_processor() const { return detached_; }
    vw::FileChooser::ResultCallback file_completion(bool model) {
        // Hosts may retain the editor after its borrowed model is destroyed.
        if (detached_) return [](std::vector<std::string>) {};
        return model_.editor_file_completion(model, chooser_lifetime_);
    }

#if GPU_NAM_HAS_EDITOR_OWNER_OBSERVER
    // The instance is already gone here, so nothing may touch the store. A
    // gesture still open at this point cannot be ended against it.
    void on_owner_released() override {
        active_knob_ = -1;
        pointer_down_ = false;
        show_settings_ = false;
        show_slim_info_ = false;
        settings_focus_index_ = -1;
        set_continuous_repaint(false);
        invalidate_chooser_callbacks();
        detached_ = true;
    }
#endif

    void paint(cv::Canvas& canvas) override {
        compute_transform();
        // Letterbox fill behind the fixed-aspect design surface.
        canvas.set_fill_color(colors_.panel);
        canvas.fill_rect(0, 0, local_bounds().width, local_bounds().height);

        paint_background(canvas);
        if (detached_) return;  // static face only; no repaint loop
        paint_title(canvas);
        paint_meters(canvas);
        paint_knobs(canvas);
        paint_toggles(canvas);
        paint_file_slots(canvas);
        paint_gear(canvas);
        if (show_settings_) paint_settings(canvas);
#if !GPU_NAM_REPAINT_FROM_EDITOR_IDLE
        request_repaint();
#endif
    }

#if GPU_NAM_REPAINT_FROM_EDITOR_IDLE
    // The idle tick drives the meters and status readouts. A detached editor
    // shows its static face and needs no further frames.
    void editor_idle() override {
        if (!detached_) request_repaint();
    }
#endif

    void on_mouse_event(const vw::MouseEvent& e) override {
        if (detached_) return;
        switch (e.phase) {
            case vw::MousePhase::press:   pointer_press(e.position); break;
            case vw::MousePhase::drag:    pointer_move(e.position); break;
            case vw::MousePhase::release: pointer_release(); break;
            case vw::MousePhase::hover:   break;
            case vw::MousePhase::automatic:
                if (e.is_down) { pointer_down_ ? pointer_move(e.position) : pointer_press(e.position); }
                break;
        }
    }
    void on_mouse_down(vw::Point p) override { if (!detached_) pointer_press(p); }
    void on_mouse_drag(vw::Point p) override { if (!detached_) pointer_move(p); }
    void on_mouse_up(vw::Point) override { if (!detached_) pointer_release(); }

    // Open/close the settings overlay programmatically (screenshots, tests).
    void show_settings(bool on) {
        show_settings_ = on;
        if (on) settings_focus_index_ = kSettingsFirstControl;
        else {
            show_slim_info_ = false;
            settings_focus_index_ = -1;
        }
    }
    // Open/close the slim-size info popover programmatically (screenshots, tests).
    void show_slim_info(bool on) { show_slim_info_ = on; }

    // Test accessors (headless interaction verification).
    vw::Point knob_center_for_test(int i) {
        compute_transform();
        return {sx(nam_geom::knob_cx(i)), sy(nam_geom::kKnobCy)};
    }
    vw::Point toggle_center_for_test(int which) {  // 0 = noise gate, 1 = EQ
        compute_transform();
        const int knob = which == 0 ? 1 : 3;
        return {sx(nam_geom::knob_cx(knob)), sy(nam_geom::kToggleY + nam_geom::kToggleH * 0.5f)};
    }
    vw::Point gear_center_for_test() {
        compute_transform();
        return {sx(nam_geom::kGearX + nam_geom::kGearSz * 0.5f),
                sy(nam_geom::kGearY + nam_geom::kGearSz * 0.5f)};
    }
    // Settings-page hit centers. Valid only after a paint with settings open (the
    // rects are computed in paint_settings); the caller renders once, then clicks.
    static vw::Point rect_center(const vw::Rect& r) {
        return {r.x + r.width * 0.5f, r.y + r.height * 0.5f};
    }
    vw::Point output_mode_center_for_test(int i) const {  // 0=Raw 1=Normalized 2=Calibrated
        return rect_center(i == 0 ? settings_output_raw_
                           : i == 1 ? settings_output_norm_ : settings_output_cal_);
    }
    int slim_count_for_test() const { return settings_slim_count_; }
    vw::Point slim_center_for_test(int i) const {
        return rect_center(settings_slim_[static_cast<std::size_t>(i)]);
    }
    vw::Point slim_info_center_for_test() const { return rect_center(settings_slim_info_); }
    bool slim_info_open_for_test() const { return show_slim_info_; }
    int settings_focus_index_for_test() const { return settings_focus_index_; }

    bool on_key_event(const vw::KeyEvent& event) override {
        if (detached_ || !event.is_down) return false;
        if (show_settings_ && event.key == vw::KeyCode::escape) {
            close_settings();
            return true;
        }
        if (!show_settings_) return false;

        if (event.key == vw::KeyCode::tab) {
            cycle_settings_focus(event.isShiftDown() ? -1 : 1);
            return true;
        }
        if (event.key == vw::KeyCode::enter || event.key == vw::KeyCode::space) {
            activate_settings_focus();
            return true;
        }
        // Segmented controls use the conventional horizontal selector gesture.
        // Vertical arrows remain available for a future popup/dropdown owner.
        if (event.key == vw::KeyCode::left || event.key == vw::KeyCode::right) {
            cycle_settings_choice(event.key == vw::KeyCode::left ? -1 : 1);
            return true;
        }
        return false;
    }

private:
    void invalidate_chooser_callbacks() { chooser_lifetime_.reset(); }

    // ParameterEdit's destructor ends a gesture through its borrowed store.
    // Keep the single knob gesture here so owner release can abandon it after
    // the store is gone, while a normal close still ends it exactly once.
    void finish_knob_gesture() {
        if (active_knob_ < 0) return;
        const auto id = kKnobs[static_cast<std::size_t>(active_knob_)].id;
        active_knob_ = -1;
        store_.end_gesture(id);
    }

    static constexpr int kSettingsFirstControl = 1; // 0 is the close button

    int settings_focus_count() const { return 7 + settings_slim_count_; }

    vw::Rect settings_focus_rect(int index) const {
        switch (index) {
            case 0: return settings_close_;
            case 1: return settings_engine_cpu_;
            case 2: return settings_engine_gpu_;
            case 3: return settings_output_raw_;
            case 4: return settings_output_norm_;
            case 5: return settings_output_cal_;
            case 6: return settings_bypass_;
            default:
                if (index >= 7 && index < 7 + settings_slim_count_)
                    return settings_slim_[static_cast<std::size_t>(index - 7)];
                return {};
        }
    }

    void cycle_settings_focus(int delta) {
        const int count = settings_focus_count();
        if (count <= 0) return;
        int next = settings_focus_index_;
        if (next < 0 || next >= count) next = kSettingsFirstControl;
        else next = (next + delta + count) % count;
        settings_focus_index_ = next;
        request_repaint();
    }

    void activate_settings_focus() {
        switch (settings_focus_index_) {
            case 0: close_settings(); return;
            case 1: set_param(kEngine, 0.0f); return;
            case 2: set_param(kEngine, 1.0f); return;
            case 3: set_param(kOutputMode, 0.0f); return;
            case 4: set_param(kOutputMode, 1.0f); return;
            case 5: set_param(kOutputMode, 2.0f); return;
            case 6: toggle_param(kBypass); return;
            default:
                if (settings_focus_index_ >= 7 &&
                    settings_focus_index_ < 7 + settings_slim_count_) {
                    const int i = settings_focus_index_ - 7;
                    set_param(kSize, size_for_variant(i, settings_slim_count_));
                }
                return;
        }
    }

    void cycle_settings_choice(int delta) {
        if (settings_focus_index_ == 1 || settings_focus_index_ == 2) {
            settings_focus_index_ = settings_focus_index_ == 1 ? 2 : 1;
            activate_settings_focus();
        } else if (settings_focus_index_ >= 3 && settings_focus_index_ <= 5) {
            settings_focus_index_ = 3 + (settings_focus_index_ - 3 + delta + 3) % 3;
            activate_settings_focus();
        } else if (settings_focus_index_ == 6) {
            activate_settings_focus();
        } else if (settings_focus_index_ >= 7 &&
                   settings_focus_index_ < 7 + settings_slim_count_) {
            const int count = settings_slim_count_;
            settings_focus_index_ = 7 +
                (settings_focus_index_ - 7 + delta + count) % count;
            activate_settings_focus();
        }
        request_repaint();
    }

    void paint_focus_ring(cv::Canvas& canvas, const vw::Rect& rect, bool focused) {
        if (!focused || rect.width <= 0.0f || rect.height <= 0.0f) return;
        canvas.set_stroke_color(colors_.text);
        canvas.set_line_width(ss(1.5f));
        canvas.stroke_rounded_rect(rect.x - ss(3.0f), rect.y - ss(3.0f),
                                   rect.width + ss(6.0f), rect.height + ss(6.0f),
                                   ss(8.0f));
    }

    struct KnobSpec { pulp::state::ParamID id; const char* label; float lo, hi; const char* unit; };
    static constexpr std::array<KnobSpec, nam_geom::kNumKnobs> kKnobs{{
        {kInputGain,           "Input",     -20.0f,  20.0f, "dB"},
        {kNoiseGateThreshold,  "Threshold", -100.0f,  0.0f, "dB"},
        {kToneBass,            "Bass",         0.0f, 10.0f, ""},
        {kToneMiddle,          "Middle",       0.0f, 10.0f, ""},
        {kToneTreble,          "Treble",       0.0f, 10.0f, ""},
        {kOutputGain,          "Output",     -40.0f, 40.0f, "dB"},
    }};

    // ── design→screen transform (uniform scale + centering) ──
    void compute_transform() {
        const float W = local_bounds().width, H = local_bounds().height;
        scale_ = std::min(W / nam_geom::kW, H / nam_geom::kH);
        ox_ = (W - nam_geom::kW * scale_) * 0.5f;
        oy_ = (H - nam_geom::kH * scale_) * 0.5f;
    }
    float sx(float dx) const { return ox_ + dx * scale_; }
    float sy(float dy) const { return oy_ + dy * scale_; }
    float ss(float v) const { return v * scale_; }

    // ── asset loading ──
    void ensure_fonts() {
        if (fonts_done_ || asset_dir_.empty()) return;
        fonts_done_ = true;
        cv::register_font_file(asset_dir_ + "/Michroma-Regular.ttf", "Michroma");
        cv::register_font_file(asset_dir_ + "/Roboto-Regular.ttf", "Roboto");
    }
    std::string img(const char* name) const { return asset_dir_.empty() ? "" : asset_dir_ + "/" + name; }
    const std::string& svg(const char* name) {
        auto it = svg_cache_.find(name);
        if (it != svg_cache_.end()) return it->second;
        std::string content;
        if (!asset_dir_.empty()) {
            std::ifstream f(asset_dir_ + "/" + name, std::ios::binary);
            std::ostringstream ss; ss << f.rdbuf(); content = ss.str();
        }
        return svg_cache_.emplace(name, std::move(content)).first->second;
    }

    // ── painters ──
    void paint_background(cv::Canvas& canvas) {
        canvas.draw_image_from_file(img("Background.jpg"), sx(0), sy(0),
                                    ss(nam_geom::kW), ss(nam_geom::kH));
    }

    void paint_title(cv::Canvas& canvas) {
        // Neutral product title in Michroma (NOT NAM's wordmark); we state
        // factually that this plays NAM .nam captures.
        canvas.set_fill_color(colors_.text);
        canvas.set_font("Michroma", ss(19.0f));
        canvas.set_text_align(cv::TextAlign::center);
        const float cy = nam_geom::kContentT + nam_geom::kTitleH * 0.5f + 7.0f;
        canvas.fill_text("GPU NAM", sx(nam_geom::kW * 0.5f), sy(cy));
        canvas.set_text_align(cv::TextAlign::left);
    }

    void paint_gear(cv::Canvas& canvas) {
        const float cx = nam_geom::kGearX + nam_geom::kGearSz * 0.5f;
        const float cy = nam_geom::kGearY + nam_geom::kGearSz * 0.5f;
        const float radius = nam_geom::kGearSz * 0.31f;
        canvas.set_stroke_color(colors_.text_dim);
        canvas.set_line_width(ss(2.0f));
        canvas.stroke_circle(sx(cx), sy(cy), ss(radius));
        canvas.set_stroke_color(colors_.text);
        canvas.set_line_width(ss(2.4f));
        for (int i = 0; i < 8; ++i) {
            const float angle = static_cast<float>(i) * 0.785398163f;
            const float inner = radius * 1.15f;
            const float outer = radius * 1.55f;
            canvas.stroke_line(sx(cx + std::cos(angle) * inner),
                               sy(cy + std::sin(angle) * inner),
                               sx(cx + std::cos(angle) * outer),
                               sy(cy + std::sin(angle) * outer));
        }
        canvas.set_stroke_color(colors_.text_dim);
        canvas.set_line_width(ss(1.5f));
        canvas.stroke_circle(sx(cx), sy(cy), ss(radius * 0.36f));
    }

    void paint_knobs(cv::Canvas& canvas) {
        for (int i = 0; i < nam_geom::kNumKnobs; ++i) paint_knob(canvas, i);
    }

    void paint_knob(cv::Canvas& canvas, int i) {
        const KnobSpec& k = kKnobs[static_cast<std::size_t>(i)];
        const float cx = nam_geom::knob_cx(i), cy = nam_geom::kKnobCy, R = nam_geom::kKnobR;
        const float scx = sx(cx), scy = sy(cy), sR = ss(R);

        // Label above the knob.
        canvas.set_fill_color(colors_.text_dim);
        canvas.set_font("Roboto", ss(10.5f));
        canvas.set_text_align(cv::TextAlign::center);
        canvas.fill_text(k.label, scx, sy(nam_geom::kKnobLabelY));

        // Knob face (reused bitmap) + value arc + indicator.
        canvas.draw_image_from_file(img("KnobBackground.png"), scx - sR, scy - sR, 2 * sR, 2 * sR);

        const float frac = knob_frac(i);
        constexpr float kSweep = 135.0f;  // ±135° → 270° travel
        const float a0 = -kSweep * 3.14159265f / 180.0f;
        const float a1 = (-kSweep + frac * 2.0f * kSweep) * 3.14159265f / 180.0f;
        // Value arc: a thin, delicate ring hugging the cap. The reference's ring
        // is subtle — a near-invisible dark track with a fine accent sweep — so
        // keep the stroke light and the track very dim.
        const float arc_r = sR + ss(1.0f);
        stroke_arc_points(canvas, scx, scy, arc_r, a0,  kSweep * 3.14159265f / 180.0f,
                          colors_.arc_track, ss(1.7f));
        stroke_arc_points(canvas, scx, scy, arc_r, a0, a1, colors_.accent, ss(1.7f));

        // Indicator dot set inside the cap (not riding the rim), like NAM.
        const float ix = scx + std::sin(a1) * sR * 0.52f;
        const float iy = scy - std::cos(a1) * sR * 0.52f;
        canvas.set_fill_color(colors_.accent);
        canvas.fill_circle(ix, iy, ss(2.1f));

        // Value readout below.
        char buf[40];
        const float val = knob_value(i);
        if (k.unit[0]) std::snprintf(buf, sizeof buf, "%.1f %s", static_cast<double>(val), k.unit);
        else           std::snprintf(buf, sizeof buf, "%.1f", static_cast<double>(val));
        canvas.set_fill_color(colors_.text);
        canvas.set_font("Roboto", ss(10.5f));
        canvas.fill_text(buf, scx, sy(nam_geom::kKnobValueY));
        canvas.set_text_align(cv::TextAlign::left);
    }

    // Stroke a circular arc as a polyline. `a_start`/`a_end` are radians measured
    // from 12 o'clock, positive clockwise (screen coords). Robust across backends
    // (no arc-direction convention dependency).
    void stroke_arc_points(cv::Canvas& canvas, float cx, float cy, float r,
                           float a_start, float a_end, cv::Color color, float width) {
        constexpr int kSeg = 48;
        std::array<cv::Canvas::Point2D, kSeg + 1> pts{};
        for (int s = 0; s <= kSeg; ++s) {
            const float a = a_start + (a_end - a_start) * static_cast<float>(s) / kSeg;
            pts[static_cast<std::size_t>(s)] = {cx + std::sin(a) * r, cy - std::cos(a) * r};
        }
        canvas.set_stroke_color(color);
        canvas.set_line_width(width);
        canvas.stroke_path(pts.data(), pts.size());
    }

    void paint_toggles(cv::Canvas& canvas) {
        paint_toggle(canvas, 1, kNoiseGateActive, "Noise Gate");  // under Threshold
        paint_toggle(canvas, 3, kEQActive, "EQ");                 // under Middle
    }

    void paint_toggle(cv::Canvas& canvas, int under_knob, pulp::state::ParamID id,
                      const char* label) {
        const bool on = store_.get_value(id) >= 0.5f;
        const float cx = nam_geom::knob_cx(under_knob);
        const float w = nam_geom::kToggleW, h = nam_geom::kToggleH;
        const float x = cx - w * 0.5f, y = nam_geom::kToggleY;
        canvas.set_fill_color(on ? colors_.accent : colors_.toggle_off);
        canvas.fill_rounded_rect(sx(x), sy(y), ss(w), ss(h), ss(h * 0.5f));
        // Handle (reused bitmap) slides to the lit side.
        const float hd = h - 4.0f;
        const float hx = on ? (x + w - hd - 2.0f) : (x + 2.0f);
        canvas.draw_image_from_file(img("SlideSwitchHandle.png"),
                                    sx(hx), sy(y + 2.0f), ss(hd), ss(hd));
        // Label below the switch.
        canvas.set_fill_color(colors_.text_dim);
        canvas.set_font("Roboto", ss(10.5f));
        canvas.set_text_align(cv::TextAlign::center);
        canvas.fill_text(label, sx(cx), sy(nam_geom::kToggleLabelY));
        canvas.set_text_align(cv::TextAlign::left);
    }

    void paint_meters(cv::Canvas& canvas) {
        const auto [in_db, out_db] = model_.meter_levels_db();
        paint_meter(canvas, nam_geom::kMeterInL, in_db);
        paint_meter(canvas, nam_geom::kMeterOutL, out_db);
    }

    void paint_meter(cv::Canvas& canvas, float x, float level_db) {
        const float y = nam_geom::kMeterT, w = nam_geom::kMeterW, h = nam_geom::kMeterH;
        canvas.draw_image_from_file(img("MeterBackground.png"), sx(x), sy(y), ss(w), ss(h));
        const float pad = 4.0f;
        const float bx = x + pad, bw = w - 2 * pad;
        // Map −48..0 dB → 0..1 of the bar height, filling from the bottom. The
        // −48 dB floor keeps the meter dark at rest (matching NAM's idle look).
        const float frac = std::clamp((level_db + 48.0f) / 48.0f, 0.0f, 1.0f);
        if (frac > 0.001f) {
            const float bar_h = (h - 2 * pad) * frac;
            const float by = y + h - pad - bar_h;
            // Green→amber→red toward the top, like NAM's meter.
            cv::Color c = level_db > -3.0f  ? cv::Color::rgba8(226, 96, 80)
                        : level_db > -12.0f ? cv::Color::rgba8(230, 184, 90)
                                            : colors_.accent;
            canvas.set_fill_color(c);
            canvas.fill_rounded_rect(sx(bx), sy(by), ss(bw), ss(bar_h), ss(2.0f));
        }
        // Accent baseline at the meter's foot — present even at rest, like NAM's
        // blue floor line under each meter.
        canvas.set_fill_color(colors_.accent);
        canvas.fill_rect(sx(bx), sy(y + h - pad - 1.5f), ss(bw), ss(1.5f));
    }

    // Sub-region hit-rects inside each file slot: prev/next browse arrows + clear.
    struct SlotHits { vw::Rect prev, next, clear; };

    void paint_file_slots(cv::Canvas& canvas) {
        // Show the model path only once a user picks one; the bundled default
        // reads as NAM's first-open prompt (faithful to the reference default).
        const std::string model_label = model_.user_model_loaded()
                                            ? model_.model_name()
                                            : "Select model directory...";
        model_slot_ = paint_file_slot(canvas, nam_geom::kModelT, "ModelIcon.svg",
                                      model_label, model_.user_model_loaded());
        const bool ir_loaded = model_.user_ir_loaded();
        const std::string ir_label = ir_loaded ? model_.ir_name() : "Select IR directory...";
        ir_slot_ = paint_file_slot(canvas, nam_geom::kModelT + nam_geom::kIrDy,
                                   ir_loaded ? "IRIconOn.svg" : "IRIconOff.svg",
                                   ir_label, ir_loaded);
        // Cache the browse-cluster / clear hit-rects so pointer_press can route a
        // click on ‹ · › (prev/next) and the right-edge globe (clear) to the right
        // action; clicks elsewhere in the slot still open the native chooser.
        model_hits_ = slot_hits(nam_geom::kModelT);
        ir_hits_ = slot_hits(nam_geom::kModelT + nam_geom::kIrDy);
    }

    // Hit-rects (screen space) for a file slot's prev/next arrows and clear glyph,
    // matching the icon positions drawn in paint_file_slot(). The ArrowLeft/Right
    // icons are drawn oversized and overlapping, so the hit split is tighter than
    // the icons to keep prev vs next unambiguous.
    SlotHits slot_hits(float top) {
        const float fx = nam_geom::kFileFieldL;
        const float mid = top + nam_geom::kFileH * 0.5f;
        SlotHits h;
        h.prev  = {sx(fx + 24.0f), sy(mid - 12.0f), ss(19.0f), ss(24.0f)};
        h.next  = {sx(fx + 43.0f), sy(mid - 12.0f), ss(19.0f), ss(24.0f)};
        h.clear = {sx(nam_geom::kFileR - 27.0f), sy(mid - 10.0f), ss(22.0f), ss(20.0f)};
        return h;
    }

    vw::Rect paint_file_slot(cv::Canvas& canvas, float top, const char* type_icon,
                             const std::string& label, bool loaded) {
        const float fx = nam_geom::kFileFieldL;
        const float w = nam_geom::kFileR - fx;
        const float h = nam_geom::kFileH;
        const float mid = top + h * 0.5f;
        auto draw_icon = [&](const char* name, float ix, float iy, float sw, float sh) {
            const auto& s = svg(name);
            if (!s.empty()) canvas.draw_svg(s, sx(ix), sy(iy), ss(sw), ss(sh));
        };

        // Type icon (model / IR) sits to the LEFT of the field, like NAM.
        draw_icon(type_icon, nam_geom::kFileIconL, mid - 8.0f, 20.0f, 16.0f);

        // Wide FileBackground field.
        canvas.draw_image_from_file(img("FileBackground.png"), sx(fx), sy(top), ss(w), ss(h));

        // Left-aligned browse cluster inside the field: folder · ‹ · ›. The arrow
        // glyphs fill only ~35% of their 800px viewBox, so draw them oversized to
        // read as visible chevrons at this scale.
        draw_icon("File.svg",       fx + 10.0f, mid - 7.5f, 15.0f, 15.0f);
        draw_icon("ArrowLeft.svg",  fx + 28.0f, mid - 12.0f, 24.0f, 24.0f);
        draw_icon("ArrowRight.svg", fx + 44.0f, mid - 12.0f, 24.0f, 24.0f);
        // Globe at the right edge.
        draw_icon("Globe.svg", nam_geom::kFileR - 22.0f, mid - 7.5f, 15.0f, 15.0f);

        // Centered path text (loaded model name, else NAM's placeholder prompt).
        canvas.set_fill_color(loaded ? colors_.text : colors_.text_dim);
        canvas.set_font("Roboto", ss(11.0f));
        canvas.set_text_align(cv::TextAlign::center);
        canvas.fill_text(label, sx(fx + w * 0.5f + 20.0f), sy(mid + 3.8f));
        canvas.set_text_align(cv::TextAlign::left);
        return {sx(fx), sy(top), ss(w), ss(h)};
    }

    // Native file pickers for the model / IR slots. The callback keeps only a
    // shared lifetime guard, so a future asynchronous picker cannot call a
    // processor after the editor has detached or been destroyed.
    void open_model_chooser() {
        vw::FileChooser chooser;
        chooser.set_title("Load NAM model")
               .add_extension_filter("NAM capture (.nam)", "nam");
        // Default to the installed sample models so the user lands on them.
        if (const std::string dir = gpu_nam_content_subdir("Models"); !dir.empty())
            chooser.set_initial_directory(dir);
        chooser.open(file_completion(true));
    }
    void open_ir_chooser() {
        vw::FileChooser chooser;
        chooser.set_title("Load cabinet impulse response")
               .add_extension_filter("Impulse response (WAV/AIFF/FLAC)", "wav;aiff;aif;flac");
        if (const std::string dir = gpu_nam_content_subdir("Cabinets"); !dir.empty())
            chooser.set_initial_directory(dir);
        chooser.open(file_completion(false));
    }

    // ── settings page (this demo's GPU controls) ──
    // A full-panel page in the same structure as the reference's settings view:
    // a SETTINGS title, sectioned control rows with help text, and Model / About
    // blocks along the bottom. The reference's page carries output-mode +
    // input-calibration; ours carries the GPU demo's Engine + Bypass, since that
    // is what this demo adds.
    void paint_settings(cv::Canvas& canvas) {
        const float x = 34.0f, y = 34.0f;
        const float w = nam_geom::kW - 68.0f, h = nam_geom::kH - 68.0f;
        // Dim the face, then draw the page.
        canvas.set_fill_color(colors_.overlay.with_alpha(0.55f));
        canvas.fill_rect(sx(0), sy(0), ss(nam_geom::kW), ss(nam_geom::kH));
        canvas.set_fill_color(cv::Color::rgba8(20, 20, 22).with_alpha(0.985f));
        canvas.fill_rounded_rect(sx(x), sy(y), ss(w), ss(h), ss(8.0f));
        canvas.set_stroke_color(colors_.accent);
        canvas.set_line_width(ss(1.0f));
        canvas.stroke_rounded_rect(sx(x), sy(y), ss(w), ss(h), ss(8.0f));

        // Title (Michroma, like the reference's settings title).
        canvas.set_fill_color(colors_.text);
        canvas.set_font("Michroma", ss(22.0f));
        canvas.set_text_align(cv::TextAlign::center);
        canvas.fill_text("SETTINGS", sx(nam_geom::kW * 0.5f), sy(y + 42.0f));
        canvas.set_text_align(cv::TextAlign::left);

        // Close (×) top-right.
        settings_close_ = {sx(x + w - 34.0f), sy(y + 14.0f), ss(24.0f), ss(24.0f)};
        canvas.set_fill_color(colors_.text_dim);
        canvas.set_font("Roboto", ss(20.0f));
        canvas.set_text_align(cv::TextAlign::center);
        canvas.fill_text("\xC3\x97", sx(x + w - 22.0f), sy(y + 30.0f));  // ×
        canvas.set_text_align(cv::TextAlign::left);
        paint_focus_ring(canvas, settings_close_, settings_focus_index_ == 0);

        const float rowL = x + 40.0f, rowW = w - 80.0f;
        const float segW = (rowW - 14.0f) * 0.5f;
        float cy = y + 60.0f;

        // Audio engine — a two-option selector (parallels the reference's
        // Output-Mode radio). One help line keeps the page compact enough for the
        // Output-Mode and Slim rows below.
        section_label(canvas, rowL, cy, "AUDIO ENGINE");
        cy += 14.0f;
        const bool bound_at_preparation = model_.engine_bound_at_preparation();
        const bool gpu = bound_at_preparation
                             ? model_.requested_engine() == 1
                             : store_.get_value(kEngine) >= 0.5f;
        settings_engine_cpu_ = seg(canvas, rowL, cy, segW, "CPU oracle", !gpu);
        settings_engine_gpu_ = seg(canvas, rowL + segW + 14.0f, cy, segW, "GPU engine", gpu);
        paint_focus_ring(canvas, settings_engine_cpu_, settings_focus_index_ == 1);
        paint_focus_ring(canvas, settings_engine_gpu_, settings_focus_index_ == 2);
        cy += 34.0f;
        if (bound_at_preparation)
            help(canvas, rowL, cy + 12.0f, model_.engine_selection_status_text());
        else
            help(canvas, rowL, cy + 12.0f, "CPU (always available) or GPU (opt-in, bit-exact vs the CPU oracle).");
        cy += 44.0f;

        // Output Mode as a full-width 3-segment row so Raw / Normalized / Calibrated
        // are all visible at once (not a cycling toggle). Make-up math lives in
        // output_calibration.hpp. Default is Normalized (parity with NAM).
        section_label(canvas, rowL, cy, "OUTPUT MODE");
        cy += 14.0f;
        const int omode_i = static_cast<int>(std::lround(store_.get_value(kOutputMode)));
        const float osw = (rowW - 28.0f) / 3.0f;
        settings_output_raw_  = seg(canvas, rowL,                        cy, osw, "Raw",        omode_i == 0);
        settings_output_norm_ = seg(canvas, rowL + (osw + 14.0f),        cy, osw, "Normalized", omode_i == 1);
        settings_output_cal_  = seg(canvas, rowL + 2.0f * (osw + 14.0f), cy, osw, "Calibrated", omode_i == 2);
        paint_focus_ring(canvas, settings_output_raw_, settings_focus_index_ == 3);
        paint_focus_ring(canvas, settings_output_norm_, settings_focus_index_ == 4);
        paint_focus_ring(canvas, settings_output_cal_, settings_focus_index_ == 5);
        cy += 34.0f;
        help(canvas, rowL, cy + 12.0f,
             "Raw = model level \xC2\xB7 Normalized = -18 dBFS \xC2\xB7 Calibrated needs loudness metadata.");
        cy += 44.0f;

        // Bypass (left half) shares a row with the Slim size selector (right half).
        // Slim shows one segment per variant only for a packed SlimmableContainer
        // (>1 variant); selecting one rebuilds the engine off the audio thread (see
        // kSize handling). Single-variant models leave the right half empty.
        const bool byp = store_.get_value(kBypass) >= 0.5f;
        const int vc = model_.model_variant_count();
        settings_slim_count_ = 0;
        section_label(canvas, rowL, cy, "BYPASS");
        settings_slim_info_ = {};
        if (vc > 1) {
            const float slimLabelL = rowL + segW + 14.0f;
            section_label(canvas, slimLabelL, cy, "SLIM SIZE");
            // A small ⓘ dot right of the label opens a succinct popover explaining
            // that Full is not automatically "better" (more CPU + a brighter top
            // end that doesn't suit every source), so a Lite default never reads as
            // the plugin sounding wrong. Click toggles it; drawn last, on top.
            const float dotCx = slimLabelL + 62.0f, dotCy = cy - 3.0f;
            paint_info_dot(canvas, dotCx, dotCy);
            settings_slim_info_ = {sx(dotCx - 8.0f), sy(dotCy - 8.0f), ss(16.0f), ss(16.0f)};
        }
        cy += 14.0f;
        // Active is the healthy/default state and receives the positive selected
        // treatment. Bypassed remains visibly inactive instead of looking like a
        // selected feature.
        settings_bypass_ = seg(canvas, rowL, cy, segW, byp ? "Bypassed" : "Active", !byp);
        paint_focus_ring(canvas, settings_bypass_, settings_focus_index_ == 6);
        if (vc > 1) {
            const float slimL = rowL + segW + 14.0f;
            const int n = std::min(vc, static_cast<int>(settings_slim_.size()));
            const float gap = 8.0f;
            const float sw = (segW - gap * static_cast<float>(n - 1)) / static_cast<float>(n);
            const int active = variant_for_size(store_.get_value(kSize), n);
            for (int i = 0; i < n; ++i) {
                const char* lbl = (i == n - 1) ? "Full" : (i == 0 ? "Lite" : "Mid");
                settings_slim_[static_cast<std::size_t>(i)] =
                    seg(canvas, slimL + static_cast<float>(i) * (sw + gap), cy, sw, lbl, i == active);
                paint_focus_ring(canvas, settings_slim_[static_cast<std::size_t>(i)],
                                 settings_focus_index_ == 7 + i);
            }
            settings_slim_count_ = n;
        }
        cy += 40.0f;

        // Bottom: Model (left) + About (right), like the reference's Model-Info /
        // About blocks.
        const float by = y + h - 58.0f;
        section_label(canvas, rowL, by, "MODEL");
        canvas.set_fill_color(colors_.text);
        canvas.set_font("Roboto", ss(11.0f));
        canvas.fill_text(model_.model_name(), sx(rowL), sy(by + 22.0f));
        canvas.set_fill_color(colors_.text_dim);
        canvas.set_font("Roboto", ss(10.0f));
        // Drive the sub-label from the loaded model's real architecture rather than
        // a hardcoded "WaveNet" — the engine loads WaveNet A1/A2, ConvNet, LSTM,
        // Linear and Keras/RTNeural captures, so a fixed string mislabels them.
        {
            const std::string arch = model_.model_arch();
            canvas.fill_text(arch == "none" ? "no capture loaded" : arch + " capture",
                             sx(rowL), sy(by + 38.0f));
        }

        const float ax = x + w * 0.5f + 20.0f;
        section_label(canvas, ax, by, "ABOUT");
        canvas.set_fill_color(colors_.text);
        canvas.set_font("Roboto", ss(11.0f));
        canvas.fill_text(std::string("GPU NAM ") + GPU_NAM_VERSION_STRING +
                             " \xC2\xB7 Pulp GPU audio demo",
                         sx(ax), sy(by + 22.0f));
        const auto g = model_.gpu_status();
        const auto delivery_label = gpu_nam_delivery_label(g.active, g.delivery);
        canvas.set_fill_color(g.active ? colors_.accent : colors_.text_dim);
        canvas.set_font("Roboto", ss(10.0f));
        canvas.fill_text(delivery_label, sx(ax), sy(by + 38.0f));

        // Slim-info popover on top of everything, when toggled open.
        if (show_slim_info_ && settings_slim_count_ > 0) paint_slim_info_popover(canvas);
    }

    void section_label(cv::Canvas& canvas, float x, float y, const char* text) {
        canvas.set_fill_color(colors_.text_dim);
        canvas.set_font("Roboto", ss(9.5f));
        canvas.set_text_align(cv::TextAlign::left);
        canvas.fill_text(text, sx(x), sy(y));
    }
    void help(cv::Canvas& canvas, float x, float y, const char* text) {
        canvas.set_fill_color(colors_.text_dim);
        canvas.set_font("Roboto", ss(9.5f));
        canvas.set_text_align(cv::TextAlign::left);
        canvas.fill_text(text, sx(x), sy(y));
    }
    // A small ⓘ affordance: a filled dim dot with a bright "i".
    void paint_info_dot(cv::Canvas& canvas, float cx, float cy) {
        canvas.set_fill_color(colors_.text_dim);
        canvas.fill_circle(sx(cx), sy(cy), ss(6.0f));
        canvas.set_fill_color(colors_.panel);
        canvas.set_font("Roboto", ss(9.0f));
        canvas.set_text_align(cv::TextAlign::center);
        canvas.fill_text("i", sx(cx), sy(cy + 3.2f));
        canvas.set_text_align(cv::TextAlign::left);
    }
    // Succinct, blame-free note on why Full is not automatically "better", so a
    // Lite default never reads as the plugin sounding wrong.
    void paint_slim_info_popover(cv::Canvas& canvas) {
        static const char* kLines[] = {
            "Full runs a larger network: more CPU, and",
            "often a brighter, hotter top end.",
            "Bigger isn't always better \xE2\x80\x94 Lite can sit",
            "smoother in a mix. Try both; keep what fits.",
        };
        const int n = static_cast<int>(sizeof(kLines) / sizeof(kLines[0]));
        const float px = 286.0f, py = 266.0f, pw = 252.0f;
        const float pad = 10.0f, lh = 13.0f, ph = pad * 2.0f + lh * static_cast<float>(n);
        canvas.set_fill_color(cv::Color::rgba8(12, 12, 14).with_alpha(0.99f));
        canvas.fill_rounded_rect(sx(px), sy(py), ss(pw), ss(ph), ss(6.0f));
        canvas.set_stroke_color(colors_.accent);
        canvas.set_line_width(ss(1.0f));
        canvas.stroke_rounded_rect(sx(px), sy(py), ss(pw), ss(ph), ss(6.0f));
        canvas.set_fill_color(colors_.text);
        canvas.set_font("Roboto", ss(10.0f));
        canvas.set_text_align(cv::TextAlign::left);
        for (int i = 0; i < n; ++i)
            canvas.fill_text(kLines[i], sx(px + pad), sy(py + pad + lh * (static_cast<float>(i) + 0.8f)));
    }
    // A selectable segment: lit = accent fill, else dim outline. Returns its rect.
    vw::Rect seg(cv::Canvas& canvas, float x, float y, float w, const std::string& text, bool on) {
        const float h = 28.0f;
        canvas.set_fill_color(on ? colors_.accent : colors_.toggle_off);
        canvas.fill_rounded_rect(sx(x), sy(y), ss(w), ss(h), ss(6.0f));
        canvas.set_fill_color(on ? colors_.panel : colors_.text);
        canvas.set_font("Roboto", ss(12.0f));
        canvas.set_text_align(cv::TextAlign::center);
        canvas.fill_text(text, sx(x + w * 0.5f), sy(y + h * 0.64f));
        canvas.set_text_align(cv::TextAlign::left);
        return {sx(x), sy(y), ss(w), ss(h)};
    }

    // ── interaction ──
    static bool in_rect(vw::Point p, const vw::Rect& r) {
        return p.x >= r.x && p.x <= r.x + r.width && p.y >= r.y && p.y <= r.y + r.height;
    }
    static bool in_circle(vw::Point p, float cx, float cy, float r) {
        const float dx = p.x - cx, dy = p.y - cy;
        return dx * dx + dy * dy <= r * r;
    }

    void pointer_press(vw::Point p) {
        if (pointer_down_) return;
        compute_transform();
        pointer_down_ = true;

        if (show_settings_) {
            if (in_rect(p, settings_close_)) { settings_focus_index_ = 0; close_settings(); return; }
            if (settings_slim_count_ > 0 && in_rect(p, settings_slim_info_)) {
                show_slim_info_ = !show_slim_info_; return;
            }
            if (in_rect(p, settings_engine_cpu_)) { settings_focus_index_ = 1; set_param(kEngine, 0.0f); return; }
            if (in_rect(p, settings_engine_gpu_)) { settings_focus_index_ = 2; set_param(kEngine, 1.0f); return; }
            if (in_rect(p, settings_bypass_)) { settings_focus_index_ = 6; toggle_param(kBypass); return; }
            if (in_rect(p, settings_output_raw_))  { settings_focus_index_ = 3; set_param(kOutputMode, 0.0f); return; }
            if (in_rect(p, settings_output_norm_)) { settings_focus_index_ = 4; set_param(kOutputMode, 1.0f); return; }
            if (in_rect(p, settings_output_cal_))  { settings_focus_index_ = 5; set_param(kOutputMode, 2.0f); return; }
            for (int i = 0; i < settings_slim_count_; ++i)
                if (in_rect(p, settings_slim_[static_cast<std::size_t>(i)])) {
                    settings_focus_index_ = 7 + i;
                    set_param(kSize, size_for_variant(i, settings_slim_count_));
                    return;
                }
            // A click outside the page closes it; clicks inside are inert (and
            // dismiss the slim-info popover if it is open).
            const vw::Rect page{sx(34.0f), sy(34.0f),
                                ss(nam_geom::kW - 68.0f), ss(nam_geom::kH - 68.0f)};
            if (!in_rect(p, page)) close_settings();
            else show_slim_info_ = false;
            return;
        }
        if (in_circle(p, sx(nam_geom::kGearX + nam_geom::kGearSz * 0.5f),
                      sy(nam_geom::kGearY + nam_geom::kGearSz * 0.5f), ss(18.0f))) {
            show_settings(true); return;
        }
        // File-slot browse cluster: ‹ · › cycle through the folder, the globe
        // clears. These sit inside the slot rect, so test them first.
        if (in_rect(p, model_hits_.prev))  { model_.cycle_model(-1); return; }
        if (in_rect(p, model_hits_.next))  { model_.cycle_model(+1); return; }
        if (in_rect(p, model_hits_.clear)) { model_.clear_model();  return; }
        if (in_rect(p, ir_hits_.prev))     { model_.cycle_ir(-1);   return; }
        if (in_rect(p, ir_hits_.next))     { model_.cycle_ir(+1);   return; }
        if (in_rect(p, ir_hits_.clear))    { model_.clear_ir();     return; }
        // Anywhere else in a slot opens the native picker.
        if (in_rect(p, model_slot_)) { open_model_chooser(); return; }
        if (in_rect(p, ir_slot_)) { open_ir_chooser(); return; }
        // Toggles.
        if (hit_toggle(p, 1, kNoiseGateActive)) return;
        if (hit_toggle(p, 3, kEQActive)) return;
        // Knobs (vertical drag).
        for (int i = 0; i < nam_geom::kNumKnobs; ++i) {
            if (in_circle(p, sx(nam_geom::knob_cx(i)), sy(nam_geom::kKnobCy), ss(nam_geom::kKnobR + 6.0f))) {
                drag_start_y_ = p.y;
                drag_start_frac_ = knob_frac(i);
                knob_edit_value_ = store_.get_value(kKnobs[static_cast<std::size_t>(i)].id);
                active_knob_ = i;
                store_.begin_gesture(kKnobs[static_cast<std::size_t>(i)].id);
                return;
            }
        }
    }

    bool hit_toggle(vw::Point p, int under_knob, pulp::state::ParamID id) {
        const float cx = nam_geom::knob_cx(under_knob);
        const vw::Rect r{sx(cx - nam_geom::kToggleW * 0.5f), sy(nam_geom::kToggleY),
                         ss(nam_geom::kToggleW), ss(nam_geom::kToggleH)};
        if (!in_rect(p, r)) return false;
        toggle_param(id);
        return true;
    }

    void pointer_move(vw::Point p) {
        if (active_knob_ < 0) return;
        // 200 px of vertical drag spans the full range (up = increase).
        const float dfrac = (drag_start_y_ - p.y) / (200.0f * scale_);
        const float frac = std::clamp(drag_start_frac_ + dfrac, 0.0f, 1.0f);
        const KnobSpec& k = kKnobs[static_cast<std::size_t>(active_knob_)];
        knob_edit_value_ = k.lo + frac * (k.hi - k.lo);
        store_.set_value(k.id, knob_edit_value_);
    }

    void pointer_release() {
        if (!pointer_down_) return;
        pointer_down_ = false;
        finish_knob_gesture();
    }

    void close_settings() { show_settings(false); }
    void set_param(pulp::state::ParamID id, float v) {
        pulp::state::ParameterEdit t(store_);
        t.begin(id); t.set(id, v); t.finish();
    }
    void toggle_param(pulp::state::ParamID id) {
        set_param(id, store_.get_value(id) >= 0.5f ? 0.0f : 1.0f);
    }
    // Cycle the 3-way Output Mode: Raw → Normalized → Calibrated → Raw.
    // Map the Slim size param [0,1] to/from a variant index for an n-variant model.
    // The UI does not know each variant's max_value, so it assumes an even split —
    // self-consistent with size_for_variant (clicking segment i lands on variant i).
    // NamA2::set_size picks the smallest variant whose max_value >= size, so the
    // last segment always uses 1.0 to guarantee Full.
    static int variant_for_size(float size, int n) {
        if (n <= 1) return 0;
        int i = static_cast<int>(std::floor(size * static_cast<float>(n)));
        return std::clamp(i, 0, n - 1);
    }
    static float size_for_variant(int i, int n) {
        if (n <= 1 || i >= n - 1) return 1.0f;
        return (static_cast<float>(i) + 0.5f) / static_cast<float>(n);
    }

    float knob_value(int i) const {
        const KnobSpec& k = kKnobs[static_cast<std::size_t>(i)];
        if (i == active_knob_) return knob_edit_value_;
        return store_.get_value(k.id);
    }
    float knob_frac(int i) const {
        const KnobSpec& k = kKnobs[static_cast<std::size_t>(i)];
        return std::clamp((knob_value(i) - k.lo) / (k.hi - k.lo), 0.0f, 1.0f);
    }

    pulp::state::StateStore& store_;
    pulp::examples::GpuNamEditorModel& model_;
    float knob_edit_value_ = 0.0f;
    std::shared_ptr<void> chooser_lifetime_ = std::make_shared<int>(0);
    GnColors colors_;

    std::string asset_dir_;
    bool fonts_done_ = false;
    std::unordered_map<std::string, std::string> svg_cache_;

    float scale_ = 1.0f, ox_ = 0.0f, oy_ = 0.0f;
    int active_knob_ = -1;
    float drag_start_y_ = 0.0f, drag_start_frac_ = 0.0f;
    bool pointer_down_ = false;
    bool show_settings_ = false;
    bool detached_ = false;                    // processor/store no longer borrowed
    bool show_slim_info_ = false;              // slim-size info popover toggled open
    int settings_focus_index_ = -1;
    vw::Rect settings_engine_cpu_{}, settings_engine_gpu_{}, settings_bypass_{},
        settings_output_raw_{}, settings_output_norm_{}, settings_output_cal_{},
        settings_close_{}, settings_slim_info_{};
    std::array<vw::Rect, 8> settings_slim_{};  // one hit-rect per SlimmableContainer variant
    int settings_slim_count_ = 0;              // 0 unless a multi-variant model is loaded
    vw::Rect model_slot_{}, ir_slot_{};
    SlotHits model_hits_{}, ir_hits_{};
};

} // namespace pulp::examples
