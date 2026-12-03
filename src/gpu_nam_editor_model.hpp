#pragma once

// What GpuNamUi needs from the plug-in, and nothing more. The editor reads and
// drives the processor only through this interface, so the editor builds and is
// tested without the GPU audio engine behind it, and on either view layer.
// GpuNamProcessor implements it; tests use a fake.

#include "gpu_nam_delivery_status.hpp"

#include <pulp/state/store.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace pulp::examples {

enum GpuNamParams : state::ParamID {
    kInputGain  = 1,  // drive into the model, dB
    kOutputGain = 2,  // output gain, dB
    kMix        = 3,  // dry/wet, % — retained for state compat; face UI is 100% wet
    kEngine     = 4,  // 0 = CPU (default), 1 = GPU
    kBypass     = 5,
    // NAM-faithful control set. The noise gate runs on the drive before the
    // model; the Bass/Middle/Treble tone stack runs on the model output.
    kNoiseGateThreshold = 6,  // gate threshold, dB
    kToneBass           = 7,  // low shelf, 0..10 (5 = flat)
    kToneMiddle         = 8,  // mid peak,  0..10 (5 = flat)
    kToneTreble         = 9,  // high shelf,0..10 (5 = flat)
    kNoiseGateActive    = 10, // 0 = off, 1 = on
    kEQActive           = 11, // 0 = off (tone stack bypassed), 1 = on
    // Output level handling. Widened from the old binary Normalize (0 = off,
    // 1 = on): 0 still means Raw (no retarget) and 1 still means Normalized, so a
    // saved session keeps its meaning; 2 adds Calibrated (retarget the model's
    // loudness to the user's kCalibrationLevel instead of the fixed reference).
    kOutputMode         = 12,
    kCalibrationLevel   = 13, // Calibrated-mode target loudness, dBFS
    // Slim size selector for packed SlimmableContainer models (A2-Full/Lite/...):
    // 0 = smallest/cheapest variant, 1 = Full (default, highest fidelity). Inert
    // for single-variant models. The engine is rebuilt off the audio thread on a
    // change, so this is a coarse quality/CPU trade, not a per-block modulation.
    kSize               = 14,
};

/// A snapshot of the GPU engine for the editor's status readout. The mutex in
/// GpuNamProcessor protects stack lifetime and prepared metadata; transport
/// counters are independent atomic observations, not a coherent instant.
struct GpuNamGpuStatus {
    bool active = false;
    std::string backend;
    // These fields describe the public SDK capability contract observed
    // while the GPU stack was prepared off the audio thread. They do not
    // identify shared memory; provider/path details remain private to Pulp.
    bool capability_report_available = false;
    bool capability_ready = false;
    bool fallback_available = false;
    std::uint32_t prepared_lead_blocks = 0;
    nam::GpuNamDeliveryStatus delivery;
    std::uint64_t worker_produced = 0;
    std::uint64_t transport_misses = 0;
    double worker_service_avg_us = 0.0;
};

class GpuNamEditorModel {
public:
    virtual ~GpuNamEditorModel() = default;

    // Model and IR slots. UI/main thread only.
    virtual bool user_model_loaded() const = 0;
    virtual std::string model_name() const = 0;
    virtual std::string model_arch() const = 0;
    virtual int model_variant_count() const = 0;
    virtual void cycle_model(int delta) = 0;
    virtual void clear_model() = 0;
    virtual bool user_ir_loaded() const = 0;
    virtual std::string ir_name() const = 0;
    virtual void cycle_ir(int delta) = 0;
    virtual void clear_ir() = 0;

    /// A file chooser completion that loads a model (or an IR) unless the
    /// editor behind `editor_alive` or the processor is gone by then.
    virtual std::function<void(std::vector<std::string>)> editor_file_completion(
        bool model, std::weak_ptr<void> editor_alive) = 0;

    // Readouts.
    virtual std::pair<float, float> meter_levels_db() const = 0;
    /// True when the engine choice takes effect at the next preparation rather
    /// than live, which is a build-time property of the engine compiled in. The
    /// selector then shows the requested engine and a status line.
    virtual bool engine_bound_at_preparation() const = 0;
    virtual int requested_engine() const = 0;
    virtual const char* engine_selection_status_text() const = 0;
    virtual GpuNamGpuStatus gpu_status() const = 0;
};

} // namespace pulp::examples
