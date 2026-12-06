#include "gpu_nam_processor.hpp"
#include <pulp/format/vst3_entry.hpp>

// The factory version is the plugin VERSION. Older Pulp trees, such as the
// pinned ./pulp submodule, do not pass PULP_PLUGIN_VERSION to the VST3 entry,
// so fall back to the version src/CMakeLists.txt gives every target.
#ifndef PULP_PLUGIN_VERSION
#define PULP_PLUGIN_VERSION GPU_NAM_VERSION_STRING
#endif

static const Steinberg::FUID GpuNamUID(0x50554C50, 0x476E416D, 0x00000001, 0x00000001);

PULP_VST3_PLUGIN(GpuNamUID, "GPU NAM", Steinberg::Vst::PlugType::kFxDistortion,
                  "Pulp", PULP_PLUGIN_VERSION, "https://github.com/Generous-Corp/pulp",
                  pulp::examples::create_gpu_nam)
