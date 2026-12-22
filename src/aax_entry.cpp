// GPU NAM AAX entry point. The AAX SDK is supplied by the developer and is
// never redistributed with this project.

#include "gpu_nam_processor.hpp"

#include <pulp/format/aax_entry.hpp>

namespace {

class GpuNamAaxProcessor final : public pulp::examples::GpuNamProcessor {
public:
    pulp::format::PluginDescriptor descriptor() const override {
        auto info = GpuNamProcessor::descriptor();
        // Pulp derives AAX component IDs from layout order. Stereo already
        // shipped at index zero, so append mono to preserve saved sessions.
        info.supported_bus_layouts = {
            {.inputs = {2}, .outputs = {2}, .name = ""},
            {.inputs = {1}, .outputs = {1}, .name = ""},
        };
        return info;
    }
};

std::unique_ptr<pulp::format::Processor> create_gpu_nam_aax() {
    return std::make_unique<GpuNamAaxProcessor>();
}

} // namespace

PULP_AAX_PLUGIN_WITH_GUI(create_gpu_nam_aax)
