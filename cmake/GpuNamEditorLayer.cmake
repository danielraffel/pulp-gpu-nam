# Which view layer GPU NAM's editor is built on, and the checks that keep a
# broken SDK from silently dropping the editor or its tools.

# Chooses the editor's view layer for the selected Pulp SDK. Call once, after
# find_package(Pulp) and the pulp:: aliases.
#
# An SDK whose UI comes from Vellum (PULP_SDK_UI_FROM_VELLUM) serves pulp::view
# from Vellum and gives format::Processor no view hook. The editor is then built
# on Vellum's view and opened through pulp::vellum::ViewProcessor<>. Every
# translation unit that includes the processor sees that base, so the definition
# and the Vellum integration apply to the whole build. pulp::view is there the
# whole UI umbrella (design import, the scripted view and their dylibs); the
# editor needs only Vellum's view core, whose libraries the plug-in bundles
# already carry.
#
# Sets GPU_NAM_VELLUM_EDITOR and GPU_NAM_EDITOR_VIEW_LIBS in the caller's scope.
macro(gpu_nam_select_editor_layer)
    set(GPU_NAM_VELLUM_EDITOR OFF)
    set(GPU_NAM_EDITOR_VIEW_LIBS pulp::view pulp::canvas)
    if(PULP_SDK_UI_FROM_VELLUM)
        if(NOT TARGET pulp::vellum)
            message(FATAL_ERROR
                "GPU NAM: this Pulp SDK serves its UI from Vellum but exports no "
                "Pulp::vellum, which the editor needs (ViewProcessor<>)")
        endif()
        if(NOT TARGET Vellum::MirrorView_core)
            message(FATAL_ERROR
                "GPU NAM: the Vellum SDK exports no Vellum::MirrorView_core, the "
                "view and canvas the editor is drawn with")
        endif()
        set(GPU_NAM_VELLUM_EDITOR ON)
        set(GPU_NAM_EDITOR_VIEW_LIBS Vellum::MirrorView_core)
        add_compile_definitions(GPU_NAM_VELLUM_EDITOR=1)
        link_libraries(pulp::vellum)
        message(STATUS "GPU NAM: editor built on Vellum's view (this SDK serves its UI from Vellum)")
    endif()
endmacro()

# On macOS the editor, gpu-nam-shot and gpu-nam-ui-test are required. An SDK
# without a view target is broken, and skipping them would hide that.
function(gpu_nam_require_editor_view)
    if(APPLE AND NOT TARGET pulp::view)
        message(FATAL_ERROR
            "GPU NAM: the Pulp SDK exports no pulp::view, which the editor, "
            "gpu-nam-shot and gpu-nam-ui-test need")
    endif()
endfunction()
