# Opens the GPU NAM standalone's editor headless, paints several frames and
# writes the last one. A paint that requests the next frame from inside paint()
# recurses until the stack overflows under Vellum's plug-in view host, so the
# app dies on a signal and writes no PNG.
foreach(var APP SHOT)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "test_vellum_editor_opens.cmake needs -D${var}=")
    endif()
endforeach()
file(REMOVE "${SHOT}")
execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env PULP_HEADLESS=1 "PULP_SCREENSHOT=${SHOT}" PULP_FRAMES=8 "${APP}"
    RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 120)
if(NOT rc STREQUAL "0")
    message(FATAL_ERROR "the editor did not open and paint cleanly (exit: ${rc})\n${out}${err}")
endif()
if(NOT EXISTS "${SHOT}")
    message(FATAL_ERROR "the editor exited 0 but wrote no frame at ${SHOT}\n${out}${err}")
endif()
file(SIZE "${SHOT}" size)
if(size LESS 1000)
    message(FATAL_ERROR "the editor frame at ${SHOT} is only ${size} bytes")
endif()
message(STATUS "editor opened and painted 8 frames: ${SHOT} (${size} bytes)")
