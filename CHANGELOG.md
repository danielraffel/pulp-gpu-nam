# Changelog

## 1.3.7 — 2026-12-22

- Open the GPU NAM editor in Pro Tools with the same controls and layout as the AU and VST3 editors.
- Add mono-to-mono AAX inserts and preserve the existing stereo insert identity for saved sessions.
- Include the default model and editor assets in the AAX bundle.
- Built against Pulp 1.303.0 at the merged AAX scaffold update.

## 1.3.6 — 2026-12-21

- Added PACE-signed AAX to the macOS installer alongside Standalone, AU, VST3, and CLAP. The AAX build did not require product iLok authorization.
- Built with Pulp 1.302.0 and Vellum 0.2.8.

## 1.3.5 — 2026-12-21

- Reduced model preparation and replacement work by removing an unused transfer-curve calculation.
- Reduced CPU work in the dry and wet delay rings while preserving reported latency and audio output.
- Kept fallback audio continuous if the GPU worker loses its device or editor surface.
- Fixed FIFO handling for mono-output sessions, including off-rate cabinet processing.
- Added a rerunnable VST3 comparison for release builds.

## 1.3.4 — 2026-12-18

- Centered selected model and IR names in their file fields.
- Added spacing between settings controls, help text, Bypass, and the Model/About metadata.
- Kept GPU audio selectable through the Pulp GPU engine path.

## 1.3.3 — Unreleased

- Updated the macOS build to Pulp 1.300.1 with Vellum 0.2.6.
- Fixed source builds that use Pulp as a submodule. The build no longer needs Pulp's optional planning repository.

## 1.3.2 — 2026-12-17

- Made the settings gear visibly render in the editor while preserving its existing click target.
- Clarified the Active and Bypassed states in the settings control.
- Added the GPU NAM version to the settings About panel.

## 1.3.1 — 2026-12-17

- Updated the Pulp integration to the Vellum 0.2.6 and Pulp 1.299.0 GPU runtime generation.
- Added upstream provenance for NeuralAmpModelerPlugin 0.8.2 and NeuralAmpModelerCore 0.6.2.
- Fixed A2 models with non-default `head_dilation` values.
- Fixed the GPU-audio WaveNet shader include path used by the updated Pulp runtime.
- Added macOS CPU and Metal benchmark receipts with matched upstream audio hashes, latency, and callback measurements.
- Added reusable Pulp benchmark worker controls for callback timing, CPU cost, real-time ratio, output identity, RMS, and latency.

Performance measurements remain internal diagnostic evidence until repeatable quiet-host runs support a release claim.
