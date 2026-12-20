# macOS plugin performance comparison

This protocol compares GPU NAM with NeuralAmpModelerPlugin using the same host,
model, input, and machine. Start with the [VST3 comparison launcher](../tools/vst3-comparison/README.md)
and a Pulp CLI with benchmark worker support. The sections below describe the
measurement protocol and the evidence to keep with each versioned report.

## Prepare the comparison

Use the macOS release VST3 bundles for published comparisons. For experiments,
build release-mode bundles. Record the source commit,
version, compiler and build configuration for each. Hash the binary inside each
bundle and the model and input files with `shasum -a 256`. Record the Mac model,
chip, memory, macOS version, power source, and host executable hash. Use one
machine and note significant background activity. Keep the bundles in their build
directories and load them by absolute path.

Use a real mono-input WaveNet A1 capture, an A2 slimmable capture, and an LSTM
capture that both plugins successfully load. Record each model's source and hash.
Use the same mono guitar DI WAV for every case, with a fixed channel mapping and
sample rate. Keep an identical input hash across trials. Include a short silence
tail and verify the input is finite and non-silent.

Start with 48 kHz and block sizes 64, 128, 256, and 512. Test other sample rates
and a cabinet only after the matched-rate, no-cabinet cases work. Record model
variant, input and output channel counts, and sample format. Configure input and
output gains to 0 dB, wet mix to 100%, raw output, and disable gate, EQ,
calibration and cabinet on both products. Verify actual settings and routing.
The plugins may have different fixed filters or routing, so equal control labels
alone do not prove identical signal paths.

## Host requirements

The host should load both VST3 bundles through the same code and start a fresh
process for each trial. Upstream's
[`test_stereo_plugin.cpp`](https://github.com/sdatkinson/NeuralAmpModelerPlugin/blob/v0.8.2/tests/test_stereo_plugin.cpp)
shows VST3 loading and setting its model path via saved state. GPU NAM's
`GPU_NAM_MODEL` environment variable selects the default model before preparation.
The host must confirm that each requested model was successfully selected. A
successful plugin load or a non-silent render by itself does not establish this.
Capture plugin state or another reliable readback as evidence.

Measure initialization and model preparation separately with a monotonic clock.
State exactly where each interval starts and ends. Exclude preparation and a
fixed warmup from the timed processing interval. Preallocate buffers and timing
storage. Store one monotonic wall-clock duration around each plugin `process` call
without logging or allocating inside the timed interval. Preserve the raw durations
and the output as float audio. Record errors, reported latency, and the number of
frames processed. End each trial cleanly before reading its process measurements.

For each trial report:

- Mean, median, p95, p99, and maximum `process` duration in microseconds, plus
  frame count and sample rate. Identify the percentile method.
- Real-time multiple as `(frames / sample rate) / mean process duration`, with
  durations expressed in seconds. Higher is faster. For variable block sizes,
  divide total processed audio duration by total processing time instead.
- Process user and system CPU time for the measured interval, if available,
  and total elapsed time. Include worker threads in process-wide CPU accounting.
- Peak resident set size for the fresh process from `getrusage`. On macOS its
  `ru_maxrss` is bytes. Report this as whole-process peak, including the host.
- Physical footprint from `task_info` when available. Record when it was sampled
  and whether the value is a peak or a point-in-time reading. Do not label one as
  the other.
- Reported plugin latency in samples, plus measured latency where a suitable
  signal and method support it. Keep the measured and reported values separate.
- Initialization and model-load durations, with the boundaries described above.

Run at least five alternating trials per case after an untimed warmup. Keep the
individual trials and report their median and range. If either plugin fails to load,
produces non-finite output, or does not process the expected frames, mark that
case invalid and investigate before comparing speed.

## Output and GPU checks

Save both unnormalized float renders. Compare their length, peak and RMS, then
compare aligned output using the reported latency and a documented alignment
check. Report RMS and maximum absolute difference. Investigate differences in
model variant, gain, resampling, fixed filtering, prewarming and routing before
attributing them to inference. A shared host comparison includes the whole plugin
signal chain. A direct inference comparison can help isolate differences, but it
is a separate result.

Measure GPU NAM's GPU engine in a separate paced run that simulates the host
block interval. Record the selected and actual engine, reported latency, transport
misses, fallback blocks, worker service time and process-wide CPU time where the
build exposes them. Record whether the editor is open and whether the host
provides the GPU surface. Treat unavailable statistics as unavailable. A process
call duration alone excludes GPU worker activity and cannot establish GPU speed
or deadline reliability. An offline run cannot establish behavior in a live DAW.

## Reporting

Keep raw timing samples, outputs, hashes, machine details and per-trial summaries
together with the exact plugin and Core versions. Present the results by model,
engine and block size, including failures and material differences. Describe a
measured result in its tested context and avoid general performance claims until
repeated evidence supports them. Keep exploratory results out of the README until
they have been independently reproduced and reviewed.
