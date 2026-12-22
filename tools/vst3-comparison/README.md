# Repeatable VST3 comparison

The launcher supplies model and state fixtures to the Pulp benchmark worker.
Pulp runs fresh processes, alternates plugin order, and saves its controls,
measurements, and verdict. The launcher also records model, state, and
executable hashes and any embedded build provenance.

Run on macOS with Python 3 and a Pulp CLI that reports
`worker_available: true` from `pulp bench env --json`.

```sh
python3 tools/vst3-comparison/run.py \
  --pulp /path/to/pulp-cpp \
  --candidate /path/to/new/GpuNam.vst3 \
  --reference /path/to/released/GpuNam.vst3 \
  --model src/models/example.nam \
  --out reports/local-vst3 \
  --bit-identical
```

Both GPU NAM bundles use the specified model via `GPU_NAM_MODEL`. The
default engine is CPU. Use native state fixtures when comparing a configuration
that differs from the shipping defaults. For the official
NeuralAmpModelerPlugin 0.8.2 VST3, use `--upstream-v082-state` to set the
same model and the upstream default controls. For another upstream version,
capture its native component state and pass it with `--reference-state`.

The default run uses 48 kHz stereo and 64-, 128-, and 512-frame callbacks.
Use `--blocks 512` to run one configuration. Reuse the same model, worker,
build settings and host conditions for release comparisons. The output
folder holds `inputs.json`, the stimulus, and the coordinator's report and
raw rows under `run/`.

If a control fails, the coordinator withholds its verdict. Inspect the report
for output, latency, and control differences. Callback measurements for
non-equivalent renders describe the tested workload and cannot establish a
performance ranking.

## Compare a macOS release

Run a fresh comparison for every GPU NAM macOS release, using the VST3 from
the final signed installer and the VST3 from the latest upstream NAM macOS
installer. Extract both bundles or verify the installed executables against
the installer payloads. Record the installer and executable SHA-256 hashes
with the results. Name each report for both versions, for example
`GPU NAM 1.3.6 vs NeuralAmpModeler 0.8.2`.

Run the worker on a quiet host and keep its controls enabled. Publish or link
the versioned report with the release notes. If the run fails a gate or the
renders are not equivalent, record the failed check and withhold a speed
ranking. Leave earlier results labeled with the versions they measured.

Start the release comparison before publishing. Pass `--wait-for-host 3600`
to queue it for up to an hour on a reserved Mac using the default gate.
The launcher writes `admission.jsonl` even if admission fails. Missing
platform probes require a different worker build. Persistent load requires
a quieter host. Keep the signed installer and report together so the
recorded candidate executable hash can be checked against the shipped bundle.
For a release run, replace `--candidate` with `--candidate-pkg` and pass the
final signed installer. This extracts the shipped VST3 and records the
installer digest alongside the executable hash.

For new releases, upload the installer, benchmark input receipt, and machine
report to the GitHub draft. Use filenames that identify both versions and
keep the human-readable summary in the draft notes. Then publish with:

```sh
python3 tools/vst3-comparison/publish.py v1.3.7 \
  --installer GpuNam-1.3.7.signed.pkg \
  --comparison inputs-1.3.7-vs-0.8.2.json report-1.3.7-vs-0.8.2.json
```

Repeat `--comparison` for the previous GPU NAM release. The command checks
the receipt against the installer and report, then checks the SHA-256 of
each uploaded asset before publishing the draft. A complete report with
different audio output can document those differences. Its results cannot
establish an equivalent-work speed ranking.
