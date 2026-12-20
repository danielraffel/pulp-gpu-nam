# macOS GPU harness receipt

Internal diagnostic run for GPU NAM 1.3.0 on the Apple M5 Max.

- GPU runtime: Metal
- Pulp submodule: `988e9e695747c9f73643becae6269f01e02af212` plus the local shader-include fix `cc067151e9`
- Vellum runtime source: `b6d1d4b25398e8c346c0e1354c8461a18c631229`
- Model: `src/models/example.nam` WaveNet
- Sample rate: 48,000 Hz
- Device probe: authentic Apple M5 Max Metal adapter

| Block | CPU us/block | CPU real-time | GPU callback us | GPU worker service us |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 4.9 | 271.5x | 10.7 | 1491.3 |
| 128 | 10.4 | 256.6x | 21.3 | 1489.8 |
| 256 | 19.3 | 276.2x | 41.1 | 1431.6 |
| 512 | 38.7 | 275.7x | 96.0 | 1533.4 |
| 1024 | 93.4 | 228.4x | 233.9 | 1414.3 |

The worker service column is not GPU elapsed time and does not establish real-time deadline behavior. NeuralAmpModelerPlugin 0.8.2 does not expose a matching GPU engine, so this receipt is a GPU NAM characterization rather than an A/B GPU comparison.
