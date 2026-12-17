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
| 64 | 4.8 | 275.7x | 14.6 | 2508.0 |
| 128 | 12.7 | 209.9x | 26.0 | 1605.8 |
| 256 | 24.2 | 220.7x | 50.3 | 2354.7 |
| 512 | 39.1 | 272.9x | 121.4 | 3048.3 |
| 1024 | 98.5 | 216.6x | 199.4 | 1572.5 |

The worker service column is not GPU elapsed time and does not establish real-time deadline behavior. NeuralAmpModelerPlugin 0.8.2 does not expose a matching GPU engine, so this receipt is a GPU NAM characterization rather than an A/B GPU comparison.
