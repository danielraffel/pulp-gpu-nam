# Upstream reference

GPU NAM is an independent Pulp implementation. Its product version is maintained
separately from the reference plugin's version. This record identifies the
upstream source used for compatibility reviews. It does not claim that GPU NAM
is derived from that plugin's source tree.

## Reference snapshot

- NeuralAmpModelerPlugin `v0.8.2`, commit
  [`698c4e2f8ebb20da65229d3ebdcbd54efb4e6561`](https://github.com/sdatkinson/NeuralAmpModelerPlugin/commit/698c4e2f8ebb20da65229d3ebdcbd54efb4e6561)
- NeuralAmpModelerCore `v0.6.2`, commit
  [`c52bc01c510fefeb466b674a6f4441719f690177`](https://github.com/sdatkinson/NeuralAmpModelerCore/commit/c52bc01c510fefeb466b674a6f4441719f690177), as pinned by the plugin tag
- Previous plugin snapshot `v0.7.15`, commit
  [`96337e9ab6e3beb619459779bbb5c47e1b04d8c4`](https://github.com/sdatkinson/NeuralAmpModelerPlugin/commit/96337e9ab6e3beb619459779bbb5c47e1b04d8c4), which pins NeuralAmpModelerCore `v0.5.3`

Update this snapshot when doing a new compatibility review. Keep product release
numbers in the plugin build configuration and use this record for upstream
provenance.
