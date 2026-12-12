# Release Checklist — `radoxv/observations`

1. Verify pinned toolchain and dependency baselines (`.v-version`,
   `tools/v-commit`, `v.mod`, `.github/workflows/ci.yml` `v_deps`,
   `vlint.toml`, `tools/drift/cli-version`) and ensure `v.mod` and
   `observations.v` (`pub const version`) agree.
2. Run full local verification: `V_C_ERROR_BUG_REPORT_DISABLED=1 make check`
   (import DAG, docs & Quick Start, external probe, fmt, vet, tests, LSan
   0-leak, `vlint`, DRIFT check & gate, bridge provenance) plus Windows
   cross-check.
3. Obtain explicit owner approval on `.drift/config.toml` and all
   `.drift/contracts/observations-*.toml` contracts via `drift approve`.
4. Confirm green GitHub Actions CI on both Linux and Windows (`ci / ci-gate`)
   and run `tools/harden-github-repo.sh` to enforce branch and tag rulesets.
5. Build reproducible release artifacts via `make package` and verify both
   inner and outer `SHA256SUMS` manifests.
6. Run a [Countergreen](https://github.com/rad-ox/countergreen) test-adequacy
   review on the code diff and an [Assertide](https://github.com/rad-ox/assertide)
   evidence-bound verification over current HEAD CI, DRIFT, and Countergreen
   receipts before tagging.
7. Push an annotated SemVer tag (`vX.Y.Z`) matching `v.mod` and `CHANGELOG.md`
   so `.github/workflows/release.yml` publishes the GitHub Release, verified
   source archive, `SHA256SUMS`, and SLSA provenance attestation.

Never claim hard real-time bounds, hardware-in-the-loop qualification, or
functional-safety certification from unit/law/DRIFT checks.
