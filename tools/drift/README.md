# DRIFT bridge & runner tooling

This directory holds the pinned DRIFT CLI version (`cli-version`), upstream
revision (`revision`), vendored MIT `drift_v` V bridge (`bridges/drift_v/` with
`PROVENANCE.sha256`), contract bridge tests (`tests/`), and local/CI runners
(`run-drift.sh`, `run-pr-tests.sh`).

Contracts live in `.drift/contracts/` using the `.drift/profiles/observations-api@1.toml`
profile. Approvals are strictly owner-controlled via `drift approve`.
Never copy approval seals from another repository or self-approve contracts.
