# DRIFT Governance — Owner Activation

Pinned upstream DRIFT revision lives in [`tools/drift/revision`](../tools/drift/revision)
and CLI version in [`tools/drift/cli-version`](../tools/drift/cli-version)
(schema `0.3`). The vendored MIT V bridge under `tools/drift/bridges/drift_v/`
is verified via `tools/drift/bridges/drift_v/PROVENANCE.sha256` (`make bridge-provenance`).

1. Run `make drift-check` and `make drift-gate` locally, verifying every
   `observations-*.toml` contract achieves `verified` status and kills its
   contract mutants.
2. Owner reviews all contract diffs and seals explicit approvals via
   `drift approve`. Agents never run `drift approve` on the owner's behalf.
3. For protected CI enforcement, configure `require_signed_approval = true`
   with owner-managed `tools/drift/allowed_signers` outside `.drift/`,
   protected branch rulesets, and independent verification outside PR write
   permissions. Never run untrusted PR code under `pull_request_target` with
   secrets.
4. Protect `tools/drift/cli.sha256`, `tools/drift/cli-version`,
   `tools/drift/revision`, `tools/drift/bridges/drift_v/PROVENANCE.sha256`,
   `tools/v-commit`, `tools/verify_drift.py`, `tools/test.py`, and
   `tools/check_imports.py` under owner review.
