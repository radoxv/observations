# Evidence and Reproducibility

`tools/drift/run-drift.sh` allocates a fresh `.drift-work/run.*` directory per
invocation. Resolved views, observation JSONL shards, contract-mutant plans,
native output, toolchain/commit metadata, and exit status remain isolated per
run. Never mix shards across invocations or reuse stale evidence from an
earlier commit.

For authenticated local DRIFT runs via `tools/drift/run-drift.sh`, verify the
upstream DRIFT release binary signature/provenance first, then record its
executable SHA-256 in `tools/drift/cli.sha256` (ignored/owner-managed).
`tools/verify_drift.py` verifies the executable digest and `tools/drift/cli-version`
before invoking the CLI.

`bash tools/drift/run-drift.sh pilot` runs the local DRIFT gate;
`bash tools/drift/run-drift.sh release` requests the explicit release phase.
Neither replaces a protected CI workflow or independent black-box acceptance.
Missing evidence is always a blocker, never a silent waiver.
