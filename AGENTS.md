# Agent guide — `radoxv/observations`

Pinned V baseline lives in `.v-version` and `tools/v-commit`. Support both
default GC and `-gc none`. Allowed runtime dependencies are strictly
`radoxv/base` and `radoxv/kernels` (plus transitive `radoxv/memory`), as
declared in `v.mod` and enforced by `tools/check_imports.py`.

## Read only what the change needs

1. Start with the target module and nearby tests. When DRIFT is active, use
   `drift recall query` to locate the relevant seam. Do not bulk-read `docs/` or all contracts.
2. Public API → `docs/api-design.md` and `docs/modules/<mod>.md`.
3. Manual memory (`-gc none`) or ownership → `docs/ownership-lifetime.md`.
4. Covered behaviour → only the affected `.drift/contracts/observations-<mod>.toml` and the DRIFT skill.
5. V compiler or `vlib` bugs → follow the [upstream V guide](https://github.com/radoxv/.github/blob/main/docs/upstream-v.md).

## Hard invariants

- Keep the 3-layer import DAG strictly acyclic (`quality`, `provenance`, `uncertainty`
  → `observations` → `series`) and reject unexpected dependencies; run `make check-imports`.
- Fail closed on `.unset` enums, invalid zero values, mismatched clock domains,
  non-finite floats, non-PSD covariances, and out-of-bounds inputs; never
  partially mutate on rejection.
- Never conflate absent/unknown readings with numeric zero (`0.0` / `0`), or
  interval enclosures with Gaussian standard deviations.
- Keep unsafe code confined and document lifetimes. Under `-gc none`, make
  owning types' `destroy()` idempotent. Set `V_C_ERROR_BUG_REPORT_DISABLED=1`
  for V checks.
- Error codes must stay strictly inside the disjoint `200000..202999` registry
  range via `base.errors.new_literal(...)`.
- Never weaken checks or oracles. Preserve negative cases and failing seeds;
  report missing or blocked evidence. Never fabricate observations or reuse stale evidence.
- Never run `drift approve` on the owner's behalf. Do not edit trust roots or
  workflows without explicit owner approval.
- Update `CHANGELOG.md` under `## [Unreleased]` or apply the `skip-changelog` label.
  On green code PRs, consider a [Countergreen](https://github.com/rad-ox/countergreen) test-adequacy
  review before merge and an [Assertide](https://github.com/rad-ox/assertide) evidence-bound check
  on completion/release handoffs.

## Verify

- `make check-imports`, `make check-docs`, `make ext-probe`, `make fmt`, `make vet`, `make test`.
- `make lsan` for `-gc none` ASan/LSan/UBSan 0-leak verification across all tests and examples.
- `make lint` (`vlint.toml` schema v2), `make bridge-provenance`, `make drift-check`, `make drift-gate`.
- `make check` runs the full local verification suite end to end.
- Start with checks closest to the change; report exactly what passed, failed, or was not run.
