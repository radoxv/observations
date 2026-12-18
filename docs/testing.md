# Verification and Testing Strategy — `radoxv/observations`

`radoxv/observations` uses native V `assert` tests without any custom test DSL.
Every module pairs a unit/boundary/negative suite (`*_test.v`) with an
independent-oracle mathematical law suite (`*_laws_test.v`).

## Local and CI Verification Matrix

| Check | Command | What it proves | Boundary of claim |
| --- | --- | --- | --- |
| Import DAG audit | `make check-imports` | Static 3-layer DAG + strict runtime allow-list (`base`, `kernels`, audited `vlib`) | Static source scan, not full VPM resolution |
| Docs & Quick Start | `make check-docs` | Version parity, module doc links, internal link integrity, Quick Start `-W -gc none -check` | Compile-checks Quick Start; does not prove prose completeness |
| External consumer probe | `make ext-probe` | External `VMODULES` consumer compiles and executes all 5 modules under default GC and `-gc none` | Exercises representative smoke path |
| Formatting & Vet | `make fmt`, `make vet` | Canonical `v fmt` and zero `v vet` diagnostics across all `.v` files including `*_test.v` | Syntax and `v vet` heuristics only |
| Native unit & law suites | `make test` | All `*_test.v`, `*_laws_test.v`, and runnable `examples/*/main.v` | Fixed-seed property checks are bounded, not exhaustive proofs |
| Sanitizers (`-gc none`) | `make lsan` | Every test binary and example runs under Linux GCC `-gc none` + ASan/LSan/UBSan with 0 leaks and 0 UB | Covers tested Linux x86-64 code paths |
| Semantic policy lint | `make lint` | `vlint` schema v2 (`vlint.toml`) passes with 0 diagnostics | Static pattern/AST rules |
| DRIFT contract gate | `make drift-check`, `make drift-gate`, `make bridge-provenance` | Schema check, vendored bridge SHA-256 provenance, contract observation verification and mutant sensitivity | Local gate; distinct from protected release workflow |
| Windows cross-check | `v -os windows -check` + GitHub Actions Windows runner | Portable compilation and native Windows test execution | Requires Windows runner for runtime verification |

## Oracle and Negative-Case Discipline

- Every negative case checks exact numeric error codes (`200000..202999`) and
  verifies error atomicity (state unchanged after rejected call).
- Mathematical law suites use independent reference implementations (2x2/3x3
  cofactor inverse, naive matrix multiplication, two-pass variance, plain-slice
  ring model) and pinned deterministic seeds.
- Test adequacy on green PRs is audited with [Countergreen](https://github.com/rad-ox/countergreen)
  before merge; completion and release claims are checked with
  [Assertide](https://github.com/rad-ox/assertide).
- No test result here constitutes hardware-in-the-loop (HIL) validation,
  WCET bounds, or functional-safety certification.

## ThreadSanitizer (`make tsan` / `make check-ci`)

- `make tsan` compiles and executes `observations_test.v quality/quality_test.v uncertainty/uncertainty_test.v provenance/provenance_test.v` under `-gc none -cc gcc -fsanitize=thread` (with `setarch "$(uname -m)" -R` and `TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1`) exercising concurrent `spawn` workers with `0` data races.
- `make check-ci` runs `make check` followed by `make tsan` (matching Linux CI `run_tsan: true`).
