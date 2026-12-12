# API Design Guidelines — `radoxv/observations`

Design rules and review checklist for public APIs in `radoxv/observations`
(Design Standard 0.2). Approved behavioural guarantees live in
`.drift/contracts/observations-*.toml`; this document records the conventions
governing public signatures, errors, and ownership.

## 1. Core Principles

1. **Native first & progressive dogfooding.** Reuse V native `?T`, `!T`,
   `IError`, `time.Duration`, `[]f64`, plus `radoxv/base` (`base.errors`,
   `base.types`, `base.clock`) and `radoxv/kernels` (`kernels.units`,
   `kernels.numeric`, `kernels.stats`) rather than redefining clocks, units,
   IDs, or statistics.
2. **Absence is never zero.** Unknown or bad readings (`Status.unknown`,
   `Status.bad`) carry no value (`has_value() == false`, `value() == none`).
   `require_fresh` and `require_value` fail closed with `err_missing_value`.
3. **Mechanism over policy.** Freshness limits, `UsabilityPolicy`,
   `OverflowPolicy`, `OrderPolicy`, `UncertaintyMode`, and covariance
   tolerances are always explicit caller inputs. Every policy/mode/status enum
   defines `.unset` as its zero value and fails closed.
4. **Fail-closed zero values & `*Config.validate() !`.** Every domain struct
   zero value (`Struct{}`) has `is_valid() == false` and is rejected by
   operations. Every `*Config` / `*Policy` struct exposes `pub fn (c ...) validate() !`
   and never exposes `pub: valid` or `pub: initialized` boolean fields.
5. **Non-scalar uncertainty preserved.** Standard deviation, closed interval
   `[lo, hi]`, and symmetric PSD covariance `Sigma` remain distinct variants;
   never silently coerce an interval half-width into a Gaussian sigma.
6. **Clock-domain isolation.** Timestamps from different `ClockDomain` or
   `domain_id` values cannot be subtracted, ordered, or freshness-checked
   against each other (`err_clock_domain_mismatch`).
7. **Visible costs and single-owner `-gc none` safety.** Heap-owning types
   (`Source`, `ModelRef`, `Covariance`, `Uncertainty`, `Observation[T]`,
   `Estimate[T]`, `Window[T]`) expose `clone()` and idempotent `destroy()`;
   read-only borrowed views (`SourceView`, `ModelView`) never expose `destroy()`.
8. **Error atomicity.** Mutating operations (`Window.push`, `prune_older_than`,
   `copy_into`, `collect_fresh_values_into`) validate fully before mutating
   live state or destination buffers.
9. **Docstrings on every public declaration.** Every `pub struct`, `pub enum`,
   `pub fn`, and `pub const` block carries an English docstring stating
   preconditions, ownership, failure codes, and costs where applicable.

## 2. Public Naming Conventions

| Verb / Suffix | Normative meaning | Never use for |
| --- | --- | --- |
| `new_<type>` / `from_<repr>` | Construct validated value or owned object | Spawning threads or performing I/O |
| `*_with_config` / `*_with_policy` | Construct or execute with explicit config/policy | Hiding default policy values |
| `validate() !` | Check `*Config`/`*Policy` invariants without mutating | Silently normalizing bad inputs |
| `is_valid()` | Report whether value was validly constructed | Checking reading quality (`is_nominal()`) |
| `value() ?T` | Return optional value (`none` if absent/invalid) | Returning `0` sentinel for unknown |
| `require_fresh` / `require_value` | Enforce quality + freshness or return typed `!T` error | Silently returning stale/uncertain data |
| `*_view()` | Return non-owning borrowed `*View` (0 alloc) | Transferring ownership |
| `*_copy()` / `clone()` | Return independent owned copy (caller calls `destroy()`) | Returning aliased internal pointers |
| `*_into(inputs..., mut dst, policy...)` | Write into caller-provided `dst` (error-atomic) | Implicitly allocating output slice |
| `copy_into(mut dst)` | Copy internal elements into caller-provided `dst` | Exposing internal backing slice |
| `combine` / `hull` / `intersect` | Pure algebraic combination returning new value | Mutating operands in place |
| `convert_*` | Dimensional unit conversion preserving uncertainty physics | Dropping affine offsets or scaling std_dev by offset |
| `fuse_*` | Statistically sound independent fusion | Silently ignoring clock-domain or unit mismatch |
| `destroy()` | Release owned heap storage idempotently under `-gc none` | Destroying borrowed views |

## 3. Error Codes (`200000..202999`)

- `200000..200099`: `observations`
- `200100..200199`: `observations.quality`
- `200200..200299`: `observations.provenance`
- `200300..200399`: `observations.uncertainty`
- `200400..200499`: `observations.series`

Every error is constructed with `base.errors.new_literal(code, category, msg)`
and released by callers via `base.errors.destroy_error(err)` under `-gc none`.

## 4. API Review Checklist

- [ ] Reuses V/`vlib`, `radoxv/base`, and `radoxv/kernels` before adding new types.
- [ ] Zero values and `.unset` enum variants fail closed; `*Config` has `validate() !`; no `pub: valid`/`initialized` bool fields.
- [ ] Unknown/bad absence is strictly distinct from zero (`?T` / `err_missing_value`).
- [ ] Clock domain, unit compatibility, finiteness, symmetry/PSD, and error atomicity enforced.
- [ ] `*_into` uses `(inputs..., mut dst, policy/limits...)` with canonical `dst`.
- [ ] Ownership, cloning, borrowed views, and idempotent `destroy()` verified by `make lsan` (0 leaks) and `make lint`.
- [ ] `make check-imports` confirms acyclic 3-layer DAG with zero forbidden dependencies.
- [ ] Unit tests, law tests with independent oracles, module docs, and DRIFT contracts updated together.
