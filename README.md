# observations

[![CI](https://github.com/radoxv/observations/actions/workflows/ci.yml/badge.svg)](https://github.com/radoxv/observations/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-rad--ox-ea4aaa?logo=githubsponsors)](https://github.com/sponsors/rad-ox)

Explicit-provenance physical observations and statistical estimates for **V**:
typed `Observation[T]` and `Estimate[T]`, a bounded quality semilattice
separating `unknown`/`stale`/`uncertain`/`bad`/`valid`, clock-domain-isolated
freshness (`SampleTime`), non-scalar uncertainty (standard deviation, closed
interval enclosure, and symmetric PSD covariance with Mahalanobis distance and
Joseph-form Gaussian fusion), and bounded telemetry windows (`Window[T]`).

- **Absence is never zero:** `.unknown` and `.bad` observations carry no value
  (`value()` returns `none`; `require_fresh` fails closed with
  `err_missing_value`), preventing unmeasured sensors from masquerading as `0`.
- **Mandatory provenance, time, clock domain, unit, and quality:** zero values
  and `.unset` policies fail closed everywhere; timestamps from different clock
  domains cannot be subtracted or compared.
- **Non-scalar uncertainty:** scalar standard deviation, closed interval
  `[lo, hi]`, and symmetric positive semi-definite `N x N` covariance matrices
  are explicit, validated, and never silently conflated.
- **Dual memory model:** supports both V default GC and `-gc none` with
  single-owner idempotent `destroy()` and 0-leak ASan/LSan/UBSan verification
  via `make lsan`. Runtime dependencies are strictly limited to
  [`radoxv/base`](https://github.com/radoxv/base) and
  [`radoxv/kernels`](https://github.com/radoxv/kernels) (plus transitive
  [`radoxv/memory`](https://github.com/radoxv/memory)), verified by
  `python3 tools/check_imports.py`.

## Installation

Add `observations` and its runtime dependencies to your `v.mod` (exact CI
release tag pins live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)
`v_deps`):

```v
Module {
	name: 'my_app'
	version: '0.1.0'
	dependencies: [
		'https://github.com/radoxv/observations',
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/base',
	]
}
```

## Quick Start

Record a typed physical reading on a deterministic monotonic clock, enforce
freshness (`require_fresh`), distinguish missing readings from zero, and
convert scalar observations across affine units while preserving uncertainty
physics.

```v
module main

import time
import base.clock
import base.errors
import kernels.units
import observations
import observations.provenance
import observations.quality
import observations.uncertainty

fn run() ! {
	t_wall := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	mut mc := clock.new_manual_clock(t_wall, 1_000_000_000)!
	defer { mc.destroy() }

	mut src := provenance.new_source('plant/boiler-1/temp')!
	defer { src.destroy() }

	t0 := provenance.from_instant(mc.monotonic_now()!)!
	mut unc := uncertainty.from_std_dev(0.25)!
	defer { unc.destroy() }

	mut sample := observations.new_observation_with_uncertainty[f64](25.0, src, t0,
		units.unit_celsius(), quality.valid(), unc)!
	defer { sample.destroy() }

	mc.advance(40 * time.millisecond)!
	now := provenance.from_instant(mc.monotonic_now()!)!
	temp_c := sample.require_fresh(now, 100 * time.millisecond)!
	assert temp_c == 25.0

	mut in_kelvin := observations.convert_observation_f64(sample, units.unit_kelvin())!
	defer { in_kelvin.destroy() }
	mut k_unc := in_kelvin.uncertainty_copy()!
	defer { k_unc.destroy() }
	assert k_unc.std_dev()! == 0.25

	mut absent := observations.new_absent_observation[f64](src, now, units.unit_celsius(),
		quality.unknown(.no_data)!)!
	defer { absent.destroy() }
	assert absent.value() == none
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('observations quick start failed')
		exit(1)
	}
}
```

See the [runnable example](examples/basic/main.v) for a simulated offline
telemetry pipeline with `ManualClock`, bounded `Window[f64]`, statistical
`Estimate[f64]` reduction, and inverse-variance sensor fusion.

## Modules

| Module | Import | Use it for |
| --- | --- | --- |
| [Observations](docs/modules/observations.md) | `import observations` | `Observation[T]`, `Estimate[T]`, `ReadPolicy`, `require_fresh`, linear/affine unit conversion, inverse-variance scalar estimate fusion |
| [Quality](docs/modules/quality.md) | `import observations.quality` | `Status` (`valid`/`uncertain`/`stale`/`unknown`/`bad`), `Reason`, diagnostic flags, `UsabilityPolicy`, bounded join-semilattice `combine` |
| [Provenance](docs/modules/provenance.md) | `import observations.provenance` | `ClockDomain`, `SampleTime` (monotonic, manual, UTC wall, device clock), `Source`/`SourceConfig`/`SourceView`, `ModelRef`/`ModelConfig`/`ModelView` |
| [Uncertainty](docs/modules/uncertainty.md) | `import observations.uncertainty` | `UncertaintyKind`, closed `Interval`, symmetric PSD `Covariance`, Cholesky `mahalanobis_sq`, linear propagation `J * Sigma * J^T`, scalar and Joseph-form Gaussian fusion |
| [Series](docs/modules/series.md) | `import observations.series` | Bounded `Window[T]` ring with explicit `OverflowPolicy`/`OrderPolicy`, `prune_older_than`, `SeriesSummary`, `estimate_mean_f64` via `kernels.stats.Moments`, zero-alloc `collect_fresh_values_into` |

## Documentation

- [Architecture and import DAG](docs/architecture.md) · [API design](docs/api-design.md)
- [Ownership, lifetime, and `-gc none` safety](docs/ownership-lifetime.md) · [Mathematical laws](docs/laws.md)
- [DRIFT contracts](docs/contract.md) · [Testing](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md)
- [Release checklist](docs/release.md)

## Verification & Development

Machine-readable toolchain, dependency, linter, and verifier pins live in
[`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`vlint.toml`](vlint.toml), [`.github/workflows/ci.yml`](.github/workflows/ci.yml)
(`v_deps`), and [`tools/drift/cli-version`](tools/drift/cli-version)
(5 contracts / 55 cases). Install `radoxv/base`, `radoxv/memory`, and
`radoxv/kernels` in `~/.vmodules` or check them out as siblings named `base`,
`memory`, and `kernels`.

```sh
make check   # imports, docs and Quick Start, external probe, fmt, vet, tests,
             # ASan/LSan/UBSan, vlint, DRIFT check & gate with mutants, bridge provenance
make package # reproducible source archive and SHA256SUMS in .build/dist
```

[Organization CI](https://github.com/radoxv/.github) runs documentation checks,
native Linux and Windows tests, external consumer probes, Linux ASan/LSan/UBSan
checks, `vlint` (resolved for the `vlint.toml` schema), DRIFT schema checks,
and bridge provenance verification. Native CI is distinct from an owner-approved
protected DRIFT release gate.

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

Released under the [MIT License](LICENSE).
