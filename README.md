# observations

[![CI](https://img.shields.io/github/actions/workflow/status/radoxv/observations/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/radoxv/observations/actions/workflows/ci.yml)
![V 0.5.3](https://img.shields.io/badge/V-0.5.3-5D87BF?style=flat-square)
[![License: MIT](https://img.shields.io/badge/license-MIT-455A64?style=flat-square)](LICENSE)
[![Sponsor](https://img.shields.io/badge/sponsor-rad--ox-EA4AAA?style=flat-square&logo=githubsponsors)](https://github.com/sponsors/rad-ox)

Physical sensor readings and statistical estimates for V: `Observation[T]` and
`Estimate[T]`, a quality semilattice (`valid`/`uncertain`/`stale`/`unknown`/`bad`),
clock-domain freshness, standard-deviation/interval/covariance uncertainty, and
bounded telemetry windows.

- **Missing readings are never zero:** `.unknown` and `.bad` observations carry `none`, and `require_fresh` rejects stale or absent samples instead of returning `0`.
- **Clock domains & units checked:** timestamps from different clock domains cannot be compared, and affine unit conversions preserve uncertainty scale.
- **Small dependency graph:** builds with default GC or `-gc none` on top of `base` and `kernels` (plus transitive `memory`); Linux CI checks 0 leaks under ASan/LSan/UBSan.

## Installation

Add `observations` and its direct dependencies to your `v.mod` (exact tested refs including transitive `memory` live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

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

For verified multi-module installation from pinned release tarballs, see the
[organization distribution guide](https://github.com/radoxv/.github/blob/main/README.md#ecosystem-bill-of-materials-bom-and-clean-room-smoke-test)
([`ecosystem/versions.json`](https://github.com/radoxv/.github/blob/main/ecosystem/versions.json)
and [`tools/bootstrap_vmodules.py`](https://github.com/radoxv/.github/blob/main/tools/bootstrap_vmodules.py)).

## Quick Start

Record a reading with standard-deviation uncertainty, verify freshness on a
manual clock, convert Celsius to Kelvin, and check that absent readings return
`none`:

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
	t_wall := clock.new_timestamp(1_700_000_000, 0, 0, .utc_z, 0, .manual)!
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
	assert sample.require_fresh(now, 100 * time.millisecond)! == 25.0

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

See [`examples/basic/main.v`](examples/basic/main.v) for bounded `Window[f64]`
aggregation, `Estimate[f64]` reduction, and inverse-variance fusion (verified
leak-free with `make lsan`).

## Modules

| Module | Import | Summary |
| :--- | :--- | :--- |
| [Observations](docs/modules/observations.md) | `import observations` | `Observation[T]`, `Estimate[T]`, `ReadPolicy`, `require_fresh`, unit conversion, scalar & deterministic batch fusion |
| [Quality](docs/modules/quality.md) | `import observations.quality` | `Status` (`valid`/`uncertain`/`stale`/`unknown`/`bad`), `Reason`, `UsabilityPolicy`, semilattice `combine` |
| [Provenance](docs/modules/provenance.md) | `import observations.provenance` | `ClockDomain`, `SampleTime`, `Source`/`SourceView`, `ModelRef`/`ModelView` |
| [Uncertainty](docs/modules/uncertainty.md) | `import observations.uncertainty` | `Interval`, symmetric PSD `Covariance`, persistent `CholeskyFactor` rank-1 update/downdate, Mahalanobis distance, linear propagation, Gaussian & batch fusion |
| [Series](docs/modules/series.md) | `import observations.series` | Bounded `Window[T]` ring, `prune_older_than`, `SeriesSummary`, `estimate_mean_f64`, `SlidingMedian`, `SlidingExtrema`, `TimedSlidingExtrema` |

## Documentation

- [Architecture & Import DAG](docs/architecture.md) · [API Design](docs/api-design.md)
- [Ownership & Lifetime (`-gc none`)](docs/ownership-lifetime.md) · [Mathematical Laws](docs/laws.md)
- [Behaviour Contracts (DRIFT)](docs/contract.md) · [Testing](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md) · [Release Checklist](docs/release.md)

## Verification & Development

Pins live in [`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`vlint.toml`](vlint.toml), [`tools/drift/cli-version`](tools/drift/cli-version),
and [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (5 contracts / 72
cases). Install `base`, `memory`, and `kernels` in
`~/.vmodules` or as sibling checkouts.

```sh
V_C_ERROR_BUG_REPORT_DISABLED=1 make check   # full local verification gate
make package                                  # reproducible source archive and SHA256SUMS in .build/dist
```

<details>
<summary>Individual verification targets</summary>

`make check-imports`, `make check-docs`, `make ext-probe`, `make fmt`, `make vet`, `make test`, `make lsan`, `make tsan`, `make check-ci`, `make lint`, `make drift-check`, `make drift-gate`, and `make bridge-provenance`.

</details>

Shared CI in [`radoxv/.github`](https://github.com/radoxv/.github) runs docs
checks, native Linux/Windows tests, Linux ASan/LSan/UBSan checks, `vlint`, and
DRIFT schema validation. The mutation-backed DRIFT gate runs locally and on
protected releases.

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

## License

MIT — see [`LICENSE`](LICENSE).
