# Behaviour Contracts and Assurance — `radoxv/observations`

DRIFT schema `0.3` is the sole authoritative behaviour contract for
`radoxv/observations`. Contracts live under `.drift/contracts/` and use the
shared profile [`.drift/profiles/observations-api@1.toml`](../.drift/profiles/observations-api@1.toml):

| Contract | Surface | Bound code |
| --- | --- | --- |
| `observations-core` | `observations` | `observations.v`, `observation.v`, `estimate.v`, `scalar_fusion_batch.v`, `observations_test.v`, `observations_laws_test.v`, `scalar_fusion_batch_test.v` |
| `observations-quality` | `observations.quality` | `quality/quality.v`, `quality/quality_test.v`, `quality/quality_laws_test.v` |
| `observations-provenance` | `observations.provenance` | `provenance/provenance.v`, `provenance/provenance_test.v`, `provenance/provenance_laws_test.v` |
| `observations-uncertainty` | `observations.uncertainty` | `uncertainty/uncertainty.v`, `uncertainty/cholesky_update.v`, `uncertainty/scalar_fusion.v`, `uncertainty/uncertainty_test.v`, `uncertainty/uncertainty_laws_test.v`, `uncertainty/cholesky_update_test.v`, `uncertainty/cholesky_update_laws_test.v`, `uncertainty/scalar_fusion_test.v`, `uncertainty/scalar_fusion_laws_test.v` |
| `observations-series` | `observations.series` | `series/series.v`, `series/sliding_median.v`, `series/sliding_extrema.v`, `series/series_test.v`, `series/series_laws_test.v`, `series/sliding_median_test.v`, `series/sliding_median_laws_test.v`, `series/sliding_extrema_test.v`, `series/sliding_extrema_laws_test.v` |

## Assurance Rules

- Documentation (`README.md`, `docs/modules/*.md`) explains the API; approved
  DRIFT contracts remain the sole authoritative behaviour specification.
- Owner review and explicit approval (`drift approve`) are mandatory; agents
  never self-approve contracts or copy approval seals from another repository.
- Contract cases assert stable decimal error codes (`200000..202999`) and
  canonical `base.errors.Code` category names rather than fragile diagnostic
  message prose.
- `scope.indirect = "none"` is declared explicitly on every contract because
  all modules operate strictly on in-memory values and local slices with no
  network, filesystem, or environment side effects.
- `verified` establishes scoped contract evidence according to the DRIFT
  protocol, not universal correctness or functional-safety certification.
  `killed` measures sensitivity to contract mutants, not implementation
  mutation coverage.
