# Module `observations.quality`

Unambiguous quality classification and bounded join-semilattice algebra for
physical observations and estimates. Pure value types: **0 heap allocations**.

- **Import:** `import observations.quality`
- **Dependencies:** `base.errors`
- **Error code block:** `200100..200199`

## Error Codes & Categories

Each module maps errors strictly into its own disjoint code block using
`base.errors.new_literal(code, category, msg)`:

| Constant | Code | `base.errors.Code` | Raised by |
| --- | --- | --- | --- |
| `err_invalid_status` | `200101` | `invalid_input` | `new_quality` (`.unset` status) |
| `err_invalid_reason` | `200102` | `invalid_input` | `new_quality`, `uncertain`, `stale`, `unknown`, `bad`, `mark_stale` (`.unset` reason, `.valid` with non-`.ok`, non-`.valid` with `.ok`) |
| `err_invalid_policy` | `200103` | `invalid_input` | `is_usable` (`.unset` `UsabilityPolicy`) |
| `err_uninitialized` | `200104` | `invalid_input` | `is_usable`, `with_flags`, `mark_stale`, `combine` on uninitialized/invalid `Quality` |
| `err_invalid_flags` | `200105` | `invalid_input` | `new_quality`, `valid_with_flags`, `with_flags` (unknown flag bits outside `flag_all_known`) |

## Enums & Flags

- **`Status`** (`.unset` zero value fails closed):
  - `valid` (severity 1) — nominal measured/estimated value
  - `uncertain` (severity 2) — degraded precision/calibration, value present
  - `stale` (severity 3) — held or expired value, value present
  - `unknown` (severity 4) — unmeasured/absent, **no value**
  - `bad` (severity 5) — fault/corrupt/diverged, **no value**
- **`Reason`** (`.unset` zero value fails closed):
  `ok`, `no_data`, `expired`, `sensor_fault`, `out_of_range`, `saturated`,
  `uncalibrated`, `comm_loss`, `clock_skew`, `substituted`,
  `insufficient_samples`, `model_diverged`.
  - **Consistency invariant:** `Status.valid` requires `Reason.ok`; all other
    non-unset statuses require `Reason != .unset && Reason != .ok`.
- **`UsabilityPolicy`** (`.unset` zero value fails closed) — exact 4×5 acceptance table:

  | Policy \ Status | `valid` | `uncertain` | `stale` | `unknown` | `bad` |
  | --- | --- | --- | --- | --- | --- |
  | `valid_only` | `true` | `false` | `false` | `false` | `false` |
  | `allow_uncertain` | `true` | `true` | `false` | `false` | `false` |
  | `allow_stale` | `true` | `false` | `true` | `false` | `false` |
  | `allow_degraded` | `true` | `true` | `true` | `false` | `false` |

- **Diagnostic caveat bitmask (`u32`):**
  `flag_none`, `flag_synthetic`, `flag_interpolated`, `flag_extrapolated`,
  `flag_clamped`, `flag_filtered`, `flag_substituted`, `flag_all_known`.
  Every flag is a monotonic processing/caveat annotation combined via bitwise OR
  in `combine`, keeping `valid()` (`flag_none`) as the exact identity element.
  Unknown bits are rejected with `err_invalid_flags`.

## `Quality` API

- Constructors:
  - `new_quality(status Status, reason Reason, flags u32) !Quality`
  - `valid() Quality`, `valid_with_flags(flags u32) !Quality`
  - `uncertain(reason Reason) !Quality`, `stale(reason Reason) !Quality`
  - `unknown(reason Reason) !Quality`, `bad(reason Reason) !Quality`
- Predicates & Accessors:
  - `is_valid() bool` (enforces the complete invariant: non-unset status/reason, valid-iff-ok pairing, and zero unknown flag bits)
  - `has_value() bool` (`valid`, `uncertain`, `stale` only)
  - `is_nominal() bool`, `is_uncertain() bool`, `is_stale() bool`, `is_unknown() bool`, `is_bad() bool`
  - `status() Status`, `reason() Reason`, `flags() u32`, `has_flag(flag u32) bool`, `severity() int`
  - `is_usable(policy UsabilityPolicy) !bool`
- Transformations & Semilattice:
  - `with_flags(flags u32) !Quality` (ORs validated flags onto a valid `Quality`)
  - `mark_stale(reason Reason) !Quality` (always validates receiver `is_valid()` -> `err_uninitialized` and `reason != .unset && reason != .ok` -> `err_invalid_reason` first; transitions `.valid`/`.uncertain` to `.stale(reason)` preserving flags; returns `.stale`, `.unknown`, and `.bad` unchanged with original reason and flags preserved!)
  - `combine(a Quality, b Quality) !Quality` — exact bounded join-semilattice with identity `valid()`: commutative, associative, idempotent, severity-monotonic, bitwise-OR flags, deterministic lexicographic `(severity, int(reason))` tie-breaking.
