// Module observations provides canonical physical Observation[T] and Estimate[T]
// values with mandatory provenance, clock-domain freshness, physical units,
// quality classification (absence distinct from zero), and non-scalar uncertainty.
module observations

import time
import base.errors
import observations.quality

// Library version aligned with v.mod.
pub const version = '0.3.3'

// Local stable error codes for root module observations (200000..200099).
pub const err_uninitialized = 200001
pub const err_invalid_observation = 200002
pub const err_invalid_estimate = 200003
pub const err_missing_value = 200004
pub const err_unusable_quality = 200005
pub const err_stale_observation = 200006
pub const err_clock_domain_mismatch = 200007
pub const err_future_observation = 200008
pub const err_invalid_limit = 200009
pub const err_invalid_unit = 200010
pub const err_unit_mismatch = 200011
pub const err_nan_or_inf = 200012
pub const err_invalid_policy = 200013
pub const err_invalid_uncertainty = 200014
pub const err_overflow = 200015

// ReadPolicy defines explicit freshness and quality usability thresholds for reading
// observations and estimates. Zero value fails closed via validate().
pub struct ReadPolicy {
pub:
	max_age   time.Duration
	usability quality.UsabilityPolicy
}

// validate verifies max_age >= 0 and usability != .unset without mutating p.
pub fn (p ReadPolicy) validate() ! {
	if i64(p.max_age) < 0 {
		err := errors.new_literal(err_invalid_limit, .invalid_input, 'max_age cannot be negative')
		return err
	}
	if p.usability == .unset {
		err := errors.new_literal(err_invalid_policy, .invalid_input, 'unset usability policy')
		return err
	}
}
