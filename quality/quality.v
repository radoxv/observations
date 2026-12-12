// Module quality defines unambiguous observation and estimate quality statuses,
// diagnostic reasons, bitmask flags, usability policies, and a bounded
// join-semilattice combine operator. Pure value types; 0 heap allocations.
module quality

import base.errors

// Local stable error codes for module observations.quality (200100..200199).
pub const err_invalid_status = 200101
pub const err_invalid_reason = 200102
pub const err_invalid_policy = 200103
pub const err_uninitialized = 200104
pub const err_invalid_flags = 200105

// Diagnostic caveat bitmask flags carried alongside Quality.
// Every flag is a monotonic processing/caveat annotation combined via bitwise OR,
// preserving valid() (flag_none) as the exact identity element of combine.
pub const flag_none = u32(0)
pub const flag_synthetic = u32(1) << 0
pub const flag_interpolated = u32(1) << 1
pub const flag_extrapolated = u32(1) << 2
pub const flag_clamped = u32(1) << 3
pub const flag_filtered = u32(1) << 4
pub const flag_substituted = u32(1) << 5
pub const flag_all_known = flag_synthetic | flag_interpolated | flag_extrapolated | flag_clamped | flag_filtered | flag_substituted

// Status classifies whether a reading is valid, degraded, stale, absent, or faulty.
// Zero value .unset fails closed. Unknown and bad never carry a numeric value.
pub enum Status {
	unset
	valid
	uncertain
	stale
	unknown
	bad
}

// Reason provides a stable machine-readable diagnostic cause paired with Status.
// Zero value .unset fails closed. Status.valid requires Reason.ok; non-valid statuses require Reason != .ok.
pub enum Reason {
	unset
	ok
	no_data
	expired
	sensor_fault
	out_of_range
	saturated
	uncalibrated
	comm_loss
	clock_skew
	substituted
	insufficient_samples
	model_diverged
}

// UsabilityPolicy selects which non-absent quality statuses a caller accepts.
// Zero value .unset fails closed. Exact acceptance sets:
// - valid_only:      {valid}
// - allow_uncertain: {valid, uncertain}
// - allow_stale:     {valid, stale}
// - allow_degraded:  {valid, uncertain, stale}
// Neither .unknown nor .bad is ever usable under any policy.
pub enum UsabilityPolicy {
	unset
	valid_only
	allow_uncertain
	allow_stale
	allow_degraded
}

// Quality pairs a validated Status, consistent Reason, and known diagnostic flags.
// Zero value Quality{} has is_valid() == false and fails closed. Value type; 0 heap allocations.
pub struct Quality {
	st  Status
	rsn Reason
	flg u32
}

// new_quality constructs a validated Quality, rejecting .unset status/reason,
// inconsistent (valid vs non-ok) pairings, or unknown flag bits.
pub fn new_quality(status Status, reason Reason, flags u32) !Quality {
	if status == .unset {
		return errors.new_literal(err_invalid_status, .invalid_input, 'quality status must not be unset')
	}
	if reason == .unset {
		return errors.new_literal(err_invalid_reason, .invalid_input, 'quality reason must not be unset')
	}
	if status == .valid && reason != .ok {
		return errors.new_literal(err_invalid_reason, .invalid_input, 'valid quality requires Reason.ok')
	}
	if status != .valid && reason == .ok {
		return errors.new_literal(err_invalid_reason, .invalid_input, 'non-valid quality must not use Reason.ok')
	}
	if (flags & ~flag_all_known) != 0 {
		return errors.new_literal(err_invalid_flags, .invalid_input, 'unknown quality flag bits')
	}
	return Quality{
		st:  status
		rsn: reason
		flg: flags
	}
}

// valid returns the canonical nominal Quality (Status.valid, Reason.ok, flag_none),
// which acts as the identity element of combine.
pub fn valid() Quality {
	return Quality{
		st:  .valid
		rsn: .ok
		flg: flag_none
	}
}

// valid_with_flags constructs a nominal Quality with validated diagnostic flags.
pub fn valid_with_flags(flags u32) !Quality {
	return new_quality(.valid, .ok, flags)
}

// uncertain constructs a degraded-precision Quality with a non-ok diagnostic Reason.
pub fn uncertain(reason Reason) !Quality {
	return new_quality(.uncertain, reason, flag_none)
}

// stale constructs a stale Quality with a non-ok diagnostic Reason.
pub fn stale(reason Reason) !Quality {
	return new_quality(.stale, reason, flag_none)
}

// unknown constructs an absent/unmeasured Quality (distinct from numeric zero).
pub fn unknown(reason Reason) !Quality {
	return new_quality(.unknown, reason, flag_none)
}

// bad constructs a faulty/invalid-reading Quality (carries no usable value).
pub fn bad(reason Reason) !Quality {
	return new_quality(.bad, reason, flag_none)
}

// is_valid reports whether q satisfies all Quality invariants: non-unset status/reason,
// consistent (valid <-> ok) pairing, and only known diagnostic flag bits.
pub fn (q Quality) is_valid() bool {
	if q.st == .unset || q.rsn == .unset {
		return false
	}
	if (q.flg & ~flag_all_known) != 0 {
		return false
	}
	if q.st == .valid {
		return q.rsn == .ok
	}
	return q.rsn != .ok
}

// status returns the Status of q (.unset on zero value).
pub fn (q Quality) status() Status {
	return q.st
}

// reason returns the diagnostic Reason of q (.unset on zero value).
pub fn (q Quality) reason() Reason {
	return q.rsn
}

// flags returns the diagnostic bitmask of q.
pub fn (q Quality) flags() u32 {
	return q.flg
}

// has_flag reports whether all bits in flag (non-zero known mask) are set on q.
pub fn (q Quality) has_flag(flag u32) bool {
	return q.is_valid() && flag != 0 && (flag & ~flag_all_known) == 0 && (q.flg & flag) == flag
}

// has_value reports whether q permits an attached payload (.valid, .uncertain, or .stale).
pub fn (q Quality) has_value() bool {
	return q.is_valid() && (q.st == .valid || q.st == .uncertain || q.st == .stale)
}

// is_nominal reports whether q is validly constructed with Status.valid.
pub fn (q Quality) is_nominal() bool {
	return q.is_valid() && q.st == .valid
}

// is_uncertain reports whether q is validly constructed with Status.uncertain.
pub fn (q Quality) is_uncertain() bool {
	return q.is_valid() && q.st == .uncertain
}

// is_stale reports whether q is validly constructed with Status.stale.
pub fn (q Quality) is_stale() bool {
	return q.is_valid() && q.st == .stale
}

// is_unknown reports whether q is validly constructed with Status.unknown.
pub fn (q Quality) is_unknown() bool {
	return q.is_valid() && q.st == .unknown
}

// is_bad reports whether q is validly constructed with Status.bad.
pub fn (q Quality) is_bad() bool {
	return q.is_valid() && q.st == .bad
}

// severity returns the monotonic quality severity rank (0=invalid, 1=valid .. 5=bad).
pub fn (q Quality) severity() int {
	if !q.is_valid() {
		return 0
	}
	return match q.st {
		.unset { 0 }
		.valid { 1 }
		.uncertain { 2 }
		.stale { 3 }
		.unknown { 4 }
		.bad { 5 }
	}
}

// is_usable evaluates whether q is acceptable under an explicit UsabilityPolicy.
// Fails closed on uninitialized q (err_uninitialized) or .unset policy (err_invalid_policy).
pub fn (q Quality) is_usable(policy UsabilityPolicy) !bool {
	if !q.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quality is uninitialized or invalid')
	}
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'usability policy must not be unset')
	}
	return match policy {
		.unset { false }
		.valid_only { q.st == .valid }
		.allow_uncertain { q.st == .valid || q.st == .uncertain }
		.allow_stale { q.st == .valid || q.st == .stale }
		.allow_degraded { q.st == .valid || q.st == .uncertain || q.st == .stale }
	}
}

// with_flags returns a copy of q with additional validated diagnostic flags ORed in.
pub fn (q Quality) with_flags(flags u32) !Quality {
	if !q.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quality is uninitialized or invalid')
	}
	if (flags & ~flag_all_known) != 0 {
		return errors.new_literal(err_invalid_flags, .invalid_input, 'unknown quality flag bits')
	}
	return Quality{
		st:  q.st
		rsn: q.rsn
		flg: q.flg | flags
	}
}

// mark_stale transitions .valid or .uncertain quality to .stale(reason), preserving flags.
// Always validates receiver (err_uninitialized) and reason != .unset/.ok (err_invalid_reason) first.
// Already-.stale, .unknown, and .bad qualities are returned unchanged (reason and flags preserved).
pub fn (q Quality) mark_stale(reason Reason) !Quality {
	if !q.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quality is uninitialized or invalid')
	}
	if reason == .unset || reason == .ok {
		return errors.new_literal(err_invalid_reason, .invalid_input, 'mark_stale requires a non-ok diagnostic reason')
	}
	if q.st == .valid || q.st == .uncertain {
		return Quality{
			st:  .stale
			rsn: reason
			flg: q.flg
		}
	}
	return q
}

// combine joins two valid Qualities under a commutative, associative, idempotent
// bounded join-semilattice with identity element valid().
pub fn combine(a Quality, b Quality) !Quality {
	if !a.is_valid() || !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'quality is uninitialized or invalid')
	}
	sa := a.severity()
	sb := b.severity()
	flg := a.flg | b.flg
	if sa > sb {
		return Quality{
			st:  a.st
			rsn: a.rsn
			flg: flg
		}
	}
	if sb > sa {
		return Quality{
			st:  b.st
			rsn: b.rsn
			flg: flg
		}
	}
	rsn := if int(a.rsn) >= int(b.rsn) { a.rsn } else { b.rsn }
	return Quality{
		st:  a.st
		rsn: rsn
		flg: flg
	}
}
