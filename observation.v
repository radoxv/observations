// Typed physical Observation[T] and scalar unit conversion preserving uncertainty physics.
module observations

import math
import time
import base.errors
import kernels.units
import observations.provenance
import observations.quality
import observations.uncertainty

fn map_provenance_err(err IError, is_estimate bool) IError {
	c := errors.code_of(err)
	errors.destroy_error(err)
	return match c {
		provenance.err_clock_domain_mismatch {
			errors.new_literal(err_clock_domain_mismatch, .conflict, 'clock domain mismatch')
		}
		provenance.err_future_sample {
			errors.new_literal(err_future_observation, .invalid_input, 'observation timestamp is in the future')
		}
		provenance.err_invalid_limit {
			errors.new_literal(err_invalid_limit, .invalid_input, 'max_age cannot be negative')
		}
		provenance.err_stale_sample {
			errors.new_literal(err_stale_observation, .timeout, 'observation is stale')
		}
		provenance.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'observation age overflow')
		}
		else {
			if is_estimate {
				errors.new_literal(err_invalid_estimate, .invalid_input, 'invalid estimate timestamp')
			} else {
				errors.new_literal(err_invalid_observation, .invalid_input, 'invalid observation timestamp')
			}
		}
	}
}

fn map_unc_err(err IError) IError {
	c := errors.code_of(err)
	errors.destroy_error(err)
	return match c {
		uncertainty.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'uncertainty overflow')
		}
		uncertainty.err_nan_or_inf {
			errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite uncertainty')
		}
		else {
			errors.new_literal(err_invalid_uncertainty, .invalid_input, 'invalid uncertainty')
		}
	}
}

fn validate_payload[T](value T, unit units.Unit) ! {
	$if T is f32 {
		if !math.is_finite(f64(value)) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'f32 observation value must be finite')
		}
	} $else $if T is f64 {
		if !math.is_finite(value) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'f64 observation value must be finite')
		}
	} $else $if T is units.Quantity {
		if !value.is_valid() {
			return errors.new_literal(err_invalid_unit, .invalid_input, 'quantity payload must be valid')
		}
		if !math.is_finite(value.value()) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'quantity payload value must be finite')
		}
		vu := value.unit()
		if !vu.dimension().equals(unit.dimension()) || vu.scale() != unit.scale()
			|| vu.offset() != unit.offset() {
			return errors.new_literal(err_unit_mismatch, .invalid_input, 'quantity payload unit must exactly match observation unit')
		}
	}
}

fn validate_scalar_unc[T](unc uncertainty.Uncertainty) ! {
	if !unc.is_valid() {
		return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'uncertainty must be valid')
	}
	$if T is f32 || T is f64 || T is i8 || T is i16 || T is i32 || T is i64 || T is int || T is u8 || T is u16 || T is u32 || T is u64 || T is usize || T is isize || T is bool || T is units.Quantity {
		if unc.dim() != 1 {
			return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'scalar payload requires 1-dimensional uncertainty')
		}
	}
}

fn convert_scalar_unit(val f64, src units.Unit, target units.Unit) !f64 {
	if !src.is_valid() || !target.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'invalid unit in conversion')
	}
	if !src.dimension().equals(target.dimension()) {
		return errors.new_literal(err_unit_mismatch, .invalid_input, 'incompatible unit dimensions')
	}
	if !math.is_finite(val) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in unit conversion')
	}
	if src.scale() == target.scale() && src.offset() == target.offset() {
		return val
	}
	off_diff := src.offset() - target.offset()
	if !math.is_finite(off_diff) {
		return errors.new_literal(err_overflow, .invalid_input, 'unit offset difference overflow')
	}
	ratio := src.scale() / target.scale()
	mut val_part := 0.0
	if val == 0.0 {
		val_part = 0.0
	} else if math.is_finite(ratio) && ratio != 0.0 && math.is_finite(val * ratio) {
		val_part = val * ratio
	} else {
		mv, ev := math.frexp(val)
		ms, es := math.frexp(src.scale())
		mt, et := math.frexp(target.scale())
		val_part = math.ldexp((mv * ms) / mt, ev + es - et)
	}
	off_part := if off_diff == 0.0 { 0.0 } else { off_diff / target.scale() }
	res := val_part + off_part
	if !math.is_finite(val_part) || !math.is_finite(off_part) || !math.is_finite(res) {
		return errors.new_literal(err_overflow, .invalid_input, 'unit conversion overflow')
	}
	return res
}

fn convert_uncertainty_f64(unc uncertainty.Uncertainty, src_u units.Unit, target units.Unit) !uncertainty.Uncertainty {
	if !unc.is_valid() {
		return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'uncertainty must be valid')
	}
	match unc.kind() {
		.scalar_std_dev {
			ratio := src_u.scale() / target.scale()
			if !math.is_finite(ratio) || ratio == 0.0 {
				return errors.new_literal(err_overflow, .invalid_input, 'unit scale ratio overflow or underflow')
			}
			return unc.scale_linear(ratio) or { return map_unc_err(err) }
		}
		.interval {
			iv := unc.interval() or { return map_unc_err(err) }
			lo_v := convert_scalar_unit(iv.lower(), src_u, target)!
			hi_v := convert_scalar_unit(iv.upper(), src_u, target)!
			next_iv := if lo_v <= hi_v {
				uncertainty.new_interval(lo_v, hi_v) or { return map_unc_err(err) }
			} else {
				uncertainty.new_interval(hi_v, lo_v) or { return map_unc_err(err) }
			}
			return uncertainty.from_interval(next_iv) or { return map_unc_err(err) }
		}
		.covariance {
			ratio := src_u.scale() / target.scale()
			if !math.is_finite(ratio) || ratio == 0.0 {
				return errors.new_literal(err_overflow, .invalid_input, 'unit scale ratio overflow or underflow')
			}
			return unc.scale_linear(ratio) or { return map_unc_err(err) }
		}
		.unset {
			return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'unset uncertainty kind')
		}
	}
}

// Observation[T] pairs a typed measurement with mandatory source provenance,
// clock-domain SampleTime, physical Unit, Quality, absence-aware value flag,
// optional per-sample sequence number, and optional non-scalar Uncertainty.
// Single-owner of provenance and uncertainty; generic payload T is copied by value
// (shallow copy for pointer-bearing T). Call destroy() idempotently under -gc none.
pub struct Observation[T] {
	at      provenance.SampleTime
	u       units.Unit
	qual    quality.Quality
	has_val bool
	val     T
	has_unc bool
	has_seq bool
	seq_num u64
	valid   bool
mut:
	src provenance.Source
	unc uncertainty.Uncertainty
}

// new_observation constructs a present Observation[T] requiring qual.has_value().
// Clones source (caller retains ownership). Rejects NaN/Inf for f32/f64 and requires
// exact unit agreement (dimension, scale, offset) when T is kernels.units.Quantity.
pub fn new_observation[T](value T, source provenance.Source, at provenance.SampleTime, unit units.Unit, qual quality.Quality) !Observation[T] {
	if !unit.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'observation unit must be valid')
	}
	if !source.is_valid() || !at.is_valid() || !qual.is_valid() || !qual.has_value() {
		return errors.new_literal(err_invalid_observation, .invalid_input, 'invalid observation source, timestamp, or quality')
	}
	validate_payload[T](value, unit)!
	return Observation[T]{
		at:      at
		u:       unit
		qual:    qual
		has_val: true
		val:     value
		has_unc: false
		has_seq: false
		seq_num: 0
		valid:   true
		src:     source.clone()
		unc:     uncertainty.Uncertainty{}
	}
}

// new_observation_with_uncertainty constructs a present Observation[T] with mandatory valid unc.
// For scalar payloads (f32, f64, i64, u64, int, bool, units.Quantity), requires unc.dim() == 1
// (rejects higher-dimensional covariance with err_invalid_uncertainty). Clones source and unc.
pub fn new_observation_with_uncertainty[T](value T, source provenance.Source, at provenance.SampleTime, unit units.Unit, qual quality.Quality, unc uncertainty.Uncertainty) !Observation[T] {
	if !unit.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'observation unit must be valid')
	}
	if !source.is_valid() || !at.is_valid() || !qual.is_valid() || !qual.has_value() {
		return errors.new_literal(err_invalid_observation, .invalid_input, 'invalid observation source, timestamp, or quality')
	}
	validate_payload[T](value, unit)!
	validate_scalar_unc[T](unc)!
	return Observation[T]{
		at:      at
		u:       unit
		qual:    qual
		has_val: true
		val:     value
		has_unc: true
		has_seq: false
		seq_num: 0
		valid:   true
		src:     source.clone()
		unc:     unc.clone()
	}
}

// new_absent_observation constructs an absent Observation[T] (.unknown or .bad quality).
// Never stores or returns a zero sentinel value; rejects qualities with has_value() == true.
pub fn new_absent_observation[T](source provenance.Source, at provenance.SampleTime, unit units.Unit, qual quality.Quality) !Observation[T] {
	if !unit.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'observation unit must be valid')
	}
	if !source.is_valid() || !at.is_valid() || !qual.is_valid() || qual.has_value() {
		return errors.new_literal(err_invalid_observation, .invalid_input, 'absent observation requires valid source, timestamp, and non-value quality')
	}
	return Observation[T]{
		at:      at
		u:       unit
		qual:    qual
		has_val: false
		has_unc: false
		has_seq: false
		seq_num: 0
		valid:   true
		src:     source.clone()
		unc:     uncertainty.Uncertainty{}
	}
}

// is_valid reports whether o satisfies all Observation invariants: constructed, valid provenance,
// time, unit, quality, consistent has_val == qual.has_value(), and valid uncertainty if present.
pub fn (o Observation[T]) is_valid() bool {
	return o.valid && o.src.is_valid() && o.at.is_valid() && o.u.is_valid() && o.qual.is_valid()
		&& o.has_val == o.qual.has_value() && (!o.has_unc || o.unc.is_valid())
}

// sequence returns the optional per-sample sequence number (none distinguishes absent from 0).
pub fn (o Observation[T]) sequence() ?u64 {
	if !o.is_valid() || !o.has_seq {
		return none
	}
	return o.seq_num
}

// with_sequence returns an owned clone of o tagged with explicit per-sample sequence seq.
pub fn (o Observation[T]) with_sequence(seq u64) !Observation[T] {
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	return Observation[T]{
		at:      o.at
		u:       o.u
		qual:    o.qual
		has_val: o.has_val
		val:     o.val
		has_unc: o.has_unc
		has_seq: true
		seq_num: seq
		valid:   true
		src:     o.src.clone()
		unc:     if o.has_unc { o.unc.clone() } else { uncertainty.Uncertainty{} }
	}
}

// has_value reports whether o is valid and carries a present measurement payload.
pub fn (o Observation[T]) has_value() bool {
	return o.is_valid() && o.has_val
}

// has_uncertainty reports whether o is valid and carries an explicit Uncertainty.
pub fn (o Observation[T]) has_uncertainty() bool {
	return o.is_valid() && o.has_unc && o.unc.is_valid()
}

// value returns the measurement payload, or none if invalid or absent (never 0 for unknown).
pub fn (o Observation[T]) value() ?T {
	if !o.has_value() {
		return none
	}
	return o.val
}

// source_view returns a zero-allocation borrowed SourceView valid while o lives.
pub fn (o Observation[T]) source_view() provenance.SourceView {
	return o.src.view()
}

// sample_time returns the clock-domain-tagged SampleTime of o.
pub fn (o Observation[T]) sample_time() provenance.SampleTime {
	return o.at
}

// unit returns the physical Unit of o.
pub fn (o Observation[T]) unit() units.Unit {
	return o.u
}

// quality returns the Quality of o.
pub fn (o Observation[T]) quality() quality.Quality {
	return o.qual
}

// uncertainty_kind returns the attached UncertaintyKind, or none if no uncertainty is present.
pub fn (o Observation[T]) uncertainty_kind() ?uncertainty.UncertaintyKind {
	if !o.has_uncertainty() {
		return none
	}
	return o.unc.kind()
}

// uncertainty_copy returns an independent owned clone of o's Uncertainty (caller calls destroy()).
// Fails with err_uninitialized or err_invalid_uncertainty when absent.
pub fn (o Observation[T]) uncertainty_copy() !uncertainty.Uncertainty {
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	if !o.has_unc || !o.unc.is_valid() {
		return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'observation has no uncertainty')
	}
	return o.unc.clone()
}

// age_at returns now - o.sample_time() within the same clock domain.
pub fn (o Observation[T]) age_at(now provenance.SampleTime) !time.Duration {
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	age := o.at.age_at(now) or { return map_provenance_err(err, false) }
	return age
}

// is_fresh reports whether o's timestamp is within max_age of now in the same clock domain.
pub fn (o Observation[T]) is_fresh(now provenance.SampleTime, max_age time.Duration) !bool {
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	fresh := o.at.is_fresh_at(now, max_age) or { return map_provenance_err(err, false) }
	return fresh
}

// require_value returns o's value if present and acceptable under usability policy.
pub fn (o Observation[T]) require_value(usability quality.UsabilityPolicy) !T {
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	if usability == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset usability policy')
	}
	if !o.has_val {
		return errors.new_literal(err_missing_value, .not_found, 'observation has no value')
	}
	usable := o.qual.is_usable(usability) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid usability policy')
	}
	if !usable {
		return errors.new_literal(err_unusable_quality, .invalid_input, 'observation quality is not usable under policy')
	}
	return o.val
}

// require_fresh returns o's value only when valid, present, nominal (.valid quality),
// in the same clock domain as now, non-future, and age <= max_age.
pub fn (o Observation[T]) require_fresh(now provenance.SampleTime, max_age time.Duration) !T {
	return o.require_fresh_with_policy(now, ReadPolicy{
		max_age:   max_age
		usability: .valid_only
	})
}

// require_fresh_with_policy returns o's value enforcing policy.usability and policy.max_age at now.
pub fn (o Observation[T]) require_fresh_with_policy(now provenance.SampleTime, policy ReadPolicy) !T {
	policy.validate()!
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	if !now.is_valid() {
		return errors.new_literal(err_invalid_observation, .invalid_input, 'current timestamp must be valid')
	}
	if !o.at.same_domain(now) {
		return errors.new_literal(err_clock_domain_mismatch, .conflict, 'clock domain mismatch')
	}
	if !o.has_val {
		return errors.new_literal(err_missing_value, .not_found, 'observation has no value')
	}
	usable := o.qual.is_usable(policy.usability) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid usability policy')
	}
	if !usable {
		return errors.new_literal(err_unusable_quality, .invalid_input, 'observation quality is not usable under policy')
	}
	_ := o.at.require_fresh_at(now, policy.max_age) or { return map_provenance_err(err, false) }
	return o.val
}

// evaluate_freshness returns a cloned Observation[T] whose quality is downgraded via
// mark_stale(.expired) if age_at(now) > max_age (leaving .unknown/.bad unchanged).
pub fn (o Observation[T]) evaluate_freshness(now provenance.SampleTime, max_age time.Duration) !Observation[T] {
	if !o.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	if i64(max_age) < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'max_age cannot be negative')
	}
	age := o.age_at(now)!
	next_qual := if age > max_age {
		o.qual.mark_stale(.expired) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_observation, .invalid_input, 'failed to mark stale')
		}
	} else {
		o.qual
	}
	return Observation[T]{
		at:      o.at
		u:       o.u
		qual:    next_qual
		has_val: o.has_val
		val:     o.val
		has_unc: o.has_unc
		has_seq: o.has_seq
		seq_num: o.seq_num
		valid:   true
		src:     o.src.clone()
		unc:     if o.has_unc { o.unc.clone() } else { uncertainty.Uncertainty{} }
	}
}

// clone returns an owned copy of o (deep-clones source and uncertainty; copies payload T by value).
// Caller must call destroy() on the returned copy under -gc none.
pub fn (o Observation[T]) clone() Observation[T] {
	if !o.is_valid() {
		return Observation[T]{}
	}
	return Observation[T]{
		at:      o.at
		u:       o.u
		qual:    o.qual
		has_val: o.has_val
		val:     o.val
		has_unc: o.has_unc
		has_seq: o.has_seq
		seq_num: o.seq_num
		valid:   true
		src:     o.src.clone()
		unc:     if o.has_unc { o.unc.clone() } else { uncertainty.Uncertainty{} }
	}
}

// destroy releases owned source and uncertainty storage idempotently under -gc none.
// Does not recursively destroy generic payload T.
pub fn (mut o Observation[T]) destroy() {
	o.src.destroy()
	o.unc.destroy()
	o = Observation[T]{}
}

// convert_observation_f64 converts a scalar Observation[f64] to a dimensionally compatible
// target Unit, preserving linear/affine offset physics for values and attached uncertainty.
pub fn convert_observation_f64(obs Observation[f64], target units.Unit) !Observation[f64] {
	if !obs.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'observation is uninitialized')
	}
	if !target.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'target unit must be valid')
	}
	if !obs.u.dimension().equals(target.dimension()) {
		return errors.new_literal(err_unit_mismatch, .invalid_input, 'target unit dimension mismatch')
	}
	next_val := if obs.has_val {
		convert_scalar_unit(obs.val, obs.u, target)!
	} else {
		0.0
	}
	next_unc := if obs.has_unc {
		convert_uncertainty_f64(obs.unc, obs.u, target)!
	} else {
		uncertainty.Uncertainty{}
	}
	return Observation[f64]{
		at:      obs.at
		u:       target
		qual:    obs.qual
		has_val: obs.has_val
		val:     next_val
		has_unc: obs.has_unc
		has_seq: obs.has_seq
		seq_num: obs.seq_num
		valid:   true
		src:     obs.src.clone()
		unc:     next_unc
	}
}
