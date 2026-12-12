// Typed Estimate[T] with mandatory model provenance and uncertainty, unit conversion,
// and inverse-variance scalar estimate fusion.
module observations

import time
import base.errors
import kernels.units
import observations.provenance
import observations.quality
import observations.uncertainty

// Estimate[T] pairs an inferred/estimated quantity with mandatory Source, ModelRef,
// SampleTime, physical Unit, Quality, and (when present) mandatory Uncertainty.
// Single-owner heap type; call destroy() idempotently under -gc none.
pub struct Estimate[T] {
	at      provenance.SampleTime
	u       units.Unit
	qual    quality.Quality
	has_val bool
	val     T
	has_unc bool
	valid   bool
mut:
	src provenance.Source
	mdl provenance.ModelRef
	unc uncertainty.Uncertainty
}

// new_estimate constructs a present Estimate[T] requiring valid source, model, at, unit,
// value-bearing quality, and valid Uncertainty (unc.dim() == 1 for scalar T, exact unit
// agreement when T is kernels.units.Quantity). Clones source, model, and unc.
pub fn new_estimate[T](value T, source provenance.Source, model provenance.ModelRef, at provenance.SampleTime, unit units.Unit, qual quality.Quality, unc uncertainty.Uncertainty) !Estimate[T] {
	if !unit.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'estimate unit must be valid')
	}
	if !source.is_valid() || !model.is_valid() || !at.is_valid() || !qual.is_valid()
		|| !qual.has_value() {
		return errors.new_literal(err_invalid_estimate, .invalid_input, 'invalid estimate source, model, timestamp, or quality')
	}
	validate_payload[T](value, unit)!
	validate_scalar_unc[T](unc)!
	return Estimate[T]{
		at:      at
		u:       unit
		qual:    qual
		has_val: true
		val:     value
		has_unc: true
		valid:   true
		src:     source.clone()
		mdl:     model.clone()
		unc:     unc.clone()
	}
}

// new_absent_estimate constructs an absent Estimate[T] (.unknown or .bad quality)
// without requiring a dummy value or synthetic zero uncertainty.
pub fn new_absent_estimate[T](source provenance.Source, model provenance.ModelRef, at provenance.SampleTime, unit units.Unit, qual quality.Quality) !Estimate[T] {
	if !unit.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'estimate unit must be valid')
	}
	if !source.is_valid() || !model.is_valid() || !at.is_valid() || !qual.is_valid()
		|| qual.has_value() {
		return errors.new_literal(err_invalid_estimate, .invalid_input, 'absent estimate requires valid source, model, timestamp, and non-value quality')
	}
	return Estimate[T]{
		at:      at
		u:       unit
		qual:    qual
		has_val: false
		has_unc: false
		valid:   true
		src:     source.clone()
		mdl:     model.clone()
		unc:     uncertainty.Uncertainty{}
	}
}

// is_valid reports whether e satisfies all Estimate invariants: valid provenance, model,
// time, unit, quality, has_val == qual.has_value(), and has_unc == has_val with valid unc.
pub fn (e Estimate[T]) is_valid() bool {
	return e.valid && e.src.is_valid() && e.mdl.is_valid() && e.at.is_valid() && e.u.is_valid()
		&& e.qual.is_valid() && e.has_val == e.qual.has_value() && e.has_unc == e.has_val
		&& (!e.has_unc || e.unc.is_valid())
}

// has_value reports whether e is valid and carries a present estimated value.
pub fn (e Estimate[T]) has_value() bool {
	return e.is_valid() && e.has_val
}

// has_uncertainty reports whether e is valid and carries a valid Uncertainty.
pub fn (e Estimate[T]) has_uncertainty() bool {
	return e.is_valid() && e.has_unc && e.unc.is_valid()
}

// value returns the estimated payload, or none if invalid or absent.
pub fn (e Estimate[T]) value() ?T {
	if !e.has_value() {
		return none
	}
	return e.val
}

// source_view returns a zero-allocation borrowed SourceView valid while e lives.
pub fn (e Estimate[T]) source_view() provenance.SourceView {
	return e.src.view()
}

// model_view returns a zero-allocation borrowed ModelView valid while e lives.
pub fn (e Estimate[T]) model_view() provenance.ModelView {
	return e.mdl.view()
}

// sample_time returns the clock-domain-tagged SampleTime of e.
pub fn (e Estimate[T]) sample_time() provenance.SampleTime {
	return e.at
}

// unit returns the physical Unit of e.
pub fn (e Estimate[T]) unit() units.Unit {
	return e.u
}

// quality returns the Quality of e.
pub fn (e Estimate[T]) quality() quality.Quality {
	return e.qual
}

// uncertainty_kind returns the UncertaintyKind of e, or none if absent.
pub fn (e Estimate[T]) uncertainty_kind() ?uncertainty.UncertaintyKind {
	if !e.has_uncertainty() {
		return none
	}
	return e.unc.kind()
}

// uncertainty_copy returns an independent owned clone of e's Uncertainty (caller calls destroy()).
pub fn (e Estimate[T]) uncertainty_copy() !uncertainty.Uncertainty {
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'estimate is uninitialized')
	}
	if !e.has_unc || !e.unc.is_valid() {
		return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'estimate has no uncertainty')
	}
	return e.unc.clone()
}

// age_at returns now - e.sample_time() within the same clock domain.
pub fn (e Estimate[T]) age_at(now provenance.SampleTime) !time.Duration {
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'estimate is uninitialized')
	}
	age := e.at.age_at(now) or { return map_provenance_err(err, true) }
	return age
}

// is_fresh reports whether e's timestamp is within max_age of now in the same clock domain.
pub fn (e Estimate[T]) is_fresh(now provenance.SampleTime, max_age time.Duration) !bool {
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'estimate is uninitialized')
	}
	fresh := e.at.is_fresh_at(now, max_age) or { return map_provenance_err(err, true) }
	return fresh
}

// require_value returns e's value if present and acceptable under usability policy.
pub fn (e Estimate[T]) require_value(usability quality.UsabilityPolicy) !T {
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'estimate is uninitialized')
	}
	if usability == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset usability policy')
	}
	if !e.has_val {
		return errors.new_literal(err_missing_value, .not_found, 'estimate has no value')
	}
	usable := e.qual.is_usable(usability) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid usability policy')
	}
	if !usable {
		return errors.new_literal(err_unusable_quality, .invalid_input, 'estimate quality is not usable under policy')
	}
	return e.val
}

// require_fresh returns e's value only when valid, present, nominal (.valid quality),
// in the same clock domain as now, non-future, and age <= max_age.
pub fn (e Estimate[T]) require_fresh(now provenance.SampleTime, max_age time.Duration) !T {
	return e.require_fresh_with_policy(now, ReadPolicy{
		max_age:   max_age
		usability: .valid_only
	})
}

// require_fresh_with_policy returns e's value enforcing policy.usability and policy.max_age at now.
pub fn (e Estimate[T]) require_fresh_with_policy(now provenance.SampleTime, policy ReadPolicy) !T {
	policy.validate()!
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'estimate is uninitialized')
	}
	if !now.is_valid() {
		return errors.new_literal(err_invalid_estimate, .invalid_input, 'current timestamp must be valid')
	}
	if !e.at.same_domain(now) {
		return errors.new_literal(err_clock_domain_mismatch, .conflict, 'clock domain mismatch')
	}
	if !e.has_val {
		return errors.new_literal(err_missing_value, .not_found, 'estimate has no value')
	}
	usable := e.qual.is_usable(policy.usability) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid usability policy')
	}
	if !usable {
		return errors.new_literal(err_unusable_quality, .invalid_input, 'estimate quality is not usable under policy')
	}
	_ := e.at.require_fresh_at(now, policy.max_age) or { return map_provenance_err(err, true) }
	return e.val
}

// evaluate_freshness returns a cloned Estimate[T] whose quality is downgraded via
// mark_stale(.expired) if age_at(now) > max_age (leaving .unknown/.bad unchanged).
pub fn (e Estimate[T]) evaluate_freshness(now provenance.SampleTime, max_age time.Duration) !Estimate[T] {
	if !e.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'estimate is uninitialized')
	}
	if i64(max_age) < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'max_age cannot be negative')
	}
	age := e.age_at(now)!
	next_qual := if age > max_age {
		e.qual.mark_stale(.expired) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_estimate, .invalid_input, 'failed to mark stale')
		}
	} else {
		e.qual
	}
	return Estimate[T]{
		at:      e.at
		u:       e.u
		qual:    next_qual
		has_val: e.has_val
		val:     e.val
		has_unc: e.has_unc
		valid:   true
		src:     e.src.clone()
		mdl:     e.mdl.clone()
		unc:     if e.has_unc { e.unc.clone() } else { uncertainty.Uncertainty{} }
	}
}

// clone returns an owned copy of e (deep-clones source, model, and uncertainty; copies payload T by value).
// Caller must call destroy() on the returned copy under -gc none.
pub fn (e Estimate[T]) clone() Estimate[T] {
	if !e.is_valid() {
		return Estimate[T]{}
	}
	return Estimate[T]{
		at:      e.at
		u:       e.u
		qual:    e.qual
		has_val: e.has_val
		val:     e.val
		has_unc: e.has_unc
		valid:   true
		src:     e.src.clone()
		mdl:     e.mdl.clone()
		unc:     if e.has_unc { e.unc.clone() } else { uncertainty.Uncertainty{} }
	}
}

// destroy releases owned source, model, and uncertainty storage idempotently under -gc none.
pub fn (mut e Estimate[T]) destroy() {
	e.src.destroy()
	e.mdl.destroy()
	e.unc.destroy()
	e = Estimate[T]{}
}

// convert_estimate_f64 converts a scalar Estimate[f64] to a dimensionally compatible
// target Unit, preserving model provenance and linear/affine uncertainty physics.
pub fn convert_estimate_f64(est Estimate[f64], target units.Unit) !Estimate[f64] {
	if !est.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'estimate is uninitialized')
	}
	if !target.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'target unit must be valid')
	}
	if !est.u.dimension().equals(target.dimension()) {
		return errors.new_literal(err_unit_mismatch, .invalid_input, 'target unit dimension mismatch')
	}
	next_val := if est.has_val {
		convert_scalar_unit(est.val, est.u, target)!
	} else {
		0.0
	}
	next_unc := if est.has_unc {
		convert_uncertainty_f64(est.unc, est.u, target)!
	} else {
		uncertainty.Uncertainty{}
	}
	return Estimate[f64]{
		at:      est.at
		u:       target
		qual:    est.qual
		has_val: est.has_val
		val:     next_val
		has_unc: est.has_unc
		valid:   true
		src:     est.src.clone()
		mdl:     est.mdl.clone()
		unc:     next_unc
	}
}

// fuse_scalar_estimates combines two independent fresh scalar Estimate[f64] readings
// via inverse-variance Gaussian fusion, automatic compatible unit conversion into a.unit(),
// and semilattice quality join.
// Freshness monotonicity: the returned Estimate's SampleTime is the oldest contributing
// input timestamp min(a.sample_time(), b.sample_time()), never rejuvenating stale data.
pub fn fuse_scalar_estimates(a Estimate[f64], b Estimate[f64], fused_source provenance.Source, fused_model provenance.ModelRef, now provenance.SampleTime, policy ReadPolicy) !Estimate[f64] {
	policy.validate()!
	if !a.is_valid() || !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'estimate is uninitialized')
	}
	if !fused_source.is_valid() || !fused_model.is_valid() || !now.is_valid() {
		return errors.new_literal(err_invalid_estimate, .invalid_input, 'invalid fusion source, model, or timestamp')
	}
	val_a := a.require_fresh_with_policy(now, policy)!
	_ := b.require_fresh_with_policy(now, policy)!
	if !a.u.dimension().equals(b.u.dimension()) {
		return errors.new_literal(err_unit_mismatch, .invalid_input, 'incompatible estimate unit dimensions for fusion')
	}
	mut b_conv := convert_estimate_f64(b, a.u)!
	defer {
		b_conv.destroy()
	}
	val_b := b_conv.value() or {
		return errors.new_literal(err_missing_value, .not_found, 'estimate has no value')
	}
	std_a := a.unc.std_dev() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'scalar fusion requires scalar std_dev or 1x1 covariance')
	}
	std_b := b_conv.unc.std_dev() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'scalar fusion requires scalar std_dev or 1x1 covariance')
	}
	fused_val, fused_std := uncertainty.fuse_scalar_gaussian(val_a, std_a, val_b, std_b) or {
		c := errors.code_of(err)
		errors.destroy_error(err)
		if c == uncertainty.err_overflow {
			return errors.new_literal(err_overflow, .invalid_input, 'gaussian fusion overflow')
		}
		if c == uncertainty.err_nan_or_inf {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite gaussian fusion result')
		}
		return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'invalid uncertainty for scalar gaussian fusion')
	}
	fused_qual := quality.combine(a.qual, b.qual) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_estimate, .invalid_input, 'failed to combine estimate qualities')
	}
	cmp := a.at.compare_in_domain(b.at) or { return map_provenance_err(err, true) }
	oldest_at := if cmp <= 0 { a.at } else { b.at }
	mut fused_unc := uncertainty.from_std_dev(fused_std) or { return map_unc_err(err) }
	defer {
		fused_unc.destroy()
	}
	return new_estimate[f64](fused_val, fused_source, fused_model, oldest_at, a.u, fused_qual,
		fused_unc)
}
