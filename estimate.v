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
	_ = value
	_ = source
	_ = model
	_ = at
	_ = unit
	_ = qual
	_ = unc
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// new_absent_estimate constructs an absent Estimate[T] (.unknown or .bad quality)
// without requiring a dummy value or synthetic zero uncertainty.
pub fn new_absent_estimate[T](source provenance.Source, model provenance.ModelRef, at provenance.SampleTime, unit units.Unit, qual quality.Quality) !Estimate[T] {
	_ = source
	_ = model
	_ = at
	_ = unit
	_ = qual
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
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
	_ = e
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// age_at returns now - e.sample_time() within the same clock domain.
pub fn (e Estimate[T]) age_at(now provenance.SampleTime) !time.Duration {
	_ = e
	_ = now
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// is_fresh reports whether e's timestamp is within max_age of now in the same clock domain.
pub fn (e Estimate[T]) is_fresh(now provenance.SampleTime, max_age time.Duration) !bool {
	_ = e
	_ = now
	_ = max_age
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// require_value returns e's value if present and acceptable under usability policy.
pub fn (e Estimate[T]) require_value(usability quality.UsabilityPolicy) !T {
	_ = e
	_ = usability
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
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
	_ = e
	_ = now
	_ = policy
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// evaluate_freshness returns a cloned Estimate[T] whose quality is downgraded via
// mark_stale(.expired) if age_at(now) > max_age (leaving .unknown/.bad unchanged).
pub fn (e Estimate[T]) evaluate_freshness(now provenance.SampleTime, max_age time.Duration) !Estimate[T] {
	_ = e
	_ = now
	_ = max_age
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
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
	_ = est
	_ = target
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// fuse_scalar_estimates combines two independent fresh scalar Estimate[f64] readings
// via inverse-variance Gaussian fusion, automatic compatible unit conversion into a.unit(),
// and semilattice quality join.
// Freshness monotonicity: the returned Estimate's SampleTime is the oldest contributing
// input timestamp min(a.sample_time(), b.sample_time()), never rejuvenating stale data.
pub fn fuse_scalar_estimates(a Estimate[f64], b Estimate[f64], fused_source provenance.Source, fused_model provenance.ModelRef, now provenance.SampleTime, policy ReadPolicy) !Estimate[f64] {
	_ = a
	_ = b
	_ = fused_source
	_ = fused_model
	_ = now
	_ = policy
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}
