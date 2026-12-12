// Typed physical Observation[T] and scalar unit conversion preserving uncertainty physics.
module observations

import math
import time
import base.clock
import base.errors
import kernels.units
import observations.provenance
import observations.quality
import observations.uncertainty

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
	_ = value
	_ = source
	_ = at
	_ = unit
	_ = qual
	_ = math.is_finite(0.0)
	_ = clock.TimeSource.unset
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// new_observation_with_uncertainty constructs a present Observation[T] with mandatory valid unc.
// For scalar payloads (f32, f64, i64, u64, int, bool, units.Quantity), requires unc.dim() == 1
// (rejects higher-dimensional covariance with err_invalid_uncertainty). Clones source and unc.
pub fn new_observation_with_uncertainty[T](value T, source provenance.Source, at provenance.SampleTime, unit units.Unit, qual quality.Quality, unc uncertainty.Uncertainty) !Observation[T] {
	_ = value
	_ = source
	_ = at
	_ = unit
	_ = qual
	_ = unc
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// new_absent_observation constructs an absent Observation[T] (.unknown or .bad quality).
// Never stores or returns a zero sentinel value; rejects qualities with has_value() == true.
pub fn new_absent_observation[T](source provenance.Source, at provenance.SampleTime, unit units.Unit, qual quality.Quality) !Observation[T] {
	_ = source
	_ = at
	_ = unit
	_ = qual
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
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
	_ = o
	_ = seq
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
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
	_ = o
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// age_at returns now - o.sample_time() within the same clock domain.
pub fn (o Observation[T]) age_at(now provenance.SampleTime) !time.Duration {
	_ = o
	_ = now
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// is_fresh reports whether o's timestamp is within max_age of now in the same clock domain.
pub fn (o Observation[T]) is_fresh(now provenance.SampleTime, max_age time.Duration) !bool {
	_ = o
	_ = now
	_ = max_age
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// require_value returns o's value if present and acceptable under usability policy.
pub fn (o Observation[T]) require_value(usability quality.UsabilityPolicy) !T {
	_ = o
	_ = usability
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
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
	_ = o
	_ = now
	_ = policy
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}

// evaluate_freshness returns a cloned Observation[T] whose quality is downgraded via
// mark_stale(.expired) if age_at(now) > max_age (leaving .unknown/.bad unchanged).
pub fn (o Observation[T]) evaluate_freshness(now provenance.SampleTime, max_age time.Duration) !Observation[T] {
	_ = o
	_ = now
	_ = max_age
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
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
	_ = obs
	_ = target
	return errors.new_literal(err_uninitialized, .internal, 'not implemented')
}
