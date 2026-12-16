// Deterministic block-compensated batch inverse-variance fusion for independent
// scalar Estimate[f64] readings, enforcing unit conversion before weighting,
// ReadPolicy freshness/usability checks, semilattice quality join, oldest-timestamp
// freshness monotonicity, and bit-exact invariance across arbitrary worker partitions.
module observations

import math
import base.errors
import kernels.units
import observations.provenance
import observations.quality
import observations.uncertainty

// ScalarEstimateFusionPart holds an independently reduced contiguous partition
// [start_index .. end_index) of scalar Estimate[f64] readings already converted
// into target_unit, ready for deterministic bit-exact canonical finalization across
// any number of workers or chunk splits.
// Single-owner heap container; call destroy() idempotently under -gc none.
pub struct ScalarEstimateFusionPart {
	target_u  units.Unit
	qual      quality.Quality
	oldest_at provenance.SampleTime
	eval_now  provenance.SampleTime
	policy    ReadPolicy
	valid     bool
mut:
	num_part uncertainty.ScalarFusionPart
}

// is_valid reports whether p holds a validly constructed ScalarEstimateFusionPart.
pub fn (p ScalarEstimateFusionPart) is_valid() bool {
	return p.valid && p.num_part.is_valid() && p.target_u.is_valid() && p.qual.is_valid()
		&& p.oldest_at.is_valid() && p.eval_now.is_valid() && i64(p.policy.max_age) >= 0
		&& p.policy.usability != .unset
}

// len returns the number of estimates reduced in p (0 if invalid).
pub fn (p ScalarEstimateFusionPart) len() int {
	if !p.is_valid() {
		return 0
	}
	return p.num_part.len()
}

// start_index returns the inclusive global start index of p (-1 if invalid).
pub fn (p ScalarEstimateFusionPart) start_index() int {
	if !p.is_valid() {
		return -1
	}
	return p.num_part.start_index()
}

// end_index returns the exclusive global end index of p (-1 if invalid).
pub fn (p ScalarEstimateFusionPart) end_index() int {
	if !p.is_valid() {
		return -1
	}
	return p.num_part.end_index()
}

// unit returns the common physical target Unit of p.
pub fn (p ScalarEstimateFusionPart) unit() units.Unit {
	return p.target_u
}

// quality returns the semilattice-combined Quality of all estimates in p.
pub fn (p ScalarEstimateFusionPart) quality() quality.Quality {
	return p.qual
}

// oldest_sample_time returns the oldest contributing SampleTime in p.
pub fn (p ScalarEstimateFusionPart) oldest_sample_time() provenance.SampleTime {
	return p.oldest_at
}

// clone returns an independent owned copy of p (caller must destroy() under -gc none).
pub fn (p ScalarEstimateFusionPart) clone() ScalarEstimateFusionPart {
	if !p.is_valid() {
		return ScalarEstimateFusionPart{}
	}
	return ScalarEstimateFusionPart{
		target_u:  p.target_u
		qual:      p.qual
		oldest_at: p.oldest_at
		eval_now:  p.eval_now
		policy:    p.policy
		valid:     true
		num_part:  p.num_part.clone()
	}
}

// destroy releases owned partition storage idempotently under -gc none.
pub fn (mut p ScalarEstimateFusionPart) destroy() {
	p.num_part.destroy()
	p = ScalarEstimateFusionPart{}
}

fn convert_estimate_std_to_unit(est Estimate[f64], target units.Unit) !f64 {
	std_raw := est.unc.std_dev() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'scalar fusion requires scalar std_dev or 1x1 covariance')
	}
	if !math.is_finite(std_raw) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite estimate standard deviation')
	}
	if std_raw <= 0.0 {
		return errors.new_literal(err_invalid_uncertainty, .invalid_input, 'scalar fusion requires strictly positive standard deviation')
	}
	if est.u.scale() == target.scale() {
		return std_raw
	}
	src_scale := math.abs(est.u.scale())
	dst_scale := math.abs(target.scale())
	ratio := src_scale / dst_scale
	mut scaled := 0.0
	// Avoid overflow, underflow, or subnormal precision loss on extreme unit scale ratios.
	if math.is_finite(ratio) && ratio >= 1e-290 && ratio <= 1e290 {
		cand := std_raw * ratio
		if math.is_finite(cand) && cand >= 1e-290 {
			scaled = cand
		} else {
			mv, ev := math.frexp(std_raw)
			ms, es := math.frexp(src_scale)
			mt, et := math.frexp(dst_scale)
			scaled = math.ldexp((mv * ms) / mt, ev + es - et)
		}
	} else {
		mv, ev := math.frexp(std_raw)
		ms, es := math.frexp(src_scale)
		mt, et := math.frexp(dst_scale)
		scaled = math.ldexp((mv * ms) / mt, ev + es - et)
	}
	if !math.is_finite(scaled) {
		return errors.new_literal(err_overflow, .invalid_input, 'converted estimate standard deviation overflow')
	}
	if scaled <= 0.0 {
		return errors.new_literal(err_overflow, .invalid_input, 'converted standard deviation underflowed to zero')
	}
	return scaled
}

fn map_batch_fusion_err(err IError) IError {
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

// reduce_scalar_estimates_partition validates, unit-converts into target_unit, and
// reduces a contiguous partition of independent fresh scalar Estimate[f64] readings
// at global indices [start_index .. start_index + estimates.len).
// Caller owns the returned ScalarEstimateFusionPart and must call destroy() under -gc none.
pub fn reduce_scalar_estimates_partition(estimates []Estimate[f64], start_index int, target_unit units.Unit, now provenance.SampleTime, policy ReadPolicy) !ScalarEstimateFusionPart {
	policy.validate()!
	if !target_unit.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'target unit must be valid')
	}
	if !now.is_valid() {
		return errors.new_literal(err_invalid_estimate, .invalid_input, 'current timestamp must be valid')
	}
	if start_index < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'partition start_index must be non-negative')
	}
	if estimates.len == 0 {
		return errors.new_literal(err_invalid_estimate, .invalid_input, 'estimate batch partition must not be empty')
	}
	if start_index > max_int - estimates.len {
		return errors.new_literal(err_overflow, .invalid_input, 'partition index range overflow')
	}
	n := estimates.len
	mut means := []f64{len: n, cap: n}
	defer {
		unsafe { means.free() }
	}
	mut stds := []f64{len: n, cap: n}
	defer {
		unsafe { stds.free() }
	}
	mut fused_qual := quality.valid()
	mut oldest_at := provenance.SampleTime{}
	for i := 0; i < n; i++ {
		est := estimates[i]
		if !est.is_valid() {
			return errors.new_literal(err_uninitialized, .invalid_input, 'estimate is uninitialized')
		}
		raw_val := est.require_fresh_with_policy(now, policy)!
		if !est.u.dimension().equals(target_unit.dimension()) {
			return errors.new_literal(err_unit_mismatch, .invalid_input, 'incompatible estimate unit dimensions for fusion')
		}
		conv_val := convert_scalar_unit(raw_val, est.u, target_unit)!
		conv_std := convert_estimate_std_to_unit(est, target_unit)!
		means[i] = conv_val
		stds[i] = conv_std
		if i == 0 {
			fused_qual = est.qual
			oldest_at = est.at
		} else {
			fused_qual = quality.combine(fused_qual, est.qual) or {
				errors.destroy_error(err)
				return errors.new_literal(err_invalid_estimate, .invalid_input, 'failed to combine estimate qualities')
			}
			cmp := est.at.compare_in_domain(oldest_at) or { return map_provenance_err(err, true) }
			if cmp < 0 {
				oldest_at = est.at
			}
		}
	}
	num_part := uncertainty.reduce_scalar_gaussian_partition(means, stds, start_index) or {
		return map_batch_fusion_err(err)
	}
	return ScalarEstimateFusionPart{
		target_u:  target_unit
		qual:      fused_qual
		oldest_at: oldest_at
		eval_now:  now
		policy:    policy
		valid:     true
		num_part:  num_part
	}
}

// finalize_scalar_estimate_partitions merges contiguous, non-overlapping partitions
// covering [0 .. N) in ascending index order into a single Estimate[f64].
// Enforces identical target_unit, clock domain, evaluation timestamp now, and ReadPolicy
// across all partitions so output is unconditionally bit-for-bit identical to
// fuse_scalar_estimates_batch regardless of worker count or chunk boundaries.
pub fn finalize_scalar_estimate_partitions(parts []ScalarEstimateFusionPart, fused_source provenance.Source, fused_model provenance.ModelRef) !Estimate[f64] {
	if !fused_source.is_valid() || !fused_model.is_valid() {
		return errors.new_literal(err_invalid_estimate, .invalid_input, 'invalid fusion source or model')
	}
	if parts.len == 0 {
		return errors.new_literal(err_invalid_estimate, .invalid_input, 'at least one fusion partition is required')
	}
	if !parts[0].is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'fusion partition is uninitialized')
	}
	target_u := parts[0].target_u
	eval_now := parts[0].eval_now
	pol0 := parts[0].policy
	mut fused_qual := parts[0].qual
	mut oldest_at := parts[0].oldest_at
	mut expected_start := 0
	mut num_parts := []uncertainty.ScalarFusionPart{len: parts.len, cap: parts.len}
	defer {
		unsafe { num_parts.free() }
	}
	for i := 0; i < parts.len; i++ {
		p := parts[i]
		if !p.is_valid() {
			return errors.new_literal(err_uninitialized, .invalid_input, 'fusion partition is uninitialized')
		}
		if p.start_index() != expected_start {
			return errors.new_literal(err_invalid_estimate, .invalid_input, 'fusion partitions must be contiguous and start at index 0')
		}
		if !p.target_u.dimension().equals(target_u.dimension())
			|| p.target_u.scale() != target_u.scale() || p.target_u.offset() != target_u.offset() {
			return errors.new_literal(err_unit_mismatch, .invalid_input, 'fusion partition target units must match exactly')
		}
		if i > 0 {
			if p.policy.max_age != pol0.max_age || p.policy.usability != pol0.usability {
				return errors.new_literal(err_invalid_policy, .invalid_input, 'fusion partition read policies must match')
			}
			if !p.eval_now.same_domain(eval_now) || !p.oldest_at.same_domain(oldest_at) {
				return errors.new_literal(err_clock_domain_mismatch, .conflict, 'fusion partition clock domain mismatch')
			}
			now_cmp := p.eval_now.compare_in_domain(eval_now) or {
				return map_provenance_err(err, true)
			}
			if now_cmp != 0 {
				return errors.new_literal(err_invalid_estimate, .invalid_input, 'fusion partition evaluation timestamps must match')
			}
			fused_qual = quality.combine(fused_qual, p.qual) or {
				errors.destroy_error(err)
				return errors.new_literal(err_invalid_estimate, .invalid_input, 'failed to combine partition qualities')
			}
			cmp := p.oldest_at.compare_in_domain(oldest_at) or {
				return map_provenance_err(err, true)
			}
			if cmp < 0 {
				oldest_at = p.oldest_at
			}
		}
		expected_start = p.end_index()
		// Shallow borrow of num_part for read-only merge; num_parts.free() frees only slice header.
		num_parts[i] = p.num_part
	}
	fused_val, fused_std := uncertainty.finalize_scalar_gaussian_partitions(num_parts) or {
		return map_batch_fusion_err(err)
	}
	mut fused_unc := uncertainty.from_std_dev(fused_std) or { return map_unc_err(err) }
	defer {
		fused_unc.destroy()
	}
	return new_estimate[f64](fused_val, fused_source, fused_model, oldest_at, target_u,
		fused_qual, fused_unc)
}

// fuse_scalar_estimates_batch combines N >= 1 independent fresh scalar Estimate[f64]
// readings via deterministic block-compensated inverse-variance Gaussian fusion
// (converting all compatible inputs into estimates[0].unit() before weighting),
// semilattice quality join, and oldest-timestamp freshness monotonicity.
// Output value and standard deviation are bit-for-bit invariant to worker partitioning
// via reduce_scalar_estimates_partition + finalize_scalar_estimate_partitions.
pub fn fuse_scalar_estimates_batch(estimates []Estimate[f64], fused_source provenance.Source, fused_model provenance.ModelRef, now provenance.SampleTime, policy ReadPolicy) !Estimate[f64] {
	policy.validate()!
	if !fused_source.is_valid() || !fused_model.is_valid() || !now.is_valid() {
		return errors.new_literal(err_invalid_estimate, .invalid_input, 'invalid fusion source, model, or timestamp')
	}
	if estimates.len == 0 {
		return errors.new_literal(err_invalid_estimate, .invalid_input, 'estimate batch must not be empty')
	}
	if !estimates[0].is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'estimate is uninitialized')
	}
	target_u := estimates[0].unit()
	mut part := reduce_scalar_estimates_partition(estimates, 0, target_u, now, policy)!
	defer {
		part.destroy()
	}
	mut parts := []ScalarEstimateFusionPart{len: 1, cap: 1}
	defer {
		unsafe { parts.free() }
	}
	parts[0] = part
	return finalize_scalar_estimate_partitions(parts, fused_source, fused_model)
}
