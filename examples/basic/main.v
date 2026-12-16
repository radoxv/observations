module main

import time
import base.clock
import base.errors
import kernels.units
import observations
import observations.provenance
import observations.quality
import observations.series
import observations.uncertainty

fn push_sample(mut win series.Window[f64], src provenance.Source, ts provenance.SampleTime, value f64, seq u64) ! {
	mut base_obs := observations.new_observation[f64](value, src, ts, units.unit_celsius(),
		quality.valid())!
	defer { base_obs.destroy() }
	mut obs := base_obs.with_sequence(seq)!
	defer { obs.destroy() }
	win.push(obs)!
}

fn run() ! {
	wall0 := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	mut mc := clock.new_manual_clock(wall0, 1_000_000_000)!
	defer { mc.destroy() }

	mut src_a := provenance.new_source_with_config(provenance.SourceConfig{
		id:      'plant/boiler-1/temp-a'
		frame:   'boiler_core'
		channel: '/sensors/temp_a'
	})!
	defer { src_a.destroy() }

	mut win := series.new_window[f64](series.WindowConfig{
		capacity:      8
		overflow:      .overwrite_oldest
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!
	defer { win.destroy() }

	readings := [24.8, 25.0, 25.2]!
	for i, r in readings {
		ts := provenance.from_instant(mc.monotonic_now()!)!
		push_sample(mut win, src_a, ts, r, u64(i))!
		mc.advance(20 * time.millisecond)!
	}

	now := provenance.from_instant(mc.monotonic_now()!)!
	mut absent := observations.new_absent_observation[f64](src_a, now, units.unit_celsius(),
		quality.unknown(.no_data)!)!
	defer { absent.destroy() }
	win.push(absent)!

	read_pol := observations.ReadPolicy{
		max_age:   200 * time.millisecond
		usability: .valid_only
	}
	summary := series.summarize_f64(&win, now, read_pol)!
	assert summary.total_count == 4
	assert summary.usable_count == 3
	assert summary.absent_count == 1

	mut mdl_stats := provenance.new_model('rolling_temp', '1.0.0', .sample_statistics)!
	defer { mdl_stats.destroy() }
	mut est_a := series.estimate_mean_f64(&win, src_a, mdl_stats, now, series.ReductionConfig{
		read:             read_pol
		min_samples:      2
		uncertainty_mode: .standard_error
	})!
	defer { est_a.destroy() }

	mut src_b := provenance.new_source('plant/boiler-1/temp-b')!
	defer { src_b.destroy() }
	mut mdl_b := provenance.new_model('rtd_probe', '2.1.0', .direct_measurement)!
	defer { mdl_b.destroy() }
	mut unc_b := uncertainty.from_std_dev(0.20)!
	defer { unc_b.destroy() }
	mut est_b := observations.new_estimate[f64](298.35, src_b, mdl_b, now, units.unit_kelvin(),
		quality.valid(), unc_b)!
	defer { est_b.destroy() }

	mut fused_src := provenance.new_source('plant/boiler-1/temp-fused')!
	defer { fused_src.destroy() }
	mut fused_mdl := provenance.new_model('temp_fusion', '1.0.0', .weighted_fusion)!
	defer { fused_mdl.destroy() }
	mut fused := observations.fuse_scalar_estimates(est_a, est_b, fused_src, fused_mdl, now,
		read_pol)!
	defer { fused.destroy() }

	val := fused.require_fresh(now, 200 * time.millisecond)!
	assert val > 24.9 && val < 25.3

	mut sm := series.new_sliding_median(series.SlidingMedianConfig{
		window_size: 3
	})!
	defer { sm.destroy() }
	mut se := series.new_sliding_extrema(series.SlidingExtremaConfig{
		window_size: 3
	})!
	defer { se.destroy() }
	for r in readings {
		sm.push(r)!
		se.push(r)!
	}
	assert sm.median()! == 25.0
	ext := se.extrema()!
	assert ext.min == 24.8 && ext.max == 25.2

	// Deterministic block-compensated batch scalar fusion
	mut est_batch := [est_a, est_b]
	defer { unsafe { est_batch.free() } }
	mut fused_batch := observations.fuse_scalar_estimates_batch(est_batch, fused_src,
		fused_mdl, now, read_pol)!
	defer { fused_batch.destroy() }
	batch_val := fused_batch.require_fresh(now, 200 * time.millisecond)!
	assert batch_val > 24.9 && batch_val < 25.3

	// Persistent O(d^2) rank-1 Cholesky update & downdate
	mut cov := uncertainty.new_isotropic_covariance(2, 4.0)!
	defer { cov.destroy() }
	mut chol := uncertainty.cholesky_from_covariance(cov)!
	defer { chol.destroy() }
	rv := [1.0, 0.5]
	defer { unsafe { rv.free() } }
	mut chol_up := uncertainty.cholesky_rank1_update(chol, 1.0, rv)!
	defer { chol_up.destroy() }
	mut chol_rt := uncertainty.cholesky_rank1_downdate(chol_up, 1.0, rv)!
	defer { chol_rt.destroy() }
	assert chol_rt.dim() == 2
	println('ok')
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('observations basic example failed')
		exit(1)
	}
}
