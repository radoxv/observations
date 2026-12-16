module main

import math
import time
import base.clock
import base.errors
import drift_v
import kernels.units
import observations
import observations.provenance
import observations.quality
import observations.series
import x.json2

fn run_series_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := 0
	mut int_sec := 0
	mut float_out := 0.0
	mut float_sec := 0.0
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''

	ts := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	mut mc := clock.new_manual_clock(ts, 1_000_000_000)!
	defer {
		mc.destroy()
	}
	mut src := provenance.new_source('sensor/series-1')!
	defer {
		src.destroy()
	}
	t0 := provenance.from_instant(mc.monotonic_now()!)!

	match op {
		'window_reject_overflow' {
			mut win := series.new_window[f64](series.WindowConfig{
				capacity:      2
				overflow:      .reject
				order:         .non_decreasing
				expected_unit: units.unit_celsius()
			})!
			defer {
				win.destroy()
			}
			mut o1 := observations.new_observation[f64](10.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				o1.destroy()
			}
			mut o2 := observations.new_observation[f64](20.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				o2.destroy()
			}
			mut o3 := observations.new_observation[f64](30.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				o3.destroy()
			}
			win.push(o1)!
			win.push(o2)!
			if _ := win.push(o3) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = win.len()
			v0 := win.value_at(0) or { -1.0 }
			v1 := win.value_at(1) or { -1.0 }
			text_out = 'fifo=[${int(v0)},${int(v1)}]'
		}
		'window_overwrite_oldest' {
			mut win := series.new_window[f64](series.WindowConfig{
				capacity:      2
				overflow:      .overwrite_oldest
				order:         .non_decreasing
				expected_unit: units.unit_celsius()
			})!
			defer {
				win.destroy()
			}
			mut o1 := observations.new_observation[f64](10.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				o1.destroy()
			}
			mut o2 := observations.new_observation[f64](20.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				o2.destroy()
			}
			mut o3 := observations.new_observation[f64](30.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				o3.destroy()
			}
			win.push(o1)!
			win.push(o2)!
			win.push(o3)!
			int_out = win.len()
			int_sec = int(win.evicted_count())
			float_out = win.value_at(0) or { -1.0 }
			win.clear()
			bool_out = win.len() == 0 && win.evicted_count() == 1
		}
		'window_non_monotonic_rejected' {
			mut win := series.new_window[f64](series.WindowConfig{
				capacity:      4
				overflow:      .reject
				order:         .strictly_increasing
				expected_unit: units.unit_celsius()
			})!
			defer {
				win.destroy()
			}
			mc.advance(20 * time.millisecond)!
			t20 := provenance.from_instant(mc.monotonic_now()!)!
			mut o1 := observations.new_observation[f64](10.0, src, t20, units.unit_celsius(),
				quality.valid())!
			defer {
				o1.destroy()
			}
			mut o2 := observations.new_observation[f64](20.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				o2.destroy()
			}
			win.push(o1)!
			if _ := win.push(o2) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = win.len()
		}
		'window_unit_mismatch' {
			mut win := series.new_window[f64](series.WindowConfig{
				capacity:      4
				overflow:      .reject
				order:         .non_decreasing
				expected_unit: units.unit_celsius()
			})!
			defer {
				win.destroy()
			}
			mut o1 := observations.new_observation[f64](273.15, src, t0, units.unit_kelvin(),
				quality.valid())!
			defer {
				o1.destroy()
			}
			if _ := win.push(o1) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'window_domain_mismatch' {
			mut mc2 := clock.new_manual_clock(ts, 1_000_000_000)!
			defer {
				mc2.destroy()
			}
			t_other := provenance.from_instant(mc2.monotonic_now()!)!
			mut win := series.new_window[f64](series.WindowConfig{
				capacity:      4
				overflow:      .reject
				order:         .non_decreasing
				expected_unit: units.unit_celsius()
			})!
			defer {
				win.destroy()
			}
			mut o1 := observations.new_observation[f64](10.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				o1.destroy()
			}
			mut o2 := observations.new_observation[f64](20.0, src, t_other, units.unit_celsius(),
				quality.valid())!
			defer {
				o2.destroy()
			}
			win.push(o1)!
			if _ := win.push(o2) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'window_prune_stale' {
			mut win := series.new_window[f64](series.WindowConfig{
				capacity:      4
				overflow:      .reject
				order:         .non_decreasing
				expected_unit: units.unit_celsius()
			})!
			defer {
				win.destroy()
			}
			mc.advance(10 * time.millisecond)!
			t10 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(70 * time.millisecond)!
			t80 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(20 * time.millisecond)!
			t100 := provenance.from_instant(mc.monotonic_now()!)!

			mut o1 := observations.new_observation[f64](10.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				o1.destroy()
			}
			mut o2 := observations.new_observation[f64](20.0, src, t10, units.unit_celsius(),
				quality.valid())!
			defer {
				o2.destroy()
			}
			mut o3 := observations.new_observation[f64](30.0, src, t80, units.unit_celsius(),
				quality.valid())!
			defer {
				o3.destroy()
			}
			win.push(o1)!
			win.push(o2)!
			win.push(o3)!
			int_out = win.prune_older_than(t100, 50 * time.millisecond)!
			int_sec = win.len()
		}
		'window_prune_future' {
			mut win := series.new_window[f64](series.WindowConfig{
				capacity:      4
				overflow:      .reject
				order:         .non_decreasing
				expected_unit: units.unit_celsius()
			})!
			defer {
				win.destroy()
			}
			mc.advance(10 * time.millisecond)!
			t10 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(20 * time.millisecond)!
			t30 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(20 * time.millisecond)!
			t50 := provenance.from_instant(mc.monotonic_now()!)!

			mut o1 := observations.new_observation[f64](10.0, src, t10, units.unit_celsius(),
				quality.valid())!
			defer {
				o1.destroy()
			}
			mut o2 := observations.new_observation[f64](20.0, src, t50, units.unit_celsius(),
				quality.valid())!
			defer {
				o2.destroy()
			}
			win.push(o1)!
			win.push(o2)!
			if _ := win.prune_older_than(t30, 5 * time.millisecond) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = win.len()
			v0 := win.value_at(0) or { -1.0 }
			v1 := win.value_at(1) or { -1.0 }
			assert win.len() == 2 && int(v0) == 10 && int(v1) == 20
			text_out = 'fifo=[${int(v0)},${int(v1)}]'
		}
		'summarize_conservation' {
			mut win := series.new_window[f64](series.WindowConfig{
				capacity:      8
				overflow:      .reject
				order:         .unordered
				expected_unit: units.unit_celsius()
			})!
			defer {
				win.destroy()
			}
			mc.advance(10 * time.millisecond)!
			t10 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(70 * time.millisecond)!
			t80 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(10 * time.millisecond)!
			t90 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(5 * time.millisecond)!
			t95 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(5 * time.millisecond)!
			t100 := provenance.from_instant(mc.monotonic_now()!)!

			mut s1 := observations.new_absent_observation[f64](src, t0, units.unit_celsius(),
				quality.unknown(.no_data)!)!
			defer {
				s1.destroy()
			}
			mut s2 := observations.new_absent_observation[f64](src, t90, units.unit_celsius(),
				quality.bad(.sensor_fault)!)!
			defer {
				s2.destroy()
			}
			mut s3 := observations.new_observation[f64](1.0, src, t10, units.unit_celsius(),
				quality.valid())!
			defer {
				s3.destroy()
			}
			mut s4 := observations.new_observation[f64](2.0, src, t90, units.unit_celsius(),
				quality.stale(.substituted)!)!
			defer {
				s4.destroy()
			}
			mut s5 := observations.new_observation[f64](3.0, src, t80, units.unit_celsius(),
				quality.valid())!
			defer {
				s5.destroy()
			}
			mut s6 := observations.new_observation[f64](4.0, src, t95, units.unit_celsius(),
				quality.valid())!
			defer {
				s6.destroy()
			}
			win.push(s1)!
			win.push(s2)!
			win.push(s3)!
			win.push(s4)!
			win.push(s5)!
			win.push(s6)!

			pol := observations.ReadPolicy{
				max_age:   50 * time.millisecond
				usability: .valid_only
			}
			sum := series.summarize_f64(&win, t100, pol)!
			text_out = 'total=${sum.total_count}|usable=${sum.usable_count}|absent=${sum.absent_count}|stale=${sum.stale_count}|rej=${sum.rejected_quality_count}'
		}
		'estimate_mean_stats' {
			mut mdl := provenance.new_model('mean', '1.0', .sample_statistics)!
			defer {
				mdl.destroy()
			}
			mut win := series.new_window[f64](series.WindowConfig{
				capacity:      4
				overflow:      .reject
				order:         .non_decreasing
				expected_unit: units.unit_celsius()
			})!
			defer {
				win.destroy()
			}
			mc.advance(10 * time.millisecond)!
			t10 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(10 * time.millisecond)!
			t20 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(10 * time.millisecond)!
			t30 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(20 * time.millisecond)!
			t50 := provenance.from_instant(mc.monotonic_now()!)!

			mut o1 := observations.new_observation[f64](10.0, src, t10, units.unit_celsius(),
				quality.valid())!
			defer {
				o1.destroy()
			}
			mut o2 := observations.new_observation[f64](20.0, src, t20, units.unit_celsius(),
				quality.valid())!
			defer {
				o2.destroy()
			}
			mut o3 := observations.new_observation[f64](30.0, src, t30, units.unit_celsius(),
				quality.valid())!
			defer {
				o3.destroy()
			}
			win.push(o1)!
			win.push(o2)!
			win.push(o3)!

			pol := observations.ReadPolicy{
				max_age:   100 * time.millisecond
				usability: .valid_only
			}
			mut est_sd := series.estimate_mean_f64(&win, src, mdl, t50, series.ReductionConfig{
				read:             pol
				min_samples:      2
				uncertainty_mode: .sample_std_dev
			})!
			defer {
				est_sd.destroy()
			}
			mut est_se := series.estimate_mean_f64(&win, src, mdl, t50, series.ReductionConfig{
				read:             pol
				min_samples:      2
				uncertainty_mode: .standard_error
			})!
			defer {
				est_se.destroy()
			}
			float_out = est_sd.value() or { 0.0 }
			mut u_sd := est_sd.uncertainty_copy()!
			sd_val := u_sd.std_dev()!
			u_sd.destroy()
			mut u_se := est_se.uncertainty_copy()!
			float_sec = u_se.std_dev()!
			u_se.destroy()
			oldest_ok := est_sd.sample_time().compare_in_domain(t10)! == 0
			text_out = 'sd=${sd_val:.6f}|oldest_ts=${oldest_ok}'
		}
		'estimate_mean_insufficient' {
			mut mdl := provenance.new_model('mean', '1.0', .sample_statistics)!
			defer {
				mdl.destroy()
			}
			mut win := series.new_window[f64](series.WindowConfig{
				capacity:      4
				overflow:      .reject
				order:         .non_decreasing
				expected_unit: units.unit_celsius()
			})!
			defer {
				win.destroy()
			}
			mut o1 := observations.new_observation[f64](10.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				o1.destroy()
			}
			win.push(o1)!
			if mut est := series.estimate_mean_f64(&win, src, mdl, t0, series.ReductionConfig{
				read:             observations.ReadPolicy{
					max_age:   100 * time.millisecond
					usability: .valid_only
				}
				min_samples:      2
				uncertainty_mode: .sample_std_dev
			})
			{
				est.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'collect_into_small_dst' {
			mut win := series.new_window[f64](series.WindowConfig{
				capacity:      4
				overflow:      .reject
				order:         .non_decreasing
				expected_unit: units.unit_celsius()
			})!
			defer {
				win.destroy()
			}
			mut o1 := observations.new_observation[f64](1.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				o1.destroy()
			}
			mut o2 := observations.new_observation[f64](2.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				o2.destroy()
			}
			mut o3 := observations.new_observation[f64](3.0, src, t0, units.unit_celsius(),
				quality.valid())!
			defer {
				o3.destroy()
			}
			win.push(o1)!
			win.push(o2)!
			win.push(o3)!
			mut dst := [-99.0, -88.0]
			defer {
				unsafe { dst.free() }
			}
			if _ := series.collect_fresh_values_into[f64](&win, t0, mut dst, observations.ReadPolicy{
				max_age:   100 * time.millisecond
				usability: .valid_only
			})
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			text_out = 'dst=[${int(dst[0])},${int(dst[1])}]'
		}
		'sliding_median_invalid_config' {
			mut all_rejected := true
			zero_cfg := series.SlidingMedianConfig{}
			if _ := zero_cfg.validate() {
				all_rejected = false
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			neg_cfg := series.SlidingMedianConfig{
				window_size: -1
			}
			if mut sm_neg := series.new_sliding_median(neg_cfg) {
				sm_neg.destroy()
				all_rejected = false
			} else {
				if errors.code_of(err) != series.err_invalid_config {
					all_rejected = false
				}
				errors.destroy_error(err)
			}
			big_cfg := series.SlidingMedianConfig{
				window_size: series.max_window_capacity + 1
			}
			if mut sm_big := series.new_sliding_median(big_cfg) {
				sm_big.destroy()
				all_rejected = false
			} else {
				if errors.code_of(err) != series.err_invalid_config {
					all_rejected = false
				}
				errors.destroy_error(err)
			}
			bool_out = all_rejected
		}
		'sliding_median_empty_and_non_finite' {
			mut sm := series.new_sliding_median(series.SlidingMedianConfig{
				window_size: 3
			})!
			defer {
				sm.destroy()
			}
			mut empty_code := 0
			if _ := sm.median() {
			} else {
				empty_code = errors.code_of(err)
				errors.destroy_error(err)
			}
			s0 := sm.push_slot(10.0)!
			s1 := sm.push_slot(30.0)!
			s2 := sm.push_slot(20.0)!
			if _ := sm.push(math.nan()) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut inf_code := 0
			if _ := sm.push(math.inf(1)) {
			} else {
				inf_code = errors.code_of(err)
				errors.destroy_error(err)
			}
			int_out = sm.len()
			int_sec = int(sm.evicted_count())
			float_out = sm.median()!
			handles_intact := sm.contains_slot(s0) && sm.contains_slot(s1) && sm.contains_slot(s2)
			// Verify next valid push preserves monotonic generation continuity without skipped IDs.
			s3 := sm.push_slot(40.0)!
			bool_out = handles_intact && s3.generation() == s2.generation() + 1
				&& sm.evicted_count() == 1
			text_out = 'empty_err=${empty_code}|inf_err=${inf_code}'
		}
		'sliding_median_fifo_parity_duplicates' {
			mut sm := series.new_sliding_median(series.SlidingMedianConfig{
				window_size: 4
			})!
			defer {
				sm.destroy()
			}
			seq := [5.0, 5.0, 1.0, 9.0, 5.0, 20.0]!
			want := [5.0, 5.0, 5.0, 5.0, 5.0, 7.0]!
			mut all_match := true
			for i, x in seq {
				sm.push(x)!
				m := sm.median()!
				if m != want[i] {
					all_match = false
				}
				if i == 4 {
					float_sec = m
				}
			}
			int_out = sm.len()
			int_sec = int(sm.evicted_count())
			float_out = sm.median()!
			bool_out = all_match
		}
		'sliding_median_extreme_midpoint' {
			mut sm := series.new_sliding_median(series.SlidingMedianConfig{
				window_size: 2
			})!
			defer {
				sm.destroy()
			}
			sm.push(-1e308)!
			sm.push(1e308)!
			m_opp := sm.median()!
			sm.push(1e308)!
			m_eq := sm.median()!
			sm.push(1.5e308)!
			m_hi := sm.median()!
			float_out = m_opp
			float_sec = m_hi / 1e308
			bool_out = math.is_finite(m_opp) && math.is_finite(m_eq) && m_eq == 1e308
				&& math.is_finite(m_hi)
		}
		'sliding_median_generational_slot' {
			mut sm := series.new_sliding_median(series.SlidingMedianConfig{
				window_size: 3
			})!
			defer {
				sm.destroy()
			}
			s0 := sm.push_slot(10.0)!
			s1 := sm.push_slot(30.0)!
			s2 := sm.push_slot(20.0)!
			// Interior removal invalidates s1; next push reuses s1's physical slot with higher gen.
			sm.remove(s1)!
			float_sec = sm.median()!
			s3 := sm.push_slot(40.0)!
			mut stale_interior_rejected := false
			if _ := sm.remove(s1) {
			} else {
				stale_interior_rejected = errors.code_of(err) == series.err_invalid_slot
				errors.destroy_error(err)
			}
			bool_out = stale_interior_rejected && s3.slot_index() == s1.slot_index()
				&& s3.generation() > s1.generation() && !sm.contains_slot(s1)
				&& sm.contains_slot(s0) && sm.contains_slot(s2) && sm.contains_slot(s3)
			// Full-window FIFO eviction invalidates oldest handle s0 and reuses its slot.
			s4 := sm.push_slot(50.0)!
			if _ := sm.remove(s0) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			int_out = sm.len()
			int_sec = int(sm.evicted_count())
			float_out = sm.median()!
			bool_sec = !sm.contains_slot(s0) && s4.slot_index() == s0.slot_index()
				&& s4.generation() > s0.generation() && sm.contains_slot(s4)
				&& sm.value_of(s4)! == 50.0
		}
		'sliding_extrema_invalid_and_non_finite' {
			mut cfg_code := 0
			zero_cfg := series.SlidingExtremaConfig{}
			if _ := zero_cfg.validate() {
			} else {
				cfg_code = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut se := series.new_sliding_extrema(series.SlidingExtremaConfig{
				window_size: 3
			})!
			defer {
				se.destroy()
			}
			mut empty_code := 0
			if _ := se.min() {
			} else {
				empty_code = errors.code_of(err)
				errors.destroy_error(err)
			}
			se.push(10.0)!
			se.push(30.0)!
			se.push(20.0)!
			if _ := se.push(math.nan()) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut inf_code := 0
			if _ := se.push(math.inf(1)) {
			} else {
				inf_code = errors.code_of(err)
				errors.destroy_error(err)
			}
			int_out = se.len()
			int_sec = int(se.evicted_count())
			ext := se.extrema()!
			float_out = ext.min
			float_sec = ext.max
			bool_out = se.is_full() && se.span()! == 20.0
			text_out = 'cfg_err=${cfg_code}|empty_err=${empty_code}|inf_err=${inf_code}'
		}
		'sliding_extrema_fifo_signed_zero_span' {
			mut se := series.new_sliding_extrema(series.SlidingExtremaConfig{
				window_size: 3
			})!
			defer {
				se.destroy()
			}
			seq := [100.0, 1.0, 5.0, 20.0, 12.0]!
			for x in seq {
				se.push(x)!
			}
			int_out = se.len()
			int_sec = int(se.evicted_count())
			ext := se.extrema()!
			float_out = ext.min
			float_sec = ext.max

			// Signed-zero IEEE-754 total order (-0.0 < +0.0) regardless of arrival order
			neg_zero := math.copysign(0.0, -1.0)
			mut sz := series.new_sliding_extrema(series.SlidingExtremaConfig{
				window_size: 2
			})!
			defer {
				sz.destroy()
			}
			sz.push(neg_zero)!
			sz.push(0.0)!
			order_a := math.signbit(sz.min()!) && !math.signbit(sz.max()!)
			sz.clear()
			sz.push(0.0)!
			sz.push(neg_zero)!
			order_b := math.signbit(sz.min()!) && !math.signbit(sz.max()!)
			bool_out = order_a && order_b

			// Span overflow on [-max_f64, +max_f64]
			mut ovf := series.new_sliding_extrema(series.SlidingExtremaConfig{
				window_size: 2
			})!
			defer {
				ovf.destroy()
			}
			ovf.push(-math.max_f64)!
			ovf.push(math.max_f64)!
			mut span_code := 0
			if _ := ovf.span() {
			} else {
				span_code = errors.code_of(err)
				errors.destroy_error(err)
			}
			bool_sec = ovf.min()! == -math.max_f64 && ovf.max()! == math.max_f64
			text_out = 'span_err=${span_code}'
		}
		'timed_sliding_extrema_horizon' {
			mc.advance(20 * time.millisecond)!
			t20 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(10 * time.millisecond)!
			t30 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(20 * time.millisecond)!
			t50 := provenance.from_instant(mc.monotonic_now()!)!
			mc.advance(60 * time.millisecond)!
			t110 := provenance.from_instant(mc.monotonic_now()!)!

			mut te := series.new_timed_sliding_extrema(series.TimedSlidingExtremaConfig{
				capacity: 3
				max_age:  100 * time.millisecond
				overflow: .reject
			})!
			defer {
				te.destroy()
			}
			te.push(100.0, t0)!
			te.push(5.0, t0)!
			te.push(50.0, t20)!
			mut full_code := 0
			if _ := te.push(1.0, t50) {
			} else {
				full_code = errors.code_of(err)
				errors.destroy_error(err)
			}
			// Prune at intermediate t30 (t20 < t30 < t50) proves rejected push did not advance horizon.
			horizon_untouched := te.prune(t30)! == 0
			atomic_after_reject := horizon_untouched && te.len() == 3 && te.min()! == 5.0
				&& te.max()! == 100.0
			te.push(30.0, t110)!
			int_out = te.len()
			int_sec = int(te.expired_count())
			ext := te.extrema()!
			float_out = ext.min
			float_sec = ext.max
			bool_out = atomic_after_reject
			text_out = 'full_err=${full_code}|evicted=${te.evicted_count()}'
		}
		'timed_sliding_extrema_regressive_and_domain' {
			mut mc2 := clock.new_manual_clock(ts, 1_000_000_000)!
			defer {
				mc2.destroy()
			}
			t_other := provenance.from_instant(mc2.monotonic_now()!)!
			mc.advance(25 * time.millisecond)!
			t25 := provenance.from_instant(mc.monotonic_now()!)!

			mut te := series.new_timed_sliding_extrema(series.TimedSlidingExtremaConfig{
				capacity: 4
				max_age:  100 * time.millisecond
				overflow: .overwrite_oldest
			})!
			defer {
				te.destroy()
			}
			te.push(10.0, t0)!
			te.push(25.0, t25)!

			if _ := te.push(1.0, t0) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut prune_reg := 0
			if _ := te.prune(t0) {
			} else {
				prune_reg = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut dom_code := 0
			if _ := te.push(1.0, t_other) {
			} else {
				dom_code = errors.code_of(err)
				errors.destroy_error(err)
			}
			int_out = te.len()
			ext := te.extrema()!
			float_out = ext.min
			float_sec = ext.max
			bool_out = te.evicted_count() == 0 && te.expired_count() == 0
			text_out = 'prune_reg=${prune_reg}|dom_err=${dom_code}'
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['int_secondary'] = json2.Any(int_sec)
	obs_map['float_output'] = json2.Any(float_out)
	obs_map['float_secondary'] = json2.Any(float_sec)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs_map['text_output'] = json2.Any(text_out)
	obs_json := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs_json.free()
			obs_map.free()
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs_json)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs_json)!
		ctx.record_observation_with_writes(case_id, payload, []string{})
	}
}

fn test_observations_series_contract() ! {
	cases := [
		'window-reject-overflow-is-error-atomic',
		'window-overwrite-oldest-tracks-evictions-and-fifo',
		'window-order-policy-rejects-non-monotonic-sample',
		'window-unit-mismatch-rejected',
		'window-clock-domain-mismatch-rejected',
		'window-prune-older-than-evicts-stale',
		'window-prune-future-sample-rejected-atomically',
		'summarize-conservation-precedence-across-overlapping-conditions',
		'estimate-mean-sample-std-dev-standard-error-and-oldest-time',
		'estimate-mean-insufficient-samples-rejected',
		'collect-fresh-values-into-error-atomic-on-small-dst',
		'sliding-median-invalid-config-rejected',
		'sliding-median-empty-and-non-finite-rejected-atomically',
		'sliding-median-bounded-fifo-odd-even-and-duplicates',
		'sliding-median-even-extreme-midpoint-overflow-safe',
		'sliding-median-generational-slot-eviction-and-stale-handle-rejected',
		'sliding-extrema-invalid-config-and-non-finite-rejected-atomically',
		'sliding-extrema-bounded-fifo-signed-zero-and-span-overflow',
		'timed-sliding-extrema-horizon-simultaneous-expiry-and-reject',
		'timed-sliding-extrema-regressive-time-and-domain-mismatch-rejected',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'observations-series'
		test:     'tools.drift.tests.observations_series_drift_test#test_observations_series_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_series_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
