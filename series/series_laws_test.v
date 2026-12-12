module series

import math
import time
import base.clock
import base.errors
import kernels.units
import observations
import observations.provenance
import observations.quality

struct ModelEntry {
	val    f64
	ts_ns  i64
	qual   quality.Quality
	absent bool
}

struct PastSampleTime {
	ts    provenance.SampleTime
	ts_ns i64
}

struct Rng {
mut:
	state u64
}

fn (mut r Rng) next() u64 {
	r.state = r.state * 6364136223846793005 + 1442695040888963407
	return r.state
}

fn check_window_matches_model(win &Window[f64], model []ModelEntry) {
	assert win.len() == model.len
	assert win.len() >= 0 && win.len() <= win.cap()
	for i := 0; i < model.len; i++ {
		if model[i].absent {
			assert win.value_at(i) == none
		} else {
			v := win.value_at(i) or { panic('expected value at ${i}') }
			assert v == model[i].val
		}
		q := win.quality_at(i) or { panic('expected quality at ${i}') }
		assert q.status() == model[i].qual.status()
	}
}

fn run_trace_episode(cap int, ov OverflowPolicy, ord OrderPolicy, src provenance.Source, mut mc clock.ManualClock, mc_other clock.ManualClock, start_ns i64, mut rng Rng) !i64 {
	mut win := new_window[f64](WindowConfig{
		capacity:      cap
		overflow:      ov
		order:         ord
		expected_unit: units.unit_celsius()
	})!
	defer {
		win.destroy()
	}

	mut model := []ModelEntry{cap: 128}
	defer {
		unsafe { model.free() }
	}
	mut past_times := []PastSampleTime{cap: 16}
	defer {
		unsafe { past_times.free() }
	}
	mut past_cursor := 0
	mut model_evicted := u64(0)
	mut model_has_domain := false
	mut now_ns := start_ns
	t_init := provenance.from_instant(mc.monotonic_now()!)!
	past_times << PastSampleTime{
		ts:    t_init
		ts_ns: now_ns
	}

	for step := 0; step < 60; step++ {
		r := rng.next()
		op := int(r % 10)
		if op < 5 {
			branch := int((r >> 8) % 4)
			mut t_cur := provenance.SampleTime{}
			mut sample_ns := now_ns
			if branch == 0 && past_times.len > 0 {
				idx := int((r >> 16) % u64(past_times.len))
				chosen := past_times[idx]
				t_cur = chosen.ts
				sample_ns = chosen.ts_ns
			} else if branch == 1 {
				t_cur = provenance.from_instant(mc.monotonic_now()!)!
				sample_ns = now_ns
			} else {
				mc.advance(10 * time.millisecond)!
				now_ns += 10
				t_cur = provenance.from_instant(mc.monotonic_now()!)!
				sample_ns = now_ns
				entry := PastSampleTime{
					ts:    t_cur
					ts_ns: sample_ns
				}
				if past_times.len < 16 {
					past_times << entry
				} else {
					past_times[past_cursor % 16] = entry
					past_cursor++
				}
			}
			val := f64(step) * 1.25
			is_absent := ((r >> 12) % 6) == 0
			q := if is_absent {
				quality.unknown(.no_data)!
			} else {
				quality.valid()
			}
			mut obs := if is_absent {
				observations.new_absent_observation[f64](src, t_cur, units.unit_celsius(),
					q)!
			} else {
				observations.new_observation[f64](val, src, t_cur, units.unit_celsius(),
					q)!
			}
			// Compute expected result on model
			mut exp_ok := true
			mut exp_code := 0
			if model.len > 0 && ord != .unordered {
				last_ns := model[model.len - 1].ts_ns
				if ord == .non_decreasing && sample_ns < last_ns {
					exp_ok = false
					exp_code = err_non_monotonic_time
				} else if ord == .strictly_increasing && sample_ns <= last_ns {
					exp_ok = false
					exp_code = err_non_monotonic_time
				}
			}
			if exp_ok && model.len == cap && ov == .reject {
				exp_ok = false
				exp_code = err_window_full
			}
			if _ := win.push(obs) {
				assert exp_ok
				model_has_domain = true
				if model.len == cap {
					for k := 1; k < model.len; k++ {
						model[k - 1] = model[k]
					}
					model[model.len - 1] = ModelEntry{
						val:    val
						ts_ns:  sample_ns
						qual:   q
						absent: is_absent
					}
					model_evicted++
				} else {
					model << ModelEntry{
						val:    val
						ts_ns:  sample_ns
						qual:   q
						absent: is_absent
					}
				}
			} else {
				c := errors.code_of(err)
				errors.destroy_error(err)
				assert !exp_ok
				assert c == exp_code
			}
			obs.destroy()
		} else if op == 5 {
			// Attempt wrong domain push
			t_bad := provenance.from_instant(mc_other.monotonic_now()!)!
			mut obs_bad := observations.new_observation[f64](1.0, src, t_bad, units.unit_celsius(),
				quality.valid())!
			if model_has_domain {
				if _ := win.push(obs_bad) {
					assert false
				} else {
					c := errors.code_of(err)
					errors.destroy_error(err)
					assert c == err_clock_domain_mismatch
				}
			}
			obs_bad.destroy()
		} else if op == 6 {
			// Attempt wrong unit push
			t_cur := provenance.from_instant(mc.monotonic_now()!)!
			mut obs_u := observations.new_observation[f64](1.0, src, t_cur, units.unit_kelvin(),
				quality.valid())!
			if _ := win.push(obs_u) {
				assert false
			} else {
				c := errors.code_of(err)
				errors.destroy_error(err)
				assert c == err_unit_mismatch
			}
			obs_u.destroy()
		} else if op == 7 {
			// Pop
			if mut popped := win.pop() {
				assert model.len > 0
				if model[0].absent {
					assert !popped.has_value()
				} else {
					assert popped.value() or { -999.0 } == model[0].val
				}
				popped.destroy()
				for k := 1; k < model.len; k++ {
					model[k - 1] = model[k]
				}
				model.trim(model.len - 1)
			} else {
				assert model.len == 0
			}
		} else if op == 8 {
			// Prune older than 20ms at current mc time
			t_now := provenance.from_instant(mc.monotonic_now()!)!
			removed := win.prune_older_than(t_now, 20 * time.millisecond)!
			mut exp_removed := 0
			mut kept := 0
			for k := 0; k < model.len; k++ {
				age_ms := now_ns - model[k].ts_ns
				if age_ms > 20 {
					exp_removed++
				} else {
					model[kept] = model[k]
					kept++
				}
			}
			model.trim(kept)
			assert removed == exp_removed
		} else {
			// Clear
			win.clear()
			model.clear()
			model_has_domain = false
		}
		assert win.evicted_count() == model_evicted
		check_window_matches_model(&win, model)
	}

	return now_ns
}

fn test_law_state_aware_window_trace_against_slice_model() ! {
	caps := [1, 2, 4, 16]
	overflows := [OverflowPolicy.reject, .overwrite_oldest]
	orders := [OrderPolicy.non_decreasing, .strictly_increasing, .unordered]
	defer {
		unsafe {
			caps.free()
			overflows.free()
			orders.free()
		}
	}

	base_ts := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	mut src := provenance.new_source('sensor/law-trace')!
	defer {
		src.destroy()
	}
	mut mc := clock.new_manual_clock(base_ts, 1_000_000_000)!
	defer {
		mc.destroy()
	}
	mut mc_other := clock.new_manual_clock(base_ts, 1_000_000_000)!
	defer {
		mc_other.destroy()
	}

	mut rng := Rng{
		state: u64(0x9E3779B97F4A7C15)
	}
	mut cur_ns := i64(0)
	for cap in caps {
		for ov in overflows {
			for ord in orders {
				cur_ns = run_trace_episode(cap, ov, ord, src, mut mc, mc_other, cur_ns, mut
					rng)!
			}
		}
	}
}

fn check_estimate_mode(est &observations.Estimate[f64], mode UncertaintyMode, oracle_sd f64, oracle_se f64, lo f64, hi f64) ! {
	mut u := est.uncertainty_copy()!
	defer {
		u.destroy()
	}
	match mode {
		.sample_std_dev {
			assert math.abs(u.std_dev()! - oracle_sd) < 1e-12
		}
		.standard_error {
			assert math.abs(u.std_dev()! - oracle_se) < 1e-12
		}
		.min_max_interval {
			iv := u.interval()!
			assert math.abs(iv.lower() - lo) < 1e-12
			assert math.abs(iv.upper() - hi) < 1e-12
		}
		.unset {}
	}
}

fn run_estimate_mode_check(win &Window[f64], src provenance.Source, mdl provenance.ModelRef, t_now provenance.SampleTime, pol observations.ReadPolicy, mode UncertaintyMode, oracle_mean f64, oracle_sd f64, oracle_se f64, lo f64, hi f64, now_ms i64, oldest_usable_ms i64) ! {
	rcfg := ReductionConfig{
		read:             pol
		min_samples:      2
		uncertainty_mode: mode
	}
	mut est := estimate_mean_f64(win, src, mdl, t_now, rcfg)!
	assert math.abs((est.value() or { 0.0 }) - oracle_mean) < 1e-12
	age := est.age_at(t_now)!
	assert age == time.Duration(now_ms - oldest_usable_ms) * time.millisecond
	check_estimate_mode(&est, mode, oracle_sd, oracle_se, lo, hi)!
	est.destroy()
}

fn run_conservation_trial(mut mc clock.ManualClock, mut win Window[f64], cur_ms i64, allow_unordered bool, mut rng Rng, src provenance.Source, mdl provenance.ModelRef, modes []UncertaintyMode) !i64 {
	win.clear()
	n_samples := 4 + int(rng.next() % 10)
	mut ref_vals := []f64{cap: 16}
	defer {
		unsafe { ref_vals.free() }
	}
	mut ref_times := []i64{cap: 16}
	defer {
		unsafe { ref_times.free() }
	}
	mut ref_quals := []quality.Quality{cap: 16}
	defer {
		unsafe { ref_quals.free() }
	}
	mut ref_absent := []bool{cap: 16}
	defer {
		unsafe { ref_absent.free() }
	}
	mut past_times := []PastSampleTime{cap: 16}
	defer {
		unsafe { past_times.free() }
	}
	mut t_ms := cur_ms

	for i := 0; i < n_samples; i++ {
		mut t_i := provenance.SampleTime{}
		mut sample_ms := t_ms
		if allow_unordered && past_times.len > 0 && (rng.next() % 3) == 0 {
			chosen := past_times[int(rng.next() % u64(past_times.len))]
			t_i = chosen.ts
			sample_ms = chosen.ts_ns
		} else {
			step_ms := i64(5 + (rng.next() % 25))
			mc.advance(time.Duration(step_ms) * time.millisecond)!
			t_ms += step_ms
			t_i = provenance.from_instant(mc.monotonic_now()!)!
			sample_ms = t_ms
			if past_times.len < 16 {
				past_times << PastSampleTime{
					ts:    t_i
					ts_ns: sample_ms
				}
			}
		}

		kind := int(rng.next() % 5)
		v := f64(i) * 3.5 - 10.0
		if kind == 0 {
			mut o := observations.new_absent_observation[f64](src, t_i, units.unit_celsius(),
				quality.unknown(.no_data)!)!
			win.push(o)!
			o.destroy()
			ref_vals << 0.0
			ref_times << sample_ms
			ref_quals << quality.unknown(.no_data)!
			ref_absent << true
		} else if kind == 1 {
			q := quality.stale(.expired)!
			mut o := observations.new_observation[f64](v, src, t_i, units.unit_celsius(),
				q)!
			win.push(o)!
			o.destroy()
			ref_vals << v
			ref_times << sample_ms
			ref_quals << q
			ref_absent << false
		} else if kind == 2 {
			q := quality.uncertain(.uncalibrated)!
			mut o := observations.new_observation[f64](v, src, t_i, units.unit_celsius(),
				q)!
			win.push(o)!
			o.destroy()
			ref_vals << v
			ref_times << sample_ms
			ref_quals << q
			ref_absent << false
		} else {
			q := quality.valid()
			mut o := observations.new_observation[f64](v, src, t_i, units.unit_celsius(),
				q)!
			win.push(o)!
			o.destroy()
			ref_vals << v
			ref_times << sample_ms
			ref_quals << q
			ref_absent << false
		}
	}

	mc.advance(10 * time.millisecond)!
	now_ms := t_ms + 10
	t_now := provenance.from_instant(mc.monotonic_now()!)!
	max_age_ms := i64(80)
	pol := observations.ReadPolicy{
		max_age:   time.Duration(max_age_ms) * time.millisecond
		usability: .allow_uncertain
	}

	mut exp_usable := 0
	mut exp_absent := 0
	mut exp_stale := 0
	mut exp_rej := 0
	mut usable_vals := []f64{cap: 16}
	defer {
		unsafe { usable_vals.free() }
	}
	mut oldest_usable_ms := i64(-1)
	for i := 0; i < ref_vals.len; i++ {
		if ref_absent[i] {
			exp_absent++
		} else if now_ms - ref_times[i] > max_age_ms {
			exp_stale++
		} else if !ref_quals[i].is_usable(.allow_uncertain)! {
			exp_rej++
		} else {
			exp_usable++
			usable_vals << ref_vals[i]
			if oldest_usable_ms < 0 || ref_times[i] < oldest_usable_ms {
				oldest_usable_ms = ref_times[i]
			}
		}
	}

	summary := summarize_f64(&win, t_now, pol)!
	assert summary.total_count == ref_vals.len
	assert summary.usable_count == exp_usable
	assert summary.absent_count == exp_absent
	assert summary.stale_count == exp_stale
	assert summary.rejected_quality_count == exp_rej
	assert summary.usable_count + summary.absent_count + summary.stale_count +
		summary.rejected_quality_count == summary.total_count

	if exp_usable >= 2 {
		mut sum := 0.0
		mut lo := usable_vals[0]
		mut hi := usable_vals[0]
		for x in usable_vals {
			sum += x
			if x < lo {
				lo = x
			}
			if x > hi {
				hi = x
			}
		}
		oracle_mean := sum / f64(usable_vals.len)
		mut sq_sum := 0.0
		for x in usable_vals {
			d := x - oracle_mean
			sq_sum += d * d
		}
		oracle_sd := math.sqrt(sq_sum / f64(usable_vals.len - 1))
		oracle_se := oracle_sd / math.sqrt(f64(usable_vals.len))

		for mode in modes {
			run_estimate_mode_check(&win, src, mdl, t_now, pol, mode, oracle_mean, oracle_sd,
				oracle_se, lo, hi, now_ms, oldest_usable_ms)!
		}
	}

	return now_ms
}

fn test_law_conservation_and_two_pass_oracle() ! {
	base_ts := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	mut src := provenance.new_source('sensor/law-oracle')!
	mut mdl := provenance.new_model('oracle', '1.0', .sample_statistics)!
	mut mc := clock.new_manual_clock(base_ts, 1_000_000_000)!
	mut win := new_window[f64](WindowConfig{
		capacity:      16
		overflow:      .overwrite_oldest
		order:         .non_decreasing
		expected_unit: units.unit_celsius()
	})!

	mut rng := Rng{
		state: u64(0x123456789ABCDEF0)
	}
	modes := [UncertaintyMode.sample_std_dev, .standard_error, .min_max_interval]
	defer {
		unsafe { modes.free() }
	}
	mut cur_ms := i64(0)

	for trial := 0; trial < 15; trial++ {
		cur_ms = run_conservation_trial(mut mc, mut win, cur_ms, false, mut rng, src,
			mdl, modes)!
	}
	win.destroy()

	mut win_unord := new_window[f64](WindowConfig{
		capacity:      16
		overflow:      .overwrite_oldest
		order:         .unordered
		expected_unit: units.unit_celsius()
	})!
	for trial := 0; trial < 15; trial++ {
		cur_ms = run_conservation_trial(mut mc, mut win_unord, cur_ms, true, mut rng,
			src, mdl, modes)!
	}
	win_unord.destroy()
	mc.destroy()
	mdl.destroy()
	src.destroy()
}
