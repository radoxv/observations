module series

import math
import time
import base.clock
import base.errors
import observations.provenance

struct ExtremaRng {
mut:
	s u64
}

fn (mut r ExtremaRng) next_u64() u64 {
	r.s += 0x9e3779b97f4a7c15
	mut z := r.s
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

fn (mut r ExtremaRng) next_f64() f64 {
	return f64(r.next_u64() >> 11) * (1.0 / f64(u64(1) << 53))
}

// Completely independent IEEE-754 sortable bit-key (no shared ordering helpers with SUT):
// maps all finite f64 strictly monotonically to u64 with -0.0 < +0.0.
fn oracle_f64_key(v f64) u64 {
	bits := math.f64_bits(v)
	return if (bits >> 63) != 0 { ~bits } else { bits ^ (u64(1) << 63) }
}

// Independent O(W) brute-force oracle using raw IEEE-754 sortable bit keys.
fn oracle_extrema_scan(ring []f64, head int, count int) (f64, f64) {
	w := ring.len
	mut mn := ring[head]
	mut mx := mn
	mut mn_k := oracle_f64_key(mn)
	mut mx_k := mn_k
	for i := 1; i < count; i++ {
		x := ring[(head + i) % w]
		k := oracle_f64_key(x)
		if k < mn_k {
			mn = x
			mn_k = k
		}
		if k > mx_k {
			mx = x
			mx_k = k
		}
	}
	return mn, mx
}

fn assert_extrema_invariants(e &SlidingExtrema) {
	w := e.cfg.window_size
	if e.count == 0 {
		assert e.min_len == 0
		assert e.max_len == 0
		assert e.oldest_seq == e.next_seq
		return
	}
	assert e.min_len >= 1 && e.min_len <= e.count
	assert e.max_len >= 1 && e.max_len <= e.count
	assert e.oldest_seq + u64(e.count) == e.next_seq

	// Verify min_dq has strictly increasing seq and strictly increasing bit keys
	for i := 0; i < e.min_len; i++ {
		cur := e.min_dq[(e.min_head + i) % w]
		assert cur.seq >= e.oldest_seq && cur.seq < e.next_seq
		if i > 0 {
			prev := e.min_dq[(e.min_head + i - 1) % w]
			assert prev.seq < cur.seq
			assert oracle_f64_key(prev.val) < oracle_f64_key(cur.val)
		}
	}
	// Verify max_dq has strictly increasing seq and strictly decreasing bit keys
	for i := 0; i < e.max_len; i++ {
		cur := e.max_dq[(e.max_head + i) % w]
		assert cur.seq >= e.oldest_seq && cur.seq < e.next_seq
		if i > 0 {
			prev := e.max_dq[(e.max_head + i - 1) % w]
			assert prev.seq < cur.seq
			assert oracle_f64_key(prev.val) > oracle_f64_key(cur.val)
		}
	}
}

fn run_stream_vs_oracle(w int, stream []f64, check_every_struct bool) ! {
	mut se := new_sliding_extrema(SlidingExtremaConfig{
		window_size: w
	})!
	defer {
		se.destroy()
	}
	mut ref_ring := []f64{len: w, cap: w}
	defer {
		unsafe { ref_ring.free() }
	}
	mut r_head := 0
	mut r_cnt := 0
	mut expected_evicted := u64(0)

	for i := 0; i < stream.len; i++ {
		v := stream[i]
		se.push(v)!
		if r_cnt == w {
			ref_ring[r_head] = v
			r_head = (r_head + 1) % w
			expected_evicted++
		} else {
			ref_ring[(r_head + r_cnt) % w] = v
			r_cnt++
		}
		assert se.len() == r_cnt
		assert se.evicted_count() == expected_evicted
		exp_mn, exp_mx := oracle_extrema_scan(ref_ring, r_head, r_cnt)
		got := se.extrema()!
		assert math.f64_bits(got.min) == math.f64_bits(exp_mn)
		assert math.f64_bits(got.max) == math.f64_bits(exp_mx)
		assert math.f64_bits(se.min()!) == math.f64_bits(exp_mn)
		assert math.f64_bits(se.max()!) == math.f64_bits(exp_mx)
		if check_every_struct {
			assert_extrema_invariants(&se)
		}
	}
	// Drain with pop_oldest and verify every single intermediate step against oracle
	for r_cnt > 0 {
		popped := se.pop_oldest() or {
			assert false
			0.0
		}
		assert math.f64_bits(popped) == math.f64_bits(ref_ring[r_head])
		r_head = (r_head + 1) % w
		r_cnt--
		assert se.len() == r_cnt
		if r_cnt > 0 {
			exp_mn, exp_mx := oracle_extrema_scan(ref_ring, r_head, r_cnt)
			got := se.extrema()!
			assert math.f64_bits(got.min) == math.f64_bits(exp_mn)
			assert math.f64_bits(got.max) == math.f64_bits(exp_mx)
		}
		if check_every_struct {
			assert_extrema_invariants(&se)
		}
	}
}

fn check_window_patterns(w int, mut rng ExtremaRng) ! {
	neg_zero := math.copysign(0.0, -1.0)
	n := w * 4 + 23
	mut buf := []f64{len: n, cap: n}
	defer {
		unsafe { buf.free() }
	}
	// 1. Random stream
	for i := 0; i < n; i++ {
		buf[i] = (rng.next_f64() - 0.5) * 200.0
	}
	run_stream_vs_oracle(w, buf, true)!

	// 2. Monotone ascending
	for i := 0; i < n; i++ {
		buf[i] = f64(i) * 1.25 - 50.0
	}
	run_stream_vs_oracle(w, buf, true)!

	// 3. Monotone descending
	for i := 0; i < n; i++ {
		buf[i] = 100.0 - f64(i) * 0.75
	}
	run_stream_vs_oracle(w, buf, true)!

	// 4. Plateau & heavy duplicates + signed zeros
	for i := 0; i < n; i++ {
		bucket := int(rng.next_u64() % 5)
		buf[i] = match bucket {
			0 { neg_zero }
			1 { 0.0 }
			2 { -1.0 }
			3 { 1.0 }
			else { 0.0 }
		}
	}
	run_stream_vs_oracle(w, buf, true)!
}

fn test_law_sliding_extrema_bit_exact_oracle_all_patterns() ! {
	mut rng := ExtremaRng{
		s: 0x51a7_2026_0075
	}
	windows := [1, 2, 7, 16, 64]
	defer {
		unsafe { windows.free() }
	}
	for w in windows {
		check_window_patterns(w, mut rng)!
	}
}

fn check_large_window(w int, mut rng ExtremaRng) ! {
	mut se := new_sliding_extrema(SlidingExtremaConfig{
		window_size: w
	})!
	defer {
		se.destroy()
	}
	mut ref_ring := []f64{len: w, cap: w}
	defer {
		unsafe { ref_ring.free() }
	}
	mut r_head := 0
	mut r_cnt := 0
	n := w + 512
	for i := 0; i < n; i++ {
		v := (rng.next_f64() - 0.5) * 1e6
		se.push(v)!
		if r_cnt == w {
			ref_ring[r_head] = v
			r_head = (r_head + 1) % w
		} else {
			ref_ring[(r_head + r_cnt) % w] = v
			r_cnt++
		}
		if i % 64 == 0 || (i >= w - 2 && i <= w + 8) || i == n - 1 {
			exp_mn, exp_mx := oracle_extrema_scan(ref_ring, r_head, r_cnt)
			got := se.extrema()!
			assert math.f64_bits(got.min) == math.f64_bits(exp_mn)
			assert math.f64_bits(got.max) == math.f64_bits(exp_mx)
		}
	}
}

fn test_law_sliding_extrema_large_windows_1024_and_8192() ! {
	mut rng := ExtremaRng{
		s: 0x8192_1024_0075
	}
	large_ws := [1024, 8192]
	defer {
		unsafe { large_ws.free() }
	}
	for w in large_ws {
		check_large_window(w, mut rng)!
	}
}

fn check_timed_policy(pol OverflowPolicy, mut rng ExtremaRng) ! {
	ts0 := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	mut mc := clock.new_manual_clock(ts0, 1_000_000_000)!
	defer {
		mc.destroy()
	}
	cap := 16
	max_age := 50 * time.millisecond
	mut te := new_timed_sliding_extrema(TimedSlidingExtremaConfig{
		capacity: cap
		max_age:  max_age
		overflow: pol
	})!
	defer {
		te.destroy()
	}
	mut ref_vals := []f64{len: cap, cap: cap}
	defer {
		unsafe { ref_vals.free() }
	}
	mut ref_ts := []provenance.SampleTime{len: cap, cap: cap}
	defer {
		unsafe { ref_ts.free() }
	}
	mut r_head := 0
	mut r_cnt := 0

	for step := 0; step < 300; step++ {
		dt_ms := match int(rng.next_u64() % 4) {
			0 { i64(0) }
			1 { i64(5) }
			2 { i64(15) }
			else { i64(40) }
		}
		if dt_ms > 0 {
			mc.advance(time.Duration(dt_ms) * time.millisecond)!
		}
		now := provenance.from_instant(mc.monotonic_now()!)!
		op := int(rng.next_u64() % 5)
		if op == 0 {
			mut exp_rm := 0
			for r_cnt > 0 {
				age := ref_ts[r_head].age_at(now)!
				if age > max_age {
					r_head = (r_head + 1) % cap
					r_cnt--
					exp_rm++
				} else {
					break
				}
			}
			got_rm := te.prune(now)!
			assert got_rm == exp_rm
		} else if op == 1 && r_cnt > 0 {
			exp_v := ref_vals[r_head]
			r_head = (r_head + 1) % cap
			r_cnt--
			got_v := te.pop_oldest() or {
				assert false
				0.0
			}
			assert math.f64_bits(got_v) == math.f64_bits(exp_v)
		} else {
			v := if (rng.next_u64() % 7) == 0 {
				math.copysign(0.0, -1.0)
			} else if (rng.next_u64() % 7) == 1 {
				0.0
			} else {
				f64(int(rng.next_u64() % 21) - 10)
			}
			mut to_exp := 0
			for j := 0; j < r_cnt; j++ {
				age := ref_ts[(r_head + j) % cap].age_at(now)!
				if age > max_age {
					to_exp++
				} else {
					break
				}
			}
			if r_cnt - to_exp == cap && pol == .reject {
				if _ := te.push(v, now) {
					assert false
				} else {
					c := errors.code_of(err)
					errors.destroy_error(err)
					assert c == err_window_full
				}
			} else {
				te.push(v, now)!
				for _ in 0 .. to_exp {
					r_head = (r_head + 1) % cap
					r_cnt--
				}
				if r_cnt == cap {
					r_head = (r_head + 1) % cap
					r_cnt--
				}
				tail := (r_head + r_cnt) % cap
				ref_vals[tail] = v
				ref_ts[tail] = now
				r_cnt++
			}
		}
		assert te.len() == r_cnt
		if r_cnt > 0 {
			exp_mn, exp_mx := oracle_extrema_scan(ref_vals, r_head, r_cnt)
			got := te.extrema()!
			assert math.f64_bits(got.min) == math.f64_bits(exp_mn)
			assert math.f64_bits(got.max) == math.f64_bits(exp_mx)
		} else {
			assert te.is_empty()
		}
	}
}

fn test_law_timed_sliding_extrema_vs_linear_fresh_oracle() ! {
	mut rng := ExtremaRng{
		s: 0x7143_d00d_0075
	}
	policies := [OverflowPolicy.overwrite_oldest, OverflowPolicy.reject]
	defer {
		unsafe { policies.free() }
	}
	for pol in policies {
		check_timed_policy(pol, mut rng)!
	}
}
