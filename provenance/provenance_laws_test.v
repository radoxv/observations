module provenance

import base.clock
import base.errors

struct LawRng {
mut:
	state u64
}

fn (mut r LawRng) next() u64 {
	r.state += u64(0x9e3779b97f4a7c15)
	mut z := r.state
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return z ^ (z >> 31)
}

fn oracle_cmp_u64(a u64, b u64) int {
	if a < b {
		return -1
	}
	if a > b {
		return 1
	}
	return 0
}

fn oracle_cmp_wall(a clock.Timestamp, b clock.Timestamp) int {
	if a.unix_seconds() < b.unix_seconds() {
		return -1
	}
	if a.unix_seconds() > b.unix_seconds() {
		return 1
	}
	if a.nanoseconds() < b.nanoseconds() {
		return -1
	}
	if a.nanoseconds() > b.nanoseconds() {
		return 1
	}
	return 0
}

fn test_law_same_domain_equivalence_relation() ! {
	w := clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!
	mut mc1 := clock.new_manual_clock(w, 100)!
	defer {
		mc1.destroy()
	}
	mut mc2 := clock.new_manual_clock(w, 100)!
	defer {
		mc2.destroy()
	}
	samples := [
		from_instant(clock.monotonic_now())!,
		from_instant(clock.monotonic_now())!,
		from_instant(mc1.monotonic_now()!)!,
		from_instant(mc1.monotonic_now()!)!,
		from_instant(mc2.monotonic_now()!)!,
		from_wall(w)!,
		from_wall(clock.new_timestamp(1700000005, 123, 0, .utc_z, 0, .manual)!)!,
		from_device_clock(1, 50)!,
		from_device_clock(1, 90)!,
		from_device_clock(2, 50)!,
	]
	defer {
		unsafe { samples.free() }
	}

	for a in samples {
		assert a.same_domain(a)
		for b in samples {
			assert a.same_domain(b) == b.same_domain(a)
			for c in samples {
				if a.same_domain(b) && b.same_domain(c) {
					assert a.same_domain(c)
				}
			}
		}
	}
	// Invalid zero value is never in any equivalence class
	z := SampleTime{}
	assert !z.same_domain(z)
	for a in samples {
		assert !z.same_domain(a)
		assert !a.same_domain(z)
	}
}

fn test_law_total_order_and_monotonic_age_additivity_device_ticks() ! {
	seed := u64(0x13572468ace0bdf9)
	mut rng := LawRng{
		state: seed
	}

	// Generate 40 device-clock SampleTimes across the full u64 range + clusters
	mut pts := []SampleTime{cap: 40}
	defer {
		unsafe { pts.free() }
	}
	for i := 0; i < 40; i++ {
		ticks := if i < 5 {
			u64(i)
		} else if i < 10 {
			max_u64 - u64(i - 5)
		} else {
			rng.next()
		}
		pts << from_device_clock(99, ticks)!
	}

	// Total order laws: reflexivity, antisymmetry, transitivity, oracle agreement
	for a in pts {
		assert a.compare_in_domain(a)! == 0
		for b in pts {
			cab := a.compare_in_domain(b)!
			cba := b.compare_in_domain(a)!
			assert cab in [-1, 0, 1]
			assert cab == -cba
			assert cab == oracle_cmp_u64(a.monotonic_ns() or { 0 }, b.monotonic_ns() or { 0 })
			if cab <= 0 {
				for c in pts {
					if b.compare_in_domain(c)! <= 0 {
						assert a.compare_in_domain(c)! <= 0
					}
				}
			}
		}
	}

	// Representable age additivity: age(t0, t1) + age(t1, t2) == age(t0, t2)
	for i := 0; i < 64; i++ {
		base := rng.next()
		d01 := rng.next() & u64(0x3fff_ffff_ffff_ffff)
		d12 := rng.next() & u64(0x3fff_ffff_ffff_ffff)
		// Ensure base + d01 + d12 does not wrap u64 and d01 + d12 <= max_i64
		if base > max_u64 - d01 - d12 || d01 + d12 > u64(max_i64) {
			continue
		}
		t0 := from_device_clock(3, base)!
		t1 := from_device_clock(3, base + d01)!
		t2 := from_device_clock(3, base + d01 + d12)!
		a01 := t0.age_at(t1)!
		a12 := t1.age_at(t2)!
		a02 := t0.age_at(t2)!
		assert i64(a01) == i64(d01)
		assert i64(a12) == i64(d12)
		assert i64(a01) + i64(a12) == i64(a02)
		assert t0.require_fresh_at(t2, a02)! == a02
	}
}

fn test_law_total_order_and_age_additivity_wall_utc() ! {
	seed := u64(0x24681357bdf0ace1)
	mut rng := LawRng{
		state: seed
	}

	mut wall_pts := []SampleTime{cap: 30}
	defer {
		unsafe { wall_pts.free() }
	}
	for i := 0; i < 30; i++ {
		sec := if i == 0 {
			min_i64
		} else if i == 1 {
			max_i64
		} else {
			i64(rng.next())
		}
		nsec := int(rng.next() % u64(1_000_000_000))
		ts := clock.new_timestamp(sec, nsec, 0, .utc_z, 0, .manual)!
		wall_pts << from_wall(ts)!
	}

	for a in wall_pts {
		assert a.compare_in_domain(a)! == 0
		wa := a.wall() or { clock.Timestamp{} }
		for b in wall_pts {
			wb := b.wall() or { clock.Timestamp{} }
			cab := a.compare_in_domain(b)!
			assert cab == -b.compare_in_domain(a)!
			assert cab == oracle_cmp_wall(wa, wb)
			if cab > 0 {
				if _ := a.age_at(b) {
					assert false, 'seed=${seed}: expected err_future_sample'
				} else {
					assert errors.code_of(err) == err_future_sample
					errors.destroy_error(err)
				}
			}
		}
	}

	// Wall UTC age additivity across second boundaries
	for _ in 0 .. 50 {
		s0 := i64(rng.next() % u64(1_000_000_000)) + 1_700_000_000
		n0 := int(rng.next() % u64(1_000_000_000))
		dt1_ns := i64(rng.next() % u64(5_000_000_000))
		dt2_ns := i64(rng.next() % u64(5_000_000_000))

		tot1 := i64(n0) + dt1_ns
		s1 := s0 + tot1 / 1_000_000_000
		n1 := int(tot1 % 1_000_000_000)

		tot2 := i64(n1) + dt2_ns
		s2 := s1 + tot2 / 1_000_000_000
		n2 := int(tot2 % 1_000_000_000)

		t0 := from_wall(clock.new_timestamp(s0, n0, 0, .utc_z, 0, .manual)!)!
		t1 := from_wall(clock.new_timestamp(s1, n1, 0, .utc_z, 0, .manual)!)!
		t2 := from_wall(clock.new_timestamp(s2, n2, 0, .utc_z, 0, .manual)!)!

		a01 := t0.age_at(t1)!
		a12 := t1.age_at(t2)!
		a02 := t0.age_at(t2)!
		assert i64(a01) == dt1_ns
		assert i64(a12) == dt2_ns
		assert i64(a02) == dt1_ns + dt2_ns
		assert i64(a01) + i64(a12) == i64(a02)
	}
}
