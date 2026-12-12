module quality

import base.errors

const non_ok_reasons = [
	Reason.no_data,
	.expired,
	.sensor_fault,
	.out_of_range,
	.saturated,
	.uncalibrated,
	.comm_loss,
	.clock_skew,
	.substituted,
	.insufficient_samples,
	.model_diverged,
]!

const all_reasons = [
	Reason.unset,
	.ok,
	.no_data,
	.expired,
	.sensor_fault,
	.out_of_range,
	.saturated,
	.uncalibrated,
	.comm_loss,
	.clock_skew,
	.substituted,
	.insufficient_samples,
	.model_diverged,
]!

fn oracle_severity(st Status) int {
	return match st {
		.unset { 0 }
		.valid { 1 }
		.uncertain { 2 }
		.stale { 3 }
		.unknown { 4 }
		.bad { 5 }
	}
}

// Independent reference oracle for bounded join-semilattice combine.
fn oracle_combine(a Quality, b Quality) Quality {
	sa := oracle_severity(a.status())
	sb := oracle_severity(b.status())
	flg := a.flags() | b.flags()
	if sa > sb {
		return new_quality(a.status(), a.reason(), flg) or { Quality{} }
	}
	if sb > sa {
		return new_quality(b.status(), b.reason(), flg) or { Quality{} }
	}
	rsn := if int(a.reason()) >= int(b.reason()) { a.reason() } else { b.reason() }
	return new_quality(a.status(), rsn, flg) or { Quality{} }
}

fn build_all_canonical_qualities() ![]Quality {
	mut out := []Quality{cap: 1 + 4 * non_ok_reasons.len}
	mut ok := false
	defer {
		if !ok {
			unsafe { out.free() }
		}
	}
	out << valid()
	for st in [Status.uncertain, .stale, .unknown, .bad]! {
		for rsn in non_ok_reasons {
			out << new_quality(st, rsn, flag_none)!
		}
	}
	ok = true
	return out
}

fn test_semilattice_exhaustive_pairs_and_flags() ! {
	base := build_all_canonical_qualities()!
	defer {
		unsafe { base.free() }
	}
	id := valid()
	flag_samples := [
		flag_none,
		flag_synthetic,
		flag_interpolated,
		flag_extrapolated,
		flag_clamped,
		flag_filtered,
		flag_substituted,
		flag_all_known,
	]!

	for a0 in base {
		// Identity and idempotence across all flag masks
		for flg in flag_samples {
			a := a0.with_flags(flg)!
			assert combine(a, id)! == a
			assert combine(id, a)! == a
			assert combine(a, a)! == a
		}
	}

	// Exhaustive 45x45 pairs with varying flags
	for i, a0 in base {
		fa := flag_samples[i % flag_samples.len]
		a := a0.with_flags(fa)!
		for j, b0 in base {
			fb := flag_samples[(j * 3 + 1) % flag_samples.len]
			b := b0.with_flags(fb)!
			ab := combine(a, b)!
			ba := combine(b, a)!
			expected := oracle_combine(a, b)
			assert ab == expected
			assert ab == ba
			expected_sev := if a.severity() >= b.severity() {
				a.severity()
			} else {
				b.severity()
			}
			assert ab.severity() == expected_sev
			assert ab.flags() == (a.flags() | b.flags())
		}
	}
}

fn test_semilattice_exhaustive_associativity_triples() ! {
	base := build_all_canonical_qualities()!
	defer {
		unsafe { base.free() }
	}
	flag_samples := [
		flag_none,
		flag_synthetic,
		flag_interpolated,
		flag_extrapolated,
		flag_clamped,
		flag_filtered,
		flag_substituted,
		flag_all_known,
	]!

	mut flagged := []Quality{cap: base.len}
	defer {
		unsafe { flagged.free() }
	}
	for i, q in base {
		flagged << q.with_flags(flag_samples[i % flag_samples.len])!
	}

	for a in flagged {
		for b in flagged {
			ab := combine(a, b)!
			for c in flagged {
				bc := combine(b, c)!
				lhs := combine(ab, c)!
				rhs := combine(a, bc)!
				assert lhs == rhs
			}
		}
	}
}

fn test_mark_stale_exhaustive_monotonicity_and_validation() ! {
	base := build_all_canonical_qualities()!
	defer {
		unsafe { base.free() }
	}
	for i, q0 in base {
		flg := if (i & 1) == 0 { flag_synthetic | flag_filtered } else { flag_clamped }
		q := q0.with_flags(flg)!
		for r in all_reasons {
			if r == .unset || r == .ok {
				if _ := q.mark_stale(r) {
					assert false
				} else {
					assert errors.code_of(err) == err_invalid_reason
					assert errors.category_of(err) == .invalid_input
					errors.destroy_error(err)
				}
				continue
			}
			res := q.mark_stale(r)!
			assert res.flags() == q.flags()
			assert res.severity() >= q.severity()
			if q.status() == .valid || q.status() == .uncertain {
				assert res.status() == .stale
				assert res.reason() == r
			} else {
				assert res == q
			}
		}
	}
}
