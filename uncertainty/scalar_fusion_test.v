module uncertainty

import math
import base.errors

fn expect_sf_err(err IError, expected int) {
	c := errors.code_of(err)
	cat := errors.category_of(err)
	errors.destroy_error(err)
	assert c == expected
	assert cat == .invalid_input
}

fn test_scalar_fusion_batch_validation_and_negative_cases() ! {
	empty := []f64{}
	one := [10.0]
	two := [10.0, 20.0]
	zero_s := [1.0, 0.0]
	neg_s := [1.0, -0.5]
	nan_m := [1.0, math.nan()]
	inf_s := [1.0, math.inf(1)]
	defer {
		unsafe {
			empty.free()
			one.free()
			two.free()
			zero_s.free()
			neg_s.free()
			nan_m.free()
			inf_s.free()
		}
	}

	if _, _ := fuse_scalar_gaussian_batch(empty, empty) {
		assert false
	} else {
		expect_sf_err(err, err_invalid_dimension)
	}
	if _, _ := fuse_scalar_gaussian_batch(one, two) {
		assert false
	} else {
		expect_sf_err(err, err_dimension_mismatch)
	}
	if _, _ := fuse_scalar_gaussian_batch(two, zero_s) {
		assert false
	} else {
		expect_sf_err(err, err_zero_variance)
	}
	if _, _ := fuse_scalar_gaussian_batch(two, neg_s) {
		assert false
	} else {
		expect_sf_err(err, err_negative_uncertainty)
	}
	if _, _ := fuse_scalar_gaussian_batch(nan_m, two) {
		assert false
	} else {
		expect_sf_err(err, err_nan_or_inf)
	}
	if _, _ := fuse_scalar_gaussian_batch(two, inf_s) {
		assert false
	} else {
		expect_sf_err(err, err_nan_or_inf)
	}

	// Single-element batch returns bit-exact (mean, sigma), including sigma == max_f64
	one_s25 := [2.5]
	one_s1 := [1.0]
	one_s_irr := [0.3]
	one_s_max := [math.max_f64]
	defer {
		unsafe {
			one_s25.free()
			one_s1.free()
			one_s_irr.free()
			one_s_max.free()
		}
	}
	m1, s1 := fuse_scalar_gaussian_batch(one, one_s25)!
	assert math.f64_bits(m1) == math.f64_bits(10.0)
	assert math.f64_bits(s1) == math.f64_bits(2.5)
	m_irr, s_irr := fuse_scalar_gaussian_batch(one, one_s_irr)!
	assert math.f64_bits(m_irr) == math.f64_bits(10.0)
	assert math.f64_bits(s_irr) == math.f64_bits(0.3)
	m_max, s_max := fuse_scalar_gaussian_batch(one, one_s_max)!
	assert math.f64_bits(m_max) == math.f64_bits(10.0)
	assert math.f64_bits(s_max) == math.f64_bits(math.max_f64)

	// Subnormal fused std underflow to exact 0.0 fails closed with err_overflow
	sub4_m := [1.0, 2.0, 3.0, 4.0]
	sub4_s := [5e-324, 5e-324, 5e-324, 5e-324]
	defer {
		unsafe {
			sub4_m.free()
			sub4_s.free()
		}
	}
	if _, _ := fuse_scalar_gaussian_batch(sub4_m, sub4_s) {
		assert false
	} else {
		expect_sf_err(err, err_overflow)
	}

	// Overflow-safe block-64 eligibility at max_int boundary (no signed i + 64 wrap)
	assert sf_can_use_block64(0, 0, 64)
	assert !sf_can_use_block64(0, 0, 63)
	assert !sf_can_use_block64(64, max_int - 63, max_int)
	assert sf_can_use_block64(0, max_int - 64, max_int)

	// Partition validation: negative start, uninitialized part, gap/non-zero start, overlap
	mut uninit := ScalarFusionPart{}
	assert !uninit.is_valid()
	assert uninit.len() == 0
	assert uninit.start_index() == -1
	assert uninit.end_index() == -1
	uninit.destroy()
	uninit.destroy()

	if mut p := reduce_scalar_gaussian_partition(one, one, -1) {
		p.destroy()
		assert false
	} else {
		expect_sf_err(err, err_invalid_dimension)
	}
	if mut p := reduce_scalar_gaussian_partition(one, one, max_int) {
		p.destroy()
		assert false
	} else {
		expect_sf_err(err, err_overflow)
	}

	mut empty_parts := []ScalarFusionPart{}
	defer {
		unsafe { empty_parts.free() }
	}
	if _, _ := finalize_scalar_gaussian_partitions(empty_parts) {
		assert false
	} else {
		expect_sf_err(err, err_invalid_dimension)
	}

	mut uninit_parts := [ScalarFusionPart{}]
	defer {
		unsafe { uninit_parts.free() }
	}
	if _, _ := finalize_scalar_gaussian_partitions(uninit_parts) {
		assert false
	} else {
		expect_sf_err(err, err_uninitialized)
	}

	// Non-zero start index rejected
	mut p_late := reduce_scalar_gaussian_partition(one, one_s1, 1)!
	defer {
		p_late.destroy()
	}
	mut bad_start := [p_late]
	defer {
		unsafe { bad_start.free() }
	}
	if _, _ := finalize_scalar_gaussian_partitions(bad_start) {
		assert false
	} else {
		expect_sf_err(err, err_dimension_mismatch)
	}

	// Gap between [0..1) and [2..3) rejected
	mut p0 := reduce_scalar_gaussian_partition(one, one_s1, 0)!
	defer {
		p0.destroy()
	}
	mut p2 := reduce_scalar_gaussian_partition(one, one_s1, 2)!
	defer {
		p2.destroy()
	}
	mut gap_parts := [p0, p2]
	defer {
		unsafe { gap_parts.free() }
	}
	if _, _ := finalize_scalar_gaussian_partitions(gap_parts) {
		assert false
	} else {
		expect_sf_err(err, err_dimension_mismatch)
	}
}

fn check_perm_split(p_vec []f64, s_three []f64) ! {
	mp, sp := fuse_scalar_gaussian_batch(p_vec, s_three)!
	assert math.abs(mp - 14.0) < 1e-14
	assert math.abs(sp - 5.77350269189625731e-01) < 1e-15
	mut part_a := reduce_scalar_gaussian_partition(p_vec[0..2], s_three[0..2], 0)!
	defer {
		part_a.destroy()
	}
	mut part_b := reduce_scalar_gaussian_partition(p_vec[2..3], s_three[2..3], 2)!
	defer {
		part_b.destroy()
	}
	mut pair_parts := [part_a, part_b]
	defer {
		unsafe { pair_parts.free() }
	}
	mp_split, sp_split := finalize_scalar_gaussian_partitions(pair_parts)!
	assert math.f64_bits(mp_split) == math.f64_bits(mp)
	assert math.f64_bits(sp_split) == math.f64_bits(sp)
}

fn test_scalar_fusion_batch_multiprecision_decimal_oracle_vectors() ! {
	// Independent 120-digit Python Decimal multiprecision reference vectors,
	// including both Adv counterexamples and extreme dynamic ranges.
	// 1. Adv CE1: (0, 1) + (1e308, 1e200) -> naive (sigma_min/sigma_i)^2 underflows to 0!
	ce1_m := [0.0, 1e308]
	ce1_s := [1.0, 1e200]
	defer {
		unsafe {
			ce1_m.free()
			ce1_s.free()
		}
	}
	m1, s1 := fuse_scalar_gaussian_batch(ce1_m, ce1_s)!
	assert math.abs(m1 - 9.99999999999999988e-93) / 1e-92 < 1e-15
	assert math.abs(s1 - 1.0) < 1e-15

	// 2. Adv CE1b: (1e-300, 1e-100) + (1e300, 1e100) -> 1e-100 dominates despite 1e-200 ratio
	ce1b_m := [1e-300, 1e300]
	ce1b_s := [1e-100, 1e100]
	defer {
		unsafe {
			ce1b_m.free()
			ce1b_s.free()
		}
	}
	m1b, s1b := fuse_scalar_gaussian_batch(ce1b_m, ce1b_s)!
	assert math.abs(m1b - 1.00000000000000002e-100) / 1e-100 < 1e-15
	assert math.abs(s1b - 1.00000000000000002e-100) / 1e-100 < 1e-15

	// 3. Adv CE1c: (0, 1e-100) + (1e308, 1e70) -> 1e-32
	ce1c_m := [0.0, 1e308]
	ce1c_s := [1e-100, 1e70]
	defer {
		unsafe {
			ce1c_m.free()
			ce1c_s.free()
		}
	}
	m1c, s1c := fuse_scalar_gaussian_batch(ce1c_m, ce1c_s)!
	assert math.abs(m1c - 9.99999999999999919e-33) / 1e-32 < 1e-15
	assert math.abs(s1c - 1.00000000000000002e-100) / 1e-100 < 1e-15

	// 4. Adv CE2: (-1e308, 1) + (+1e308, 1) -> x_i - x_ref overflows, true mean = 0.0
	ce2_m := [-1e308, 1e308]
	ce2_s := [1.0, 1.0]
	defer {
		unsafe {
			ce2_m.free()
			ce2_s.free()
		}
	}
	m2, s2 := fuse_scalar_gaussian_batch(ce2_m, ce2_s)!
	assert m2 == 0.0
	assert math.abs(s2 - 7.07106781186547573e-01) < 1e-15

	// 5. B3: ALL 6 permutations of (-1e308, +1e308, 42.0) AND distant (-1e308, 1e-250, +1e308)
	// survive >110-bit exponent separation via multi-band ExpSum AND stay bit-exact across splits!
	perms := [
		[-1e308, 1e308, 42.0],
		[-1e308, 42.0, 1e308],
		[42.0, -1e308, 1e308],
		[42.0, 1e308, -1e308],
		[1e308, -1e308, 42.0],
		[1e308, 42.0, -1e308],
	]
	s_three := [1.0, 1.0, 1.0]
	defer {
		for k := 0; k < perms.len; k++ {
			unsafe { perms[k].free() }
		}
		unsafe {
			perms.free()
			s_three.free()
		}
	}
	for p_vec in perms {
		check_perm_split(p_vec, s_three)!
	}
	tiny_mid := [-1e308, 1e-250, 1e308]
	defer {
		unsafe { tiny_mid.free() }
	}
	mtm, _ := fuse_scalar_gaussian_batch(tiny_mid, s_three)!
	assert math.abs(mtm - (1e-250 / 3.0)) / (1e-250 / 3.0) < 1e-14

	// 6. Tiny x with large sigma (fast-path guard check: 1e-250 / 1e120 would underflow without guard!)
	tx_m := [1e-250, 3e-250]
	tx_s := [1e60, 1e60]
	defer {
		unsafe {
			tx_m.free()
			tx_s.free()
		}
	}
	mtx, stx := fuse_scalar_gaussian_batch(tx_m, tx_s)!
	assert math.abs(mtx - 2.00000000000000011e-250) / 2e-250 < 1e-15
	assert math.abs(stx - 7.07106781186547527e+59) / 7e59 < 1e-15

	// 7. Extreme small and extreme large sigmas (1e-308 and 1e307)
	sub_m := [10.0, 20.0]
	sub_s := [1e-308, 2e-308]
	huge_s := [1e307, 2e307]
	defer {
		unsafe {
			sub_m.free()
			sub_s.free()
			huge_s.free()
		}
	}
	msub, ssub := fuse_scalar_gaussian_batch(sub_m, sub_s)!
	assert math.abs(msub - 12.0) < 1e-14
	assert math.abs(ssub - 8.94427190999916028e-309) / 8.944e-309 < 1e-14
	mhuge, shuge := fuse_scalar_gaussian_batch(sub_m, huge_s)!
	assert math.abs(mhuge - 12.0) < 1e-14
	assert math.abs(shuge - 8.94427190999915922e+306) / 8.944e306 < 1e-14

	// 8. Non-adjacent 1e16 cancellation: (1e16,1), (1,1), (-1e16,1), (2,2), (3,3) -> 6/11
	c5_m := [1e16, 1.0, -1e16, 2.0, 3.0]
	c5_s := [1.0, 1.0, 1.0, 2.0, 3.0]
	defer {
		unsafe {
			c5_m.free()
			c5_s.free()
		}
	}
	mc5, sc5 := fuse_scalar_gaussian_batch(c5_m, c5_s)!
	assert math.abs(mc5 - 5.45454545454545414e-01) < 1e-14
	assert math.abs(sc5 - 5.45454545454545414e-01) < 1e-14

	// 9. Mixed cancellation + huge-value outlier with huge sigma
	mw_m := [1e15 + 0.3, -1e15 + 0.7, 5.0, 1e300]
	mw_s := [1.5, 1.5, 0.5, 1e160]
	defer {
		unsafe {
			mw_m.free()
			mw_s.free()
		}
	}
	mmw, smw := fuse_scalar_gaussian_batch(mw_m, mw_s)!
	assert math.abs(mmw - 4.18181818181818166e+00) < 1e-14
	assert math.abs(smw - 4.52267016866645444e-01) < 1e-14

	// 10. Adv #8: multi-tier cancellation across 3 bands [2^150, 2^96, 2^55, 8, -2^150, -2^96, -2^55, 0] -> exact 1.0
	mt_m := [math.ldexp(1.0, 150), math.ldexp(1.0, 96), math.ldexp(1.0, 55), 8.0,
		-math.ldexp(1.0, 150), -math.ldexp(1.0, 96), -math.ldexp(1.0, 55), 0.0]
	mt_s := [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
	defer {
		unsafe {
			mt_m.free()
			mt_s.free()
		}
	}
	mmt, _ := fuse_scalar_gaussian_batch(mt_m, mt_s)!
	assert mmt == 1.0

	// 11. Adv-R2 #6: exact 2-element weighted cancellation [2^900, -169*2^900] with stds [1, 13] -> exact 0.0
	// Bit-exact across whole batch and split [0..1)+[1..2).
	w2_m := [math.ldexp(1.0, 900), -169.0 * math.ldexp(1.0, 900)]
	w2_s := [1.0, 13.0]
	defer {
		unsafe {
			w2_m.free()
			w2_s.free()
		}
	}
	mw2, sw2 := fuse_scalar_gaussian_batch(w2_m, w2_s)!
	assert mw2 == 0.0
	mut wp0 := reduce_scalar_gaussian_partition(w2_m[0..1], w2_s[0..1], 0)!
	defer {
		wp0.destroy()
	}
	mut wp1 := reduce_scalar_gaussian_partition(w2_m[1..2], w2_s[1..2], 1)!
	defer {
		wp1.destroy()
	}
	mut wparts := [wp0, wp1]
	defer {
		unsafe { wparts.free() }
	}
	mw2_p, sw2_p := finalize_scalar_gaussian_partitions(wparts)!
	assert math.f64_bits(mw2_p) == math.f64_bits(mw2)
	assert math.f64_bits(sw2_p) == math.f64_bits(sw2)

	// 12. Adv-R4 #3: 3-element weighted cancellation [2^900, -169*2^900, 1] with stds [1, 13, 1] -> exact 169/339
	w3_m := [math.ldexp(1.0, 900), -169.0 * math.ldexp(1.0, 900), 1.0]
	w3_s := [1.0, 13.0, 1.0]
	defer {
		unsafe {
			w3_m.free()
			w3_s.free()
		}
	}
	mw3, _ := fuse_scalar_gaussian_batch(w3_m, w3_s)!
	exp_w3 := 169.0 / 339.0
	assert math.abs(mw3 - exp_w3) < 1e-15

	// 13. Adv-R5 #3: equal non-dyadic sigmas [3, 3, 3] with exact canceling means [1, 4, -5]*2^900 -> exact 0.0
	eq3_m := [math.ldexp(1.0, 900), 4.0 * math.ldexp(1.0, 900), -5.0 * math.ldexp(1.0, 900)]
	eq3_s := [3.0, 3.0, 3.0]
	defer {
		unsafe {
			eq3_m.free()
			eq3_s.free()
		}
	}
	meq3, seq3 := fuse_scalar_gaussian_batch(eq3_m, eq3_s)!
	assert meq3 == 0.0
	assert math.abs(seq3 - (3.0 / math.sqrt(3.0))) < 1e-14
	mut eqp0 := reduce_scalar_gaussian_partition(eq3_m[0..1], eq3_s[0..1], 0)!
	defer {
		eqp0.destroy()
	}
	mut eqp1 := reduce_scalar_gaussian_partition(eq3_m[1..3], eq3_s[1..3], 1)!
	defer {
		eqp1.destroy()
	}
	mut eqparts := [eqp0, eqp1]
	defer {
		unsafe { eqparts.free() }
	}
	meq3_p, seq3_p := finalize_scalar_gaussian_partitions(eqparts)!
	assert math.f64_bits(meq3_p) == math.f64_bits(meq3)
	assert math.f64_bits(seq3_p) == math.f64_bits(seq3)

	// 14. Adv-R6 HIGH #2: mixed partitions with equal-sigma canceling subgroup
	// [2^900, 4*2^900, -5*2^900, 0] with sigmas [3, 3, 3, 1] -> exact 0.0 across all splits!
	mix_m := [math.ldexp(1.0, 900), 4.0 * math.ldexp(1.0, 900), -5.0 * math.ldexp(1.0, 900), 0.0]
	mix_s := [3.0, 3.0, 3.0, 1.0]
	defer {
		unsafe {
			mix_m.free()
			mix_s.free()
		}
	}
	mmix, smix := fuse_scalar_gaussian_batch(mix_m, mix_s)!
	assert math.f64_bits(mmix) == math.f64_bits(0.0)
	assert math.abs(smix - (math.sqrt(3.0) / 2.0)) < 1e-14
	mut mp0 := reduce_scalar_gaussian_partition(mix_m[0..3], mix_s[0..3], 0)!
	defer {
		mp0.destroy()
	}
	mut mp1 := reduce_scalar_gaussian_partition(mix_m[3..4], mix_s[3..4], 3)!
	defer {
		mp1.destroy()
	}
	mut mparts := [mp0, mp1]
	defer {
		unsafe { mparts.free() }
	}
	mmix_p, smix_p := finalize_scalar_gaussian_partitions(mparts)!
	assert math.f64_bits(mmix_p) == math.f64_bits(mmix)
	assert math.f64_bits(smix_p) == math.f64_bits(smix)

	// 15. Adv-R6 LOW #1: exact sticky-bit rounding [4, 2^-51, 2^-200, 0] -> nextafter(1.0, +inf)
	// and canonical +0.0 across permutations of [-0.0, +0.0, +0.0].
	stk_m := [4.0, math.ldexp(1.0, -51), math.ldexp(1.0, -200), 0.0]
	stk_s := [3.0, 3.0, 3.0, 3.0]
	defer {
		unsafe {
			stk_m.free()
			stk_s.free()
		}
	}
	mstk, _ := fuse_scalar_gaussian_batch(stk_m, stk_s)!
	assert math.f64_bits(mstk) == math.f64_bits(math.nextafter(1.0, math.inf(1)))
	zneg_m := [-0.0, 0.0, 0.0]
	zpos_m := [0.0, -0.0, 0.0]
	z_s := [1.0, 1.0, 1.0]
	defer {
		unsafe {
			zneg_m.free()
			zpos_m.free()
			z_s.free()
		}
	}
	mz1, _ := fuse_scalar_gaussian_batch(zneg_m, z_s)!
	mz2, _ := fuse_scalar_gaussian_batch(zpos_m, z_s)!
	assert math.f64_bits(mz1) == math.f64_bits(0.0)
	assert math.f64_bits(mz2) == math.f64_bits(0.0)
}
