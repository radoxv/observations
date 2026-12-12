module quality

import base.errors

fn test_zero_value_fails_closed() {
	z := Quality{}
	assert !z.is_valid()
	assert z.status() == .unset
	assert z.reason() == .unset
	assert z.flags() == 0
	assert z.severity() == 0
	assert !z.has_value()
	assert !z.is_nominal()
	assert !z.is_uncertain()
	assert !z.is_stale()
	assert !z.is_unknown()
	assert !z.is_bad()
	assert !z.has_flag(flag_synthetic)
	assert !z.has_flag(flag_none)

	// Receiver validation takes precedence over argument validation on uninitialized Quality.
	if _ := z.is_usable(.valid_only) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := z.is_usable(.unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := z.with_flags(flag_synthetic) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := z.mark_stale(.expired) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := z.mark_stale(.ok) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := combine(z, valid()) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := combine(valid(), z) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_corrupted_struct_invariants_fail_closed() {
	corrupted := [
		Quality{
			st:  .valid
			rsn: .no_data
			flg: flag_none
		},
		Quality{
			st:  .uncertain
			rsn: .ok
			flg: flag_none
		},
		Quality{
			st:  .valid
			rsn: .ok
			flg: u32(1) << 6
		},
		Quality{
			st:  .unset
			rsn: .ok
			flg: flag_none
		},
		Quality{
			st:  .bad
			rsn: .unset
			flg: flag_none
		},
	]!
	for q in corrupted {
		assert !q.is_valid()
		assert q.severity() == 0
		assert !q.has_value()
		assert !q.has_flag(flag_synthetic)
		if _ := q.is_usable(.allow_degraded) {
			assert false
		} else {
			assert errors.code_of(err) == err_uninitialized
			assert errors.category_of(err) == .invalid_input
			errors.destroy_error(err)
		}
		if _ := q.with_flags(flag_filtered) {
			assert false
		} else {
			assert errors.code_of(err) == err_uninitialized
			assert errors.category_of(err) == .invalid_input
			errors.destroy_error(err)
		}
		if _ := q.mark_stale(.expired) {
			assert false
		} else {
			assert errors.code_of(err) == err_uninitialized
			assert errors.category_of(err) == .invalid_input
			errors.destroy_error(err)
		}
	}
}

fn test_constructors_and_predicates() ! {
	v := valid()
	assert v.is_valid()
	assert v.status() == .valid
	assert v.reason() == .ok
	assert v.flags() == flag_none
	assert v.severity() == 1
	assert v.has_value()
	assert v.is_nominal()
	assert !v.is_uncertain()
	assert !v.is_stale()
	assert !v.is_unknown()
	assert !v.is_bad()

	vf := valid_with_flags(flag_synthetic | flag_filtered)!
	assert vf.is_valid()
	assert vf.is_nominal()
	assert vf.flags() == (flag_synthetic | flag_filtered)
	assert vf.has_flag(flag_synthetic)
	assert vf.has_flag(flag_filtered)
	assert vf.has_flag(flag_synthetic | flag_filtered)
	assert !vf.has_flag(flag_clamped)
	assert !vf.has_flag(flag_synthetic | flag_clamped)
	assert !vf.has_flag(flag_none)
	assert !vf.has_flag(u32(1) << 10)

	vall := valid_with_flags(flag_all_known)!
	assert vall.flags() == flag_all_known
	assert vall.has_flag(flag_all_known)

	qu := uncertain(.uncalibrated)!
	assert qu.is_valid()
	assert qu.status() == .uncertain
	assert qu.reason() == .uncalibrated
	assert qu.severity() == 2
	assert qu.has_value()
	assert qu.is_uncertain()
	assert !qu.is_nominal()

	qs := stale(.expired)!
	assert qs.is_valid()
	assert qs.status() == .stale
	assert qs.reason() == .expired
	assert qs.severity() == 3
	assert qs.has_value()
	assert qs.is_stale()

	qunk := unknown(.no_data)!
	assert qunk.is_valid()
	assert qunk.status() == .unknown
	assert qunk.reason() == .no_data
	assert qunk.severity() == 4
	assert !qunk.has_value()
	assert qunk.is_unknown()

	qb := bad(.sensor_fault)!
	assert qb.is_valid()
	assert qb.status() == .bad
	assert qb.reason() == .sensor_fault
	assert qb.severity() == 5
	assert !qb.has_value()
	assert qb.is_bad()
}

fn test_constructor_negative_cases() {
	// err_invalid_status (200101)
	if _ := new_quality(.unset, .no_data, flag_none) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_status
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// err_invalid_reason (200102): .unset reason
	if _ := new_quality(.valid, .unset, flag_none) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_reason
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// err_invalid_reason (200102): .valid with non-.ok reason
	if _ := new_quality(.valid, .expired, flag_none) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_reason
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	// err_invalid_reason (200102): non-.valid with .ok reason
	non_valid_statuses := [Status.uncertain, .stale, .unknown, .bad]!
	for st in non_valid_statuses {
		if _ := new_quality(st, .ok, flag_none) {
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_reason
			assert errors.category_of(err) == .invalid_input
			errors.destroy_error(err)
		}
	}

	if _ := uncertain(.unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_reason
		errors.destroy_error(err)
	}
	if _ := uncertain(.ok) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_reason
		errors.destroy_error(err)
	}
	if _ := stale(.ok) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_reason
		errors.destroy_error(err)
	}
	if _ := unknown(.ok) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_reason
		errors.destroy_error(err)
	}
	if _ := bad(.ok) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_reason
		errors.destroy_error(err)
	}

	// err_invalid_flags (200105)
	bad_masks := [u32(1) << 6, u32(1) << 31, ~flag_all_known, flag_synthetic | (u32(1) << 7)]!
	for mask in bad_masks {
		if _ := new_quality(.valid, .ok, mask) {
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_flags
			assert errors.category_of(err) == .invalid_input
			errors.destroy_error(err)
		}
		if _ := valid_with_flags(mask) {
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_flags
			assert errors.category_of(err) == .invalid_input
			errors.destroy_error(err)
		}
		if _ := valid().with_flags(mask) {
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_flags
			assert errors.category_of(err) == .invalid_input
			errors.destroy_error(err)
		}
	}
}

fn test_usability_matrix_and_invalid_policy() ! {
	qu := uncertain(.uncalibrated)!
	qs := stale(.expired)!
	qk := unknown(.no_data)!
	qb := bad(.sensor_fault)!
	qv := valid()

	// valid_only: {valid}
	assert qv.is_usable(.valid_only)! == true
	assert qu.is_usable(.valid_only)! == false
	assert qs.is_usable(.valid_only)! == false
	assert qk.is_usable(.valid_only)! == false
	assert qb.is_usable(.valid_only)! == false

	// allow_uncertain: {valid, uncertain}
	assert qv.is_usable(.allow_uncertain)! == true
	assert qu.is_usable(.allow_uncertain)! == true
	assert qs.is_usable(.allow_uncertain)! == false
	assert qk.is_usable(.allow_uncertain)! == false
	assert qb.is_usable(.allow_uncertain)! == false

	// allow_stale: {valid, stale}
	assert qv.is_usable(.allow_stale)! == true
	assert qu.is_usable(.allow_stale)! == false
	assert qs.is_usable(.allow_stale)! == true
	assert qk.is_usable(.allow_stale)! == false
	assert qb.is_usable(.allow_stale)! == false

	// allow_degraded: {valid, uncertain, stale}
	assert qv.is_usable(.allow_degraded)! == true
	assert qu.is_usable(.allow_degraded)! == true
	assert qs.is_usable(.allow_degraded)! == true
	assert qk.is_usable(.allow_degraded)! == false
	assert qb.is_usable(.allow_degraded)! == false

	// .unset policy fails closed with err_invalid_policy (200103)
	for q in [qv, qu, qs, qk, qb]! {
		if _ := q.is_usable(.unset) {
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_policy
			assert errors.category_of(err) == .invalid_input
			errors.destroy_error(err)
		}
	}
}

fn test_with_flags_and_mark_stale() ! {
	qv := valid_with_flags(flag_synthetic)!.with_flags(flag_clamped | flag_filtered)!
	assert qv.status() == .valid
	assert qv.reason() == .ok
	assert qv.flags() == (flag_synthetic | flag_clamped | flag_filtered)

	// mark_stale on .valid and .uncertain transitions to .stale(reason) and preserves flags
	sv := qv.mark_stale(.expired)!
	assert sv.status() == .stale
	assert sv.reason() == .expired
	assert sv.flags() == qv.flags()

	qu := uncertain(.insufficient_samples)!.with_flags(flag_interpolated)!
	su := qu.mark_stale(.comm_loss)!
	assert su.status() == .stale
	assert su.reason() == .comm_loss
	assert su.flags() == flag_interpolated

	// mark_stale on .stale, .unknown, .bad preserves original status, reason, and flags
	qs := stale(.clock_skew)!.with_flags(flag_extrapolated)!
	assert qs.mark_stale(.expired)! == qs

	qk := unknown(.no_data)!.with_flags(flag_substituted)!
	assert qk.mark_stale(.expired)! == qk

	qb := bad(.model_diverged)!.with_flags(flag_clamped)!
	assert qb.mark_stale(.expired)! == qb

	// mark_stale MUST reject .unset and .ok EVEN on .stale, .unknown, .bad
	for q in [qv, qu, qs, qk, qb]! {
		for bad_r in [Reason.unset, .ok]! {
			if _ := q.mark_stale(bad_r) {
				assert false
			} else {
				assert errors.code_of(err) == err_invalid_reason
				assert errors.category_of(err) == .invalid_input
				errors.destroy_error(err)
			}
		}
	}
}

fn test_combine_severity_and_tie_breaking() ! {
	qv := valid()
	qu := uncertain(.uncalibrated)!.with_flags(flag_filtered)!
	qs := stale(.expired)!.with_flags(flag_interpolated)!
	qk := unknown(.no_data)!
	qb := bad(.sensor_fault)!.with_flags(flag_substituted)!

	// Identity
	assert combine(qu, qv)! == qu
	assert combine(qv, qu)! == qu

	// Higher severity wins and flags OR
	c_us := combine(qu, qs)!
	assert c_us.status() == .stale
	assert c_us.reason() == .expired
	assert c_us.flags() == (flag_filtered | flag_interpolated)

	c_kb := combine(qk, qb)!
	assert c_kb.status() == .bad
	assert c_kb.reason() == .sensor_fault
	assert c_kb.flags() == flag_substituted

	// Tie-breaking on equal severity: deterministic max(int(a.rsn), int(b.rsn))
	q1 := uncertain(.no_data)! // smaller enum int
	q2 := uncertain(.model_diverged)! // larger enum int
	assert int(Reason.no_data) < int(Reason.model_diverged)
	t12 := combine(q1, q2)!
	t21 := combine(q2, q1)!
	assert t12 == t21
	assert t12.status() == .uncertain
	assert t12.reason() == .model_diverged
}
