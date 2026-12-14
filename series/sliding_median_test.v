module series

import math
import base.errors

fn expect_median_err(err IError, expected_code int, expected_cat errors.Code) {
	c := errors.code_of(err)
	cat := errors.category_of(err)
	errors.destroy_error(err)
	assert c == expected_code
	assert cat == expected_cat
}

fn test_sliding_median_config_and_uninitialized() ! {
	zero_cfg := SlidingMedianConfig{}
	if _ := zero_cfg.validate() {
		assert false
	} else {
		expect_median_err(err, err_invalid_config, .invalid_input)
	}

	neg_cfg := SlidingMedianConfig{
		window_size: -5
	}
	if _ := neg_cfg.validate() {
		assert false
	} else {
		expect_median_err(err, err_invalid_config, .invalid_input)
	}

	too_big := SlidingMedianConfig{
		window_size: max_window_capacity + 1
	}
	if mut sm := new_sliding_median(too_big) {
		sm.destroy()
		assert false
	} else {
		expect_median_err(err, err_invalid_config, .invalid_input)
	}

	// Zero-value MedianSlot fails closed
	zero_slot := MedianSlot{}
	assert !zero_slot.is_valid()
	assert zero_slot.slot_index() == -1
	assert zero_slot.generation() == 0
	assert !zero_slot.equals(zero_slot)

	// Uninitialized SlidingMedian fails closed on all operations
	mut uninit := SlidingMedian{}
	assert !uninit.is_valid()
	assert uninit.len() == 0
	assert uninit.cap() == 0
	assert uninit.is_empty()
	assert !uninit.is_full()
	assert uninit.evicted_count() == 0
	assert !uninit.contains_slot(zero_slot)
	assert uninit.pop_oldest() == none

	if _ := uninit.median() {
		assert false
	} else {
		expect_median_err(err, err_uninitialized, .invalid_input)
	}
	if _ := uninit.push(1.0) {
		assert false
	} else {
		expect_median_err(err, err_uninitialized, .invalid_input)
	}
	if _ := uninit.push_slot(1.0) {
		assert false
	} else {
		expect_median_err(err, err_uninitialized, .invalid_input)
	}
	if _ := uninit.value_of(zero_slot) {
		assert false
	} else {
		expect_median_err(err, err_uninitialized, .invalid_input)
	}
	if _ := uninit.remove(zero_slot) {
		assert false
	} else {
		expect_median_err(err, err_uninitialized, .invalid_input)
	}
	uninit.clear()
	uninit.destroy()
	uninit.destroy()
}

fn test_sliding_median_empty_and_non_finite_error_atomicity() ! {
	mut sm := new_sliding_median(SlidingMedianConfig{
		window_size: 3
	})!
	defer {
		sm.destroy()
	}
	assert sm.is_valid()
	assert sm.cap() == 3
	assert sm.len() == 0
	assert sm.is_empty()
	assert !sm.is_full()

	// Empty window median fails closed
	if _ := sm.median() {
		assert false
	} else {
		expect_median_err(err, err_insufficient_samples, .invalid_input)
	}

	// Non-finite rejected on empty window
	if _ := sm.push(math.nan()) {
		assert false
	} else {
		expect_median_err(err, err_nan_or_inf, .invalid_input)
	}
	assert sm.is_empty()

	s0 := sm.push_slot(10.0)!
	s1 := sm.push_slot(30.0)!
	assert sm.len() == 2
	assert sm.median()! == 20.0

	// Non-finite rejected atomically on partial window
	bad_vals := [math.nan(), math.inf(1), math.inf(-1)]!
	for bv in bad_vals {
		if _ := sm.push(bv) {
			assert false
		} else {
			expect_median_err(err, err_nan_or_inf, .invalid_input)
		}
		assert sm.len() == 2
		assert sm.evicted_count() == 0
		assert sm.median()! == 20.0
		assert sm.contains_slot(s0)
		assert sm.contains_slot(s1)
	}

	// Fill window and verify error atomicity on full window (no spurious eviction!)
	s2 := sm.push_slot(20.0)!
	assert sm.is_full()
	assert sm.median()! == 20.0
	for bv in bad_vals {
		if _ := sm.push_slot(bv) {
			assert false
		} else {
			expect_median_err(err, err_nan_or_inf, .invalid_input)
		}
		assert sm.len() == 3
		assert sm.evicted_count() == 0
		assert sm.median()! == 20.0
		assert sm.contains_slot(s0) && sm.contains_slot(s1) && sm.contains_slot(s2)
	}

	// Destroyed SlidingMedian fails closed and destroy() is idempotent
	sm.destroy()
	sm.destroy()
	assert !sm.is_valid()
	if _ := sm.median() {
		assert false
	} else {
		expect_median_err(err, err_uninitialized, .invalid_input)
	}
}

fn test_sliding_median_window_sizes_parity_and_duplicates() ! {
	// W = 1
	mut w1 := new_sliding_median(SlidingMedianConfig{
		window_size: 1
	})!
	defer {
		w1.destroy()
	}
	w1.push(42.5)!
	assert w1.is_full()
	assert w1.median()! == 42.5
	assert w1.evicted_count() == 0
	w1.push(-7.25)!
	assert w1.len() == 1
	assert w1.evicted_count() == 1
	assert w1.median()! == -7.25
	assert w1.pop_oldest() or { 0.0 } == -7.25
	assert w1.is_empty()
	if _ := w1.median() {
		assert false
	} else {
		expect_median_err(err, err_insufficient_samples, .invalid_input)
	}

	// W = 2 (exercises lo_len == 0 && hi_len == 1 transition & root swap!)
	mut w2 := new_sliding_median(SlidingMedianConfig{
		window_size: 2
	})!
	defer {
		w2.destroy()
	}
	w2.push(10.0)!
	assert w2.median()! == 10.0
	w2.push(20.0)!
	assert w2.median()! == 15.0
	// Evict 10 (from lo), replace with 30 -> must swap roots to lo=[20], hi=[30]
	w2.push(30.0)!
	assert w2.median()! == 25.0
	// Evict 20 (from lo), replace with 5 -> lo=[5], hi=[30]
	w2.push(5.0)!
	assert w2.median()! == 17.5
	// Evict 30 (from hi), replace with 1 -> must swap roots to lo=[1], hi=[5]
	w2.push(1.0)!
	assert w2.median()! == 3.0

	// W = 4 with heavy duplicates and all-equal window
	mut w4 := new_sliding_median(SlidingMedianConfig{
		window_size: 4
	})!
	defer {
		w4.destroy()
	}
	seq := [5.0, 5.0, 5.0, 5.0, 1.0, 9.0, 5.0, 20.0]!
	expected := [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 7.0]!
	for i, x in seq {
		w4.push(x)!
		assert w4.median()! == expected[i]
	}
	assert w4.len() == 4
	assert w4.evicted_count() == 4
}

fn test_sliding_median_overflow_safe_midpoint_and_subnormals() ! {
	mut sm := new_sliding_median(SlidingMedianConfig{
		window_size: 2
	})!
	defer {
		sm.destroy()
	}

	// Opposite-sign extremes: lo = -1e308, hi = +1e308 (hi - lo would overflow!)
	sm.push(-1e308)!
	sm.push(1e308)!
	m_opp := sm.median()!
	assert math.is_finite(m_opp)
	assert m_opp == 0.0

	// Opposite-sign max_f64 extremes
	sm.clear()
	sm.push(-math.max_f64)!
	sm.push(math.max_f64)!
	m_max_opp := sm.median()!
	assert math.is_finite(m_max_opp)
	assert m_max_opp == 0.0

	// Opposite-sign asymmetric extremes
	sm.clear()
	sm.push(-1e308)!
	sm.push(0.5e308)!
	m_asym := sm.median()!
	assert math.is_finite(m_asym)
	assert math.abs(m_asym - (-0.25e308)) <= 1e295

	// Same-sign large values: lo + hi would overflow!
	sm.clear()
	sm.push(1e308)!
	sm.push(1.5e308)!
	m_same_hi := sm.median()!
	assert math.is_finite(m_same_hi)
	assert math.abs(m_same_hi - 1.25e308) <= 1e295

	// Same-sign equal max_f64
	sm.clear()
	sm.push(math.max_f64)!
	sm.push(math.max_f64)!
	assert sm.median()! == math.max_f64

	// Smallest positive subnormals: exact nearest-even rounding (5e-324 + 1e-323)/2 = 1e-323
	sub := math.f64_from_bits(u64(1))
	sub2 := math.f64_from_bits(u64(2))
	sm.clear()
	sm.push(sub)!
	sm.push(sub)!
	assert math.f64_bits(sm.median()!) == u64(1)

	sm.clear()
	sm.push(sub)!
	sm.push(sub2)!
	assert math.f64_bits(sm.median()!) == u64(2)

	// Negative subnormal with 0.0 rounds to nearest-even (-0.0 == 0.0)
	sm.clear()
	sm.push(-sub)!
	sm.push(0.0)!
	assert sm.median()! == 0.0

	// Exact nearest-even rounding on large integer + 1.0 (avoiding double rounding)
	sm.clear()
	sm.push(1.0)!
	sm.push(9007199254740994.0)!
	assert sm.median()! == 4503599627370498.0

	// Coordinate-wise monotonicity: increasing lo by 1 ULP must not decrease median
	lo_a := math.f64_from_bits(u64(0x3ca0000000000000))
	lo_b := math.f64_from_bits(u64(0x3ca0000000000001))
	sm.clear()
	sm.push(lo_a)!
	sm.push(1.5)!
	med_a := sm.median()!
	sm.clear()
	sm.push(lo_b)!
	sm.push(1.5)!
	med_b := sm.median()!
	assert med_b >= med_a

	// Opposite-sign negative subnormal + normal 1e-300: exact nearest-even bit pattern
	sm.clear()
	sm.push(math.f64_from_bits(u64(0x8000000000ffffff)))!
	sm.push(1e-300)!
	assert math.f64_bits(sm.median()!) == u64(0x01956e1fc2f8f359)

	// Opposite-sign subnormals
	sm.clear()
	sm.push(-sub)!
	sm.push(sub)!
	assert sm.median()! == 0.0

	// Signed zero consistency
	sm.clear()
	sm.push(-0.0)!
	sm.push(0.0)!
	assert sm.median()! == 0.0
}

fn test_sliding_median_upper_heap_upward_repair_on_interior_remove() ! {
	// Deterministic fixture forcing an upward sift in hi_heap after interior removal:
	// pushing [0,1,0,4,0,2,0,6,0,5,0,3] places [1,4,2,6,5,3] into hi_heap;
	// removing 6 moves last node 3 into 6's slot, which must sift up past parent 4.
	mut sm := new_sliding_median(SlidingMedianConfig{
		window_size: 12
	})!
	defer {
		sm.destroy()
	}
	seq := [0.0, 1.0, 0.0, 4.0, 0.0, 2.0, 0.0, 6.0, 0.0, 5.0, 0.0, 3.0]!
	mut slots := []MedianSlot{cap: 12}
	defer {
		unsafe { slots.free() }
	}
	for x in seq {
		slots << sm.push_slot(x)!
	}
	assert sm.len() == 12
	assert sm.median()! == 0.5
	sm.remove(slots[7])! // remove 6.0 -> last node 3.0 sifts upward past 4.0 in hi_heap
	assert sm.len() == 11
	assert !sm.contains_slot(slots[7])
	assert sm.median()! == 0.0
	for i := 1; i < sm.hi_len; i++ {
		p := (i - 1) / 2
		assert sm.slots[sm.hi_heap[p]].val <= sm.slots[sm.hi_heap[i]].val
	}
	// Remove all six zeros (indices 0,2,4,6,8,10) -> remaining [1,2,3,4,5] -> median 3.0
	zero_idxs := [0, 2, 4, 6, 8, 10]!
	for zi in zero_idxs {
		sm.remove(slots[zi])!
	}
	assert sm.len() == 5
	assert sm.median()! == 3.0
}

fn test_sliding_median_generational_slots_eviction_and_clear() ! {
	mut sm := new_sliding_median(SlidingMedianConfig{
		window_size: 4
	})!
	defer {
		sm.destroy()
	}

	s0 := sm.push_slot(10.0)!
	s1 := sm.push_slot(40.0)!
	s2 := sm.push_slot(20.0)!
	s3 := sm.push_slot(30.0)!
	assert s0.is_valid() && s1.is_valid() && s2.is_valid() && s3.is_valid()
	assert !s0.equals(s1)
	assert s0.equals(s0)
	assert sm.value_of(s0)! == 10.0
	assert sm.value_of(s1)! == 40.0
	assert sm.value_of(s2)! == 20.0
	assert sm.value_of(s3)! == 30.0
	assert sm.median()! == 25.0

	// Interior removal: remove s2 (20.0) while others remain valid
	sm.remove(s2)!
	assert sm.len() == 3
	assert !sm.contains_slot(s2)
	assert sm.contains_slot(s0) && sm.contains_slot(s1) && sm.contains_slot(s3)
	assert sm.median()! == 30.0

	// Stale handle rejected atomically
	if _ := sm.remove(s2) {
		assert false
	} else {
		expect_median_err(err, err_invalid_slot, .invalid_input)
	}
	if _ := sm.value_of(s2) {
		assert false
	} else {
		expect_median_err(err, err_invalid_slot, .invalid_input)
	}

	// Re-insert reuses physical slot index of s2 with strictly higher generation
	s4 := sm.push_slot(50.0)!
	assert s4.slot_index() == s2.slot_index()
	assert s4.generation() > s2.generation()
	assert !s4.equals(s2)
	assert sm.contains_slot(s4)
	assert !sm.contains_slot(s2)
	assert sm.median()! == 35.0

	// Attempting to remove old handle s2 MUST NOT touch s4
	if _ := sm.remove(s2) {
		assert false
	} else {
		expect_median_err(err, err_invalid_slot, .invalid_input)
	}
	assert sm.contains_slot(s4)
	assert sm.value_of(s4)! == 50.0
	assert sm.len() == 4

	// Full-window FIFO eviction invalidates s0 and reuses s0's slot with new generation
	s5 := sm.push_slot(5.0)!
	assert sm.evicted_count() == 1
	assert !sm.contains_slot(s0)
	assert s5.slot_index() == s0.slot_index()
	assert s5.generation() > s0.generation()
	assert sm.contains_slot(s5)
	// Active values: [40, 30, 50, 5] -> sorted [5, 30, 40, 50] -> median 35.0
	assert sm.median()! == 35.0

	// clear() invalidates all handles while retaining capacity and evicted_count
	sm.clear()
	assert sm.is_empty()
	assert sm.cap() == 4
	assert sm.evicted_count() == 1
	assert !sm.contains_slot(s1) && !sm.contains_slot(s3) && !sm.contains_slot(s4)
		&& !sm.contains_slot(s5)

	// Re-push after clear gets a fresh generation strictly higher than s5
	s6 := sm.push_slot(99.0)!
	assert s6.generation() > s5.generation()
	assert !sm.contains_slot(s5)
	assert sm.contains_slot(s6)
	assert sm.median()! == 99.0

	// Out-of-bounds slot index fails closed
	bad_oob := MedianSlot{
		index:      999
		generation: 1
	}
	assert !sm.contains_slot(bad_oob)
	if _ := sm.remove(bad_oob) {
		assert false
	} else {
		expect_median_err(err, err_invalid_slot, .invalid_input)
	}
}

fn test_sliding_median_generation_overflow_fails_atomically() ! {
	mut sm := new_sliding_median(SlidingMedianConfig{
		window_size: 2
	})!
	defer {
		sm.destroy()
	}
	s0 := sm.push_slot(12.0)!
	sm.next_gen = max_u64
	if _ := sm.push(24.0) {
		assert false
	} else {
		expect_median_err(err, err_overflow, .invalid_input)
	}
	assert sm.len() == 1
	assert sm.contains_slot(s0)
	assert sm.median()! == 12.0
}
