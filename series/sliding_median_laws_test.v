module series

import math
import base.errors

struct MedianOracleEntry {
	slot MedianSlot
	val  f64
}

struct MedianRng {
mut:
	state u64
}

fn (mut r MedianRng) next() u64 {
	r.state = r.state * 6364136223846793005 + 1442695040888963407
	return r.state
}

fn (mut r MedianRng) next_f64() f64 {
	// Deterministic signed finite f64 across [-1000, +1000]
	u := r.next() >> 11
	return (f64(u) * (1.0 / 9007199254740992.0) - 0.5) * 2000.0
}

// Independent O(N log N) in-place heapsort for differential median oracle (0 heap allocations).
fn oracle_heapsort_f64(mut a []f64, n int) {
	if n <= 1 {
		return
	}
	// Build max-heap
	for start := (n - 2) / 2; start >= 0; start-- {
		mut root := start
		for {
			left := 2 * root + 1
			if left >= n {
				break
			}
			mut swap_idx := root
			if a[swap_idx] < a[left] {
				swap_idx = left
			}
			right := left + 1
			if right < n && a[swap_idx] < a[right] {
				swap_idx = right
			}
			if swap_idx == root {
				break
			}
			tmp := a[root]
			a[root] = a[swap_idx]
			a[swap_idx] = tmp
			root = swap_idx
		}
	}
	// Extract descending
	for end := n - 1; end > 0; end-- {
		tmp := a[end]
		a[end] = a[0]
		a[0] = tmp
		mut root := 0
		for {
			left := 2 * root + 1
			if left >= end {
				break
			}
			mut swap_idx := root
			if a[swap_idx] < a[left] {
				swap_idx = left
			}
			right := left + 1
			if right < end && a[swap_idx] < a[right] {
				swap_idx = right
			}
			if swap_idx == root {
				break
			}
			t := a[root]
			a[root] = a[swap_idx]
			a[swap_idx] = t
			root = swap_idx
		}
	}
}

// Independent magnitude-scaled reference midpoint (does not share production safe_midpoint).
fn oracle_exact_midpoint(lo f64, hi f64) f64 {
	// Scale down by 2^-2 whenever same-sign addition could overflow (max magnitude >= 2^1022).
	thresh := math.ldexp(1.0, 1022)
	if (lo > 0.0 && hi > 0.0 && hi >= thresh) || (lo < 0.0 && hi < 0.0 && lo <= -thresh) {
		return math.ldexp(math.ldexp(lo, -2) + math.ldexp(hi, -2), 1)
	}
	return (lo + hi) / 2.0
}

fn oracle_median_from_model(model []MedianOracleEntry, mut scratch []f64) f64 {
	n := model.len
	for i := 0; i < n; i++ {
		scratch[i] = model[i].val
	}
	oracle_heapsort_f64(mut scratch, n)
	if (n % 2) == 1 {
		return scratch[n / 2]
	}
	return oracle_exact_midpoint(scratch[(n / 2) - 1], scratch[n / 2])
}

// Exhaustively verifies every structural invariant of SlidingMedian after any operation:
//   - size balance |lo| - |hi| in {0, 1} and count == lo_len + hi_len <= W
//   - slot conservation count + free_len == alloc_cursor <= W
//   - exact bijection active slots <-> heap nodes with back-pointers slot <-> heap_pos
//   - zero duplicate slot IDs across lo_heap, hi_heap, and free_stack
//   - max-heap ordering on lo_heap, min-heap ordering on hi_heap, separation lo[0] <= hi[0]
//   - FIFO doubly-linked list matches model order, slot indices, generations, and values
fn assert_sliding_median_invariants(m &SlidingMedian, model []MedianOracleEntry, mut seen []u8) {
	w := m.cfg.window_size
	assert m.is_valid()
	assert m.count == model.len
	assert m.count == m.lo_len + m.hi_len
	assert m.count >= 0 && m.count <= w
	assert m.lo_len == m.hi_len || m.lo_len == m.hi_len + 1
	assert m.alloc_cursor >= 0 && m.alloc_cursor <= w
	assert m.free_len >= 0 && m.free_len <= w
	assert m.count + m.free_len == m.alloc_cursor

	for i := 0; i < w; i++ {
		seen[i] = 0
	}

	// Verify lo_heap bijection + max-heap property
	for i := 0; i < m.lo_len; i++ {
		s := m.lo_heap[i]
		assert s >= 0 && s < m.alloc_cursor
		assert seen[s] == 0
		seen[s] = 1
		e := m.slots[s]
		assert e.heap == .lo
		assert e.heap_pos == i
		assert e.gen > 0 && e.gen < m.next_gen
		assert math.is_finite(e.val)
		if i > 0 {
			parent := (i - 1) / 2
			assert m.slots[m.lo_heap[parent]].val >= e.val
		}
	}

	// Verify hi_heap bijection + min-heap property
	for i := 0; i < m.hi_len; i++ {
		s := m.hi_heap[i]
		assert s >= 0 && s < m.alloc_cursor
		assert seen[s] == 0
		seen[s] = 2
		e := m.slots[s]
		assert e.heap == .hi
		assert e.heap_pos == i
		assert e.gen > 0 && e.gen < m.next_gen
		assert math.is_finite(e.val)
		if i > 0 {
			parent := (i - 1) / 2
			assert m.slots[m.hi_heap[parent]].val <= e.val
		}
	}

	// Verify ordered separation: max(lo) <= min(hi)
	if m.lo_len > 0 && m.hi_len > 0 {
		assert m.slots[m.lo_heap[0]].val <= m.slots[m.hi_heap[0]].val
	}

	// Verify free_stack disjointness and inactive state
	for i := 0; i < m.free_len; i++ {
		s := m.free_stack[i]
		assert s >= 0 && s < m.alloc_cursor
		assert seen[s] == 0
		seen[s] = 3
		assert m.slots[s].heap == .none
		assert m.slots[s].gen == 0
	}

	// Verify every slot in [0..alloc_cursor) was accounted for, and [alloc_cursor..w) is untouched
	for s := 0; s < m.alloc_cursor; s++ {
		assert seen[s] != 0
	}
	for s := m.alloc_cursor; s < w; s++ {
		assert m.slots[s].heap == .none
		assert m.slots[s].gen == 0
	}

	// Verify FIFO doubly-linked list matches model exactly
	if model.len == 0 {
		assert m.fifo_head == -1
		assert m.fifo_tail == -1
	} else {
		assert m.fifo_head >= 0 && m.fifo_tail >= 0
		assert m.slots[m.fifo_head].fifo_prev == -1
		assert m.slots[m.fifo_tail].fifo_next == -1
		mut cur := m.fifo_head
		mut prev := -1
		for i := 0; i < model.len; i++ {
			assert cur >= 0 && cur < m.alloc_cursor
			assert cur == model[i].slot.slot_index()
			assert m.slots[cur].gen == model[i].slot.generation()
			assert m.slots[cur].val == model[i].val
			assert m.slots[cur].fifo_prev == prev
			prev = cur
			cur = m.slots[cur].fifo_next
		}
		assert cur == -1
		assert prev == m.fifo_tail
	}
}

fn verify_stream_against_oracle(window_size int, vals []f64, check_every_step_invariants bool) ! {
	mut sm := new_sliding_median(SlidingMedianConfig{
		window_size: window_size
	})!
	defer {
		sm.destroy()
	}
	mut model := []MedianOracleEntry{cap: window_size + 1}
	defer {
		unsafe { model.free() }
	}
	mut scratch := []f64{len: window_size, cap: window_size}
	defer {
		unsafe { scratch.free() }
	}
	mut seen := []u8{len: window_size, cap: window_size}
	defer {
		unsafe { seen.free() }
	}
	mut exp_evicted := u64(0)

	for step, v in vals {
		slot := sm.push_slot(v)!
		if model.len == window_size {
			for k := 1; k < model.len; k++ {
				model[k - 1] = model[k]
			}
			model[model.len - 1] = MedianOracleEntry{
				slot: slot
				val:  v
			}
			exp_evicted++
		} else {
			model << MedianOracleEntry{
				slot: slot
				val:  v
			}
		}
		assert sm.evicted_count() == exp_evicted
		got := sm.median()!
		want := oracle_median_from_model(model, mut scratch)
		assert got == want
		if check_every_step_invariants || (step % 17) == 0 || step == vals.len - 1 {
			assert_sliding_median_invariants(&sm, model, mut seen)
		}
	}
}

fn run_differential_streams_for_window(w int, mut rng MedianRng) ! {
	n := if w <= 17 { w * 6 + 15 } else { w * 3 + 32 }
	full_inv := w <= 17
	mut stream := []f64{len: n, cap: n}
	defer {
		unsafe { stream.free() }
	}

	// 1. Uniform pseudo-random stream
	for i := 0; i < n; i++ {
		stream[i] = rng.next_f64()
	}
	verify_stream_against_oracle(w, stream, full_inv)!

	// 2. Strictly increasing stream
	for i := 0; i < n; i++ {
		stream[i] = f64(i) * 1.5 - 50.0
	}
	verify_stream_against_oracle(w, stream, full_inv)!

	// 3. Strictly decreasing stream
	for i := 0; i < n; i++ {
		stream[i] = f64(n - i) * 2.25 - 100.0
	}
	verify_stream_against_oracle(w, stream, full_inv)!

	// 4. All-constant stream
	for i := 0; i < n; i++ {
		stream[i] = 7.75
	}
	verify_stream_against_oracle(w, stream, full_inv)!

	// 5. Heavy duplicate ternary stream + signed zeros
	for i := 0; i < n; i++ {
		k := int(rng.next() % 4)
		stream[i] = match k {
			0 { -0.0 }
			1 { 0.0 }
			2 { 1.0 }
			else { -1.0 }
		}
	}
	verify_stream_against_oracle(w, stream, full_inv)!

	// 6. Extreme-magnitude alternating stream (-1e308 / +1e308 / -max_f64 / +max_f64)
	for i := 0; i < n; i++ {
		k := int(rng.next() % 4)
		stream[i] = match k {
			0 { -1e308 }
			1 { 1e308 }
			2 { -math.max_f64 }
			else { math.max_f64 }
		}
	}
	verify_stream_against_oracle(w, stream, full_inv)!

	// 7. Subnormal + near-min-normal stream (exercises exact subnormal tie rounding)
	for i := 0; i < n; i++ {
		k := int(rng.next() % 6)
		stream[i] = match k {
			0 { math.f64_from_bits(u64(1)) }
			1 { math.f64_from_bits(u64(2)) }
			2 { math.f64_from_bits(u64(3)) }
			3 { -math.f64_from_bits(u64(1)) }
			4 { 0.0 }
			else { math.f64_from_bits(u64(0x0010000000000001)) }
		}
	}
	verify_stream_against_oracle(w, stream, full_inv)!
}

fn test_law_sliding_median_differential_streams() ! {
	window_sizes := [1, 2, 3, 17, 256]
	defer {
		unsafe { window_sizes.free() }
	}
	mut rng := MedianRng{
		state: u64(0x243F6A8885A308D3)
	}
	for w in window_sizes {
		run_differential_streams_for_window(w, mut rng)!
	}
}

fn run_mixed_ops_episode(window_size int, steps int, mut rng MedianRng) ! {
	mut sm := new_sliding_median(SlidingMedianConfig{
		window_size: window_size
	})!
	defer {
		sm.destroy()
	}
	mut model := []MedianOracleEntry{cap: window_size + 1}
	defer {
		unsafe { model.free() }
	}
	mut stale := []MedianSlot{cap: 64}
	defer {
		unsafe { stale.free() }
	}
	mut stale_cursor := 0
	mut scratch := []f64{len: window_size, cap: window_size}
	defer {
		unsafe { scratch.free() }
	}
	mut seen := []u8{len: window_size, cap: window_size}
	defer {
		unsafe { seen.free() }
	}
	mut exp_evicted := u64(0)
	mut full_replacements := 0
	mut interior_removals := 0

	// Phase 1: Pre-fill to full capacity so even larger windows (W=17, 64) reach
	// full occupancy and exercise in-place replacement after interior removals.
	for i := 0; i < window_size; i++ {
		v := if (i % 4) == 0 {
			f64((i % 5) - 2)
		} else {
			rng.next_f64()
		}
		slot := sm.push_slot(v)!
		model << MedianOracleEntry{
			slot: slot
			val:  v
		}
	}
	assert sm.is_full()
	assert sm.median()! == oracle_median_from_model(model, mut scratch)
	assert_sliding_median_invariants(&sm, model, mut seen)

	// Phase 2: Mixed operations biased to stay near capacity for the first 75% of steps
	// (no clear during the high-occupancy phase), then allow clear + refill.
	high_occ_end := (steps * 3) / 4
	for step := 0; step < steps; step++ {
		r := rng.next()
		op := int(r % 20)
		if op < 13 {
			// Push finite value (heavy duplicates on 25% of pushes)
			v := if ((r >> 8) % 4) == 0 {
				f64(int((r >> 12) % 5) - 2)
			} else {
				rng.next_f64()
			}
			slot := sm.push_slot(v)!
			if model.len == window_size {
				full_replacements++
				evicted_slot := model[0].slot
				if stale.len < 64 {
					stale << evicted_slot
				} else {
					stale[stale_cursor % 64] = evicted_slot
					stale_cursor++
				}
				for k := 1; k < model.len; k++ {
					model[k - 1] = model[k]
				}
				model[model.len - 1] = MedianOracleEntry{
					slot: slot
					val:  v
				}
				exp_evicted++
			} else {
				model << MedianOracleEntry{
					slot: slot
					val:  v
				}
			}
		} else if op < 16 && model.len > 0 {
			// Interior or boundary removal by generational handle
			pick := int((r >> 8) % u64(model.len))
			target := model[pick].slot
			assert sm.contains_slot(target)
			assert sm.value_of(target)! == model[pick].val
			sm.remove(target)!
			interior_removals++
			assert !sm.contains_slot(target)
			if stale.len < 64 {
				stale << target
			} else {
				stale[stale_cursor % 64] = target
				stale_cursor++
			}
			for k := pick + 1; k < model.len; k++ {
				model[k - 1] = model[k]
			}
			model.trim(model.len - 1)
		} else if op == 16 {
			// pop_oldest
			if got := sm.pop_oldest() {
				assert model.len > 0
				assert got == model[0].val
				evicted_slot := model[0].slot
				if stale.len < 64 {
					stale << evicted_slot
				} else {
					stale[stale_cursor % 64] = evicted_slot
					stale_cursor++
				}
				for k := 1; k < model.len; k++ {
					model[k - 1] = model[k]
				}
				model.trim(model.len - 1)
			} else {
				assert model.len == 0
			}
		} else if op == 17 && stale.len > 0 {
			// Stale handle rejection (must be error-atomic)
			s := stale[int((r >> 8) % u64(stale.len))]
			assert !sm.contains_slot(s)
			if _ := sm.remove(s) {
				assert false
			} else {
				c := errors.code_of(err)
				errors.destroy_error(err)
				assert c == err_invalid_slot
			}
		} else if op == 18 {
			// Non-finite rejection (must be error-atomic)
			bad := match int((r >> 8) % 3) {
				0 { math.nan() }
				1 { math.inf(1) }
				else { math.inf(-1) }
			}
			if _ := sm.push(bad) {
				assert false
			} else {
				c := errors.code_of(err)
				errors.destroy_error(err)
				assert c == err_nan_or_inf
			}
		} else if step >= high_occ_end {
			// Clear (invalidates all active handles, preserves evicted_count)
			for i := 0; i < model.len; i++ {
				if stale.len < 64 {
					stale << model[i].slot
				} else {
					stale[stale_cursor % 64] = model[i].slot
					stale_cursor++
				}
			}
			sm.clear()
			model.clear()
		} else {
			// Check every live handle is readable and distinct
			for i := 0; i < model.len; i++ {
				assert sm.contains_slot(model[i].slot)
				assert sm.value_of(model[i].slot)! == model[i].val
			}
		}

		assert sm.evicted_count() == exp_evicted
		if model.len == 0 {
			if _ := sm.median() {
				assert false
			} else {
				c := errors.code_of(err)
				errors.destroy_error(err)
				assert c == err_insufficient_samples
			}
		} else {
			assert sm.median()! == oracle_median_from_model(model, mut scratch)
		}
		assert_sliding_median_invariants(&sm, model, mut seen)
	}
	assert full_replacements > 0
	assert interior_removals > 0
}

fn test_law_sliding_median_mixed_operations_and_structural_invariants() ! {
	window_sizes := [1, 2, 3, 4, 17, 64]
	defer {
		unsafe { window_sizes.free() }
	}
	mut rng := MedianRng{
		state: u64(0x9E3779B97F4A7C15)
	}
	for w in window_sizes {
		steps := if w <= 17 { 250 } else { 180 }
		run_mixed_ops_episode(w, steps, mut rng)!
	}
}
