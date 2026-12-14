// Bounded O(log W) sliding median over finite f64 samples backed by two indexed
// binary heaps (lower max-heap + upper min-heap) and a fixed-capacity generational
// slot table with O(1) FIFO eviction tracking and zero post-init allocations.
module series

import math
import base.errors

// SlidingMedianConfig declares the fixed maximum window capacity for a SlidingMedian.
// Zero value fails closed via validate().
pub struct SlidingMedianConfig {
pub:
	window_size int
}

// validate verifies SlidingMedianConfig invariants without mutating state.
pub fn (c SlidingMedianConfig) validate() ! {
	if c.window_size < 1 || c.window_size > max_window_capacity {
		return errors.new_literal(err_invalid_config, .invalid_input, 'sliding median window_size out of bounds')
	}
}

// MedianSlot is an opaque, instance-local generational handle identifying an active
// entry inside the SlidingMedian instance that issued it. Zero value is invalid
// (is_valid() == false). Handles remain stable across heap swaps, rebalancing, and
// unrelated slot removals within the same instance, and become permanently invalid
// once their entry is evicted, removed, or cleared. Handles are not isolated across
// distinct SlidingMedian instances and must not be passed to another instance.
pub struct MedianSlot {
	index      int
	generation u64
}

// is_valid reports whether s carries a non-zero generation and non-negative slot index.
pub fn (s MedianSlot) is_valid() bool {
	return s.generation > 0 && s.index >= 0
}

// slot_index returns the stable physical slot index, or -1 if s is invalid.
pub fn (s MedianSlot) slot_index() int {
	if !s.is_valid() {
		return -1
	}
	return s.index
}

// generation returns the monotonic slot generation (0 if invalid).
pub fn (s MedianSlot) generation() u64 {
	if !s.is_valid() {
		return 0
	}
	return s.generation
}

// equals reports whether s and other are both valid and reference the same slot and generation.
pub fn (s MedianSlot) equals(other MedianSlot) bool {
	return s.is_valid() && other.is_valid() && s.index == other.index
		&& s.generation == other.generation
}

enum MedianHeapTag {
	none
	lo
	hi
}

struct MedianEntry {
mut:
	val       f64
	gen       u64
	heap      MedianHeapTag
	heap_pos  int
	fifo_prev int
	fifo_next int
}

// SlidingMedian maintains the exact running median of a bounded sliding window of
// finite f64 samples in O(log W) time per update/eviction and O(1) time per query,
// with zero heap allocations on the hot path after construction.
// Non-copyable single-owner heap container; call destroy() idempotently under -gc none.
pub struct SlidingMedian {
	cfg   SlidingMedianConfig
	valid bool
mut:
	slots        []MedianEntry
	lo_heap      []int
	hi_heap      []int
	free_stack   []int
	lo_len       int
	hi_len       int
	free_len     int
	alloc_cursor int
	count        int
	fifo_head    int
	fifo_tail    int
	evicted      u64
	next_gen     u64
}

// new_sliding_median pre-allocates a fixed-capacity SlidingMedian after validating cfg.
pub fn new_sliding_median(cfg SlidingMedianConfig) !SlidingMedian {
	cfg.validate()!
	w := cfg.window_size
	heap_cap := (w / 2) + 2
	slots := []MedianEntry{len: w, cap: w}
	lo_heap := []int{len: heap_cap, cap: heap_cap}
	hi_heap := []int{len: heap_cap, cap: heap_cap}
	free_stack := []int{len: w, cap: w}
	return SlidingMedian{
		cfg:        cfg
		valid:      true
		slots:      slots
		lo_heap:    lo_heap
		hi_heap:    hi_heap
		free_stack: free_stack
		fifo_head:  -1
		fifo_tail:  -1
		next_gen:   1
	}
}

// is_valid reports whether m was validly constructed and not destroyed.
pub fn (m SlidingMedian) is_valid() bool {
	if !m.valid || m.cfg.window_size < 1 || m.cfg.window_size > max_window_capacity {
		return false
	}
	min_heap_cap := (m.cfg.window_size / 2) + 2
	return m.slots.len == m.cfg.window_size && m.lo_heap.len >= min_heap_cap
		&& m.hi_heap.len >= min_heap_cap && m.free_stack.len == m.cfg.window_size
}

// len returns the current number of active samples (0 <= len <= cap).
pub fn (m SlidingMedian) len() int {
	return m.count
}

// cap returns the fixed maximum window capacity W (0 if uninitialized).
pub fn (m SlidingMedian) cap() int {
	if !m.is_valid() {
		return 0
	}
	return m.cfg.window_size
}

// is_empty reports whether m holds zero samples.
pub fn (m SlidingMedian) is_empty() bool {
	return m.count == 0
}

// is_full reports whether m holds cap() active samples.
pub fn (m SlidingMedian) is_full() bool {
	return m.is_valid() && m.count == m.cfg.window_size
}

// evicted_count returns the cumulative count of samples evicted by full-window push().
pub fn (m SlidingMedian) evicted_count() u64 {
	return m.evicted
}

// contains_slot reports whether generational handle slot refers to a currently active entry in m.
pub fn (m SlidingMedian) contains_slot(slot MedianSlot) bool {
	if !m.is_valid() || !slot.is_valid() || slot.index >= m.slots.len {
		return false
	}
	entry := m.slots[slot.index]
	return entry.heap != .none && entry.gen == slot.generation
}

// value_of returns the active sample value identified by slot in O(1) time.
// Fails closed with err_uninitialized or err_invalid_slot on stale/evicted/invalid handles.
pub fn (m SlidingMedian) value_of(slot MedianSlot) !f64 {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'sliding median is uninitialized')
	}
	if !slot.is_valid() || slot.index >= m.slots.len {
		return errors.new_literal(err_invalid_slot, .invalid_input, 'invalid sliding median slot handle')
	}
	entry := m.slots[slot.index]
	if entry.heap == .none || entry.gen != slot.generation {
		return errors.new_literal(err_invalid_slot, .invalid_input, 'stale or inactive sliding median slot handle')
	}
	return entry.val
}

// safe_midpoint computes the correctly rounded (0.5 ULP), overflow-safe, and
// coordinate-wise monotonic IEEE-754 binary64 midpoint for finite lo <= hi.
// Opposite-sign sums never overflow; same-sign sums only overflow when both operands
// are huge normal numbers (exponent >= 970), where 0.5*lo and 0.5*hi are bit-exact.
fn safe_midpoint(lo f64, hi f64) f64 {
	s := lo + hi
	if math.is_finite(s) {
		return s * 0.5
	}
	return 0.5 * lo + 0.5 * hi
}

// median returns the exact running median of active samples in O(1) time.
// Odd count returns the exact central sample; even count returns the overflow-safe
// midpoint of the two central samples. Fails closed on uninitialized or empty state.
pub fn (m SlidingMedian) median() !f64 {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'sliding median is uninitialized')
	}
	if m.count == 0 {
		return errors.new_literal(err_insufficient_samples, .invalid_input, 'sliding median window is empty')
	}
	if m.lo_len > m.hi_len {
		return m.slots[m.lo_heap[0]].val
	}
	return safe_midpoint(m.slots[m.lo_heap[0]].val, m.slots[m.hi_heap[0]].val)
}

fn (mut m SlidingMedian) sift_up_lo(start int) int {
	mut pos := start
	slot := m.lo_heap[pos]
	val := m.slots[slot].val
	for pos > 0 {
		parent := (pos - 1) / 2
		p_slot := m.lo_heap[parent]
		if m.slots[p_slot].val >= val {
			break
		}
		m.lo_heap[pos] = p_slot
		m.slots[p_slot].heap_pos = pos
		pos = parent
	}
	m.lo_heap[pos] = slot
	m.slots[slot].heap_pos = pos
	return pos
}

fn (mut m SlidingMedian) sift_down_lo(start int) int {
	mut pos := start
	slot := m.lo_heap[pos]
	val := m.slots[slot].val
	n := m.lo_len
	for {
		left := 2 * pos + 1
		if left >= n {
			break
		}
		mut best := left
		mut best_slot := m.lo_heap[left]
		mut best_val := m.slots[best_slot].val
		right := left + 1
		if right < n {
			r_slot := m.lo_heap[right]
			r_val := m.slots[r_slot].val
			if r_val > best_val {
				best = right
				best_slot = r_slot
				best_val = r_val
			}
		}
		if val >= best_val {
			break
		}
		m.lo_heap[pos] = best_slot
		m.slots[best_slot].heap_pos = pos
		pos = best
	}
	m.lo_heap[pos] = slot
	m.slots[slot].heap_pos = pos
	return pos
}

fn (mut m SlidingMedian) sift_up_hi(start int) int {
	mut pos := start
	slot := m.hi_heap[pos]
	val := m.slots[slot].val
	for pos > 0 {
		parent := (pos - 1) / 2
		p_slot := m.hi_heap[parent]
		if m.slots[p_slot].val <= val {
			break
		}
		m.hi_heap[pos] = p_slot
		m.slots[p_slot].heap_pos = pos
		pos = parent
	}
	m.hi_heap[pos] = slot
	m.slots[slot].heap_pos = pos
	return pos
}

fn (mut m SlidingMedian) sift_down_hi(start int) int {
	mut pos := start
	slot := m.hi_heap[pos]
	val := m.slots[slot].val
	n := m.hi_len
	for {
		left := 2 * pos + 1
		if left >= n {
			break
		}
		mut best := left
		mut best_slot := m.hi_heap[left]
		mut best_val := m.slots[best_slot].val
		right := left + 1
		if right < n {
			r_slot := m.hi_heap[right]
			r_val := m.slots[r_slot].val
			if r_val < best_val {
				best = right
				best_slot = r_slot
				best_val = r_val
			}
		}
		if val <= best_val {
			break
		}
		m.hi_heap[pos] = best_slot
		m.slots[best_slot].heap_pos = pos
		pos = best
	}
	m.hi_heap[pos] = slot
	m.slots[slot].heap_pos = pos
	return pos
}

fn (mut m SlidingMedian) push_lo(slot int) {
	pos := m.lo_len
	m.lo_heap[pos] = slot
	m.slots[slot].heap = .lo
	m.slots[slot].heap_pos = pos
	m.lo_len++
	m.sift_up_lo(pos)
}

fn (mut m SlidingMedian) push_hi(slot int) {
	pos := m.hi_len
	m.hi_heap[pos] = slot
	m.slots[slot].heap = .hi
	m.slots[slot].heap_pos = pos
	m.hi_len++
	m.sift_up_hi(pos)
}

fn (mut m SlidingMedian) pop_root_lo() int {
	root := m.lo_heap[0]
	m.lo_len--
	if m.lo_len > 0 {
		last := m.lo_heap[m.lo_len]
		m.lo_heap[0] = last
		m.slots[last].heap_pos = 0
		m.sift_down_lo(0)
	}
	m.slots[root].heap = .none
	m.slots[root].heap_pos = -1
	return root
}

fn (mut m SlidingMedian) pop_root_hi() int {
	root := m.hi_heap[0]
	m.hi_len--
	if m.hi_len > 0 {
		last := m.hi_heap[m.hi_len]
		m.hi_heap[0] = last
		m.slots[last].heap_pos = 0
		m.sift_down_hi(0)
	}
	m.slots[root].heap = .none
	m.slots[root].heap_pos = -1
	return root
}

fn (mut m SlidingMedian) remove_from_heap(slot int) {
	tag := m.slots[slot].heap
	pos := m.slots[slot].heap_pos
	m.slots[slot].heap = .none
	m.slots[slot].heap_pos = -1
	if tag == .lo {
		m.lo_len--
		if pos < m.lo_len {
			last := m.lo_heap[m.lo_len]
			m.lo_heap[pos] = last
			m.slots[last].heap_pos = pos
			new_pos := m.sift_up_lo(pos)
			if new_pos == pos {
				m.sift_down_lo(pos)
			}
		}
	} else if tag == .hi {
		m.hi_len--
		if pos < m.hi_len {
			last := m.hi_heap[m.hi_len]
			m.hi_heap[pos] = last
			m.slots[last].heap_pos = pos
			new_pos := m.sift_up_hi(pos)
			if new_pos == pos {
				m.sift_down_hi(pos)
			}
		}
	}
}

fn (mut m SlidingMedian) rebalance() {
	for m.lo_len > m.hi_len + 1 {
		moved := m.pop_root_lo()
		m.push_hi(moved)
	}
	for m.lo_len < m.hi_len {
		moved := m.pop_root_hi()
		m.push_lo(moved)
	}
}

fn (mut m SlidingMedian) fifo_append(slot int) {
	m.slots[slot].fifo_prev = m.fifo_tail
	m.slots[slot].fifo_next = -1
	if m.fifo_tail >= 0 {
		m.slots[m.fifo_tail].fifo_next = slot
	} else {
		m.fifo_head = slot
	}
	m.fifo_tail = slot
}

fn (mut m SlidingMedian) fifo_unlink(slot int) {
	prev := m.slots[slot].fifo_prev
	next := m.slots[slot].fifo_next
	if prev >= 0 {
		m.slots[prev].fifo_next = next
	} else {
		m.fifo_head = next
	}
	if next >= 0 {
		m.slots[next].fifo_prev = prev
	} else {
		m.fifo_tail = prev
	}
	m.slots[slot].fifo_prev = -1
	m.slots[slot].fifo_next = -1
}

fn (mut m SlidingMedian) evict_slot(idx int) {
	m.fifo_unlink(idx)
	m.remove_from_heap(idx)
	m.slots[idx].gen = 0
	m.slots[idx].val = 0.0
	m.free_stack[m.free_len] = idx
	m.free_len++
	m.count--
	m.rebalance()
}

// push_slot validates and inserts finite val in O(log W) time, evicting the oldest
// sample automatically when len() == cap(), and returns its generational MedianSlot handle.
// Error-atomic: rejects uninitialized state, NaN/Inf, or generation overflow without mutation.
pub fn (mut m SlidingMedian) push_slot(val f64) !MedianSlot {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'sliding median is uninitialized')
	}
	if !math.is_finite(val) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'sliding median value must be finite')
	}
	if m.next_gen == max_u64 {
		return errors.new_literal(err_overflow, .invalid_input, 'sliding median generation counter overflow')
	}
	gen := m.next_gen
	m.next_gen++

	if m.count == m.cfg.window_size {
		// Full window: reuse the oldest slot directly in place (zero allocation,
		// preserves lo_len/hi_len balance without resizing either heap).
		oldest := m.fifo_head
		if m.cfg.window_size > 1 {
			m.fifo_unlink(oldest)
			m.fifo_append(oldest)
		}
		old_val := m.slots[oldest].val
		m.slots[oldest].val = val
		m.slots[oldest].gen = gen
		m.evicted++

		pos := m.slots[oldest].heap_pos
		if m.slots[oldest].heap == .lo {
			if val > old_val {
				m.sift_up_lo(pos)
			} else if val < old_val {
				m.sift_down_lo(pos)
			}
			if m.hi_len > 0 && m.slots[m.lo_heap[0]].val > m.slots[m.hi_heap[0]].val {
				lo_root := m.lo_heap[0]
				hi_root := m.hi_heap[0]
				m.lo_heap[0] = hi_root
				m.slots[hi_root].heap = .lo
				m.slots[hi_root].heap_pos = 0
				m.hi_heap[0] = lo_root
				m.slots[lo_root].heap = .hi
				m.slots[lo_root].heap_pos = 0
				m.sift_down_hi(0)
			}
		} else {
			if val < old_val {
				m.sift_up_hi(pos)
			} else if val > old_val {
				m.sift_down_hi(pos)
			}
			if m.slots[m.lo_heap[0]].val > m.slots[m.hi_heap[0]].val {
				lo_root := m.lo_heap[0]
				hi_root := m.hi_heap[0]
				m.lo_heap[0] = hi_root
				m.slots[hi_root].heap = .lo
				m.slots[hi_root].heap_pos = 0
				m.hi_heap[0] = lo_root
				m.slots[lo_root].heap = .hi
				m.slots[lo_root].heap_pos = 0
				m.sift_down_lo(0)
			}
		}
		return MedianSlot{
			index:      oldest
			generation: gen
		}
	}

	mut slot := 0
	if m.free_len > 0 {
		m.free_len--
		slot = m.free_stack[m.free_len]
	} else {
		slot = m.alloc_cursor
		m.alloc_cursor++
	}
	m.slots[slot] = MedianEntry{
		val:       val
		gen:       gen
		heap:      .none
		heap_pos:  -1
		fifo_prev: -1
		fifo_next: -1
	}
	m.fifo_append(slot)
	m.count++
	if m.lo_len > 0 {
		if val <= m.slots[m.lo_heap[0]].val {
			m.push_lo(slot)
		} else {
			m.push_hi(slot)
		}
	} else if m.hi_len > 0 {
		if val <= m.slots[m.hi_heap[0]].val {
			m.push_lo(slot)
		} else {
			m.push_hi(slot)
		}
	} else {
		m.push_lo(slot)
	}
	m.rebalance()
	return MedianSlot{
		index:      slot
		generation: gen
	}
}

// push validates and inserts finite val in O(log W) time, evicting the oldest
// sample automatically when len() == cap(). Error-atomic on invalid input.
pub fn (mut m SlidingMedian) push(val f64) ! {
	_ = m.push_slot(val)!
}

// pop_oldest removes and returns the oldest active sample in O(log W) time,
// or none when m is uninitialized or empty.
pub fn (mut m SlidingMedian) pop_oldest() ?f64 {
	if !m.is_valid() || m.count == 0 {
		return none
	}
	oldest := m.fifo_head
	val := m.slots[oldest].val
	m.evict_slot(oldest)
	return val
}

// remove deletes the active sample identified by generational handle slot in O(log W) time.
// Error-atomic: rejects uninitialized state or invalid/stale/evicted handles without mutation.
pub fn (mut m SlidingMedian) remove(slot MedianSlot) ! {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'sliding median is uninitialized')
	}
	if !slot.is_valid() || slot.index >= m.slots.len {
		return errors.new_literal(err_invalid_slot, .invalid_input, 'invalid sliding median slot handle')
	}
	entry := m.slots[slot.index]
	if entry.heap == .none || entry.gen != slot.generation {
		return errors.new_literal(err_invalid_slot, .invalid_input, 'stale or inactive sliding median slot handle')
	}
	m.evict_slot(slot.index)
}

// clear removes all active samples in O(len) time, invalidating all previously issued
// MedianSlot handles while retaining backing capacity and preserving evicted_count().
pub fn (mut m SlidingMedian) clear() {
	if !m.is_valid() {
		return
	}
	for i := 0; i < m.lo_len; i++ {
		s := m.lo_heap[i]
		m.slots[s] = MedianEntry{
			heap:      .none
			heap_pos:  -1
			fifo_prev: -1
			fifo_next: -1
		}
	}
	for i := 0; i < m.hi_len; i++ {
		s := m.hi_heap[i]
		m.slots[s] = MedianEntry{
			heap:      .none
			heap_pos:  -1
			fifo_prev: -1
			fifo_next: -1
		}
	}
	m.lo_len = 0
	m.hi_len = 0
	m.free_len = 0
	m.alloc_cursor = 0
	m.count = 0
	m.fifo_head = -1
	m.fifo_tail = -1
}

// destroy releases all pre-allocated buffers idempotently under -gc none.
pub fn (mut m SlidingMedian) destroy() {
	if m.slots.cap > 0 {
		unsafe { m.slots.free() }
	}
	if m.lo_heap.cap > 0 {
		unsafe { m.lo_heap.free() }
	}
	if m.hi_heap.cap > 0 {
		unsafe { m.hi_heap.free() }
	}
	if m.free_stack.cap > 0 {
		unsafe { m.free_stack.free() }
	}
	m = SlidingMedian{}
}
