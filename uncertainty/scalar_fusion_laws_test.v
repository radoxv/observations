module uncertainty

import math

struct SfRng {
mut:
	s u64
}

fn (mut r SfRng) next_u64() u64 {
	r.s += 0x9e3779b97f4a7c15
	mut z := r.s
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

fn (mut r SfRng) next_f64() f64 {
	return f64(r.next_u64() >> 11) * (1.0 / f64(u64(1) << 53))
}

fn reduce_sub_part(means []f64, stds []f64, lo int, hi int) !ScalarFusionPart {
	sub_len := hi - lo
	mut sm := []f64{len: sub_len, cap: sub_len}
	defer {
		unsafe { sm.free() }
	}
	mut ss := []f64{len: sub_len, cap: sub_len}
	defer {
		unsafe { ss.free() }
	}
	for k := 0; k < sub_len; k++ {
		sm[k] = means[lo + k]
		ss[k] = stds[lo + k]
	}
	return reduce_scalar_gaussian_partition(sm, ss, lo)
}

fn check_worker_split_parity(means []f64, stds []f64, p_cnt int, ref_m f64, ref_s f64) ! {
	n := means.len
	mut parts := []ScalarFusionPart{cap: p_cnt}
	defer {
		for k := 0; k < parts.len; k++ {
			parts[k].destroy()
		}
		unsafe { parts.free() }
	}
	for w := 0; w < p_cnt; w++ {
		lo := (w * n) / p_cnt
		hi := ((w + 1) * n) / p_cnt
		if lo < hi {
			parts << reduce_sub_part(means, stds, lo, hi)!
		}
	}
	got_m, got_s := finalize_scalar_gaussian_partitions(parts)!
	assert math.f64_bits(got_m) == math.f64_bits(ref_m)
	assert math.f64_bits(got_s) == math.f64_bits(ref_s)
}

fn check_length_invariance(n int, workers []int, mut rng SfRng) ! {
	mut means := []f64{len: n, cap: n}
	defer {
		unsafe { means.free() }
	}
	mut stds := []f64{len: n, cap: n}
	defer {
		unsafe { stds.free() }
	}
	for i := 0; i < n; i++ {
		if i % 37 == 0 {
			means[i] = 1e200 * (if (i & 1) == 0 { 1.0 } else { -1.0 })
			stds[i] = 1e120
		} else {
			base := if (i & 1) == 0 { 1e14 } else { -1e14 }
			means[i] = base + (rng.next_f64() - 0.5) * 10.0
			stds[i] = 0.25 + rng.next_f64() * 3.0
		}
	}
	ref_m, ref_s := fuse_scalar_gaussian_batch(means, stds)!
	for p_cnt in workers {
		check_worker_split_parity(means, stds, p_cnt, ref_m, ref_s)!
	}
}

fn test_law_scalar_fusion_bit_exact_across_arbitrary_worker_splits() ! {
	lengths := [7, 63, 64, 65, 191, 1000, 2053]
	workers := [1, 2, 3, 4, 7, 8]
	defer {
		unsafe {
			lengths.free()
			workers.free()
		}
	}
	mut rng := SfRng{
		s: 0x78_2026_beef
	}
	for n in lengths {
		check_length_invariance(n, workers, mut rng)!
	}
}

fn test_law_scalar_fusion_catastrophic_cancellation_and_idempotence() ! {
	// 1. Catastrophic cancellation: 2048 pairs of (+1e15 + 0.375, s_k) and (-1e15 + 0.375, s_k)
	// True fused mean is identically 0.375!
	n := 4096
	mut means := []f64{len: n, cap: n}
	mut stds := []f64{len: n, cap: n}
	defer {
		unsafe {
			means.free()
			stds.free()
		}
	}
	for i := 0; i < n; i++ {
		sign := if (i & 1) == 0 { 1e15 } else { -1e15 }
		means[i] = sign + 0.375
		stds[i] = 0.5 + f64((i / 2) % 11) * 0.25
	}
	got_m, got_s := fuse_scalar_gaussian_batch(means, stds)!
	assert math.abs(got_m - 0.375) / 0.375 < 1e-14
	assert got_s > 0.0 && math.is_finite(got_s)

	// 2. Idempotence: N identical estimates (c, sigma) -> exact mean == c, std == sigma / sqrt(N)
	const_val := 12345.678901234567
	for k := 0; k < n; k++ {
		means[k] = const_val
		stds[k] = 4.0
	}
	im, is_val := fuse_scalar_gaussian_batch(means, stds)!
	assert im == const_val
	assert math.abs(is_val - (4.0 / math.sqrt(f64(n)))) < 1e-14

	// 3. Exact agreement with binary fuse_scalar_gaussian for N = 2
	bm := [10.0, 20.0]
	bs := [2.0, 4.0]
	defer {
		unsafe {
			bm.free()
			bs.free()
		}
	}
	m_bin, s_bin := fuse_scalar_gaussian(10.0, 2.0, 20.0, 4.0)!
	m_bat, s_bat := fuse_scalar_gaussian_batch(bm, bs)!
	assert math.abs(m_bat - m_bin) < 1e-14
	assert math.abs(s_bat - s_bin) < 1e-14
}
