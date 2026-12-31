//! Core vqsort: base case, partition, pivot sampling, recursion.

use crate::lane::Lane;
use crate::networks::median_of_3;
use crate::rng::random_bits;
use crate::simd::{
    all_false, all_true, count_true, first_n_mask, first_true, lane_mask, Simd,
};
use crate::traits::{Order, SortTraits};

type LaneOf<T> = <<T as SortTraits>::S as Simd>::Lane;

const K_MAX_ROWS: usize = 16;
const K_MAX_COLS: usize = 16;
const K_PARTITION_UNROLL: usize = 4;
const MAX_LEVELS: usize = 50;

#[inline]
fn base_case_num_lanes<S: Simd>() -> usize {
    K_MAX_ROWS * S::N.min(K_MAX_COLS)
}

#[inline]
fn lanes_per_chunk<S: Simd>() -> usize {
    64 / core::mem::size_of::<S::Lane>()
}

#[inline]
fn sample_lanes<S: Simd>() -> usize {
    2 * lanes_per_chunk::<S>()
}

#[inline]
fn buf_lanes<S: Simd>() -> usize {
    let sample = sample_lanes::<S>() + base_case_num_lanes::<S>() + S::N;
    let part = 2 * (3 * K_PARTITION_UNROLL + 1) * S::N;
    sample.max(part).max(base_case_num_lanes::<S>() + S::N)
}

#[repr(align(64))]
struct AlignedBuf<T: Lane> {
    lanes: [core::mem::MaybeUninit<T>; 512],
}

impl<T: Lane> AlignedBuf<T> {
    fn new() -> Self {
        Self {
            lanes: [const { core::mem::MaybeUninit::uninit() }; 512],
        }
    }

    fn as_mut_ptr(&mut self) -> *mut T {
        self.lanes.as_mut_ptr() as *mut T
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PivotResult {
    Done,
    Normal,
    IsFirst,
    WasLast,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RecurseMode {
    Sort,
    Select,
}

unsafe fn sift_down<T: SortTraits>(
    st: T,
    lanes: *mut <T::S as Simd>::Lane,
    num_lanes: usize,
    mut start: usize,
) {
    let n1 = T::LANES_PER_KEY;
    unsafe {
        while start < num_lanes {
            let left = 2 * start + n1;
            let right = 2 * start + 2 * n1;
            if left >= num_lanes {
                break;
            }
            let mut idx_larger = start;
            if st.compare1(lanes.add(start), lanes.add(left)) {
                idx_larger = left;
            }
            if right < num_lanes && st.compare1(lanes.add(idx_larger), lanes.add(right)) {
                idx_larger = right;
            }
            if idx_larger == start {
                break;
            }
            st.swap(lanes.add(start), lanes.add(idx_larger));
            start = idx_larger;
        }
    }
}

unsafe fn heap_sort<T: SortTraits>(st: T, lanes: *mut <T::S as Simd>::Lane, num_lanes: usize) {
    let n1 = T::LANES_PER_KEY;
    if num_lanes <= n1 {
        return;
    }
    unsafe {
        let mut i = ((num_lanes - n1) / n1 / 2) * n1;
        loop {
            sift_down(st, lanes, num_lanes, i);
            if i < n1 {
                break;
            }
            i -= n1;
        }
        let mut i = num_lanes - n1;
        while i != 0 {
            st.swap(lanes, lanes.add(i));
            sift_down(st, lanes, i, 0);
            i -= n1;
        }
    }
}

unsafe fn heap_select<T: SortTraits>(
    st: T,
    lanes: *mut <T::S as Simd>::Lane,
    num_lanes: usize,
    k_lanes: usize,
) {
    let n1 = T::LANES_PER_KEY;
    let k = k_lanes + n1;
    if num_lanes == n1 {
        return;
    }
    unsafe {
        let mut i = ((k - n1) / n1 / 2) * n1;
        loop {
            sift_down(st, lanes, k, i);
            if i < n1 {
                break;
            }
            i -= n1;
        }
        let mut i = k;
        while i <= num_lanes - n1 {
            if st.compare1(lanes.add(i), lanes) {
                st.swap(lanes, lanes.add(i));
                sift_down(st, lanes, k, 0);
            }
            i += n1;
        }
        st.swap(lanes, lanes.add(k - n1));
    }
}

unsafe fn insertion_sort<T: SortTraits>(
    st: T,
    keys: *mut <T::S as Simd>::Lane,
    num_lanes: usize,
) {
    let n1 = T::LANES_PER_KEY;
    unsafe {
        let mut i = n1;
        while i < num_lanes {
            let mut j = i;
            while j >= n1 && st.compare1(keys.add(j), keys.add(j - n1)) {
                st.swap(keys.add(j), keys.add(j - n1));
                j -= n1;
            }
            i += n1;
        }
    }
}

#[inline(always)]
unsafe fn prefetch_ahead<T>(ptr: *const T, lane_delta: isize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let addr = ptr.offset(lane_delta) as *const i8;
        core::arch::x86_64::_mm_prefetch(addr, core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ptr, lane_delta);
    }
}

unsafe fn base_case<T: SortTraits>(
    st: T,
    keys: *mut <T::S as Simd>::Lane,
    num_lanes: usize,
    buf: *mut <T::S as Simd>::Lane,
) where
    <T::S as Simd>::Lane: crate::basecase::BaseLane,
{
    unsafe { st.sort_base_case(keys, num_lanes, buf) };
}

unsafe fn partition_rightmost<T: SortTraits>(
    st: T,
    keys: *mut <T::S as Simd>::Lane,
    num: usize,
    pivot: T::S,
    buf_l: &mut usize,
    write_r: &mut usize,
    buf: *mut <T::S as Simd>::Lane,
) -> usize {
    let n = T::S::N;
    let remainder = num & (K_PARTITION_UNROLL * n - 1);
    let min = remainder + if remainder < n { K_PARTITION_UNROLL * n } else { 0 };
    let mut num_here = min.min(num);
    let mut num_main = num - num_here;
    if num_main < 2 * K_PARTITION_UNROLL * n {
        num_here = num;
        num_main = 0;
    }

    let max_buf = (3 * K_PARTITION_UNROLL + 1) * n;
    let mut p_read_r = unsafe { keys.add(num) };
    *buf_l = 0;
    let mut buf_r = 2 * max_buf;

    let mut i = 0;
    unsafe {
        while i <= num_here - n {
            p_read_r = p_read_r.sub(n);
            let v = T::S::loadu(p_read_r);
            let comp = st.compare(pivot, v);
            let lr = st.compress_keys(v, comp);
            let num_r = count_true(comp);
            lr.storeu(buf.add(*buf_l));
            lr.storeu(buf.add(buf_r - n));
            *buf_l += n - num_r;
            buf_r -= num_r;
            i += n;
        }
        let remaining = num_here - i;
        if remaining != 0 {
            p_read_r = p_read_r.sub(remaining);
            let mut tmp = [LaneOf::<T>::zero(); 16];
            core::ptr::copy_nonoverlapping(p_read_r, tmp.as_mut_ptr(), remaining);
            // pad unread lanes so they do not affect compress counts incorrectly:
            // they will be compressed too, so fill with a value and mask them as left
            // by using a compare against pivot... simpler: copy remaining, treat extra
            // lanes as not-right by setting mask bits only for valid lanes.
            let v = T::S::loadu(tmp.as_ptr());
            let valid = first_n_mask(remaining, n);
            let comp = st.compare(pivot, v) & valid;
            let lr = st.compress_keys(v, comp);
            let num_r = count_true(comp);
            lr.storeu(buf.add(*buf_l));
            lr.storeu(buf.add(buf_r - n));
            *buf_l += remaining - num_r;
            buf_r -= num_r;
        }

        let num_written_r = 2 * max_buf - buf_r;
        *write_r = num - num_written_r;
        core::ptr::copy_nonoverlapping(buf.add(buf_r), keys.add(*write_r), num_written_r);
    }
    num_main
}

#[inline(always)]
unsafe fn store_left_right<T: SortTraits>(
    st: T,
    v: T::S,
    pivot: T::S,
    keys: *mut <T::S as Simd>::Lane,
    write_l: &mut usize,
    remaining: &mut usize,
) {
    let n = T::S::N;
    let comp = st.compare(pivot, v);
    *remaining -= n;
    let lr = st.compress_keys(v, comp);
    let num_left = n - count_true(comp);
    unsafe {
        lr.storeu(keys.add(*write_l));
        lr.storeu(keys.add(*remaining + *write_l));
    }
    *write_l += num_left;
}

#[inline(always)]
unsafe fn store_right_and_buf<T: SortTraits>(
    st: T,
    v: T::S,
    pivot: T::S,
    keys: *mut <T::S as Simd>::Lane,
    write_r: &mut usize,
    buf: *mut <T::S as Simd>::Lane,
    buf_l: &mut usize,
) {
    let n = T::S::N;
    let comp = st.compare(pivot, v);
    let lr = st.compress_keys(v, comp);
    let num_r = count_true(comp);
    unsafe {
        lr.storeu(buf.add(*buf_l));
        lr.storeu(keys.add(*write_r - n));
    }
    *buf_l += n - num_r;
    *write_r -= num_r;
}

#[inline(always)]
unsafe fn store_left_right4<T: SortTraits>(
    st: T,
    v0: T::S,
    v1: T::S,
    v2: T::S,
    v3: T::S,
    pivot: T::S,
    keys: *mut <T::S as Simd>::Lane,
    write_l: &mut usize,
    remaining: &mut usize,
) {
    unsafe {
        store_left_right(st, v0, pivot, keys, write_l, remaining);
        store_left_right(st, v1, pivot, keys, write_l, remaining);
        store_left_right(st, v2, pivot, keys, write_l, remaining);
        store_left_right(st, v3, pivot, keys, write_l, remaining);
    }
}

#[inline(never)]
unsafe fn partition<T: SortTraits>(
    st: T,
    keys: *mut <T::S as Simd>::Lane,
    num: usize,
    pivot: T::S,
    buf: *mut <T::S as Simd>::Lane,
) -> usize {
    let n = T::S::N;
    let mut buf_l = 0usize;
    let mut write_r = 0usize;
    let num_main = unsafe { partition_rightmost(st, keys, num, pivot, &mut buf_l, &mut write_r, buf) };

    let mut write_l = 0usize;
    let mut remaining = write_r - write_l;
    let mut read_l = keys;
    let mut read_r = unsafe { keys.add(num_main) };

    unsafe {
        if num_main != 0 {
            let vl0 = T::S::loadu(read_l);
            let vl1 = T::S::loadu(read_l.add(n));
            let vl2 = T::S::loadu(read_l.add(2 * n));
            let vl3 = T::S::loadu(read_l.add(3 * n));
            read_l = read_l.add(K_PARTITION_UNROLL * n);
            read_r = read_r.sub(K_PARTITION_UNROLL * n);
            let vr0 = T::S::loadu(read_r);
            let vr1 = T::S::loadu(read_r.add(n));
            let vr2 = T::S::loadu(read_r.add(2 * n));
            let vr3 = T::S::loadu(read_r.add(3 * n));

            while read_l != read_r {
                let capacity_l = (read_l.offset_from(keys) as usize) - write_l;
                let load_ptr = if capacity_l > K_PARTITION_UNROLL * n {
                    read_r = read_r.sub(K_PARTITION_UNROLL * n);
                    prefetch_ahead(read_r, -((3 * K_PARTITION_UNROLL * n) as isize));
                    read_r
                } else {
                    let p = read_l;
                    read_l = read_l.add(K_PARTITION_UNROLL * n);
                    prefetch_ahead(read_l, (3 * K_PARTITION_UNROLL * n) as isize);
                    p
                };
                let v0 = T::S::loadu(load_ptr);
                let v1 = T::S::loadu(load_ptr.add(n));
                let v2 = T::S::loadu(load_ptr.add(2 * n));
                let v3 = T::S::loadu(load_ptr.add(3 * n));
                store_left_right4(st, v0, v1, v2, v3, pivot, keys, &mut write_l, &mut remaining);
            }

            store_left_right4(st, vl0, vl1, vl2, vl3, pivot, keys, &mut write_l, &mut remaining);
            store_left_right(st, vr0, pivot, keys, &mut write_l, &mut remaining);
            store_left_right(st, vr1, pivot, keys, &mut write_l, &mut remaining);

            write_r = write_l + remaining;
            store_right_and_buf(st, vr2, pivot, keys, &mut write_r, buf, &mut buf_l);
            store_right_and_buf(st, vr3, pivot, keys, &mut write_r, buf, &mut buf_l);
        }

        core::ptr::copy_nonoverlapping(buf, keys.add(write_l), buf_l);
    }
    write_l + buf_l
}

fn equal_for_fill<T: SortTraits>(st: T, a: T::S, b: T::S) -> u64 {
    if LaneOf::<T>::IS_FLOAT {
        // bit equality so -0 and +0 stay distinct when filling
        let mut mask = 0u64;
        for i in 0..T::S::N {
            if a.lane(i).to_bits_eq(b.lane(i)) {
                mask |= 1 << i;
            }
        }
        mask
    } else {
        st.equal_keys(a, b)
    }
}

unsafe fn maybe_partition_two_value<T: SortTraits>(
    st: T,
    keys: *mut <T::S as Simd>::Lane,
    num: usize,
    value_l: T::S,
    value_r: T::S,
    third: &mut T::S,
    buf: *mut <T::S as Simd>::Lane,
) -> bool {
    let n = T::S::N;
    let mut i = 0usize;
    let mut write_l = 0usize;
    unsafe {
        if num >= n {
            while i <= num - n {
                let v = T::S::loadu(keys.add(i));
                let eq_l = equal_for_fill(st, v, value_l);
                let eq_r = equal_for_fill(st, v, value_r);
                if !all_true::<T::S>(eq_l | eq_r) {
                    let neither = !(eq_l | eq_r) & lane_mask::<T::S>();
                    let lane = first_true(neither);
                    *third = st.set_key(keys.add(i + lane));
                    if i >= n {
                        while write_l <= i - n {
                            value_r.storeu(keys.add(write_l));
                            write_l += n;
                        }
                    }
                    let tail = i - write_l;
                    if tail != 0 {
                        let mut tmp = [LaneOf::<T>::zero(); 16];
                        value_r.storeu(tmp.as_mut_ptr());
                        core::ptr::copy_nonoverlapping(tmp.as_ptr(), keys.add(write_l), tail);
                    }
                    return false;
                }
                value_l.storeu(keys.add(write_l));
                write_l += count_true(eq_l);
                i += n;
            }
        }
        let remaining = num - i;
        if remaining != 0 {
            core::ptr::copy_nonoverlapping(keys.add(i), buf, remaining);
            let v = T::S::loadu(buf);
            let valid = first_n_mask(remaining, n);
            let eq_l = equal_for_fill(st, v, value_l) & valid;
            let eq_r = equal_for_fill(st, v, value_r);
            let eq = eq_l | eq_r | !valid;
            if !all_true::<T::S>(eq) {
                let lane = first_true(!eq & lane_mask::<T::S>());
                *third = st.set_key(keys.add(i + lane));
                if i >= n {
                    while write_l <= i - n {
                        value_r.storeu(keys.add(write_l));
                        write_l += n;
                    }
                }
                let tail = i - write_l;
                if tail != 0 {
                    let mut tmp = [LaneOf::<T>::zero(); 16];
                    value_r.storeu(tmp.as_mut_ptr());
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), keys.add(write_l), tail);
                }
                return false;
            }
            let mut tmp = [LaneOf::<T>::zero(); 16];
            value_l.storeu(tmp.as_mut_ptr());
            core::ptr::copy_nonoverlapping(tmp.as_ptr(), keys.add(write_l), remaining);
            write_l += count_true(eq_l);
        }
        i = write_l;
        if num >= n {
            while i <= num - n {
                value_r.storeu(keys.add(i));
                i += n;
            }
        }
        if i < num {
            let mut tmp = [LaneOf::<T>::zero(); 16];
            value_r.storeu(tmp.as_mut_ptr());
            core::ptr::copy_nonoverlapping(tmp.as_ptr(), keys.add(i), num - i);
        }
    }
    true
}

unsafe fn maybe_partition_two_value_r<T: SortTraits>(
    st: T,
    keys: *mut <T::S as Simd>::Lane,
    num: usize,
    value_l: T::S,
    value_r: T::S,
    third: &mut T::S,
    buf: *mut <T::S as Simd>::Lane,
) -> bool {
    let n = T::S::N;
    let mut pos = num - n;
    let mut count_r = 0usize;
    unsafe {
        loop {
            let v = T::S::loadu(keys.add(pos));
            let eq_l = equal_for_fill(st, v, value_l);
            let eq_r = equal_for_fill(st, v, value_r);
            if !all_true::<T::S>(eq_l | eq_r) {
                let neither = !(eq_l | eq_r) & lane_mask::<T::S>();
                let lane = first_true(neither);
                *third = st.set_key(keys.add(pos + lane));
                pos += n;
                let end_l = num - count_r;
                while pos + n <= end_l {
                    value_l.storeu(keys.add(pos));
                    pos += n;
                }
                if pos < end_l {
                    let mut tmp = [LaneOf::<T>::zero(); 16];
                    value_l.storeu(tmp.as_mut_ptr());
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), keys.add(pos), end_l - pos);
                }
                return false;
            }
            value_r.storeu(keys.add(pos));
            count_r += count_true(eq_r);
            if pos < n {
                break;
            }
            pos -= n;
        }

        let remaining = pos + n;
        let v = T::S::loadu(keys);
        let valid = first_n_mask(remaining, n);
        let eq_l = equal_for_fill(st, v, value_l);
        let eq_r = equal_for_fill(st, v, value_r) & valid;
        let eq = eq_l | eq_r | !valid;
        if !all_true::<T::S>(eq) {
            let lane = first_true(!eq & lane_mask::<T::S>());
            *third = st.set_key(keys.add(lane));
            pos += n;
            let end_l = num - count_r;
            while pos + n <= end_l {
                value_l.storeu(keys.add(pos));
                pos += n;
            }
            if pos < end_l {
                let mut tmp = [LaneOf::<T>::zero(); 16];
                value_l.storeu(tmp.as_mut_ptr());
                core::ptr::copy_nonoverlapping(tmp.as_ptr(), keys.add(pos), end_l - pos);
            }
            return false;
        }
        count_r += count_true(eq_r);
        value_r.storeu(keys);
        let end_l = num - count_r;
        let mut i = 0usize;
        if end_l >= n {
            while i <= end_l - n {
                value_l.storeu(keys.add(i));
                i += n;
            }
        }
        if i < end_l {
            value_l.storeu(buf);
            core::ptr::copy_nonoverlapping(buf, keys.add(i), end_l - i);
        }
    }
    true
}

unsafe fn partition_if_two_keys<T: SortTraits>(
    st: T,
    pivot: T::S,
    keys: *mut <T::S as Simd>::Lane,
    num: usize,
    idx_second: usize,
    second: T::S,
    third: &mut T::S,
    buf: *mut <T::S as Simd>::Lane,
) -> bool {
    let is_pivot_r = all_false::<T::S>(st.compare(pivot, second));
    unsafe {
        if is_pivot_r {
            maybe_partition_two_value_r(st, keys, num, second, pivot, third, buf)
        } else {
            maybe_partition_two_value(
                st,
                keys.add(idx_second),
                num - idx_second,
                pivot,
                second,
                third,
                buf,
            )
        }
    }
}

unsafe fn partition_if_two_samples<T: SortTraits>(
    st: T,
    keys: *mut <T::S as Simd>::Lane,
    num: usize,
    samples: *mut <T::S as Simd>::Lane,
) -> bool {
    let k = sample_lanes::<T::S>();
    let n1 = T::LANES_PER_KEY;
    let value_l = st.set_key(samples);
    let value_r = st.set_key(unsafe { samples.add(k - n1) });
    let prev = st.prev_value(value_r);
    if !all_true::<T::S>(st.equal_keys(value_l, prev)) {
        return false;
    }
    let buf = unsafe { samples.add(k) };
    let mut third = T::S::zero();
    unsafe { maybe_partition_two_value(st, keys, num, value_l, value_r, &mut third, buf) }
}

fn random_chunk_index(num_chunks: u32, bits: u32) -> usize {
    ((bits as u64 * num_chunks as u64) >> 32) as usize
}

unsafe fn draw_samples<T: SortTraits>(
    st: T,
    keys: *mut <T::S as Simd>::Lane,
    num: usize,
    buf: *mut <T::S as Simd>::Lane,
    state: &mut [u64; 3],
) {
    let n = T::S::N;
    let chunk = lanes_per_chunk::<T::S>();
    let mut keys = keys;
    let mut num = num;
    let misalign = ((keys as usize) / core::mem::size_of::<LaneOf<T>>()) & (chunk - 1);
    if misalign != 0 {
        let consume = chunk - misalign;
        keys = unsafe { keys.add(consume) };
        num -= consume;
    }

    let mut bits = [0u32; 6];
    for i in (0..6).step_by(2) {
        let bits64 = random_bits(state);
        bits[i] = bits64 as u32;
        bits[i + 1] = (bits64 >> 32) as u32;
    }
    let num_chunks = (num / chunk).min(u32::MAX as usize) as u32;
    let mut offsets = [0usize; 6];
    for i in 0..6 {
        offsets[i] = random_chunk_index(num_chunks, bits[i]) * chunk;
    }
    unsafe {
        let mut i = 0;
        while i < chunk {
            let v0 = T::S::loadu(keys.add(offsets[0] + i));
            let v1 = T::S::loadu(keys.add(offsets[1] + i));
            let v2 = T::S::loadu(keys.add(offsets[2] + i));
            median_of_3(st, v0, v1, v2).storeu(buf.add(i));
            let v3 = T::S::loadu(keys.add(offsets[3] + i));
            let v4 = T::S::loadu(keys.add(offsets[4] + i));
            let v5 = T::S::loadu(keys.add(offsets[5] + i));
            median_of_3(st, v3, v4, v5).storeu(buf.add(i + chunk));
            i += n;
        }
    }
}

unsafe fn unsorted_sample_equal<T: SortTraits>(st: T, samples: *const <T::S as Simd>::Lane) -> bool {
    let n = T::S::N;
    let k = sample_lanes::<T::S>();
    let first = st.set_key(samples);
    unsafe {
        if !LaneOf::<T>::IS_FLOAT {
            let mut diff = T::S::zero();
            let mut i = 0;
            while i < k {
                let v = T::S::loadu(samples.add(i));
                diff = diff.bitor(first.bitxor(v));
                i += n;
            }
            st.no_key_difference(diff)
        } else {
            let mut i = 0;
            while i < k {
                let v = T::S::loadu(samples.add(i));
                if !all_true::<T::S>(st.equal_keys(v, first)) {
                    return false;
                }
                i += n;
            }
            true
        }
    }
}

unsafe fn sort_samples<T: SortTraits>(
    st: T,
    buf: *mut <T::S as Simd>::Lane,
) {
    let k = sample_lanes::<T::S>();
    unsafe { base_case(st, buf, k, buf.add(k)) };
}

unsafe fn pivot_rank<T: SortTraits>(st: T, samples: *const <T::S as Simd>::Lane) -> usize {
    let k = sample_lanes::<T::S>();
    let n1 = T::LANES_PER_KEY;
    let rank_mid = k / 2;
    unsafe {
        let mut rank_prev = rank_mid - n1;
        loop {
            if !st.equal1(samples.add(rank_prev), samples.add(rank_mid)) {
                break;
            }
            if rank_prev == 0 {
                return 0;
            }
            rank_prev -= n1;
        }
        let mut rank_next = rank_prev + n1;
        loop {
            if !st.equal1(samples.add(rank_next), samples.add(rank_mid)) {
                break;
            }
            if rank_next == k - n1 {
                return rank_prev;
            }
            rank_next += n1;
        }
        let excess_if_median = rank_next - rank_mid;
        let excess_if_prev = rank_mid - rank_prev;
        if excess_if_median < excess_if_prev {
            rank_mid
        } else {
            rank_prev
        }
    }
}

unsafe fn all_equal<T: SortTraits>(
    st: T,
    pivot: T::S,
    keys: *const <T::S as Simd>::Lane,
    num: usize,
    first_mismatch: &mut usize,
) -> bool {
    let n = T::S::N;
    unsafe {
        let mut i = 0;
        if num >= n {
            while i <= num - n {
                let v = T::S::loadu(keys.add(i));
                let diff = st.not_equal_keys(v, pivot);
                if !all_false::<T::S>(diff) {
                    *first_mismatch = i + first_true(diff);
                    return false;
                }
                i += n;
            }
        }
        if i != num {
            i = num - n;
            let v = T::S::loadu(keys.add(i));
            let diff = st.not_equal_keys(v, pivot);
            if !all_false::<T::S>(diff) {
                *first_mismatch = i + first_true(diff);
                return false;
            }
        }
    }
    true
}

unsafe fn exists_any_before<T: SortTraits>(
    st: T,
    keys: *const <T::S as Simd>::Lane,
    num: usize,
    pivot: T::S,
) -> bool {
    let n = T::S::N;
    unsafe {
        let mut i = 0;
        while i <= num - n {
            let curr = T::S::loadu(keys.add(i));
            if !all_false::<T::S>(st.compare(curr, pivot)) {
                return true;
            }
            i += n;
        }
        if i != num {
            let curr = T::S::loadu(keys.add(num - n));
            if !all_false::<T::S>(st.compare(curr, pivot)) {
                return true;
            }
        }
    }
    false
}

unsafe fn exists_any_after<T: SortTraits>(
    st: T,
    keys: *const <T::S as Simd>::Lane,
    num: usize,
    pivot: T::S,
) -> bool {
    let n = T::S::N;
    unsafe {
        let mut i = 0;
        while i <= num - n {
            let curr = T::S::loadu(keys.add(i));
            if !all_false::<T::S>(st.compare(pivot, curr)) {
                return true;
            }
            i += n;
        }
        if i != num {
            let curr = T::S::loadu(keys.add(num - n));
            if !all_false::<T::S>(st.compare(pivot, curr)) {
                return true;
            }
        }
    }
    false
}

unsafe fn choose_pivot_for_equal_samples<T: SortTraits>(
    st: T,
    keys: *mut <T::S as Simd>::Lane,
    num: usize,
    samples: *mut <T::S as Simd>::Lane,
    mut second: T::S,
    mut third: T::S,
    result: &mut PivotResult,
) -> T::S {
    let pivot = st.set_key(samples);
    if all_true::<T::S>(st.equal_keys(pivot, st.first_value())) {
        *result = PivotResult::IsFirst;
        return pivot;
    }
    if all_true::<T::S>(st.equal_keys(pivot, st.last_value())) {
        *result = PivotResult::WasLast;
        return st.prev_value(pivot);
    }

    unsafe {
        if T::IS_KV {
            let before = !all_false::<T::S>(st.compare(second, pivot));
            if before {
                if exists_any_after(st, keys, num, pivot) {
                    *result = PivotResult::Normal;
                    return pivot;
                }
                *result = PivotResult::WasLast;
                return st.prev_value(pivot);
            }
            if exists_any_before(st, keys, num, pivot) {
                *result = PivotResult::Normal;
                return pivot;
            }
        } else {
            st.sort2(&mut second, &mut third);
            let before = !all_false::<T::S>(st.compare(second, pivot));
            let after = !all_false::<T::S>(st.compare(pivot, third));
            if before {
                if after || exists_any_after(st, keys, num, pivot) {
                    *result = PivotResult::Normal;
                    return pivot;
                }
                *result = PivotResult::WasLast;
                return st.prev_value(pivot);
            }
            if exists_any_before(st, keys, num, pivot) {
                *result = PivotResult::Normal;
                return pivot;
            }
        }
    }
    *result = PivotResult::IsFirst;
    pivot
}

unsafe fn try_small_pivot<T: SortTraits>(
    st: T,
    keys: *const <T::S as Simd>::Lane,
    num: usize,
    buf: *mut <T::S as Simd>::Lane,
    pivot: &mut T::S,
) -> bool {
    let n1 = T::LANES_PER_KEY;
    let stride = ((num - n1) >> 3) & !(n1 - 1);
    unsafe {
        let load = |off: usize| {
            if n1 == 1 {
                T::S::splat(*keys.add(off))
            } else {
                let mut tmp = [LaneOf::<T>::zero(); 16];
                core::ptr::copy_nonoverlapping(keys.add(off), tmp.as_mut_ptr(), n1);
                T::S::loadu(tmp.as_ptr())
            }
        };
        let mut v0 = median_of_3(st, load(0), load(3 * stride), load(6 * stride));
        let mut v1 = median_of_3(st, load(stride), load(4 * stride), load(7 * stride));
        let mut v2 = median_of_3(st, load(2 * stride), load(5 * stride), load(num - n1));
        st.sort2(&mut v0, &mut v2);
        st.sort2(&mut v0, &mut v1);
        st.sort2(&mut v1, &mut v2);
        if !all_true::<T::S>(st.compare(v0, v2)) {
            return false;
        }
        let chosen = if all_true::<T::S>(st.compare(v1, v2)) {
            v1
        } else {
            v0
        };
        chosen.storeu(buf);
        *pivot = st.set_key(buf);
        true
    }
}

#[inline(never)]
unsafe fn recurse<T: SortTraits>(
    st: T,
    keys: *mut <T::S as Simd>::Lane,
    num: usize,
    buf: *mut <T::S as Simd>::Lane,
    state: &mut [u64; 3],
    remaining_levels: usize,
    mode: RecurseMode,
    k: usize,
) {
    if num == 0 {
        return;
    }
    let base = base_case_num_lanes::<T::S>();
    if num <= base {
        unsafe { base_case(st, keys, num, buf) };
        if mode == RecurseMode::Select && k < num {
            // After sorting the base case the k-th element is in place.
        }
        return;
    }

    let mut pivot = T::S::zero();
    let mut result = PivotResult::Normal;
    unsafe {
        if num > 8 * base || !try_small_pivot(st, keys, num, buf, &mut pivot) {
            draw_samples(st, keys, num, buf, state);
            if unsorted_sample_equal(st, buf) {
                pivot = st.set_key(buf);
                let mut idx_second = 0usize;
                if all_equal(st, pivot, keys, num, &mut idx_second) {
                    return;
                }
                let second = st.set_key(keys.add(idx_second));
                let mut third = T::S::zero();
                if !T::IS_KV
                    && partition_if_two_keys(
                        st,
                        pivot,
                        keys,
                        num,
                        idx_second,
                        second,
                        &mut third,
                        buf,
                    )
                {
                    return;
                }
                pivot = choose_pivot_for_equal_samples(
                    st, keys, num, buf, second, third, &mut result,
                );
            } else {
                sort_samples(st, buf);
                if !T::IS_KV && partition_if_two_samples(st, keys, num, buf) {
                    return;
                }
                let rank = pivot_rank(st, buf);
                pivot = st.set_key(buf.add(rank));
            }
        }

        if remaining_levels == 0 {
            if mode == RecurseMode::Select {
                heap_select(st, keys, num, k);
            } else {
                heap_sort(st, keys, num);
            }
            return;
        }

        let bound = partition(st, keys, num, pivot, buf);
        match mode {
            RecurseMode::Select => {
                if result != PivotResult::IsFirst && k < bound {
                    recurse(
                        st,
                        keys,
                        bound,
                        buf,
                        state,
                        remaining_levels - 1,
                        mode,
                        k,
                    );
                } else if result != PivotResult::WasLast && k >= bound {
                    recurse(
                        st,
                        keys.add(bound),
                        num - bound,
                        buf,
                        state,
                        remaining_levels - 1,
                        mode,
                        k - bound,
                    );
                }
            }
            RecurseMode::Sort => {
                if result != PivotResult::IsFirst {
                    recurse(
                        st,
                        keys,
                        bound,
                        buf,
                        state,
                        remaining_levels - 1,
                        mode,
                        0,
                    );
                }
                if result != PivotResult::WasLast {
                    recurse(
                        st,
                        keys.add(bound),
                        num - bound,
                        buf,
                        state,
                        remaining_levels - 1,
                        mode,
                        0,
                    );
                }
            }
        }
    }
}

unsafe fn count_and_replace_nan<S: Simd>(st_last: S, keys: *mut S::Lane, num: usize) -> usize {
    if !S::Lane::IS_FLOAT {
        return 0;
    }
    let n = S::N;
    let mut num_nan = 0usize;
    let mut i = 0usize;
    unsafe {
        if num >= n {
            while i <= num - n {
                let v = S::loadu(keys.add(i));
                let is_nan = v.is_nan();
                if is_nan != 0 {
                    let mut tmp = [S::Lane::zero(); 16];
                    v.storeu(tmp.as_mut_ptr());
                    let mut sent = [S::Lane::zero(); 16];
                    st_last.storeu(sent.as_mut_ptr());
                    for lane in 0..n {
                        if (is_nan >> lane) & 1 == 1 {
                            tmp[lane] = sent[lane];
                        }
                    }
                    S::loadu(tmp.as_ptr()).storeu(keys.add(i));
                    num_nan += count_true(is_nan);
                }
                i += n;
            }
        }
        while i < num {
            let v = *keys.add(i);
            // scalar nan check via SIMD splat
            if S::splat(v).is_nan() & 1 == 1 {
                *keys.add(i) = st_last.lane(0);
                num_nan += 1;
            }
            i += 1;
        }
    }
    num_nan
}

unsafe fn fill_nan_tail<S: Simd>(keys: *mut S::Lane, num: usize, num_nan: usize, nan: S::Lane) {
    if num_nan == 0 {
        return;
    }
    unsafe {
        for i in 0..num_nan {
            *keys.add(num - num_nan + i) = nan;
        }
    }
}

fn canonical_nan<T: Lane>() -> T {
    let mut x = T::zero();
    if core::mem::size_of::<T>() == 4 {
        let bits = f32::NAN.to_bits();
        unsafe {
            core::ptr::copy_nonoverlapping(
                &bits as *const u32 as *const u8,
                &mut x as *mut T as *mut u8,
                4,
            );
        }
    } else if core::mem::size_of::<T>() == 8 && T::IS_FLOAT {
        let bits = f64::NAN.to_bits();
        unsafe {
            core::ptr::copy_nonoverlapping(
                &bits as *const u64 as *const u8,
                &mut x as *mut T as *mut u8,
                8,
            );
        }
    }
    x
}

pub unsafe fn sort_lanes<T: SortTraits>(st: T, keys: *mut <T::S as Simd>::Lane, num: usize) {
    let mut storage = AlignedBuf::<<T::S as Simd>::Lane>::new();
    let buf = storage.as_mut_ptr();
    let _ = buf_lanes::<T::S>();
    unsafe {
        let num_nan = count_and_replace_nan(st.last_value(), keys, num);
        if num > 1 {
            if num <= base_case_num_lanes::<T::S>() {
                base_case(st, keys, num, buf);
            } else {
                crate::rng::with_state(|state| {
                    recurse(st, keys, num, buf, state, MAX_LEVELS, RecurseMode::Sort, 0);
                });
            }
        }
        fill_nan_tail::<T::S>(keys, num, num_nan, canonical_nan());
    }
}

pub unsafe fn partial_sort_lanes<T: SortTraits>(
    st: T,
    keys: *mut <T::S as Simd>::Lane,
    num: usize,
    k: usize,
) {
    if k == 0 || num == 0 {
        return;
    }
    unsafe {
        let k = k.min(num);
        // Select index `k` leaves the smallest `k` lanes in `[0, k)`.
        // `k` must be a multiple of lanes-per-key.
        if k < num {
            select_lanes(st, keys, num, k);
        }
        sort_lanes(st, keys, k);
    }
}

pub unsafe fn select_lanes<T: SortTraits>(
    st: T,
    keys: *mut <T::S as Simd>::Lane,
    num: usize,
    k: usize,
) {
    if num == 0 || k >= num {
        return;
    }
    let mut storage = AlignedBuf::<<T::S as Simd>::Lane>::new();
    let buf = storage.as_mut_ptr();
    unsafe {
        // Move NaNs to the back for floats.
        let mut valid = num;
        if LaneOf::<T>::IS_FLOAT {
            let mut w = 0usize;
            for i in 0..num {
                let v = *keys.add(i);
                if S_is_nan::<T::S>(v) {
                    continue;
                }
                *keys.add(w) = v;
                w += 1;
            }
            let nan = canonical_nan::<LaneOf<T>>();
            for i in w..num {
                *keys.add(i) = nan;
            }
            valid = w;
            if k >= valid {
                return;
            }
        }
        if valid <= base_case_num_lanes::<T::S>() {
            base_case(st, keys, valid, buf);
        } else {
            crate::rng::with_state(|state| {
                recurse(
                    st,
                    keys,
                    valid,
                    buf,
                    state,
                    MAX_LEVELS,
                    RecurseMode::Select,
                    k,
                );
            });
        }
    }
}

fn S_is_nan<S: Simd>(v: S::Lane) -> bool {
    S::splat(v).is_nan() & 1 == 1
}

// Keep Order used.
#[allow(dead_code)]
fn _order_marker<O: Order>() -> bool {
    O::ASCENDING
}
