//! Native Rust port of Google Highway's vectorized quicksort (vqsort).
//!
//! Unstable, in-place sort for primitive keys. On `x86_64` the hot path uses
//! AVX2 SIMD primitives; other targets use the same algorithm with a portable
//! lane-array backend.

#![allow(unsafe_code)]

mod algorithm;
#[cfg(target_arch = "x86_64")]
mod avx2;
mod basecase;
mod keys;
mod lane;
mod networks;
mod rng;
mod simd;
#[cfg(target_arch = "x86_64")]
mod sse;
mod traits;

pub use keys::{Key32Value32, Key64Value64};

use crate::algorithm::{partial_sort_lanes, select_lanes, sort_lanes};
use crate::simd::ArraySimd;
use crate::traits::{Ascending, Descending, LaneTraits};

/// Sort `keys` in ascending order.
pub fn sort<T: Vqsort>(keys: &mut [T]) {
    T::sort(keys, true);
}

/// Sort `keys` in descending order.
pub fn sort_descending<T: Vqsort>(keys: &mut [T]) {
    T::sort(keys, false);
}

/// Place the smallest `k` keys in `keys[..k]`, sorted ascending.
pub fn partial_sort<T: Vqsort>(keys: &mut [T], k: usize) {
    T::partial_sort(keys, k, true);
}

/// Place the largest `k` keys in `keys[..k]`, sorted descending.
pub fn partial_sort_descending<T: Vqsort>(keys: &mut [T], k: usize) {
    T::partial_sort(keys, k, false);
}

/// Partition so `keys[k]` is the key that would sit there after an ascending sort.
pub fn select<T: Vqsort>(keys: &mut [T], k: usize) {
    T::select(keys, k, true);
}

/// Partition so `keys[k]` is the key that would sit there after a descending sort.
pub fn select_descending<T: Vqsort>(keys: &mut [T], k: usize) {
    T::select(keys, k, false);
}

/// Types that vqsort can sort.
pub trait Vqsort: Sized {
    fn sort(keys: &mut [Self], ascending: bool);
    fn partial_sort(keys: &mut [Self], k: usize, ascending: bool);
    fn select(keys: &mut [Self], k: usize, ascending: bool);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sort_avx2<S, T>(keys: &mut [T], ascending: bool)
where
    S: crate::simd::Simd<Lane = T>,
    T: crate::traits::LaneFirst + crate::traits::LtLane + crate::basecase::BaseLane,
{
    unsafe {
        if ascending {
            sort_lanes(
                LaneTraits::<S, Ascending, false, false>::new(),
                keys.as_mut_ptr(),
                keys.len(),
            );
        } else {
            sort_lanes(
                LaneTraits::<S, Descending, false, false>::new(),
                keys.as_mut_ptr(),
                keys.len(),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn partial_avx2<S, T>(keys: &mut [T], k: usize, ascending: bool)
where
    S: crate::simd::Simd<Lane = T>,
    T: crate::traits::LaneFirst + crate::traits::LtLane + crate::basecase::BaseLane,
{
    unsafe {
        if ascending {
            partial_sort_lanes(
                LaneTraits::<S, Ascending, false, false>::new(),
                keys.as_mut_ptr(),
                keys.len(),
                k,
            );
        } else {
            partial_sort_lanes(
                LaneTraits::<S, Descending, false, false>::new(),
                keys.as_mut_ptr(),
                keys.len(),
                k,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn select_avx2<S, T>(keys: &mut [T], k: usize, ascending: bool)
where
    S: crate::simd::Simd<Lane = T>,
    T: crate::traits::LaneFirst + crate::traits::LtLane + crate::basecase::BaseLane,
{
    unsafe {
        if ascending {
            select_lanes(
                LaneTraits::<S, Ascending, false, false>::new(),
                keys.as_mut_ptr(),
                keys.len(),
                k,
            );
        } else {
            select_lanes(
                LaneTraits::<S, Descending, false, false>::new(),
                keys.as_mut_ptr(),
                keys.len(),
                k,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sort_avx2_u64_lanes<const KV: bool, const KV128: bool>(
    lanes: &mut [u64],
    ascending: bool,
) {
    unsafe {
        if ascending {
            sort_lanes(
                LaneTraits::<avx2::Avx2U64, Ascending, KV, KV128>::new(),
                lanes.as_mut_ptr(),
                lanes.len(),
            );
        } else {
            sort_lanes(
                LaneTraits::<avx2::Avx2U64, Descending, KV, KV128>::new(),
                lanes.as_mut_ptr(),
                lanes.len(),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn partial_avx2_u64_lanes<const KV: bool, const KV128: bool>(
    lanes: &mut [u64],
    k: usize,
    ascending: bool,
) {
    unsafe {
        if ascending {
            partial_sort_lanes(
                LaneTraits::<avx2::Avx2U64, Ascending, KV, KV128>::new(),
                lanes.as_mut_ptr(),
                lanes.len(),
                k,
            );
        } else {
            partial_sort_lanes(
                LaneTraits::<avx2::Avx2U64, Descending, KV, KV128>::new(),
                lanes.as_mut_ptr(),
                lanes.len(),
                k,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn select_avx2_u64_lanes<const KV: bool, const KV128: bool>(
    lanes: &mut [u64],
    k: usize,
    ascending: bool,
) {
    unsafe {
        if ascending {
            select_lanes(
                LaneTraits::<avx2::Avx2U64, Ascending, KV, KV128>::new(),
                lanes.as_mut_ptr(),
                lanes.len(),
                k,
            );
        } else {
            select_lanes(
                LaneTraits::<avx2::Avx2U64, Descending, KV, KV128>::new(),
                lanes.as_mut_ptr(),
                lanes.len(),
                k,
            );
        }
    }
}

fn sort_u64_lanes<const KV: bool, const KV128: bool>(lanes: &mut [u64], ascending: bool) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2::have_avx2() {
            unsafe { sort_avx2_u64_lanes::<KV, KV128>(lanes, ascending) };
            return;
        }
    }
    unsafe {
        if ascending {
            sort_lanes(
                LaneTraits::<ArraySimd<u64, 4>, Ascending, KV, KV128>::new(),
                lanes.as_mut_ptr(),
                lanes.len(),
            );
        } else {
            sort_lanes(
                LaneTraits::<ArraySimd<u64, 4>, Descending, KV, KV128>::new(),
                lanes.as_mut_ptr(),
                lanes.len(),
            );
        }
    }
}

fn partial_u64_lanes<const KV: bool, const KV128: bool>(
    lanes: &mut [u64],
    k: usize,
    ascending: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2::have_avx2() {
            unsafe { partial_avx2_u64_lanes::<KV, KV128>(lanes, k, ascending) };
            return;
        }
    }
    unsafe {
        if ascending {
            partial_sort_lanes(
                LaneTraits::<ArraySimd<u64, 4>, Ascending, KV, KV128>::new(),
                lanes.as_mut_ptr(),
                lanes.len(),
                k,
            );
        } else {
            partial_sort_lanes(
                LaneTraits::<ArraySimd<u64, 4>, Descending, KV, KV128>::new(),
                lanes.as_mut_ptr(),
                lanes.len(),
                k,
            );
        }
    }
}

fn select_u64_lanes<const KV: bool, const KV128: bool>(
    lanes: &mut [u64],
    k: usize,
    ascending: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2::have_avx2() {
            unsafe { select_avx2_u64_lanes::<KV, KV128>(lanes, k, ascending) };
            return;
        }
    }
    unsafe {
        if ascending {
            select_lanes(
                LaneTraits::<ArraySimd<u64, 4>, Ascending, KV, KV128>::new(),
                lanes.as_mut_ptr(),
                lanes.len(),
                k,
            );
        } else {
            select_lanes(
                LaneTraits::<ArraySimd<u64, 4>, Descending, KV, KV128>::new(),
                lanes.as_mut_ptr(),
                lanes.len(),
                k,
            );
        }
    }
}

macro_rules! impl_primitive {
    ($t:ty, $simd:ty, $avx:ty) => {
        impl Vqsort for $t {
            fn sort(keys: &mut [Self], ascending: bool) {
                #[cfg(target_arch = "x86_64")]
                {
                    if avx2::have_avx2() {
                        unsafe { sort_avx2::<$avx, $t>(keys, ascending) };
                        return;
                    }
                }
                unsafe {
                    if ascending {
                        sort_lanes(
                            LaneTraits::<$simd, Ascending, false, false>::new(),
                            keys.as_mut_ptr(),
                            keys.len(),
                        );
                    } else {
                        sort_lanes(
                            LaneTraits::<$simd, Descending, false, false>::new(),
                            keys.as_mut_ptr(),
                            keys.len(),
                        );
                    }
                }
            }
            fn partial_sort(keys: &mut [Self], k: usize, ascending: bool) {
                #[cfg(target_arch = "x86_64")]
                {
                    if avx2::have_avx2() {
                        unsafe { partial_avx2::<$avx, $t>(keys, k, ascending) };
                        return;
                    }
                }
                unsafe {
                    if ascending {
                        partial_sort_lanes(
                            LaneTraits::<$simd, Ascending, false, false>::new(),
                            keys.as_mut_ptr(),
                            keys.len(),
                            k,
                        );
                    } else {
                        partial_sort_lanes(
                            LaneTraits::<$simd, Descending, false, false>::new(),
                            keys.as_mut_ptr(),
                            keys.len(),
                            k,
                        );
                    }
                }
            }
            fn select(keys: &mut [Self], k: usize, ascending: bool) {
                #[cfg(target_arch = "x86_64")]
                {
                    if avx2::have_avx2() {
                        unsafe { select_avx2::<$avx, $t>(keys, k, ascending) };
                        return;
                    }
                }
                unsafe {
                    if ascending {
                        select_lanes(
                            LaneTraits::<$simd, Ascending, false, false>::new(),
                            keys.as_mut_ptr(),
                            keys.len(),
                            k,
                        );
                    } else {
                        select_lanes(
                            LaneTraits::<$simd, Descending, false, false>::new(),
                            keys.as_mut_ptr(),
                            keys.len(),
                            k,
                        );
                    }
                }
            }
        }
    };
}

impl_primitive!(u16, ArraySimd<u16, 16>, avx2::Avx2U16);
impl_primitive!(i16, ArraySimd<i16, 16>, avx2::Avx2I16);
impl_primitive!(u32, ArraySimd<u32, 8>, avx2::Avx2U32);
impl_primitive!(i32, ArraySimd<i32, 8>, avx2::Avx2I32);
impl_primitive!(u64, ArraySimd<u64, 4>, avx2::Avx2U64);
impl_primitive!(i64, ArraySimd<i64, 4>, avx2::Avx2I64);
impl_primitive!(f32, ArraySimd<f32, 8>, avx2::Avx2F32);
impl_primitive!(f64, ArraySimd<f64, 4>, avx2::Avx2F64);

impl Vqsort for usize {
    fn sort(keys: &mut [Self], ascending: bool) {
        #[cfg(target_pointer_width = "64")]
        {
            let keys = unsafe {
                core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, keys.len())
            };
            u64::sort(keys, ascending);
        }
        #[cfg(target_pointer_width = "32")]
        {
            let keys = unsafe {
                core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u32, keys.len())
            };
            u32::sort(keys, ascending);
        }
    }
    fn partial_sort(keys: &mut [Self], k: usize, ascending: bool) {
        #[cfg(target_pointer_width = "64")]
        {
            let keys = unsafe {
                core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, keys.len())
            };
            u64::partial_sort(keys, k, ascending);
        }
        #[cfg(target_pointer_width = "32")]
        {
            let keys = unsafe {
                core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u32, keys.len())
            };
            u32::partial_sort(keys, k, ascending);
        }
    }
    fn select(keys: &mut [Self], k: usize, ascending: bool) {
        #[cfg(target_pointer_width = "64")]
        {
            let keys = unsafe {
                core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, keys.len())
            };
            u64::select(keys, k, ascending);
        }
        #[cfg(target_pointer_width = "32")]
        {
            let keys = unsafe {
                core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u32, keys.len())
            };
            u32::select(keys, k, ascending);
        }
    }
}

impl Vqsort for isize {
    fn sort(keys: &mut [Self], ascending: bool) {
        #[cfg(target_pointer_width = "64")]
        {
            let keys = unsafe {
                core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut i64, keys.len())
            };
            i64::sort(keys, ascending);
        }
        #[cfg(target_pointer_width = "32")]
        {
            let keys = unsafe {
                core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut i32, keys.len())
            };
            i32::sort(keys, ascending);
        }
    }
    fn partial_sort(keys: &mut [Self], k: usize, ascending: bool) {
        #[cfg(target_pointer_width = "64")]
        {
            let keys = unsafe {
                core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut i64, keys.len())
            };
            i64::partial_sort(keys, k, ascending);
        }
        #[cfg(target_pointer_width = "32")]
        {
            let keys = unsafe {
                core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut i32, keys.len())
            };
            i32::partial_sort(keys, k, ascending);
        }
    }
    fn select(keys: &mut [Self], k: usize, ascending: bool) {
        #[cfg(target_pointer_width = "64")]
        {
            let keys = unsafe {
                core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut i64, keys.len())
            };
            i64::select(keys, k, ascending);
        }
        #[cfg(target_pointer_width = "32")]
        {
            let keys = unsafe {
                core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut i32, keys.len())
            };
            i32::select(keys, k, ascending);
        }
    }
}

impl Vqsort for Key32Value32 {
    fn sort(keys: &mut [Self], ascending: bool) {
        let lanes = unsafe {
            core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, keys.len())
        };
        sort_u64_lanes::<true, false>(lanes, ascending);
    }
    fn partial_sort(keys: &mut [Self], k: usize, ascending: bool) {
        let lanes = unsafe {
            core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, keys.len())
        };
        partial_u64_lanes::<true, false>(lanes, k, ascending);
    }
    fn select(keys: &mut [Self], k: usize, ascending: bool) {
        let lanes = unsafe {
            core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, keys.len())
        };
        select_u64_lanes::<true, false>(lanes, k, ascending);
    }
}

fn sort_u128_lanes(keys: &mut [u64], ascending: bool, kv: bool) {
    if kv {
        sort_u64_lanes::<true, true>(keys, ascending);
    } else {
        sort_u64_lanes::<false, true>(keys, ascending);
    }
}

impl Vqsort for u128 {
    fn sort(keys: &mut [Self], ascending: bool) {
        let lanes =
            unsafe { core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, keys.len() * 2) };
        sort_u128_lanes(lanes, ascending, false);
    }
    fn partial_sort(keys: &mut [Self], k: usize, ascending: bool) {
        let n = keys.len();
        let lanes =
            unsafe { core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, n * 2) };
        u128_partial(lanes, n, k, ascending, false);
    }
    fn select(keys: &mut [Self], k: usize, ascending: bool) {
        let n = keys.len();
        let lanes =
            unsafe { core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, n * 2) };
        u128_select(lanes, n, k, ascending, false);
    }
}

fn u128_partial(lanes: &mut [u64], n: usize, k: usize, ascending: bool, kv: bool) {
    let k = k.min(n);
    if kv {
        partial_u64_lanes::<true, true>(lanes, k * 2, ascending);
    } else {
        partial_u64_lanes::<false, true>(lanes, k * 2, ascending);
    }
}

fn u128_select(lanes: &mut [u64], n: usize, k: usize, ascending: bool, kv: bool) {
    if k >= n {
        return;
    }
    if kv {
        select_u64_lanes::<true, true>(lanes, k * 2, ascending);
    } else {
        select_u64_lanes::<false, true>(lanes, k * 2, ascending);
    }
}

impl Vqsort for i128 {
    fn sort(keys: &mut [Self], ascending: bool) {
        let n = keys.len();
        let lanes =
            unsafe { core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, n * 2) };
        for i in 0..n {
            lanes[2 * i + 1] ^= 1u64 << 63;
        }
        sort_u128_lanes(lanes, ascending, false);
        for i in 0..n {
            lanes[2 * i + 1] ^= 1u64 << 63;
        }
    }
    fn partial_sort(keys: &mut [Self], k: usize, ascending: bool) {
        let n = keys.len();
        let lanes =
            unsafe { core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, n * 2) };
        for i in 0..n {
            lanes[2 * i + 1] ^= 1u64 << 63;
        }
        u128_partial(lanes, n, k, ascending, false);
        for i in 0..n {
            lanes[2 * i + 1] ^= 1u64 << 63;
        }
    }
    fn select(keys: &mut [Self], k: usize, ascending: bool) {
        let n = keys.len();
        if k >= n {
            return;
        }
        let lanes =
            unsafe { core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, n * 2) };
        for i in 0..n {
            lanes[2 * i + 1] ^= 1u64 << 63;
        }
        u128_select(lanes, n, k, ascending, false);
        for i in 0..n {
            lanes[2 * i + 1] ^= 1u64 << 63;
        }
    }
}

impl Vqsort for Key64Value64 {
    fn sort(keys: &mut [Self], ascending: bool) {
        let lanes = unsafe {
            core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, keys.len() * 2)
        };
        sort_u128_lanes(lanes, ascending, true);
    }
    fn partial_sort(keys: &mut [Self], k: usize, ascending: bool) {
        let n = keys.len();
        let lanes = unsafe {
            core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, n * 2)
        };
        u128_partial(lanes, n, k, ascending, true);
    }
    fn select(keys: &mut [Self], k: usize, ascending: bool) {
        let n = keys.len();
        let lanes = unsafe {
            core::slice::from_raw_parts_mut(keys.as_mut_ptr() as *mut u64, n * 2)
        };
        u128_select(lanes, n, k, ascending, true);
    }
}

