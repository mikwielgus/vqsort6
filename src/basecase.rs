//! Size-specialized base cases, matching Highway `BaseCaseDispatch`.

use crate::lane::Lane;
use crate::networks::{sort_and_merge8, sort_and_merge16};
use crate::simd::{ArraySimd, Simd};
use crate::traits::{LaneFirst, LaneTraits, LtLane, Order, SortTraits};

#[cfg(target_arch = "x86_64")]
use crate::avx2::{Avx2F32, Avx2F64, Avx2I16, Avx2I32, Avx2I64, Avx2U16, Avx2U32, Avx2U64};
#[cfg(target_arch = "x86_64")]
use crate::sse::{Sse, SseF32, SseF64};

#[inline(never)]
pub unsafe fn run<S, O, const KV: bool, const KV128: bool>(
    keys: *mut S::Lane,
    num_lanes: usize,
    buf: *mut S::Lane,
) where
    S: Simd,
    S::Lane: BaseLane,
    O: Order,
{
    let lpk = if KV128 { 2 } else { 1 };
    if num_lanes / lpk <= 1 {
        return;
    }

    let flip = S::Lane::UNSIGNED
        && core::mem::size_of::<S::Lane>() == 8
        && !KV
        && !KV128
        && !S::Lane::IS_FLOAT;
    if flip {
        unsafe {
            dispatch_i64::<O>(
                keys as *mut i64,
                num_lanes,
                buf as *mut i64,
                S::N,
                S::ACCELERATED,
            )
        };
        return;
    }

    unsafe {
        dispatch_lane::<S::Lane, O, KV, KV128>(
            keys,
            num_lanes,
            buf,
            S::N,
            S::ACCELERATED,
            lpk,
        );
    }
}

fn ceil_log2(num_keys: usize) -> u32 {
    usize::BITS - (num_keys - 1).leading_zeros()
}

pub(crate) trait BaseLane: LaneFirst + LtLane {
    unsafe fn dispatch<O: Order, const KV: bool, const KV128: bool>(
        keys: *mut Self,
        num_lanes: usize,
        buf: *mut Self,
        full_lanes: usize,
        accelerated: bool,
        lpk: usize,
    );
}

unsafe fn dispatch_lane<L, O, const KV: bool, const KV128: bool>(
    keys: *mut L,
    num_lanes: usize,
    buf: *mut L,
    full_lanes: usize,
    accelerated: bool,
    lpk: usize,
) where
    L: BaseLane,
    O: Order,
{
    unsafe { L::dispatch::<O, KV, KV128>(keys, num_lanes, buf, full_lanes, accelerated, lpk) }
}

unsafe fn dispatch_i64<O: Order>(
    keys: *mut i64,
    num_lanes: usize,
    buf: *mut i64,
    full_lanes: usize,
    accelerated: bool,
) {
    unsafe {
        dispatch_select::<i64, O, false, false>(
            accelerated,
            keys,
            buf,
            num_lanes,
            full_lanes,
            1,
            select_i64_flip::<O, false, false>,
        )
    }
}

#[inline(always)]
fn lane_sign_bit<T: Lane>() -> T {
    let mut x = T::zero();
    let bit = 1u64 << 63;
    unsafe {
        core::ptr::copy_nonoverlapping(
            &bit as *const u64 as *const u8,
            &mut x as *mut T as *mut u8,
            8,
        );
    }
    x
}

#[inline(always)]
fn flip_sign<S: Simd, const FLIP: bool>(v: S) -> S {
    if FLIP {
        v.bitxor(S::splat(lane_sign_bit::<S::Lane>()))
    } else {
        v
    }
}

type LaneOf<T> = <<T as SortTraits>::S as Simd>::Lane;

#[inline(always)]
unsafe fn load_vec<S: Simd, const FLIP: bool>(ptr: *const S::Lane) -> S {
    flip_sign::<S, FLIP>(unsafe { S::loadu(ptr) })
}

#[inline(always)]
unsafe fn store_vec<S: Simd, const FLIP: bool>(v: S, ptr: *mut S::Lane) {
    unsafe { flip_sign::<S, FLIP>(v).storeu(ptr) }
}

unsafe fn sort2_st<T: SortTraits, const FLIP: bool>(st: T, keys: *mut LaneOf<T>, lanes: usize) {
    unsafe {
        let mut v0 = load_vec::<T::S, FLIP>(keys);
        let mut v1 = load_vec::<T::S, FLIP>(keys.add(lanes));
        st.sort2(&mut v0, &mut v1);
        store_vec::<T::S, FLIP>(v0, keys);
        store_vec::<T::S, FLIP>(v1, keys.add(lanes));
    }
}

unsafe fn sort3to4_st<T: SortTraits, const FLIP: bool>(
    st: T,
    keys: *mut LaneOf<T>,
    num_keys: usize,
    buf: *mut LaneOf<T>,
    lanes: usize,
) {
    unsafe {
        let pad = st.last_value();
        pad.storeu(buf);
        let in_out3 = if num_keys == 3 {
            buf
        } else {
            keys.add(3 * lanes)
        };
        let mut v0 = load_vec::<T::S, FLIP>(keys);
        let mut v1 = load_vec::<T::S, FLIP>(keys.add(lanes));
        let mut v2 = load_vec::<T::S, FLIP>(keys.add(2 * lanes));
        let mut v3 = if num_keys == 3 {
            pad
        } else {
            load_vec::<T::S, FLIP>(in_out3)
        };
        st.sort2(&mut v0, &mut v1);
        st.sort2(&mut v2, &mut v3);
        st.sort2(&mut v0, &mut v2);
        st.sort2(&mut v1, &mut v3);
        st.sort2(&mut v1, &mut v2);
        store_vec::<T::S, FLIP>(v0, keys);
        store_vec::<T::S, FLIP>(v1, keys.add(lanes));
        store_vec::<T::S, FLIP>(v2, keys.add(2 * lanes));
        if num_keys == 3 {
            pad.storeu(buf);
        } else {
            store_vec::<T::S, FLIP>(v3, in_out3);
        }
    }
}

/// Copy the second half of a base-case range into `buf`, padding unused lanes.
/// Matches Highway `CopyHalfToPaddedBuf` so later row loads are full vectors.
unsafe fn copy_half_to_padded_buf<S: Simd, const FLIP: bool>(
    keys: *const S::Lane,
    num_lanes: usize,
    buf: *mut S::Lane,
    rows: usize,
    lanes_per_row: usize,
    pad: S,
) {
    let min_lanes = rows / 2 * lanes_per_row;
    let n = lanes_per_row;
    let total = rows * lanes_per_row;
    unsafe {
        let mut i = min_lanes;
        while i + n <= num_lanes {
            load_vec::<S, FLIP>(keys.add(i)).storeu(buf.add(i));
            i += n;
        }
        let mut j = i;
        while j < total {
            pad.storeu(buf.add(j));
            j += n;
        }
        if i < num_lanes {
            let last = num_lanes - n;
            load_vec::<S, FLIP>(keys.add(last)).storeu(buf.add(last));
        }
    }
}

unsafe fn copy_half_from_buf<S: Simd, const FLIP: bool>(
    buf: *const S::Lane,
    keys: *mut S::Lane,
    num_lanes: usize,
    rows: usize,
    lanes_per_row: usize,
) {
    let min_lanes = rows / 2 * lanes_per_row;
    let n = lanes_per_row;
    unsafe {
        let mut i = min_lanes;
        while i + n <= num_lanes {
            let v = flip_sign::<S, FLIP>(S::loadu(buf.add(i)));
            v.storeu(keys.add(i));
            i += n;
        }
        if i < num_lanes {
            // Do not overlap into the first half: those lanes are already stored.
            let valid = num_lanes - i;
            let v = flip_sign::<S, FLIP>(S::loadu(buf.add(i)));
            let mut tmp = [S::Lane::zero(); 16];
            v.storeu(tmp.as_mut_ptr());
            core::ptr::copy_nonoverlapping(tmp.as_ptr(), keys.add(i), valid);
        }
    }
}

#[inline(never)]
unsafe fn sort_rows_st<T: SortTraits, const ROWS: usize, const FLIP: bool>(
    st: T,
    keys: *mut LaneOf<T>,
    num_lanes: usize,
    buf: *mut LaneOf<T>,
    lanes_per_row: usize,
) {
    let pad = st.last_value();
    let full = num_lanes == ROWS * lanes_per_row;
    if !full {
        unsafe {
            copy_half_to_padded_buf::<T::S, FLIP>(keys, num_lanes, buf, ROWS, lanes_per_row, pad);
        }
    }
    if ROWS == 8 {
        let mut v0 = unsafe { load_vec::<T::S, FLIP>(keys) };
        let mut v1 = unsafe { load_vec::<T::S, FLIP>(keys.add(lanes_per_row)) };
        let mut v2 = unsafe { load_vec::<T::S, FLIP>(keys.add(2 * lanes_per_row)) };
        let mut v3 = unsafe { load_vec::<T::S, FLIP>(keys.add(3 * lanes_per_row)) };
        let mut v4 = unsafe {
            if full {
                load_vec::<T::S, FLIP>(keys.add(4 * lanes_per_row))
            } else {
                T::S::loadu(buf.add(4 * lanes_per_row))
            }
        };
        let mut v5 = unsafe {
            if full {
                load_vec::<T::S, FLIP>(keys.add(5 * lanes_per_row))
            } else {
                T::S::loadu(buf.add(5 * lanes_per_row))
            }
        };
        let mut v6 = unsafe {
            if full {
                load_vec::<T::S, FLIP>(keys.add(6 * lanes_per_row))
            } else {
                T::S::loadu(buf.add(6 * lanes_per_row))
            }
        };
        let mut v7 = unsafe {
            if full {
                load_vec::<T::S, FLIP>(keys.add(7 * lanes_per_row))
            } else {
                T::S::loadu(buf.add(7 * lanes_per_row))
            }
        };
        sort_and_merge8(st, &mut v0, &mut v1, &mut v2, &mut v3, &mut v4, &mut v5, &mut v6, &mut v7);
        unsafe {
            store_vec::<T::S, FLIP>(v0, keys);
            store_vec::<T::S, FLIP>(v1, keys.add(lanes_per_row));
            store_vec::<T::S, FLIP>(v2, keys.add(2 * lanes_per_row));
            store_vec::<T::S, FLIP>(v3, keys.add(3 * lanes_per_row));
            if full {
                store_vec::<T::S, FLIP>(v4, keys.add(4 * lanes_per_row));
                store_vec::<T::S, FLIP>(v5, keys.add(5 * lanes_per_row));
                store_vec::<T::S, FLIP>(v6, keys.add(6 * lanes_per_row));
                store_vec::<T::S, FLIP>(v7, keys.add(7 * lanes_per_row));
            } else {
                v4.storeu(buf.add(4 * lanes_per_row));
                v5.storeu(buf.add(5 * lanes_per_row));
                v6.storeu(buf.add(6 * lanes_per_row));
                v7.storeu(buf.add(7 * lanes_per_row));
                copy_half_from_buf::<T::S, FLIP>(buf, keys, num_lanes, 8, lanes_per_row);
            }
        }
    } else {
        let mut v0 = unsafe { load_vec::<T::S, FLIP>(keys) };
        let mut v1 = unsafe { load_vec::<T::S, FLIP>(keys.add(lanes_per_row)) };
        let mut v2 = unsafe { load_vec::<T::S, FLIP>(keys.add(2 * lanes_per_row)) };
        let mut v3 = unsafe { load_vec::<T::S, FLIP>(keys.add(3 * lanes_per_row)) };
        let mut v4 = unsafe { load_vec::<T::S, FLIP>(keys.add(4 * lanes_per_row)) };
        let mut v5 = unsafe { load_vec::<T::S, FLIP>(keys.add(5 * lanes_per_row)) };
        let mut v6 = unsafe { load_vec::<T::S, FLIP>(keys.add(6 * lanes_per_row)) };
        let mut v7 = unsafe { load_vec::<T::S, FLIP>(keys.add(7 * lanes_per_row)) };
        let mut v8 = unsafe {
            if full {
                load_vec::<T::S, FLIP>(keys.add(8 * lanes_per_row))
            } else {
                T::S::loadu(buf.add(8 * lanes_per_row))
            }
        };
        let mut v9 = unsafe {
            if full {
                load_vec::<T::S, FLIP>(keys.add(9 * lanes_per_row))
            } else {
                T::S::loadu(buf.add(9 * lanes_per_row))
            }
        };
        let mut va = unsafe {
            if full {
                load_vec::<T::S, FLIP>(keys.add(10 * lanes_per_row))
            } else {
                T::S::loadu(buf.add(10 * lanes_per_row))
            }
        };
        let mut vb = unsafe {
            if full {
                load_vec::<T::S, FLIP>(keys.add(11 * lanes_per_row))
            } else {
                T::S::loadu(buf.add(11 * lanes_per_row))
            }
        };
        let mut vc = unsafe {
            if full {
                load_vec::<T::S, FLIP>(keys.add(12 * lanes_per_row))
            } else {
                T::S::loadu(buf.add(12 * lanes_per_row))
            }
        };
        let mut vd = unsafe {
            if full {
                load_vec::<T::S, FLIP>(keys.add(13 * lanes_per_row))
            } else {
                T::S::loadu(buf.add(13 * lanes_per_row))
            }
        };
        let mut ve = unsafe {
            if full {
                load_vec::<T::S, FLIP>(keys.add(14 * lanes_per_row))
            } else {
                T::S::loadu(buf.add(14 * lanes_per_row))
            }
        };
        let mut vf = unsafe {
            if full {
                load_vec::<T::S, FLIP>(keys.add(15 * lanes_per_row))
            } else {
                T::S::loadu(buf.add(15 * lanes_per_row))
            }
        };
        sort_and_merge16(
            st, &mut v0, &mut v1, &mut v2, &mut v3, &mut v4, &mut v5, &mut v6, &mut v7, &mut v8,
            &mut v9, &mut va, &mut vb, &mut vc, &mut vd, &mut ve, &mut vf,
        );
        unsafe {
            store_vec::<T::S, FLIP>(v0, keys);
            store_vec::<T::S, FLIP>(v1, keys.add(lanes_per_row));
            store_vec::<T::S, FLIP>(v2, keys.add(2 * lanes_per_row));
            store_vec::<T::S, FLIP>(v3, keys.add(3 * lanes_per_row));
            store_vec::<T::S, FLIP>(v4, keys.add(4 * lanes_per_row));
            store_vec::<T::S, FLIP>(v5, keys.add(5 * lanes_per_row));
            store_vec::<T::S, FLIP>(v6, keys.add(6 * lanes_per_row));
            store_vec::<T::S, FLIP>(v7, keys.add(7 * lanes_per_row));
            if full {
                store_vec::<T::S, FLIP>(v8, keys.add(8 * lanes_per_row));
                store_vec::<T::S, FLIP>(v9, keys.add(9 * lanes_per_row));
                store_vec::<T::S, FLIP>(va, keys.add(10 * lanes_per_row));
                store_vec::<T::S, FLIP>(vb, keys.add(11 * lanes_per_row));
                store_vec::<T::S, FLIP>(vc, keys.add(12 * lanes_per_row));
                store_vec::<T::S, FLIP>(vd, keys.add(13 * lanes_per_row));
                store_vec::<T::S, FLIP>(ve, keys.add(14 * lanes_per_row));
                store_vec::<T::S, FLIP>(vf, keys.add(15 * lanes_per_row));
            } else {
                v8.storeu(buf.add(8 * lanes_per_row));
                v9.storeu(buf.add(9 * lanes_per_row));
                va.storeu(buf.add(10 * lanes_per_row));
                vb.storeu(buf.add(11 * lanes_per_row));
                vc.storeu(buf.add(12 * lanes_per_row));
                vd.storeu(buf.add(13 * lanes_per_row));
                ve.storeu(buf.add(14 * lanes_per_row));
                vf.storeu(buf.add(15 * lanes_per_row));
                copy_half_from_buf::<T::S, FLIP>(buf, keys, num_lanes, 16, lanes_per_row);
            }
        }
    }
}

macro_rules! impl_base_lane {
    ($lane:ty, $select:ident, $w1:ty, $w2:ty, $w4:ty, $w8:ty, $w16:ty, $a1:ty, $a2:ty, $a4:ty, $a8:ty, $a16:ty) => {
        impl_base_lane_flip!($lane, $select, $w1, $w2, $w4, $w8, $w16, $a1, $a2, $a4, $a8, $a16, false);

        impl BaseLane for $lane {
            unsafe fn dispatch<O: Order, const KV: bool, const KV128: bool>(
                keys: *mut Self,
                num_lanes: usize,
                buf: *mut Self,
                full_lanes: usize,
                accelerated: bool,
                lpk: usize,
            ) {
                unsafe {
                    dispatch_select::<$lane, O, KV, KV128>(
                        accelerated,
                        keys,
                        buf,
                        num_lanes,
                        full_lanes,
                        lpk,
                        $select::<O, KV, KV128>,
                    )
                }
            }
        }
    };
}

macro_rules! impl_base_lane_flip {
    ($lane:ty, $select:ident, $w1:ty, $w2:ty, $w4:ty, $w8:ty, $w16:ty, $a1:ty, $a2:ty, $a4:ty, $a8:ty, $a16:ty, $flip:expr) => {
        unsafe fn $select<O: Order, const KV: bool, const KV128: bool>(
            accelerated: bool,
            lanes: usize,
            keys: *mut $lane,
            buf: *mut $lane,
            num_lanes: usize,
            num_keys: usize,
            op: Op,
        ) {
            unsafe {
                if accelerated {
                    match lanes {
                        1 => run_op::<_, $flip>(LaneTraits::<$a1, O, KV, KV128>::new(), keys, buf, num_lanes, num_keys, lanes, op),
                        2 => run_op::<_, $flip>(LaneTraits::<$a2, O, KV, KV128>::new(), keys, buf, num_lanes, num_keys, lanes, op),
                        4 => run_op::<_, $flip>(LaneTraits::<$a4, O, KV, KV128>::new(), keys, buf, num_lanes, num_keys, lanes, op),
                        8 => run_op::<_, $flip>(LaneTraits::<$a8, O, KV, KV128>::new(), keys, buf, num_lanes, num_keys, lanes, op),
                        _ => run_op::<_, $flip>(LaneTraits::<$a16, O, KV, KV128>::new(), keys, buf, num_lanes, num_keys, lanes, op),
                    }
                } else {
                    match lanes {
                        1 => run_op::<_, $flip>(LaneTraits::<$w1, O, KV, KV128>::new(), keys, buf, num_lanes, num_keys, lanes, op),
                        2 => run_op::<_, $flip>(LaneTraits::<$w2, O, KV, KV128>::new(), keys, buf, num_lanes, num_keys, lanes, op),
                        4 => run_op::<_, $flip>(LaneTraits::<$w4, O, KV, KV128>::new(), keys, buf, num_lanes, num_keys, lanes, op),
                        8 => run_op::<_, $flip>(LaneTraits::<$w8, O, KV, KV128>::new(), keys, buf, num_lanes, num_keys, lanes, op),
                        _ => run_op::<_, $flip>(LaneTraits::<$w16, O, KV, KV128>::new(), keys, buf, num_lanes, num_keys, lanes, op),
                    }
                }
            }
        }
    };
}

unsafe fn dispatch_select<L, O, const KV: bool, const KV128: bool>(
    accelerated: bool,
    keys: *mut L,
    buf: *mut L,
    num_lanes: usize,
    full_lanes: usize,
    lpk: usize,
    select: unsafe fn(bool, usize, *mut L, *mut L, usize, usize, Op),
) where
    L: BaseLane,
    O: Order,
{
    let num_keys = num_lanes / lpk;
    let max_keys = full_lanes / lpk;
    let ceil = ceil_log2(num_keys);
    unsafe {
        match ceil {
            1 => select(accelerated, lpk, keys, buf, num_lanes, num_keys, Op::Sort2),
            2 => select(accelerated, lpk, keys, buf, num_lanes, num_keys, Op::Sort4),
            3 => select(accelerated, lpk, keys, buf, num_lanes, num_keys, Op::Rows8),
            4 if max_keys >= 2 => {
                select(accelerated, 2 * lpk, keys, buf, num_lanes, num_keys, Op::Rows8)
            }
            4 => select(accelerated, lpk, keys, buf, num_lanes, num_keys, Op::Rows16),
            5 if max_keys >= 4 => {
                select(accelerated, 4 * lpk, keys, buf, num_lanes, num_keys, Op::Rows8)
            }
            5 => select(accelerated, 2 * lpk, keys, buf, num_lanes, num_keys, Op::Rows16),
            6 => select(accelerated, 4 * lpk, keys, buf, num_lanes, num_keys, Op::Rows16),
            7 => select(accelerated, 8 * lpk, keys, buf, num_lanes, num_keys, Op::Rows16),
            _ => select(accelerated, 16 * lpk, keys, buf, num_lanes, num_keys, Op::Rows16),
        }
    }
}

#[derive(Clone, Copy)]
enum Op {
    Sort2,
    Sort4,
    Rows8,
    Rows16,
}

unsafe fn run_op<T: SortTraits, const FLIP: bool>(
    st: T,
    keys: *mut LaneOf<T>,
    buf: *mut LaneOf<T>,
    num_lanes: usize,
    num_keys: usize,
    lanes: usize,
    op: Op,
) {
    unsafe {
        match op {
            Op::Sort2 => sort2_st::<T, FLIP>(st, keys, lanes),
            Op::Sort4 => sort3to4_st::<T, FLIP>(st, keys, num_keys, buf, lanes),
            Op::Rows8 => sort_rows_st::<T, 8, FLIP>(st, keys, num_lanes, buf, lanes),
            Op::Rows16 => sort_rows_st::<T, 16, FLIP>(st, keys, num_lanes, buf, lanes),
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
impl_base_lane!(u16, select_u16, ArraySimd<u16, 1>, ArraySimd<u16, 2>, ArraySimd<u16, 4>, ArraySimd<u16, 8>, ArraySimd<u16, 16>, ArraySimd<u16, 1>, ArraySimd<u16, 2>, ArraySimd<u16, 4>, ArraySimd<u16, 8>, ArraySimd<u16, 16>);
#[cfg(not(target_arch = "x86_64"))]
impl_base_lane!(i16, select_i16, ArraySimd<i16, 1>, ArraySimd<i16, 2>, ArraySimd<i16, 4>, ArraySimd<i16, 8>, ArraySimd<i16, 16>, ArraySimd<i16, 1>, ArraySimd<i16, 2>, ArraySimd<i16, 4>, ArraySimd<i16, 8>, ArraySimd<i16, 16>);
#[cfg(not(target_arch = "x86_64"))]
impl_base_lane!(u32, select_u32, ArraySimd<u32, 1>, ArraySimd<u32, 2>, ArraySimd<u32, 4>, ArraySimd<u32, 8>, ArraySimd<u32, 8>, ArraySimd<u32, 1>, ArraySimd<u32, 2>, ArraySimd<u32, 4>, ArraySimd<u32, 8>, ArraySimd<u32, 8>);
#[cfg(not(target_arch = "x86_64"))]
impl_base_lane!(i32, select_i32, ArraySimd<i32, 1>, ArraySimd<i32, 2>, ArraySimd<i32, 4>, ArraySimd<i32, 8>, ArraySimd<i32, 8>, ArraySimd<i32, 1>, ArraySimd<i32, 2>, ArraySimd<i32, 4>, ArraySimd<i32, 8>, ArraySimd<i32, 8>);
#[cfg(not(target_arch = "x86_64"))]
impl_base_lane!(u64, select_u64, ArraySimd<u64, 1>, ArraySimd<u64, 2>, ArraySimd<u64, 4>, ArraySimd<u64, 4>, ArraySimd<u64, 4>, ArraySimd<u64, 1>, ArraySimd<u64, 2>, ArraySimd<u64, 4>, ArraySimd<u64, 4>, ArraySimd<u64, 4>);
#[cfg(not(target_arch = "x86_64"))]
impl_base_lane!(i64, select_i64, ArraySimd<i64, 1>, ArraySimd<i64, 2>, ArraySimd<i64, 4>, ArraySimd<i64, 4>, ArraySimd<i64, 4>, ArraySimd<i64, 1>, ArraySimd<i64, 2>, ArraySimd<i64, 4>, ArraySimd<i64, 4>, ArraySimd<i64, 4>);
#[cfg(not(target_arch = "x86_64"))]
impl_base_lane_flip!(i64, select_i64_flip, ArraySimd<i64, 1>, ArraySimd<i64, 2>, ArraySimd<i64, 4>, ArraySimd<i64, 4>, ArraySimd<i64, 4>, ArraySimd<i64, 1>, ArraySimd<i64, 2>, ArraySimd<i64, 4>, ArraySimd<i64, 4>, ArraySimd<i64, 4>, true);
#[cfg(not(target_arch = "x86_64"))]
impl_base_lane!(f32, select_f32, ArraySimd<f32, 1>, ArraySimd<f32, 2>, ArraySimd<f32, 4>, ArraySimd<f32, 8>, ArraySimd<f32, 8>, ArraySimd<f32, 1>, ArraySimd<f32, 2>, ArraySimd<f32, 4>, ArraySimd<f32, 8>, ArraySimd<f32, 8>);
#[cfg(not(target_arch = "x86_64"))]
impl_base_lane!(f64, select_f64, ArraySimd<f64, 1>, ArraySimd<f64, 2>, ArraySimd<f64, 4>, ArraySimd<f64, 4>, ArraySimd<f64, 4>, ArraySimd<f64, 1>, ArraySimd<f64, 2>, ArraySimd<f64, 4>, ArraySimd<f64, 4>, ArraySimd<f64, 4>);

#[cfg(target_arch = "x86_64")]
impl_base_lane!(u16, select_u16, ArraySimd<u16, 1>, ArraySimd<u16, 2>, ArraySimd<u16, 4>, ArraySimd<u16, 8>, ArraySimd<u16, 16>, Sse<u16, 1>, Sse<u16, 2>, Sse<u16, 4>, Sse<u16, 8>, Avx2U16);
#[cfg(target_arch = "x86_64")]
impl_base_lane!(i16, select_i16, ArraySimd<i16, 1>, ArraySimd<i16, 2>, ArraySimd<i16, 4>, ArraySimd<i16, 8>, ArraySimd<i16, 16>, Sse<i16, 1>, Sse<i16, 2>, Sse<i16, 4>, Sse<i16, 8>, Avx2I16);
#[cfg(target_arch = "x86_64")]
impl_base_lane!(u32, select_u32, ArraySimd<u32, 1>, ArraySimd<u32, 2>, ArraySimd<u32, 4>, ArraySimd<u32, 8>, ArraySimd<u32, 8>, Sse<u32, 1>, Sse<u32, 2>, Sse<u32, 4>, Avx2U32, Avx2U32);
#[cfg(target_arch = "x86_64")]
impl_base_lane!(i32, select_i32, ArraySimd<i32, 1>, ArraySimd<i32, 2>, ArraySimd<i32, 4>, ArraySimd<i32, 8>, ArraySimd<i32, 8>, Sse<i32, 1>, Sse<i32, 2>, Sse<i32, 4>, Avx2I32, Avx2I32);
#[cfg(target_arch = "x86_64")]
impl_base_lane!(u64, select_u64, ArraySimd<u64, 1>, ArraySimd<u64, 2>, ArraySimd<u64, 4>, ArraySimd<u64, 4>, ArraySimd<u64, 4>, Sse<u64, 1>, Sse<u64, 2>, Avx2U64, Avx2U64, Avx2U64);
#[cfg(target_arch = "x86_64")]
impl_base_lane!(i64, select_i64, ArraySimd<i64, 1>, ArraySimd<i64, 2>, ArraySimd<i64, 4>, ArraySimd<i64, 4>, ArraySimd<i64, 4>, Sse<i64, 1>, Sse<i64, 2>, Avx2I64, Avx2I64, Avx2I64);
#[cfg(target_arch = "x86_64")]
impl_base_lane_flip!(i64, select_i64_flip, ArraySimd<i64, 1>, ArraySimd<i64, 2>, ArraySimd<i64, 4>, ArraySimd<i64, 4>, ArraySimd<i64, 4>, Sse<i64, 1>, Sse<i64, 2>, Avx2I64, Avx2I64, Avx2I64, true);
#[cfg(target_arch = "x86_64")]
impl_base_lane!(f32, select_f32, ArraySimd<f32, 1>, ArraySimd<f32, 2>, ArraySimd<f32, 4>, ArraySimd<f32, 8>, ArraySimd<f32, 8>, SseF32<1>, SseF32<2>, SseF32<4>, Avx2F32, Avx2F32);
#[cfg(target_arch = "x86_64")]
impl_base_lane!(f64, select_f64, ArraySimd<f64, 1>, ArraySimd<f64, 2>, ArraySimd<f64, 4>, ArraySimd<f64, 4>, ArraySimd<f64, 4>, SseF64<1>, SseF64<2>, Avx2F64, Avx2F64, Avx2F64);
