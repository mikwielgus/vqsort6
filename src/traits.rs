//! Order and key traits, matching Highway `TraitsLane` / `Traits128`.

use crate::lane::{
    larger_ieee_f32, larger_ieee_f64, smaller_ieee_f32, smaller_ieee_f64, Lane,
};
use crate::simd::{all_true, Simd};

#[derive(Clone, Copy)]
pub struct Ascending;
#[derive(Clone, Copy)]
pub struct Descending;

pub trait Order: Copy {
    const ASCENDING: bool;
}

impl Order for Ascending {
    const ASCENDING: bool = true;
}
impl Order for Descending {
    const ASCENDING: bool = false;
}

pub trait SortTraits: Copy
where
    <Self::S as Simd>::Lane: crate::basecase::BaseLane,
{
    type S: Simd;
    type Order: Order;
    const LANES_PER_KEY: usize;
    const IS_KV: bool;
    const IS_128: bool;

    fn compare(self, a: Self::S, b: Self::S) -> u64;
    fn equal_keys(self, a: Self::S, b: Self::S) -> u64;
    fn not_equal_keys(self, a: Self::S, b: Self::S) -> u64 {
        !self.equal_keys(a, b) & crate::simd::lane_mask::<Self::S>()
    }
    fn first(self, a: Self::S, b: Self::S) -> Self::S;
    fn last(self, a: Self::S, b: Self::S) -> Self::S;
    fn first_value(self) -> Self::S;
    fn last_value(self) -> Self::S;
    fn prev_value(self, v: Self::S) -> Self::S;
    fn set_key(self, lanes: *const <Self::S as Simd>::Lane) -> Self::S;
    fn equal1(self, a: *const <Self::S as Simd>::Lane, b: *const <Self::S as Simd>::Lane) -> bool;
    fn compare1(self, a: *const <Self::S as Simd>::Lane, b: *const <Self::S as Simd>::Lane) -> bool;
    fn no_key_difference(self, diff: Self::S) -> bool;
    unsafe fn swap(self, a: *mut <Self::S as Simd>::Lane, b: *mut <Self::S as Simd>::Lane);

    fn compress_keys(self, keys: Self::S, mask: u64) -> Self::S;

    /// Sort a base-case range with a size-specialized network.
    unsafe fn sort_base_case(
        self,
        keys: *mut <Self::S as Simd>::Lane,
        num_lanes: usize,
        buf: *mut <Self::S as Simd>::Lane,
    ) where
        <Self::S as Simd>::Lane: crate::basecase::BaseLane;

    fn sort2(self, a: &mut Self::S, b: &mut Self::S) {
        let a_copy = *a;
        *a = self.first(*a, *b);
        if <<Self as SortTraits>::S as Simd>::Lane::IS_FLOAT {
            *b = self.last(*b, a_copy);
        } else {
            *b = self.last(a_copy, *b);
        }
    }

    fn sort2_mirrored(self, a: &mut Self::S, b: &mut Self::S) {
        let a_copy = *a;
        *a = self.first(*a, *b);
        *b = self.last(a_copy, *b);
    }

    fn reverse_keys(self, v: Self::S) -> Self::S;
    fn reverse_keys2(self, v: Self::S) -> Self::S;
    fn reverse_keys4(self, v: Self::S) -> Self::S;
    fn reverse_keys8(self, v: Self::S) -> Self::S;
    fn swap_adjacent_pairs(self, v: Self::S) -> Self::S;
    fn swap_adjacent_quads(self, v: Self::S) -> Self::S;
    fn odd_even_keys(self, odd: Self::S, even: Self::S) -> Self::S;
    fn odd_even_pairs(self, odd: Self::S, even: Self::S) -> Self::S;
    fn odd_even_quads(self, odd: Self::S, even: Self::S) -> Self::S;

    fn sort_pairs_distance1(self, v: Self::S) -> Self::S {
        let mut a = v;
        let mut swapped = self.reverse_keys2(v);
        self.sort2_mirrored(&mut a, &mut swapped);
        self.odd_even_keys(swapped, a)
    }

    fn sort_pairs_distance2(self, v: Self::S) -> Self::S {
        let mut a = v;
        let mut swapped = self.swap_adjacent_pairs(v);
        self.sort2_mirrored(&mut a, &mut swapped);
        self.odd_even_pairs(swapped, a)
    }

    fn sort_pairs_reverse4(self, v: Self::S) -> Self::S {
        let mut a = v;
        let mut swapped = self.reverse_keys4(v);
        self.sort2_mirrored(&mut a, &mut swapped);
        self.odd_even_pairs(swapped, a)
    }

    fn sort_pairs_distance4(self, v: Self::S) -> Self::S {
        let mut a = v;
        let mut swapped = self.swap_adjacent_quads(v);
        self.sort2_mirrored(&mut a, &mut swapped);
        self.odd_even_quads(swapped, a)
    }

    fn sort_pairs_reverse8(self, v: Self::S) -> Self::S {
        let mut a = v;
        let mut swapped = self.reverse_keys8(v);
        self.sort2_mirrored(&mut a, &mut swapped);
        self.odd_even_quads(swapped, a)
    }

    fn sort_pairs_reverse16(self, v: Self::S) -> Self::S {
        let mut a = v;
        let mut swapped = self.reverse_keys(v);
        self.sort2_mirrored(&mut a, &mut swapped);
        // ConcatUpperLower(swapped, a): upper half from swapped, lower from a
        Self::S::concat_upper_lower(swapped, a)
    }
}

fn lane_first_value<T: LaneFirst>() -> T {
    T::first_asc()
}
fn lane_last_value<T: LaneFirst>() -> T {
    T::last_asc()
}

pub trait LaneFirst: Lane {
    fn first_asc() -> Self;
    fn last_asc() -> Self;
    fn prev_asc(self) -> Self;
    fn prev_desc(self) -> Self;
}

macro_rules! impl_int_first {
    ($t:ty) => {
        impl LaneFirst for $t {
            fn first_asc() -> Self {
                <$t>::MIN
            }
            fn last_asc() -> Self {
                <$t>::MAX
            }
            fn prev_asc(self) -> Self {
                self.wrapping_sub(1)
            }
            fn prev_desc(self) -> Self {
                self.wrapping_add(1)
            }
        }
    };
}
impl_int_first!(u16);
impl_int_first!(i16);
impl_int_first!(u32);
impl_int_first!(i32);
impl_int_first!(u64);
impl_int_first!(i64);

impl LaneFirst for f32 {
    fn first_asc() -> Self {
        f32::NEG_INFINITY
    }
    fn last_asc() -> Self {
        f32::INFINITY
    }
    fn prev_asc(self) -> Self {
        smaller_ieee_f32(self)
    }
    fn prev_desc(self) -> Self {
        larger_ieee_f32(self)
    }
}
impl LaneFirst for f64 {
    fn first_asc() -> Self {
        f64::NEG_INFINITY
    }
    fn last_asc() -> Self {
        f64::INFINITY
    }
    fn prev_asc(self) -> Self {
        smaller_ieee_f64(self)
    }
    fn prev_desc(self) -> Self {
        larger_ieee_f64(self)
    }
}

#[derive(Clone, Copy)]
pub struct LaneTraits<S: Simd, O: Order, const KV: bool, const KV128: bool> {
    _s: core::marker::PhantomData<(S, O)>,
}

impl<S: Simd, O: Order, const KV: bool, const KV128: bool> LaneTraits<S, O, KV, KV128> {
    pub const fn new() -> Self {
        Self {
            _s: core::marker::PhantomData,
        }
    }
}

impl<S, O, const KV: bool, const KV128: bool> SortTraits for LaneTraits<S, O, KV, KV128>
where
    S: Simd,
    S::Lane: LaneFirst + LtLane + crate::basecase::BaseLane,
    O: Order,
{
    type S = S;
    type Order = O;
    const LANES_PER_KEY: usize = if KV128 { 2 } else { 1 };
    const IS_KV: bool = KV;
    const IS_128: bool = KV128;

    #[inline(always)]
    fn compare(self, a: S, b: S) -> u64 {
        if KV128 {
            let lt_lanes = if O::ASCENDING { a.lt(b) } else { b.lt(a) };
            let eq_lanes = a.eq(b);
            let mut mask = 0u64;
            let keys = S::N / 2;
            for k in 0..keys {
                let hi = 2 * k + 1;
                let lo = 2 * k;
                let hi_lt = (lt_lanes >> hi) & 1 == 1;
                let lt = if KV {
                    hi_lt
                } else {
                    let hi_eq = (eq_lanes >> hi) & 1 == 1;
                    let lo_lt = (lt_lanes >> lo) & 1 == 1;
                    hi_lt || (hi_eq && lo_lt)
                };
                if lt {
                    mask |= 0b11 << lo;
                }
            }
            mask
        } else if KV {
            let aa = a.shr32();
            let bb = b.shr32();
            if O::ASCENDING {
                aa.lt(bb)
            } else {
                bb.lt(aa)
            }
        } else if O::ASCENDING {
            a.lt(b)
        } else {
            b.lt(a)
        }
    }

    #[inline(always)]
    fn equal_keys(self, a: S, b: S) -> u64 {
        if KV128 {
            let eq_lanes = a.eq(b);
            let mut mask = 0u64;
            let keys = S::N / 2;
            for k in 0..keys {
                let hi_eq = (eq_lanes >> (2 * k + 1)) & 1 == 1;
                let lo_eq = (eq_lanes >> (2 * k)) & 1 == 1;
                let eq = if KV { hi_eq } else { hi_eq && lo_eq };
                if eq {
                    mask |= 0b11 << (2 * k);
                }
            }
            mask
        } else if KV {
            a.shr32().eq(b.shr32())
        } else {
            a.eq(b)
        }
    }

    #[inline(always)]
    fn first(self, a: S, b: S) -> S {
        if KV128 {
            let mask = self.compare(a, b);
            S::if_then_else(mask, a, b)
        } else if O::ASCENDING {
            a.min(b)
        } else {
            a.max(b)
        }
    }

    #[inline(always)]
    fn last(self, a: S, b: S) -> S {
        if KV128 {
            let mask = self.compare(a, b);
            S::if_then_else(mask, b, a)
        } else if O::ASCENDING {
            a.max(b)
        } else {
            a.min(b)
        }
    }

    #[inline(always)]
    fn first_value(self) -> S {
        if O::ASCENDING {
            S::splat(S::Lane::first_asc())
        } else {
            S::splat(S::Lane::last_asc())
        }
    }

    #[inline(always)]
    fn last_value(self) -> S {
        if O::ASCENDING {
            S::splat(S::Lane::last_asc())
        } else {
            S::splat(S::Lane::first_asc())
        }
    }

    #[inline(always)]
    fn prev_value(self, v: S) -> S {
        if KV128 {
            let mut buf = [S::Lane::zero(); 16];
            unsafe { v.storeu(buf.as_mut_ptr()) };
            let keys = S::N / 2;
            for k in 0..keys {
                if KV {
                    buf[2 * k + 1] = if O::ASCENDING {
                        buf[2 * k + 1].prev_asc()
                    } else {
                        buf[2 * k + 1].prev_desc()
                    };
                } else {
                    let lo = lane_to_u64(buf[2 * k]);
                    let hi = lane_to_u64(buf[2 * k + 1]);
                    let (nlo, nhi) = if O::ASCENDING {
                        let nlo = lo.wrapping_sub(1);
                        let nhi = if lo == 0 { hi.wrapping_sub(1) } else { hi };
                        (nlo, nhi)
                    } else {
                        let nlo = lo.wrapping_add(1);
                        let nhi = if lo == u64::MAX { hi.wrapping_add(1) } else { hi };
                        (nlo, nhi)
                    };
                    buf[2 * k] = u64_to_lane(nlo);
                    buf[2 * k + 1] = u64_to_lane(nhi);
                }
            }
            unsafe { S::loadu(buf.as_ptr()) }
        } else if KV {
            // u64 key in high 32 bits
            let mut buf = [S::Lane::zero(); 16];
            unsafe { v.storeu(buf.as_mut_ptr()) };
            for i in 0..S::N {
                let bits = lane_to_u64(buf[i]);
                let next = if O::ASCENDING {
                    bits.wrapping_sub(1u64 << 32)
                } else {
                    bits.wrapping_add(1u64 << 32)
                };
                buf[i] = u64_to_lane(next);
            }
            unsafe { S::loadu(buf.as_ptr()) }
        } else if KV128 {
            v
        } else {
            let x = v.lane(0);
            let y = if O::ASCENDING {
                x.prev_asc()
            } else {
                x.prev_desc()
            };
            S::splat(y)
        }
    }

    #[inline(always)]
    fn set_key(self, lanes: *const S::Lane) -> S {
        unsafe {
            if KV128 {
                let lo = *lanes;
                let hi = *lanes.add(1);
                let mut buf = [S::Lane::zero(); 16];
                for k in 0..(S::N / 2) {
                    buf[2 * k] = lo;
                    buf[2 * k + 1] = hi;
                }
                S::loadu(buf.as_ptr())
            } else {
                S::splat(*lanes)
            }
        }
    }

    #[inline(always)]
    fn equal1(self, a: *const S::Lane, b: *const S::Lane) -> bool {
        unsafe {
            if KV128 {
                if KV {
                    (*a.add(1)).to_bits_eq(*b.add(1))
                } else {
                    (*a).to_bits_eq(*b) && (*a.add(1)).to_bits_eq(*b.add(1))
                }
            } else if KV {
                lane_to_u64(*a) >> 32 == lane_to_u64(*b) >> 32
            } else {
                (*a).to_bits_eq(*b)
            }
        }
    }

    #[inline(always)]
    fn compare1(self, a: *const S::Lane, b: *const S::Lane) -> bool {
        unsafe {
            if KV128 {
                let ak = *a.add(1);
                let bk = *b.add(1);
                if KV {
                    if O::ASCENDING {
                        ak.lt_lane(bk)
                    } else {
                        bk.lt_lane(ak)
                    }
                } else if ak.to_bits_eq(bk) {
                    if O::ASCENDING {
                        (*a).lt_lane(*b)
                    } else {
                        (*b).lt_lane(*a)
                    }
                } else if O::ASCENDING {
                    ak.lt_lane(bk)
                } else {
                    bk.lt_lane(ak)
                }
            } else if KV {
                let ak = lane_to_u64(*a) >> 32;
                let bk = lane_to_u64(*b) >> 32;
                if O::ASCENDING {
                    ak < bk
                } else {
                    bk < ak
                }
            } else if O::ASCENDING {
                (*a).lt_lane(*b)
            } else {
                (*b).lt_lane(*a)
            }
        }
    }

    #[inline(always)]
    fn no_key_difference(self, diff: S) -> bool {
        if KV128 {
            if KV {
                let hi = S::odd_even(diff, S::zero());
                all_true::<S>(hi.eq(S::zero()))
            } else {
                all_true::<S>(diff.eq(S::zero()))
            }
        } else if KV {
            let keys = diff.shr32();
            all_true::<S>(keys.eq(S::zero()))
        } else {
            all_true::<S>(diff.eq(S::zero()))
        }
    }

    #[inline(always)]
    unsafe fn swap(self, a: *mut S::Lane, b: *mut S::Lane) {
        unsafe {
            if KV128 {
                core::ptr::swap(a, b);
                core::ptr::swap(a.add(1), b.add(1));
            } else {
                core::ptr::swap(a, b);
            }
        }
    }

    #[inline(always)]
    fn compress_keys(self, keys: S, mask: u64) -> S {
        if KV128 {
            keys.compress_not_blocks(mask)
        } else {
            keys.compress_not(mask)
        }
    }

    #[inline(always)]
    unsafe fn sort_base_case(self, keys: *mut S::Lane, num_lanes: usize, buf: *mut S::Lane)
    where
        S::Lane: crate::basecase::BaseLane,
    {
        unsafe { crate::basecase::run::<S, O, KV, KV128>(keys, num_lanes, buf) }
    }

    fn reverse_keys(self, v: S) -> S {
        if KV128 {
            v.reverse_blocks()
        } else {
            v.reverse()
        }
    }
    fn reverse_keys2(self, v: S) -> S {
        if KV128 {
            v.swap_adjacent_blocks()
        } else {
            v.reverse2()
        }
    }
    fn reverse_keys4(self, v: S) -> S {
        if KV128 {
            v.reverse_blocks()
        } else {
            v.reverse4()
        }
    }
    fn reverse_keys8(self, v: S) -> S {
        v.reverse8()
    }
    fn swap_adjacent_pairs(self, v: S) -> S {
        v.swap_adjacent_pairs()
    }
    fn swap_adjacent_quads(self, v: S) -> S {
        v.swap_adjacent_quads()
    }
    fn odd_even_keys(self, odd: S, even: S) -> S {
        if KV128 {
            S::odd_even_blocks(odd, even)
        } else {
            S::odd_even(odd, even)
        }
    }
    fn odd_even_pairs(self, odd: S, even: S) -> S {
        if KV128 {
            // ConcatUpperLower for 4 keys / 8 lanes
            S::concat_upper_lower(odd, even)
        } else {
            S::odd_even_pairs(odd, even)
        }
    }
    fn odd_even_quads(self, odd: S, even: S) -> S {
        S::odd_even_quads(odd, even)
    }
}

pub trait LtLane: Lane {
    fn lt_lane(self, other: Self) -> bool;
}
impl LtLane for u16 {
    fn lt_lane(self, other: Self) -> bool {
        self < other
    }
}
impl LtLane for i16 {
    fn lt_lane(self, other: Self) -> bool {
        self < other
    }
}
impl LtLane for u32 {
    fn lt_lane(self, other: Self) -> bool {
        self < other
    }
}
impl LtLane for i32 {
    fn lt_lane(self, other: Self) -> bool {
        self < other
    }
}
impl LtLane for u64 {
    fn lt_lane(self, other: Self) -> bool {
        self < other
    }
}
impl LtLane for i64 {
    fn lt_lane(self, other: Self) -> bool {
        self < other
    }
}
impl LtLane for f32 {
    fn lt_lane(self, other: Self) -> bool {
        self < other
    }
}
impl LtLane for f64 {
    fn lt_lane(self, other: Self) -> bool {
        self < other
    }
}

fn lane_to_u64<T: Lane>(x: T) -> u64 {
    let mut bits = 0u64;
    unsafe {
        core::ptr::copy_nonoverlapping(
            &x as *const T as *const u8,
            &mut bits as *mut u64 as *mut u8,
            core::mem::size_of::<T>().min(8),
        );
    }
    bits
}

fn u64_to_lane<T: Lane>(bits: u64) -> T {
    let mut x = T::zero();
    unsafe {
        core::ptr::copy_nonoverlapping(
            &bits as *const u64 as *const u8,
            &mut x as *mut T as *mut u8,
            core::mem::size_of::<T>().min(8),
        );
    }
    x
}

// Silence unused helpers that document intent.
#[allow(dead_code)]
fn _keep() {
    let _ = lane_first_value::<u32>;
    let _ = lane_last_value::<u32>;
}
