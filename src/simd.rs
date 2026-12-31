//! SIMD abstraction: portable lane arrays and AVX2.

use crate::lane::Lane;

pub trait Simd: Copy {
    type Lane: Lane;
    const N: usize;

    unsafe fn loadu(ptr: *const Self::Lane) -> Self;
    unsafe fn storeu(self, ptr: *mut Self::Lane);
    fn splat(x: Self::Lane) -> Self;
    fn zero() -> Self {
        Self::splat(Self::Lane::zero())
    }
    fn lane(self, i: usize) -> Self::Lane;

    /// True for the AVX2 backend. Base cases use this to pick a matching narrow kernel.
    const ACCELERATED: bool = false;

    fn eq(self, other: Self) -> u64;
    fn ne(self, other: Self) -> u64 {
        !self.eq(other) & lane_mask::<Self>()
    }
    fn lt(self, other: Self) -> u64;

    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;

    fn bitxor(self, other: Self) -> Self;
    fn bitor(self, other: Self) -> Self;

    fn reverse(self) -> Self;
    fn reverse2(self) -> Self;
    fn reverse4(self) -> Self;
    fn reverse8(self) -> Self;

    fn swap_adjacent_pairs(self) -> Self;
    fn swap_adjacent_quads(self) -> Self;

    fn odd_even(odd: Self, even: Self) -> Self;
    fn odd_even_pairs(odd: Self, even: Self) -> Self;
    fn odd_even_quads(odd: Self, even: Self) -> Self;

    /// Lane `i` comes from `yes` when bit `i` of `mask` is set, otherwise `no`.
    fn if_then_else(mask: u64, yes: Self, no: Self) -> Self;

    /// Move mask=false lanes to the front and mask=true lanes to the back.
    fn compress_not(self, mask: u64) -> Self;

    /// Logical shift right by 32. Identity for non-u64 lanes.
    fn shr32(self) -> Self;
    fn is_nan(self) -> u64;

    fn reverse_blocks(self) -> Self;
    fn swap_adjacent_blocks(self) -> Self;
    fn odd_even_blocks(odd: Self, even: Self) -> Self;
    fn compress_not_blocks(self, key_mask: u64) -> Self;

    /// Lower half of lanes from `lo`, upper half from `hi`.
    fn concat_upper_lower(hi: Self, lo: Self) -> Self;
}

#[inline(always)]
pub fn lane_mask<S: Simd>() -> u64 {
    if S::N >= 64 {
        u64::MAX
    } else {
        (1u64 << S::N) - 1
    }
}

#[inline(always)]
pub fn first_n_mask(n: usize, lanes: usize) -> u64 {
    if n >= lanes {
        if lanes >= 64 {
            u64::MAX
        } else {
            (1u64 << lanes) - 1
        }
    } else if n == 0 {
        0
    } else {
        (1u64 << n) - 1
    }
}

#[inline(always)]
pub fn count_true(mask: u64) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "popcnt"))]
    {
        unsafe { core::arch::x86_64::_popcnt64(mask as i64) as usize }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "popcnt")))]
    {
        mask.count_ones() as usize
    }
}

#[inline(always)]
pub fn first_true(mask: u64) -> usize {
    mask.trailing_zeros() as usize
}

#[inline(always)]
pub fn all_true<S: Simd>(mask: u64) -> bool {
    mask & lane_mask::<S>() == lane_mask::<S>()
}

#[inline(always)]
pub fn all_false<S: Simd>(mask: u64) -> bool {
    mask & lane_mask::<S>() == 0
}

/// Portable SIMD using a lane array.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct ArraySimd<T: Lane, const N: usize>(pub [T; N]);

fn permute<T: Lane, const N: usize>(
    v: ArraySimd<T, N>,
    idx: impl Fn(usize) -> usize,
) -> ArraySimd<T, N> {
    let mut out = [T::zero(); N];
    for i in 0..N {
        out[i] = v.0[idx(i)];
    }
    ArraySimd(out)
}

fn permute_from2<T: Lane, const N: usize>(
    odd: ArraySimd<T, N>,
    even: ArraySimd<T, N>,
    from_odd: impl Fn(usize) -> bool,
) -> ArraySimd<T, N> {
    let mut out = [T::zero(); N];
    for i in 0..N {
        out[i] = if from_odd(i) { odd.0[i] } else { even.0[i] };
    }
    ArraySimd(out)
}

macro_rules! impl_array_simd {
    ($t:ty, $n:expr, $lt:expr, $shr32:expr, $isnan:expr) => {
        impl Simd for ArraySimd<$t, $n> {
            type Lane = $t;
            const N: usize = $n;

            #[inline(always)]
            unsafe fn loadu(ptr: *const $t) -> Self {
                let mut out = [<$t>::zero(); $n];
                unsafe {
                    core::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), $n);
                }
                Self(out)
            }

            #[inline(always)]
            unsafe fn storeu(self, ptr: *mut $t) {
                unsafe {
                    core::ptr::copy_nonoverlapping(self.0.as_ptr(), ptr, $n);
                }
            }

            #[inline(always)]
            fn splat(x: $t) -> Self {
                Self([x; $n])
            }

            #[inline(always)]
            fn lane(self, i: usize) -> $t {
                self.0[i]
            }

            #[inline(always)]
            fn eq(self, other: Self) -> u64 {
                let mut mask = 0u64;
                for i in 0..$n {
                    if self.0[i] == other.0[i] {
                        mask |= 1u64 << i;
                    }
                }
                mask
            }

            #[inline(always)]
            fn lt(self, other: Self) -> u64 {
                let mut mask = 0u64;
                for i in 0..$n {
                    if $lt(self.0[i], other.0[i]) {
                        mask |= 1u64 << i;
                    }
                }
                mask
            }

            #[inline(always)]
            fn min(self, other: Self) -> Self {
                let mut out = [<$t>::zero(); $n];
                for i in 0..$n {
                    out[i] = if $lt(self.0[i], other.0[i]) {
                        self.0[i]
                    } else {
                        other.0[i]
                    };
                }
                Self(out)
            }

            #[inline(always)]
            fn max(self, other: Self) -> Self {
                let mut out = [<$t>::zero(); $n];
                for i in 0..$n {
                    out[i] = if $lt(other.0[i], self.0[i]) {
                        self.0[i]
                    } else {
                        other.0[i]
                    };
                }
                Self(out)
            }

            #[inline(always)]
            fn bitxor(self, other: Self) -> Self {
                let mut out = [<$t>::zero(); $n];
                for i in 0..$n {
                    out[i] = self.0[i].bitxor(other.0[i]);
                }
                Self(out)
            }

            #[inline(always)]
            fn bitor(self, other: Self) -> Self {
                let mut out = [<$t>::zero(); $n];
                for i in 0..$n {
                    out[i] = self.0[i].bitor(other.0[i]);
                }
                Self(out)
            }

            #[inline(always)]
            fn reverse(self) -> Self {
                permute(self, |i| $n - 1 - i)
            }

            #[inline(always)]
            fn reverse2(self) -> Self {
                permute(self, |i| i ^ 1)
            }

            #[inline(always)]
            fn reverse4(self) -> Self {
                permute(self, |i| (i & !3) + (3 - (i & 3)))
            }

            #[inline(always)]
            fn reverse8(self) -> Self {
                permute(self, |i| (i & !7) + (7 - (i & 7)))
            }

            #[inline(always)]
            fn swap_adjacent_pairs(self) -> Self {
                permute(self, |i| i ^ 2)
            }

            #[inline(always)]
            fn swap_adjacent_quads(self) -> Self {
                if $n <= 4 {
                    self.reverse()
                } else {
                    permute(self, |i| i ^ 4)
                }
            }

            #[inline(always)]
            fn odd_even(odd: Self, even: Self) -> Self {
                permute_from2(odd, even, |i| i % 2 == 1)
            }

            #[inline(always)]
            fn odd_even_pairs(odd: Self, even: Self) -> Self {
                permute_from2(odd, even, |i| ((i / 2) % 2) == 1)
            }

            #[inline(always)]
            fn odd_even_quads(odd: Self, even: Self) -> Self {
                if $n <= 4 {
                    let mut out = [<$t>::zero(); $n];
                    let half = $n / 2;
                    for i in 0..half {
                        out[i] = even.0[i];
                    }
                    for i in half..$n {
                        out[i] = odd.0[i];
                    }
                    Self(out)
                } else {
                    permute_from2(odd, even, |i| ((i / 4) % 2) == 1)
                }
            }

            #[inline(always)]
            fn if_then_else(mask: u64, yes: Self, no: Self) -> Self {
                let mut out = [<$t>::zero(); $n];
                for i in 0..$n {
                    out[i] = if (mask >> i) & 1 == 1 {
                        yes.0[i]
                    } else {
                        no.0[i]
                    };
                }
                Self(out)
            }

            #[inline(always)]
            fn compress_not(self, mask: u64) -> Self {
                let mut out = [<$t>::zero(); $n];
                let mut left = 0usize;
                for i in 0..$n {
                    if (mask >> i) & 1 == 0 {
                        out[left] = self.0[i];
                        left += 1;
                    }
                }
                let mut right = left;
                for i in 0..$n {
                    if (mask >> i) & 1 == 1 {
                        out[right] = self.0[i];
                        right += 1;
                    }
                }
                Self(out)
            }

            #[inline(always)]
            fn shr32(self) -> Self {
                $shr32(self)
            }

            #[inline(always)]
            fn is_nan(self) -> u64 {
                $isnan(self)
            }

            #[inline(always)]
            fn reverse_blocks(self) -> Self {
                if $n < 2 {
                    self
                } else {
                    permute(self, |i| {
                        let blocks: usize = $n / 2;
                        let b = i / 2;
                        let lane = i % 2;
                        blocks.saturating_sub(1).saturating_sub(b) * 2 + lane
                    })
                }
            }

            #[inline(always)]
            fn swap_adjacent_blocks(self) -> Self {
                permute(self, |i| i ^ 2)
            }

            #[inline(always)]
            fn odd_even_blocks(odd: Self, even: Self) -> Self {
                permute_from2(odd, even, |i| ((i / 2) % 2) == 1)
            }

            #[inline(always)]
            fn concat_upper_lower(hi: Self, lo: Self) -> Self {
                let mut out = lo;
                let half = $n / 2;
                for i in half..$n {
                    out.0[i] = hi.0[i];
                }
                out
            }

            fn compress_not_blocks(self, key_mask: u64) -> Self {
                let keys = $n / 2;
                let mut out = [<$t>::zero(); $n];
                let mut left = 0usize;
                for k in 0..keys {
                    if (key_mask >> (2 * k + 1)) & 1 == 0 {
                        out[2 * left] = self.0[2 * k];
                        out[2 * left + 1] = self.0[2 * k + 1];
                        left += 1;
                    }
                }
                let mut right = left;
                for k in 0..keys {
                    if (key_mask >> (2 * k + 1)) & 1 == 1 {
                        out[2 * right] = self.0[2 * k];
                        out[2 * right + 1] = self.0[2 * k + 1];
                        right += 1;
                    }
                }
                Self(out)
            }
        }
    };
}

#[inline(always)]
fn shr32_id<S: Simd>(v: S) -> S {
    v
}

#[inline(always)]
fn shr32_u64<const N: usize>(v: ArraySimd<u64, N>) -> ArraySimd<u64, N> {
    let mut out = [0u64; N];
    for i in 0..N {
        out[i] = v.0[i] >> 32;
    }
    ArraySimd(out)
}

#[inline(always)]
fn isnan_none<S>(_v: S) -> u64 {
    0
}

#[inline(always)]
fn isnan_f32<const N: usize>(v: ArraySimd<f32, N>) -> u64 {
    let mut mask = 0u64;
    for i in 0..N {
        if v.0[i].is_nan() {
            mask |= 1 << i;
        }
    }
    mask
}

#[inline(always)]
fn isnan_f64<const N: usize>(v: ArraySimd<f64, N>) -> u64 {
    let mut mask = 0u64;
    for i in 0..N {
        if v.0[i].is_nan() {
            mask |= 1 << i;
        }
    }
    mask
}

impl_array_simd!(u16, 1, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(u16, 2, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(u16, 4, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(u16, 8, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(u16, 16, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(i16, 1, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(i16, 2, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(i16, 4, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(i16, 8, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(i16, 16, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(u32, 1, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(u32, 2, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(u32, 4, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(u32, 8, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(i32, 1, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(i32, 2, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(i32, 4, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(i32, 8, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(u64, 1, |a, b| a < b, shr32_u64, isnan_none);
impl_array_simd!(u64, 2, |a, b| a < b, shr32_u64, isnan_none);
impl_array_simd!(u64, 4, |a, b| a < b, shr32_u64, isnan_none);
impl_array_simd!(i64, 1, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(i64, 2, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(i64, 4, |a, b| a < b, shr32_id, isnan_none);
impl_array_simd!(f32, 1, |a: f32, b: f32| a < b, shr32_id, isnan_f32);
impl_array_simd!(f32, 2, |a: f32, b: f32| a < b, shr32_id, isnan_f32);
impl_array_simd!(f32, 4, |a: f32, b: f32| a < b, shr32_id, isnan_f32);
impl_array_simd!(f32, 8, |a: f32, b: f32| a < b, shr32_id, isnan_f32);
impl_array_simd!(f64, 1, |a: f64, b: f64| a < b, shr32_id, isnan_f64);
impl_array_simd!(f64, 2, |a: f64, b: f64| a < b, shr32_id, isnan_f64);
impl_array_simd!(f64, 4, |a: f64, b: f64| a < b, shr32_id, isnan_f64);
