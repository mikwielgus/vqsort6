//! 128-bit SIMD backends used by size-specialized base cases.

#![cfg(target_arch = "x86_64")]

use crate::simd::Simd;
use core::arch::x86_64::*;

#[derive(Clone, Copy)]
pub struct Sse<T, const N: usize> {
    pub raw: __m128i,
    _lane: core::marker::PhantomData<T>,
}

impl<T, const N: usize> Sse<T, N> {
    #[inline(always)]
    fn from_raw(raw: __m128i) -> Self {
        Self {
            raw,
            _lane: core::marker::PhantomData,
        }
    }
}

#[inline(always)]
unsafe fn load_bytes<const N: usize, T>(ptr: *const T) -> __m128i {
    let bytes = N * core::mem::size_of::<T>();
    unsafe {
        if bytes == 16 {
            _mm_loadu_si128(ptr as *const __m128i)
        } else if bytes == 8 {
            _mm_loadl_epi64(ptr as *const __m128i)
        } else if bytes == 4 {
            _mm_cvtsi32_si128(core::ptr::read_unaligned(ptr as *const i32))
        } else if bytes == 2 {
            _mm_cvtsi32_si128(core::ptr::read_unaligned(ptr as *const u16) as i32)
        } else {
            let mut tmp = [0u8; 16];
            core::ptr::copy_nonoverlapping(ptr as *const u8, tmp.as_mut_ptr(), bytes);
            _mm_loadu_si128(tmp.as_ptr() as *const __m128i)
        }
    }
}

#[inline(always)]
unsafe fn store_bytes<const N: usize, T>(raw: __m128i, ptr: *mut T) {
    let bytes = N * core::mem::size_of::<T>();
    unsafe {
        if bytes == 16 {
            _mm_storeu_si128(ptr as *mut __m128i, raw);
        } else if bytes == 8 {
            _mm_storel_epi64(ptr as *mut __m128i, raw);
        } else if bytes == 4 {
            core::ptr::write_unaligned(ptr as *mut i32, _mm_cvtsi128_si32(raw));
        } else if bytes == 2 {
            core::ptr::write_unaligned(ptr as *mut u16, _mm_cvtsi128_si32(raw) as u16);
        } else {
            let mut tmp = [0u8; 16];
            _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, raw);
            core::ptr::copy_nonoverlapping(tmp.as_ptr(), ptr as *mut u8, bytes);
        }
    }
}

#[inline(always)]
fn mask_bits(cmp: __m128i, lanes: usize, bytes: usize) -> u64 {
    let mask = if bytes == 4 {
        unsafe { _mm_movemask_ps(_mm_castsi128_ps(cmp)) as u64 }
    } else if bytes == 8 {
        unsafe { _mm_movemask_pd(_mm_castsi128_pd(cmp)) as u64 }
    } else if bytes == 2 {
        let bits = unsafe { _mm_movemask_epi8(cmp) as u32 } & 0x5555;
        let mut x = bits;
        x = (x | (x >> 1)) & 0x3333;
        x = (x | (x >> 2)) & 0x0f0f;
        x = (x | (x >> 4)) & 0x00ff;
        x as u64
    } else {
        let bits = unsafe { _mm_movemask_epi8(cmp) as u32 };
        let mut out = 0u64;
        for i in 0..lanes {
            if (bits >> (i * bytes)) & 1 == 1 {
                out |= 1 << i;
            }
        }
        return out;
    };
    if lanes >= 64 {
        mask
    } else {
        mask & ((1u64 << lanes) - 1)
    }
}

#[inline(always)]
fn reverse_u32x4(v: __m128i) -> __m128i {
    unsafe { _mm_shuffle_epi32(v, 0b00_01_10_11) }
}
#[inline(always)]
fn reverse2_u32(v: __m128i) -> __m128i {
    unsafe { _mm_shuffle_epi32(v, 0b10_11_00_01) }
}
#[inline(always)]
fn swap_pairs_u32(v: __m128i) -> __m128i {
    unsafe { _mm_shuffle_epi32(v, 0b01_00_11_10) }
}

#[inline(always)]
fn reverse_u16x8(v: __m128i) -> __m128i {
    let idx = unsafe {
        _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1)
    };
    unsafe { _mm_shuffle_epi8(v, idx) }
}
#[inline(always)]
fn reverse2_u16(v: __m128i) -> __m128i {
    let idx = unsafe { _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13) };
    unsafe { _mm_shuffle_epi8(v, idx) }
}
#[inline(always)]
fn reverse4_u16(v: __m128i) -> __m128i {
    let idx = unsafe { _mm_setr_epi8(6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9) };
    unsafe { _mm_shuffle_epi8(v, idx) }
}
#[inline(always)]
fn swap_pairs_u16(v: __m128i) -> __m128i {
    unsafe { _mm_shuffle_epi32(v, 0b10_11_00_01) }
}
#[inline(always)]
fn swap_quads_u16(v: __m128i) -> __m128i {
    unsafe { _mm_shuffle_epi32(v, 0b01_00_11_10) }
}

#[inline(always)]
fn blend_bytes(no: __m128i, yes: __m128i, mask: __m128i) -> __m128i {
    unsafe { _mm_blendv_epi8(no, yes, mask) }
}

fn permute_lanes<T: Copy + Default, const N: usize>(v: Sse<T, N>, idx: impl Fn(usize) -> usize) -> Sse<T, N> {
    let bytes = core::mem::size_of::<T>();
    if bytes == 4 && N == 4 {
        // Callers pass a fixed permutation; handle the ones the networks use
        // through the dedicated methods below. This fallback stays correct.
    }
    let mut src = [T::default(); 16];
    let mut dst = [T::default(); 16];
    unsafe { store_bytes::<N, T>(v.raw, src.as_mut_ptr()) };
    for i in 0..N {
        dst[i] = src[idx(i)];
    }
    let _ = bytes;
    unsafe { Sse::from_raw(load_bytes::<N, T>(dst.as_ptr())) }
}

fn blend_lanes<T: Copy + Default, const N: usize>(
    yes: Sse<T, N>,
    no: Sse<T, N>,
    from_yes: impl Fn(usize) -> bool,
) -> Sse<T, N> {
    let mut y = [T::default(); 16];
    let mut n = [T::default(); 16];
    let mut out = [T::default(); 16];
    unsafe {
        store_bytes::<N, T>(yes.raw, y.as_mut_ptr());
        store_bytes::<N, T>(no.raw, n.as_mut_ptr());
    }
    for i in 0..N {
        out[i] = if from_yes(i) { y[i] } else { n[i] };
    }
    unsafe { Sse::from_raw(load_bytes::<N, T>(out.as_ptr())) }
}

macro_rules! impl_sse_int {
    ($lane:ty, $n:expr, $splat:expr, $eq:expr, $lt:expr, $min:expr, $max:expr, $shr32:expr) => {
        impl Simd for Sse<$lane, $n> {
            type Lane = $lane;
            const N: usize = $n;
            const ACCELERATED: bool = true;

            #[inline(always)]
            unsafe fn loadu(ptr: *const $lane) -> Self {
                unsafe { Self::from_raw(load_bytes::<$n, $lane>(ptr)) }
            }
            #[inline(always)]
            unsafe fn storeu(self, ptr: *mut $lane) {
                unsafe { store_bytes::<$n, $lane>(self.raw, ptr) }
            }
            #[inline(always)]
            fn splat(x: $lane) -> Self {
                unsafe { Self::from_raw($splat(x)) }
            }
            #[inline(always)]
            fn lane(self, i: usize) -> $lane {
                let mut tmp = [0 as $lane; $n];
                unsafe { self.storeu(tmp.as_mut_ptr()) };
                tmp[i]
            }
            #[inline(always)]
            fn eq(self, other: Self) -> u64 {
                unsafe { mask_bits($eq(self.raw, other.raw), $n, core::mem::size_of::<$lane>()) }
            }
            #[inline(always)]
            fn lt(self, other: Self) -> u64 {
                unsafe { mask_bits($lt(self.raw, other.raw), $n, core::mem::size_of::<$lane>()) }
            }
            #[inline(always)]
            fn min(self, other: Self) -> Self {
                unsafe { Self::from_raw($min(self.raw, other.raw)) }
            }
            #[inline(always)]
            fn max(self, other: Self) -> Self {
                unsafe { Self::from_raw($max(self.raw, other.raw)) }
            }
            #[inline(always)]
            fn bitxor(self, other: Self) -> Self {
                unsafe { Self::from_raw(_mm_xor_si128(self.raw, other.raw)) }
            }
            #[inline(always)]
            fn bitor(self, other: Self) -> Self {
                unsafe { Self::from_raw(_mm_or_si128(self.raw, other.raw)) }
            }
            #[inline(always)]
            fn reverse(self) -> Self {
                Self::from_raw(reverse_raw::<$lane, $n>(self.raw))
            }
            #[inline(always)]
            fn reverse2(self) -> Self {
                Self::from_raw(reverse2_raw::<$lane, $n>(self.raw))
            }
            #[inline(always)]
            fn reverse4(self) -> Self {
                Self::from_raw(reverse4_raw::<$lane, $n>(self.raw))
            }
            #[inline(always)]
            fn reverse8(self) -> Self {
                Self::from_raw(reverse8_raw::<$lane, $n>(self.raw))
            }
            #[inline(always)]
            fn swap_adjacent_pairs(self) -> Self {
                Self::from_raw(swap_pairs_raw::<$lane, $n>(self.raw))
            }
            #[inline(always)]
            fn swap_adjacent_quads(self) -> Self {
                Self::from_raw(swap_quads_raw::<$lane, $n>(self.raw))
            }
            #[inline(always)]
            fn odd_even(odd: Self, even: Self) -> Self {
                Self::from_raw(blend_pattern::<$lane, $n>(odd.raw, even.raw, 1))
            }
            #[inline(always)]
            fn odd_even_pairs(odd: Self, even: Self) -> Self {
                Self::from_raw(blend_pattern::<$lane, $n>(odd.raw, even.raw, 2))
            }
            #[inline(always)]
            fn odd_even_quads(odd: Self, even: Self) -> Self {
                Self::from_raw(blend_pattern::<$lane, $n>(odd.raw, even.raw, 4))
            }
            #[inline(always)]
            fn if_then_else(mask: u64, yes: Self, no: Self) -> Self {
                Self::from_raw(blend_mask::<$lane, $n>(yes.raw, no.raw, mask))
            }
            fn compress_not(self, mask: u64) -> Self {
                let mut src = [0 as $lane; $n];
                let mut out = [0 as $lane; $n];
                unsafe { self.storeu(src.as_mut_ptr()) };
                let mut left = 0usize;
                for i in 0..$n {
                    if (mask >> i) & 1 == 0 {
                        out[left] = src[i];
                        left += 1;
                    }
                }
                let mut right = left;
                for i in 0..$n {
                    if (mask >> i) & 1 == 1 {
                        out[right] = src[i];
                        right += 1;
                    }
                }
                unsafe { Self::loadu(out.as_ptr()) }
            }
            fn shr32(self) -> Self {
                unsafe { Self::from_raw($shr32(self.raw)) }
            }
            fn is_nan(self) -> u64 {
                0
            }
            fn reverse_blocks(self) -> Self {
                if $n < 2 {
                    self
                } else {
                    permute_lanes(self, |i| {
                        let blocks: usize = $n / 2;
                        let b = i / 2;
                        let lane = i % 2;
                        blocks.saturating_sub(1).saturating_sub(b) * 2 + lane
                    })
                }
            }
            fn swap_adjacent_blocks(self) -> Self {
                permute_lanes(self, |i| i ^ 2)
            }
            fn odd_even_blocks(odd: Self, even: Self) -> Self {
                blend_lanes(odd, even, |i| ((i / 2) % 2) == 1)
            }
            #[inline(always)]
            fn concat_upper_lower(hi: Self, lo: Self) -> Self {
                Self::from_raw(concat_upper_lower_raw::<$lane, $n>(hi.raw, lo.raw))
            }
            fn compress_not_blocks(self, key_mask: u64) -> Self {
                let keys = $n / 2;
                let mut src = [0 as $lane; $n];
                let mut out = [0 as $lane; $n];
                unsafe { self.storeu(src.as_mut_ptr()) };
                let mut left = 0usize;
                for k in 0..keys {
                    if (key_mask >> (2 * k + 1)) & 1 == 0 {
                        out[2 * left] = src[2 * k];
                        out[2 * left + 1] = src[2 * k + 1];
                        left += 1;
                    }
                }
                let mut right = left;
                for k in 0..keys {
                    if (key_mask >> (2 * k + 1)) & 1 == 1 {
                        out[2 * right] = src[2 * k];
                        out[2 * right + 1] = src[2 * k + 1];
                        right += 1;
                    }
                }
                unsafe { Self::loadu(out.as_ptr()) }
            }
        }
    };
}

fn reverse_raw<T, const N: usize>(v: __m128i) -> __m128i {
    match (core::mem::size_of::<T>(), N) {
        (4, 4) => reverse_u32x4(v),
        (4, 2) => reverse2_u32(v),
        (8, 2) => swap_pairs_u32(v),
        (2, 8) => reverse_u16x8(v),
        (2, 4) => reverse4_u16(v),
        (2, 2) => reverse2_u16(v),
        _ => v,
    }
}
fn reverse2_raw<T, const N: usize>(v: __m128i) -> __m128i {
    match (core::mem::size_of::<T>(), N) {
        (4, _) => reverse2_u32(v),
        (8, 2) => swap_pairs_u32(v),
        (2, _) => reverse2_u16(v),
        _ => v,
    }
}
fn reverse4_raw<T, const N: usize>(v: __m128i) -> __m128i {
    match (core::mem::size_of::<T>(), N) {
        (4, 4) => reverse_u32x4(v),
        (2, _) => reverse4_u16(v),
        _ => reverse_raw::<T, N>(v),
    }
}
fn reverse8_raw<T, const N: usize>(v: __m128i) -> __m128i {
    match (core::mem::size_of::<T>(), N) {
        (2, 8) => reverse_u16x8(v),
        _ => reverse_raw::<T, N>(v),
    }
}
fn swap_pairs_raw<T, const N: usize>(v: __m128i) -> __m128i {
    match (core::mem::size_of::<T>(), N) {
        (4, 4) => swap_pairs_u32(v),
        (2, _) => swap_pairs_u16(v),
        _ => v,
    }
}
fn swap_quads_raw<T, const N: usize>(v: __m128i) -> __m128i {
    match (core::mem::size_of::<T>(), N) {
        (2, 8) => swap_quads_u16(v),
        _ => reverse_raw::<T, N>(v),
    }
}

#[inline(always)]
fn blend_pattern<T, const N: usize>(yes: __m128i, no: __m128i, group: usize) -> __m128i {
    let bytes = core::mem::size_of::<T>();
    unsafe {
        if bytes == 4 {
            return match (N, group) {
                (1, _) => no,
                (2, 1) => _mm_blend_epi32(no, yes, 0b0010),
                (2, _) => _mm_blend_epi32(no, yes, 0b0010),
                (_, 1) => _mm_blend_epi32(no, yes, 0b1010),
                _ => _mm_blend_epi32(no, yes, 0b1100),
            };
        }
        if bytes == 8 {
            return if N < 2 {
                no
            } else {
                _mm_blend_epi32(no, yes, 0b1100)
            };
        }
        if bytes == 2 {
            return match (N, group) {
                (1, _) => no,
                (2, _) => _mm_blend_epi16(no, yes, 0b0000_0010),
                (4, 1) => _mm_blend_epi16(no, yes, 0b0000_1010),
                (4, _) => _mm_blend_epi16(no, yes, 0b0000_1100),
                (_, 1) => _mm_blend_epi16(no, yes, 0b1010_1010),
                (_, 2) => _mm_blend_epi16(no, yes, 0b1100_1100),
                _ => _mm_blend_epi16(no, yes, 0b1111_0000),
            };
        }
    }
    let mut mask = [0u8; 16];
    for lane in 0..N {
        let take_yes = if N <= group {
            lane >= N / 2
        } else {
            ((lane / group) % 2) == 1
        };
        if take_yes {
            for b in 0..bytes {
                mask[lane * bytes + b] = 0xff;
            }
        }
    }
    let m = unsafe { _mm_loadu_si128(mask.as_ptr() as *const __m128i) };
    blend_bytes(no, yes, m)
}

#[inline(always)]
fn blend_mask<T, const N: usize>(yes: __m128i, no: __m128i, mask: u64) -> __m128i {
    let bytes = core::mem::size_of::<T>();
    unsafe {
        if bytes == 4 {
            let bits = _mm_setr_epi32(1, 2, 4, 8);
            let sel = _mm_set1_epi32(mask as i32);
            let m = _mm_cmpeq_epi32(_mm_and_si128(sel, bits), bits);
            return _mm_blendv_epi8(no, yes, m);
        }
        if bytes == 8 {
            let bits = _mm_set_epi64x(2, 1);
            let sel = _mm_set1_epi64x(mask as i64);
            let m = _mm_cmpeq_epi64(_mm_and_si128(sel, bits), bits);
            return _mm_blendv_epi8(no, yes, m);
        }
        if bytes == 2 {
            let bits = _mm_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128);
            let sel = _mm_set1_epi16(mask as i16);
            let m = _mm_cmpeq_epi16(_mm_and_si128(sel, bits), bits);
            return _mm_blendv_epi8(no, yes, m);
        }
    }
    let mut bits = [0u8; 16];
    for lane in 0..N {
        if (mask >> lane) & 1 == 1 {
            for b in 0..bytes {
                bits[lane * bytes + b] = 0xff;
            }
        }
    }
    let m = unsafe { _mm_loadu_si128(bits.as_ptr() as *const __m128i) };
    blend_bytes(no, yes, m)
}

#[inline(always)]
fn concat_upper_lower_raw<T, const N: usize>(hi: __m128i, lo: __m128i) -> __m128i {
    if N < 2 {
        return lo;
    }
    blend_pattern::<T, N>(hi, lo, N / 2)
}

unsafe fn splat_u16(x: u16) -> __m128i {
    unsafe { _mm_set1_epi16(x as i16) }
}
unsafe fn splat_i16(x: i16) -> __m128i {
    unsafe { _mm_set1_epi16(x) }
}
unsafe fn splat_u32(x: u32) -> __m128i {
    unsafe { _mm_set1_epi32(x as i32) }
}
unsafe fn splat_i32(x: i32) -> __m128i {
    unsafe { _mm_set1_epi32(x) }
}
unsafe fn splat_u64(x: u64) -> __m128i {
    unsafe { _mm_set1_epi64x(x as i64) }
}
unsafe fn splat_i64(x: i64) -> __m128i {
    unsafe { _mm_set1_epi64x(x) }
}

unsafe fn eq16(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_cmpeq_epi16(a, b) }
}
unsafe fn lt_i16(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_cmpgt_epi16(b, a) }
}
unsafe fn lt_u16(a: __m128i, b: __m128i) -> __m128i {
    unsafe {
        let bias = _mm_set1_epi16(i16::MIN);
        _mm_cmpgt_epi16(_mm_xor_si128(b, bias), _mm_xor_si128(a, bias))
    }
}
unsafe fn eq32(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_cmpeq_epi32(a, b) }
}
unsafe fn lt_i32(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_cmpgt_epi32(b, a) }
}
unsafe fn lt_u32(a: __m128i, b: __m128i) -> __m128i {
    unsafe {
        let bias = _mm_set1_epi32(i32::MIN);
        _mm_cmpgt_epi32(_mm_xor_si128(b, bias), _mm_xor_si128(a, bias))
    }
}
unsafe fn eq64(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_cmpeq_epi64(a, b) }
}
unsafe fn lt_i64(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_cmpgt_epi64(b, a) }
}
unsafe fn lt_u64(a: __m128i, b: __m128i) -> __m128i {
    unsafe {
        let bias = _mm_set1_epi64x(i64::MIN);
        _mm_cmpgt_epi64(_mm_xor_si128(b, bias), _mm_xor_si128(a, bias))
    }
}
unsafe fn min_i16(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_min_epi16(a, b) }
}
unsafe fn max_i16(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_max_epi16(a, b) }
}
unsafe fn min_u16(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_min_epu16(a, b) }
}
unsafe fn max_u16(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_max_epu16(a, b) }
}
unsafe fn min_i32(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_min_epi32(a, b) }
}
unsafe fn max_i32(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_max_epi32(a, b) }
}
unsafe fn min_u32(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_min_epu32(a, b) }
}
unsafe fn max_u32(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_max_epu32(a, b) }
}
unsafe fn min_i64(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_blendv_epi8(a, b, _mm_cmpgt_epi64(a, b)) }
}
unsafe fn max_i64(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_blendv_epi8(b, a, _mm_cmpgt_epi64(a, b)) }
}
unsafe fn min_u64(a: __m128i, b: __m128i) -> __m128i {
    unsafe {
        let bias = _mm_set1_epi64x(i64::MIN);
        let gt = _mm_cmpgt_epi64(_mm_xor_si128(a, bias), _mm_xor_si128(b, bias));
        _mm_blendv_epi8(a, b, gt)
    }
}
unsafe fn max_u64(a: __m128i, b: __m128i) -> __m128i {
    unsafe {
        let bias = _mm_set1_epi64x(i64::MIN);
        let gt = _mm_cmpgt_epi64(_mm_xor_si128(a, bias), _mm_xor_si128(b, bias));
        _mm_blendv_epi8(b, a, gt)
    }
}
unsafe fn shr32_id(v: __m128i) -> __m128i {
    v
}
unsafe fn shr32_epi64(v: __m128i) -> __m128i {
    unsafe { _mm_srli_epi64(v, 32) }
}

impl_sse_int!(u16, 1, splat_u16, eq16, lt_u16, min_u16, max_u16, shr32_id);
impl_sse_int!(u16, 2, splat_u16, eq16, lt_u16, min_u16, max_u16, shr32_id);
impl_sse_int!(u16, 4, splat_u16, eq16, lt_u16, min_u16, max_u16, shr32_id);
impl_sse_int!(u16, 8, splat_u16, eq16, lt_u16, min_u16, max_u16, shr32_id);
impl_sse_int!(i16, 1, splat_i16, eq16, lt_i16, min_i16, max_i16, shr32_id);
impl_sse_int!(i16, 2, splat_i16, eq16, lt_i16, min_i16, max_i16, shr32_id);
impl_sse_int!(i16, 4, splat_i16, eq16, lt_i16, min_i16, max_i16, shr32_id);
impl_sse_int!(i16, 8, splat_i16, eq16, lt_i16, min_i16, max_i16, shr32_id);
impl_sse_int!(u32, 1, splat_u32, eq32, lt_u32, min_u32, max_u32, shr32_id);
impl_sse_int!(u32, 2, splat_u32, eq32, lt_u32, min_u32, max_u32, shr32_id);
impl_sse_int!(u32, 4, splat_u32, eq32, lt_u32, min_u32, max_u32, shr32_id);
impl_sse_int!(i32, 1, splat_i32, eq32, lt_i32, min_i32, max_i32, shr32_id);
impl_sse_int!(i32, 2, splat_i32, eq32, lt_i32, min_i32, max_i32, shr32_id);
impl_sse_int!(i32, 4, splat_i32, eq32, lt_i32, min_i32, max_i32, shr32_id);
impl_sse_int!(u64, 1, splat_u64, eq64, lt_u64, min_u64, max_u64, shr32_epi64);
impl_sse_int!(u64, 2, splat_u64, eq64, lt_u64, min_u64, max_u64, shr32_epi64);
impl_sse_int!(i64, 1, splat_i64, eq64, lt_i64, min_i64, max_i64, shr32_id);
impl_sse_int!(i64, 2, splat_i64, eq64, lt_i64, min_i64, max_i64, shr32_id);

// Float narrow backends reuse the integer compare/min paths through bit casts
// only for storage; comparisons stay scalar-lane via ArraySimd in basecase.
// Provide real SSE float types for the widths that fit in 128 bits.

#[derive(Clone, Copy)]
pub struct SseF32<const N: usize>(pub __m128);
#[derive(Clone, Copy)]
pub struct SseF64<const N: usize>(pub __m128d);

macro_rules! impl_sse_f32 {
    ($n:expr) => {
        impl Simd for SseF32<$n> {
            type Lane = f32;
            const N: usize = $n;
            const ACCELERATED: bool = true;
            unsafe fn loadu(ptr: *const f32) -> Self {
                unsafe {
                    if $n == 4 {
                        Self(_mm_loadu_ps(ptr))
                    } else if $n == 2 {
                        Self(_mm_castsi128_ps(_mm_loadl_epi64(ptr as *const __m128i)))
                    } else {
                        Self(_mm_load_ss(ptr))
                    }
                }
            }
            unsafe fn storeu(self, ptr: *mut f32) {
                unsafe {
                    if $n == 4 {
                        _mm_storeu_ps(ptr, self.0);
                    } else if $n == 2 {
                        _mm_storel_epi64(ptr as *mut __m128i, _mm_castps_si128(self.0));
                    } else {
                        _mm_store_ss(ptr, self.0);
                    }
                }
            }
            fn splat(x: f32) -> Self {
                unsafe { Self(_mm_set1_ps(x)) }
            }
            fn lane(self, i: usize) -> f32 {
                let mut tmp = [0f32; $n];
                unsafe { self.storeu(tmp.as_mut_ptr()) };
                tmp[i]
            }
            fn eq(self, other: Self) -> u64 {
                let mut a = [0f32; $n];
                let mut b = [0f32; $n];
                unsafe {
                    self.storeu(a.as_mut_ptr());
                    other.storeu(b.as_mut_ptr());
                }
                let mut mask = 0u64;
                for i in 0..$n {
                    if a[i] == b[i] {
                        mask |= 1 << i;
                    }
                }
                mask
            }
            fn lt(self, other: Self) -> u64 {
                let mut a = [0f32; $n];
                let mut b = [0f32; $n];
                unsafe {
                    self.storeu(a.as_mut_ptr());
                    other.storeu(b.as_mut_ptr());
                }
                let mut mask = 0u64;
                for i in 0..$n {
                    if a[i] < b[i] {
                        mask |= 1 << i;
                    }
                }
                mask
            }
            fn min(self, other: Self) -> Self {
                unsafe { Self(_mm_min_ps(self.0, other.0)) }
            }
            fn max(self, other: Self) -> Self {
                unsafe { Self(_mm_max_ps(self.0, other.0)) }
            }
            fn bitxor(self, other: Self) -> Self {
                unsafe { Self(_mm_xor_ps(self.0, other.0)) }
            }
            fn bitor(self, other: Self) -> Self {
                unsafe { Self(_mm_or_ps(self.0, other.0)) }
            }
            fn reverse(self) -> Self {
                rev_f32::<$n>(self, |i| $n - 1 - i)
            }
            fn reverse2(self) -> Self {
                rev_f32::<$n>(self, |i| i ^ 1)
            }
            fn reverse4(self) -> Self {
                rev_f32::<$n>(self, |i| (i & !3) + (3 - (i & 3)))
            }
            fn reverse8(self) -> Self {
                self.reverse()
            }
            fn swap_adjacent_pairs(self) -> Self {
                rev_f32::<$n>(self, |i| if $n < 4 { i } else { i ^ 2 })
            }
            fn swap_adjacent_quads(self) -> Self {
                self.reverse()
            }
            fn odd_even(odd: Self, even: Self) -> Self {
                blend_f32::<$n>(odd, even, |i| i % 2 == 1)
            }
            fn odd_even_pairs(odd: Self, even: Self) -> Self {
                blend_f32::<$n>(odd, even, |i| ((i / 2) % 2) == 1)
            }
            fn odd_even_quads(odd: Self, even: Self) -> Self {
                blend_f32::<$n>(odd, even, |i| i >= $n / 2)
            }
            fn if_then_else(mask: u64, yes: Self, no: Self) -> Self {
                blend_f32::<$n>(yes, no, |i| (mask >> i) & 1 == 1)
            }
            fn compress_not(self, mask: u64) -> Self {
                let _ = mask;
                self
            }
            fn shr32(self) -> Self {
                self
            }
            fn is_nan(self) -> u64 {
                let mut a = [0f32; $n];
                unsafe { self.storeu(a.as_mut_ptr()) };
                let mut mask = 0u64;
                for i in 0..$n {
                    if a[i].is_nan() {
                        mask |= 1 << i;
                    }
                }
                mask
            }
            fn reverse_blocks(self) -> Self {
                self.reverse()
            }
            fn swap_adjacent_blocks(self) -> Self {
                self
            }
            fn odd_even_blocks(odd: Self, even: Self) -> Self {
                Self::odd_even_pairs(odd, even)
            }
            fn compress_not_blocks(self, _: u64) -> Self {
                self
            }
            fn concat_upper_lower(hi: Self, lo: Self) -> Self {
                let h = f32_lanes(hi);
                let l = f32_lanes(lo);
                let mut out = [0f32; $n];
                let half = $n / 2;
                for i in 0..half {
                    out[i] = l[i];
                }
                for i in half..$n {
                    out[i] = h[i];
                }
                f32_from(out)
            }
        }
    };
}

fn f32_lanes<const N: usize>(v: SseF32<N>) -> [f32; N] {
    let mut tmp = [0f32; 4];
    let mut out = [0f32; N];
    unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), v.0) };
    out.copy_from_slice(&tmp[..N]);
    out
}
fn f32_from<const N: usize>(lanes: [f32; N]) -> SseF32<N> {
    let mut tmp = [0f32; 4];
    tmp[..N].copy_from_slice(&lanes);
    unsafe { SseF32(_mm_loadu_ps(tmp.as_ptr())) }
}
fn rev_f32<const N: usize>(v: SseF32<N>, idx: impl Fn(usize) -> usize) -> SseF32<N> {
    let src = f32_lanes(v);
    let mut dst = [0f32; N];
    for i in 0..N {
        dst[i] = src[idx(i)];
    }
    f32_from(dst)
}
fn blend_f32<const N: usize>(yes: SseF32<N>, no: SseF32<N>, from_yes: impl Fn(usize) -> bool) -> SseF32<N> {
    let y = f32_lanes(yes);
    let n = f32_lanes(no);
    let mut out = [0f32; N];
    for i in 0..N {
        out[i] = if from_yes(i) { y[i] } else { n[i] };
    }
    f32_from(out)
}

impl_sse_f32!(1);
impl_sse_f32!(2);
impl_sse_f32!(4);

macro_rules! impl_sse_f64 {
    ($n:expr) => {
        impl Simd for SseF64<$n> {
            type Lane = f64;
            const N: usize = $n;
            const ACCELERATED: bool = true;
            unsafe fn loadu(ptr: *const f64) -> Self {
                unsafe {
                    if $n == 2 {
                        Self(_mm_loadu_pd(ptr))
                    } else {
                        Self(_mm_load_sd(ptr))
                    }
                }
            }
            unsafe fn storeu(self, ptr: *mut f64) {
                unsafe {
                    if $n == 2 {
                        _mm_storeu_pd(ptr, self.0);
                    } else {
                        _mm_store_sd(ptr, self.0);
                    }
                }
            }
            fn splat(x: f64) -> Self {
                unsafe { Self(_mm_set1_pd(x)) }
            }
            fn lane(self, i: usize) -> f64 {
                let mut tmp = [0f64; $n];
                unsafe { self.storeu(tmp.as_mut_ptr()) };
                tmp[i]
            }
            fn eq(self, other: Self) -> u64 {
                let mut a = [0f64; $n];
                let mut b = [0f64; $n];
                unsafe {
                    self.storeu(a.as_mut_ptr());
                    other.storeu(b.as_mut_ptr());
                }
                let mut mask = 0u64;
                for i in 0..$n {
                    if a[i] == b[i] {
                        mask |= 1 << i;
                    }
                }
                mask
            }
            fn lt(self, other: Self) -> u64 {
                let mut a = [0f64; $n];
                let mut b = [0f64; $n];
                unsafe {
                    self.storeu(a.as_mut_ptr());
                    other.storeu(b.as_mut_ptr());
                }
                let mut mask = 0u64;
                for i in 0..$n {
                    if a[i] < b[i] {
                        mask |= 1 << i;
                    }
                }
                mask
            }
            fn min(self, other: Self) -> Self {
                unsafe { Self(_mm_min_pd(self.0, other.0)) }
            }
            fn max(self, other: Self) -> Self {
                unsafe { Self(_mm_max_pd(self.0, other.0)) }
            }
            fn bitxor(self, other: Self) -> Self {
                unsafe { Self(_mm_xor_pd(self.0, other.0)) }
            }
            fn bitor(self, other: Self) -> Self {
                unsafe { Self(_mm_or_pd(self.0, other.0)) }
            }
            fn reverse(self) -> Self {
                rev_f64::<$n>(self, |i| $n - 1 - i)
            }
            fn reverse2(self) -> Self {
                rev_f64::<$n>(self, |i| i ^ 1)
            }
            fn reverse4(self) -> Self {
                self.reverse()
            }
            fn reverse8(self) -> Self {
                self.reverse()
            }
            fn swap_adjacent_pairs(self) -> Self {
                self.reverse()
            }
            fn swap_adjacent_quads(self) -> Self {
                self.reverse()
            }
            fn odd_even(odd: Self, even: Self) -> Self {
                blend_f64::<$n>(odd, even, |i| i % 2 == 1)
            }
            fn odd_even_pairs(odd: Self, even: Self) -> Self {
                blend_f64::<$n>(odd, even, |i| i >= $n / 2)
            }
            fn odd_even_quads(odd: Self, even: Self) -> Self {
                Self::odd_even_pairs(odd, even)
            }
            fn if_then_else(mask: u64, yes: Self, no: Self) -> Self {
                blend_f64::<$n>(yes, no, |i| (mask >> i) & 1 == 1)
            }
            fn compress_not(self, _: u64) -> Self {
                self
            }
            fn shr32(self) -> Self {
                self
            }
            fn is_nan(self) -> u64 {
                let mut a = [0f64; $n];
                unsafe { self.storeu(a.as_mut_ptr()) };
                let mut mask = 0u64;
                for i in 0..$n {
                    if a[i].is_nan() {
                        mask |= 1 << i;
                    }
                }
                mask
            }
            fn reverse_blocks(self) -> Self {
                self.reverse()
            }
            fn swap_adjacent_blocks(self) -> Self {
                self
            }
            fn odd_even_blocks(odd: Self, even: Self) -> Self {
                Self::odd_even_pairs(odd, even)
            }
            fn compress_not_blocks(self, _: u64) -> Self {
                self
            }
            fn concat_upper_lower(hi: Self, lo: Self) -> Self {
                let h = f64_lanes(hi);
                let l = f64_lanes(lo);
                let mut out = [0f64; $n];
                let half = $n / 2;
                for i in 0..half {
                    out[i] = l[i];
                }
                for i in half..$n {
                    out[i] = h[i];
                }
                f64_from(out)
            }
        }
    };
}

fn f64_lanes<const N: usize>(v: SseF64<N>) -> [f64; N] {
    let mut tmp = [0f64; 2];
    let mut out = [0f64; N];
    unsafe { _mm_storeu_pd(tmp.as_mut_ptr(), v.0) };
    out.copy_from_slice(&tmp[..N]);
    out
}
fn f64_from<const N: usize>(lanes: [f64; N]) -> SseF64<N> {
    let mut tmp = [0f64; 2];
    tmp[..N].copy_from_slice(&lanes);
    unsafe { SseF64(_mm_loadu_pd(tmp.as_ptr())) }
}
fn rev_f64<const N: usize>(v: SseF64<N>, idx: impl Fn(usize) -> usize) -> SseF64<N> {
    let src = f64_lanes(v);
    let mut dst = [0f64; N];
    for i in 0..N {
        dst[i] = src[idx(i)];
    }
    f64_from(dst)
}
fn blend_f64<const N: usize>(yes: SseF64<N>, no: SseF64<N>, from_yes: impl Fn(usize) -> bool) -> SseF64<N> {
    let y = f64_lanes(yes);
    let n = f64_lanes(no);
    let mut out = [0f64; N];
    for i in 0..N {
        out[i] = if from_yes(i) { y[i] } else { n[i] };
    }
    f64_from(out)
}

impl_sse_f64!(1);
impl_sse_f64!(2);
