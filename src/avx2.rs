//! AVX2 SIMD backend. Shuffles, blends, and compress stay in vector registers.

#![cfg(target_arch = "x86_64")]

use crate::simd::Simd;
use core::arch::x86_64::*;

#[derive(Clone, Copy)]
pub struct Avx2U16(pub __m256i);
#[derive(Clone, Copy)]
pub struct Avx2I16(pub __m256i);
#[derive(Clone, Copy)]
pub struct Avx2U32(pub __m256i);
#[derive(Clone, Copy)]
pub struct Avx2I32(pub __m256i);
#[derive(Clone, Copy)]
pub struct Avx2U64(pub __m256i);
#[derive(Clone, Copy)]
pub struct Avx2I64(pub __m256i);
#[derive(Clone, Copy)]
pub struct Avx2F32(pub __m256);
#[derive(Clone, Copy)]
pub struct Avx2F64(pub __m256d);

#[inline(always)]
unsafe fn load256(ptr: *const u8) -> __m256i {
    unsafe { _mm256_loadu_si256(ptr as *const __m256i) }
}

#[inline(always)]
unsafe fn store256(ptr: *mut u8, v: __m256i) {
    unsafe { _mm256_storeu_si256(ptr as *mut __m256i, v) }
}

#[inline(always)]
fn mask_from_epi32(cmp: __m256i) -> u64 {
    unsafe { _mm256_movemask_ps(_mm256_castsi256_ps(cmp)) as u64 & 0xff }
}

/// Pack the even bits of a 32-bit movemask into one bit per 16-bit lane.
#[inline(always)]
fn pack_even_bits(mask: u32) -> u64 {
    let mut x = mask & 0x5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333;
    x = (x | (x >> 2)) & 0x0f0f_0f0f;
    x = (x | (x >> 4)) & 0x00ff_00ff;
    x = (x | (x >> 8)) & 0x0000_ffff;
    x as u64
}

#[inline(always)]
fn mask_from_epi16(cmp: __m256i) -> u64 {
    pack_even_bits(unsafe { _mm256_movemask_epi8(cmp) as u32 })
}

#[inline(always)]
fn mask_from_epi64(cmp: __m256i) -> u64 {
    unsafe { _mm256_movemask_pd(_mm256_castsi256_pd(cmp)) as u64 & 0xf }
}

#[repr(align(32))]
struct Align32<T>(T);

const fn compress_not_order(mask: usize, lanes: usize) -> [u8; 8] {
    let mut order = [0u8; 8];
    let mut n = 0usize;
    let mut i = 0usize;
    while i < lanes {
        if (mask >> i) & 1 == 0 {
            order[n] = i as u8;
            n += 1;
        }
        i += 1;
    }
    i = 0;
    while i < lanes {
        if (mask >> i) & 1 == 1 {
            order[n] = i as u8;
            n += 1;
        }
        i += 1;
    }
    order
}

/// Pack eight 4-bit source indices into one `u32`, matching Highway's 1 KiB
/// `kCompressNot32x8Table`. `permutevar8x32` ignores bits above the low 3.
const fn compress_not_table_32() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let order = compress_not_order(mask, 8);
        let mut packed = 0u32;
        let mut i = 0usize;
        while i < 8 {
            packed |= (order[i] as u32) << (4 * i);
            i += 1;
        }
        table[mask] = packed;
        mask += 1;
    }
    table
}

const fn compress_not_table_64() -> [[u32; 8]; 16] {
    let mut table = [[0u32; 8]; 16];
    let mut mask = 0usize;
    while mask < 16 {
        let order = compress_not_order(mask, 4);
        let mut i = 0usize;
        while i < 4 {
            table[mask][2 * i] = (order[i] as u32) * 2;
            table[mask][2 * i + 1] = (order[i] as u32) * 2 + 1;
            i += 1;
        }
        mask += 1;
    }
    table
}

const fn compress_not_table_16() -> [[u8; 16]; 256] {
    let mut table = [[0u8; 16]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let order = compress_not_order(mask, 8);
        let mut i = 0usize;
        while i < 8 {
            table[mask][2 * i] = order[i] * 2;
            table[mask][2 * i + 1] = order[i] * 2 + 1;
            i += 1;
        }
        mask += 1;
    }
    table
}

const fn shl_u16_128_table() -> [[u8; 16]; 9] {
    let mut table = [[0x80u8; 16]; 9];
    let mut shift = 0usize;
    while shift < 9 {
        let mut i = 0usize;
        while i + shift < 8 {
            table[shift][2 * i] = (2 * (i + shift)) as u8;
            table[shift][2 * i + 1] = (2 * (i + shift) + 1) as u8;
            i += 1;
        }
        shift += 1;
    }
    table
}

const fn shr_u16_128_table() -> [[u8; 16]; 9] {
    let mut table = [[0x80u8; 16]; 9];
    let mut shift = 0usize;
    while shift < 9 {
        let mut i = shift;
        while i < 8 {
            table[shift][2 * i] = (2 * (i - shift)) as u8;
            table[shift][2 * i + 1] = (2 * (i - shift) + 1) as u8;
            i += 1;
        }
        shift += 1;
    }
    table
}

const fn blend_lane_ge_16() -> [[u8; 16]; 9] {
    let mut table = [[0u8; 16]; 9];
    let mut k = 0usize;
    while k < 9 {
        let mut i = k;
        while i < 8 {
            table[k][2 * i] = 0xff;
            table[k][2 * i + 1] = 0xff;
            i += 1;
        }
        k += 1;
    }
    table
}

static COMPRESS_NOT_32: Align32<[u32; 256]> = Align32(compress_not_table_32());
static COMPRESS_SHIFTS_32: Align32<[u32; 8]> = Align32([0, 4, 8, 12, 16, 20, 24, 28]);
static COMPRESS_NOT_64: Align32<[[u32; 8]; 16]> = Align32(compress_not_table_64());
static COMPRESS_NOT_16: Align32<[[u8; 16]; 256]> = Align32(compress_not_table_16());
static SHL_U16_128: Align32<[[u8; 16]; 9]> = Align32(shl_u16_128_table());
static SHR_U16_128: Align32<[[u8; 16]; 9]> = Align32(shr_u16_128_table());
static BLEND_LANE_GE_16: Align32<[[u8; 16]; 9]> = Align32(blend_lane_ge_16());

#[inline(always)]
unsafe fn compress_not_32(v: __m256i, mask: u64) -> __m256i {
    unsafe {
        let packed = _mm256_set1_epi32(COMPRESS_NOT_32.0[(mask & 0xff) as usize] as i32);
        let shifts = _mm256_load_si256(COMPRESS_SHIFTS_32.0.as_ptr() as *const __m256i);
        let idx = _mm256_srlv_epi32(packed, shifts);
        _mm256_permutevar8x32_epi32(v, idx)
    }
}

/// AVX2 has no 64-bit permutevar. Expand each 64-bit source lane into its two
/// 32-bit halves and use `permutevar8x32`.
#[inline(always)]
unsafe fn compress_not_64(v: __m256i, mask: u64) -> __m256i {
    let idx = unsafe {
        _mm256_load_si256(COMPRESS_NOT_64.0[(mask & 0xf) as usize].as_ptr() as *const __m256i)
    };
    unsafe { _mm256_permutevar8x32_epi32(v, idx) }
}

#[inline(always)]
unsafe fn compress_not_half_16(v: __m128i, mask: u64) -> __m128i {
    let idx = unsafe {
        _mm_load_si128(COMPRESS_NOT_16.0[(mask & 0xff) as usize].as_ptr() as *const __m128i)
    };
    unsafe { _mm_shuffle_epi8(v, idx) }
}

#[inline(always)]
unsafe fn shl_u16_128(v: __m128i, shift: usize) -> __m128i {
    let idx = unsafe { _mm_load_si128(SHL_U16_128.0[shift].as_ptr() as *const __m128i) };
    unsafe { _mm_shuffle_epi8(v, idx) }
}

#[inline(always)]
unsafe fn shr_u16_128(v: __m128i, shift: usize) -> __m128i {
    let idx = unsafe { _mm_load_si128(SHR_U16_128.0[shift].as_ptr() as *const __m128i) };
    unsafe { _mm_shuffle_epi8(v, idx) }
}

#[inline(always)]
unsafe fn blend_lane_ge_128(yes: __m128i, no: __m128i, k: usize) -> __m128i {
    let mask = unsafe { _mm_load_si128(BLEND_LANE_GE_16.0[k].as_ptr() as *const __m128i) };
    unsafe { _mm_blendv_epi8(no, yes, mask) }
}

/// Compress each 128-bit half with `pshufb`, then splice false lanes in front
/// of true lanes with register shifts and blends.
#[inline(always)]
unsafe fn compress_not_16(v: __m256i, mask: u64) -> __m256i {
    unsafe {
        let half0 = _mm256_castsi256_si128(v);
        let half1 = _mm256_extracti128_si256(v, 1);
        let c0 = compress_not_half_16(half0, mask);
        let c1 = compress_not_half_16(half1, mask >> 8);
        let f0 = 8 - (mask & 0xff).count_ones() as usize;
        let f1 = 8 - ((mask >> 8) & 0xff).count_ones() as usize;
        let false_count = f0 + f1;

        let (low, high) = if false_count >= 8 {
            // Low half is entirely false lanes: F0 followed by a prefix of F1.
            let low = blend_lane_ge_128(shr_u16_128(c1, f0), c0, f0);
            let rem_f1 = false_count - 8;
            let t0_count = 8 - f0;
            let f1_rest = shl_u16_128(c1, 8 - f0);
            let t0 = shl_u16_128(c0, f0);
            let t1 = shl_u16_128(c1, f1);
            let high_ft = blend_lane_ge_128(shr_u16_128(t0, rem_f1), f1_rest, rem_f1);
            let high = blend_lane_ge_128(
                shr_u16_128(t1, rem_f1 + t0_count),
                high_ft,
                rem_f1 + t0_count,
            );
            (low, high)
        } else {
            // All false lanes fit in the low half, then T0 starts there.
            let low_false = blend_lane_ge_128(shr_u16_128(c1, f0), c0, f0);
            let t0 = shl_u16_128(c0, f0);
            let low = blend_lane_ge_128(shr_u16_128(t0, false_count), low_false, false_count);
            let t0_rest = shl_u16_128(t0, 8 - false_count);
            let t1 = shl_u16_128(c1, f1);
            let high = blend_lane_ge_128(shr_u16_128(t1, f1), t0_rest, f1);
            (low, high)
        };

        _mm256_inserti128_si256(_mm256_castsi128_si256(low), high, 1)
    }
}

// ----- 16-bit shuffles -----

#[inline(always)]
unsafe fn rev16_pairs(v: __m256i) -> __m256i {
    // Swap adjacent u16 lanes: bytes 2,3,0,1 within each 4-byte group.
    let idx = unsafe {
        _mm256_setr_epi8(
            2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11,
            8, 9, 14, 15, 12, 13,
        )
    };
    unsafe { _mm256_shuffle_epi8(v, idx) }
}

#[inline(always)]
unsafe fn rev16_quads(v: __m256i) -> __m256i {
    let idx = unsafe {
        _mm256_setr_epi8(
            6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15,
            12, 13, 10, 11, 8, 9,
        )
    };
    unsafe { _mm256_shuffle_epi8(v, idx) }
}

#[inline(always)]
unsafe fn rev16_octs(v: __m256i) -> __m256i {
    let idx = unsafe {
        _mm256_setr_epi8(
            14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6,
            7, 4, 5, 2, 3, 0, 1,
        )
    };
    unsafe { _mm256_shuffle_epi8(v, idx) }
}

#[inline(always)]
unsafe fn rev16_all(v: __m256i) -> __m256i {
    unsafe { _mm256_permute2x128_si256(rev16_octs(v), rev16_octs(v), 0x01) }
}

#[inline(always)]
unsafe fn swap16_pairs(v: __m256i) -> __m256i {
    // Swap adjacent pairs of u16 lanes, i.e. adjacent u32 lanes.
    unsafe { _mm256_shuffle_epi32(v, 0b10_11_00_01) }
}

#[inline(always)]
unsafe fn swap16_quads(v: __m256i) -> __m256i {
    // Swap adjacent groups of 4 u16 lanes, i.e. adjacent u64 lanes.
    unsafe { _mm256_shuffle_epi32(v, 0b01_00_11_10) }
}

// ----- 32-bit shuffles -----

#[inline(always)]
unsafe fn rev32_pairs(v: __m256i) -> __m256i {
    unsafe { _mm256_shuffle_epi32(v, 0b10_11_00_01) }
}

#[inline(always)]
unsafe fn rev32_quads(v: __m256i) -> __m256i {
    unsafe { _mm256_shuffle_epi32(v, 0b00_01_10_11) }
}

#[inline(always)]
unsafe fn rev32_all(v: __m256i) -> __m256i {
    let idx = unsafe { _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0) };
    unsafe { _mm256_permutevar8x32_epi32(v, idx) }
}

#[inline(always)]
unsafe fn swap32_pairs(v: __m256i) -> __m256i {
    unsafe { _mm256_shuffle_epi32(v, 0b01_00_11_10) }
}

#[inline(always)]
unsafe fn swap32_quads(v: __m256i) -> __m256i {
    unsafe { _mm256_permute2x128_si256(v, v, 0x01) }
}

// ----- 64-bit shuffles -----

#[inline(always)]
unsafe fn rev64_pairs(v: __m256i) -> __m256i {
    unsafe { _mm256_permute4x64_epi64(v, 0b10_11_00_01) }
}

#[inline(always)]
unsafe fn rev64_all(v: __m256i) -> __m256i {
    unsafe { _mm256_permute4x64_epi64(v, 0b00_01_10_11) }
}

#[inline(always)]
unsafe fn swap64_pairs(v: __m256i) -> __m256i {
    unsafe { _mm256_permute2x128_si256(v, v, 0x01) }
}

#[inline(always)]
unsafe fn mask_to_epi16(mask: u64) -> __m256i {
    unsafe {
        let bits = _mm256_set1_epi16(mask as i16);
        let lane_bits = _mm256_setr_epi16(
            1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, -32768,
        );
        _mm256_cmpeq_epi16(_mm256_and_si256(bits, lane_bits), lane_bits)
    }
}

#[inline(always)]
unsafe fn mask_to_epi32(mask: u64) -> __m256i {
    unsafe {
        let bits = _mm256_set1_epi32(mask as i32);
        let lane_bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        _mm256_cmpeq_epi32(_mm256_and_si256(bits, lane_bits), lane_bits)
    }
}

#[inline(always)]
unsafe fn mask_to_epi64(mask: u64) -> __m256i {
    unsafe {
        let bits = _mm256_set1_epi64x(mask as i64);
        let lane_bits = _mm256_setr_epi64x(1, 2, 4, 8);
        _mm256_cmpeq_epi64(_mm256_and_si256(bits, lane_bits), lane_bits)
    }
}

#[inline(always)]
unsafe fn if_then_else_epi16(mask: u64, yes: __m256i, no: __m256i) -> __m256i {
    unsafe { _mm256_blendv_epi8(no, yes, mask_to_epi16(mask)) }
}

#[inline(always)]
unsafe fn if_then_else_epi32(mask: u64, yes: __m256i, no: __m256i) -> __m256i {
    unsafe { _mm256_blendv_epi8(no, yes, mask_to_epi32(mask)) }
}

#[inline(always)]
unsafe fn if_then_else_epi64(mask: u64, yes: __m256i, no: __m256i) -> __m256i {
    unsafe { _mm256_blendv_epi8(no, yes, mask_to_epi64(mask)) }
}

macro_rules! impl_avx2_int {
    (
        $name:ident, $lane:ty, $n:expr,
        $splat:expr, $eq:expr, $lt:expr, $min:expr, $max:expr,
        $compress:expr, $shr32:expr,
        $rev:expr, $rev2:expr, $rev4:expr, $rev8:expr,
        $swap_pairs:expr, $swap_quads:expr,
        $blend_odd:expr, $blend_pairs:expr, $blend_quads:expr,
        $if_then_else:expr
    ) => {
        impl Simd for $name {
            type Lane = $lane;
            const N: usize = $n;
            const ACCELERATED: bool = true;

            #[inline(always)]
            unsafe fn loadu(ptr: *const $lane) -> Self {
                Self(unsafe { load256(ptr as *const u8) })
            }
            #[inline(always)]
            unsafe fn storeu(self, ptr: *mut $lane) {
                unsafe { store256(ptr as *mut u8, self.0) }
            }
            #[inline(always)]
            fn splat(x: $lane) -> Self {
                unsafe { Self($splat(x)) }
            }
            #[inline(always)]
            fn lane(self, i: usize) -> $lane {
                let mut tmp = [0 as $lane; $n];
                unsafe { self.storeu(tmp.as_mut_ptr()) };
                tmp[i]
            }
            #[inline(always)]
            fn eq(self, other: Self) -> u64 {
                unsafe { $eq(self.0, other.0) }
            }
            #[inline(always)]
            fn lt(self, other: Self) -> u64 {
                unsafe { $lt(self.0, other.0) }
            }
            #[inline(always)]
            fn min(self, other: Self) -> Self {
                unsafe { Self($min(self.0, other.0)) }
            }
            #[inline(always)]
            fn max(self, other: Self) -> Self {
                unsafe { Self($max(self.0, other.0)) }
            }
            #[inline(always)]
            fn bitxor(self, other: Self) -> Self {
                unsafe { Self(_mm256_xor_si256(self.0, other.0)) }
            }
            #[inline(always)]
            fn bitor(self, other: Self) -> Self {
                unsafe { Self(_mm256_or_si256(self.0, other.0)) }
            }
            #[inline(always)]
            fn reverse(self) -> Self {
                unsafe { Self($rev(self.0)) }
            }
            #[inline(always)]
            fn reverse2(self) -> Self {
                unsafe { Self($rev2(self.0)) }
            }
            #[inline(always)]
            fn reverse4(self) -> Self {
                unsafe { Self($rev4(self.0)) }
            }
            #[inline(always)]
            fn reverse8(self) -> Self {
                unsafe { Self($rev8(self.0)) }
            }
            #[inline(always)]
            fn swap_adjacent_pairs(self) -> Self {
                unsafe { Self($swap_pairs(self.0)) }
            }
            #[inline(always)]
            fn swap_adjacent_quads(self) -> Self {
                unsafe { Self($swap_quads(self.0)) }
            }
            #[inline(always)]
            fn odd_even(odd: Self, even: Self) -> Self {
                unsafe { Self($blend_odd(even.0, odd.0)) }
            }
            #[inline(always)]
            fn odd_even_pairs(odd: Self, even: Self) -> Self {
                unsafe { Self($blend_pairs(even.0, odd.0)) }
            }
            #[inline(always)]
            fn odd_even_quads(odd: Self, even: Self) -> Self {
                unsafe { Self($blend_quads(even.0, odd.0)) }
            }
            #[inline(always)]
            fn if_then_else(mask: u64, yes: Self, no: Self) -> Self {
                unsafe { Self($if_then_else(mask, yes.0, no.0)) }
            }
            #[inline(always)]
            fn compress_not(self, mask: u64) -> Self {
                unsafe { Self($compress(self.0, mask)) }
            }
            #[inline(always)]
            fn shr32(self) -> Self {
                unsafe { Self($shr32(self.0)) }
            }
            #[inline(always)]
            fn is_nan(self) -> u64 {
                0
            }
            #[inline(always)]
            fn reverse_blocks(self) -> Self {
                unsafe { Self(_mm256_permute2x128_si256(self.0, self.0, 0x01)) }
            }
            #[inline(always)]
            fn swap_adjacent_blocks(self) -> Self {
                unsafe { Self(_mm256_permute2x128_si256(self.0, self.0, 0x01)) }
            }
            #[inline(always)]
            fn odd_even_blocks(odd: Self, even: Self) -> Self {
                // 128-bit blocks: low block from even, high block from odd.
                unsafe {
                    Self(_mm256_permute2x128_si256(even.0, odd.0, 0x20))
                }
            }
            #[inline(always)]
            fn compress_not_blocks(self, key_mask: u64) -> Self {
                // Two 128-bit keys. Swap them only when the first is on the
                // right of the pivot and the second is on the left.
                let k0_right = (key_mask >> 1) & 1 == 1;
                let k1_right = (key_mask >> 3) & 1 == 1;
                if k0_right && !k1_right {
                    unsafe { Self(_mm256_permute2x128_si256(self.0, self.0, 0x01)) }
                } else {
                    self
                }
            }
            #[inline(always)]
            fn concat_upper_lower(hi: Self, lo: Self) -> Self {
                unsafe { Self(_mm256_permute2x128_si256(lo.0, hi.0, 0x20)) }
            }
        }
    };
}

unsafe fn splat_u16(x: u16) -> __m256i {
    unsafe { _mm256_set1_epi16(x as i16) }
}
unsafe fn splat_i16(x: i16) -> __m256i {
    unsafe { _mm256_set1_epi16(x) }
}
unsafe fn splat_u32(x: u32) -> __m256i {
    unsafe { _mm256_set1_epi32(x as i32) }
}
unsafe fn splat_i32(x: i32) -> __m256i {
    unsafe { _mm256_set1_epi32(x) }
}
unsafe fn splat_u64(x: u64) -> __m256i {
    unsafe { _mm256_set1_epi64x(x as i64) }
}
unsafe fn splat_i64(x: i64) -> __m256i {
    unsafe { _mm256_set1_epi64x(x) }
}

unsafe fn eq16(a: __m256i, b: __m256i) -> u64 {
    mask_from_epi16(unsafe { _mm256_cmpeq_epi16(a, b) })
}
unsafe fn lt_i16(a: __m256i, b: __m256i) -> u64 {
    mask_from_epi16(unsafe { _mm256_cmpgt_epi16(b, a) })
}
unsafe fn lt_u16(a: __m256i, b: __m256i) -> u64 {
    unsafe {
        let bias = _mm256_set1_epi16(i16::MIN);
        mask_from_epi16(_mm256_cmpgt_epi16(
            _mm256_xor_si256(b, bias),
            _mm256_xor_si256(a, bias),
        ))
    }
}
unsafe fn eq32(a: __m256i, b: __m256i) -> u64 {
    mask_from_epi32(unsafe { _mm256_cmpeq_epi32(a, b) })
}
unsafe fn lt_i32(a: __m256i, b: __m256i) -> u64 {
    mask_from_epi32(unsafe { _mm256_cmpgt_epi32(b, a) })
}
unsafe fn lt_u32(a: __m256i, b: __m256i) -> u64 {
    unsafe {
        let bias = _mm256_set1_epi32(i32::MIN);
        mask_from_epi32(_mm256_cmpgt_epi32(
            _mm256_xor_si256(b, bias),
            _mm256_xor_si256(a, bias),
        ))
    }
}
unsafe fn eq64(a: __m256i, b: __m256i) -> u64 {
    mask_from_epi64(unsafe { _mm256_cmpeq_epi64(a, b) })
}
unsafe fn lt_i64(a: __m256i, b: __m256i) -> u64 {
    mask_from_epi64(unsafe { _mm256_cmpgt_epi64(b, a) })
}
unsafe fn lt_u64(a: __m256i, b: __m256i) -> u64 {
    unsafe {
        let bias = _mm256_set1_epi64x(i64::MIN);
        mask_from_epi64(_mm256_cmpgt_epi64(
            _mm256_xor_si256(b, bias),
            _mm256_xor_si256(a, bias),
        ))
    }
}

unsafe fn min_i16(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_min_epi16(a, b) }
}
unsafe fn max_i16(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_max_epi16(a, b) }
}
unsafe fn min_u16(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_min_epu16(a, b) }
}
unsafe fn max_u16(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_max_epu16(a, b) }
}
unsafe fn min_i32(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_min_epi32(a, b) }
}
unsafe fn max_i32(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_max_epi32(a, b) }
}
unsafe fn min_u32(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_min_epu32(a, b) }
}
unsafe fn max_u32(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_max_epu32(a, b) }
}
unsafe fn min_i64(a: __m256i, b: __m256i) -> __m256i {
    unsafe {
        let gt = _mm256_cmpgt_epi64(a, b);
        _mm256_blendv_epi8(a, b, gt)
    }
}
unsafe fn max_i64(a: __m256i, b: __m256i) -> __m256i {
    unsafe {
        let gt = _mm256_cmpgt_epi64(a, b);
        _mm256_blendv_epi8(b, a, gt)
    }
}
unsafe fn min_u64(a: __m256i, b: __m256i) -> __m256i {
    unsafe {
        let bias = _mm256_set1_epi64x(i64::MIN);
        let gt = _mm256_cmpgt_epi64(_mm256_xor_si256(a, bias), _mm256_xor_si256(b, bias));
        _mm256_blendv_epi8(a, b, gt)
    }
}
unsafe fn max_u64(a: __m256i, b: __m256i) -> __m256i {
    unsafe {
        let bias = _mm256_set1_epi64x(i64::MIN);
        let gt = _mm256_cmpgt_epi64(_mm256_xor_si256(a, bias), _mm256_xor_si256(b, bias));
        _mm256_blendv_epi8(b, a, gt)
    }
}
unsafe fn shr32_id(v: __m256i) -> __m256i {
    v
}
unsafe fn shr32_epi64(v: __m256i) -> __m256i {
    unsafe { _mm256_srli_epi64(v, 32) }
}

unsafe fn blend16_odd(even: __m256i, odd: __m256i) -> __m256i {
    unsafe { _mm256_blend_epi16(even, odd, 0b1010_1010) }
}
unsafe fn blend16_pairs(even: __m256i, odd: __m256i) -> __m256i {
    unsafe { _mm256_blend_epi16(even, odd, 0b1100_1100) }
}
unsafe fn blend16_quads(even: __m256i, odd: __m256i) -> __m256i {
    unsafe { _mm256_blend_epi16(even, odd, 0b1111_0000) }
}
unsafe fn blend32_odd(even: __m256i, odd: __m256i) -> __m256i {
    unsafe { _mm256_blend_epi32(even, odd, 0b1010_1010) }
}
unsafe fn blend32_pairs(even: __m256i, odd: __m256i) -> __m256i {
    unsafe { _mm256_blend_epi32(even, odd, 0b1100_1100) }
}
unsafe fn blend32_quads(even: __m256i, odd: __m256i) -> __m256i {
    unsafe { _mm256_blend_epi32(even, odd, 0b1111_0000) }
}
unsafe fn blend64_odd(even: __m256i, odd: __m256i) -> __m256i {
    unsafe { _mm256_blend_epi32(even, odd, 0b1100_1100) }
}
unsafe fn blend64_pairs(even: __m256i, odd: __m256i) -> __m256i {
    unsafe { _mm256_blend_epi32(even, odd, 0b1111_0000) }
}
unsafe fn blend64_quads(even: __m256i, odd: __m256i) -> __m256i {
    // Only four lanes, so a quad is the whole vector. ConcatUpperLower is not
    // used for 64-bit AVX2 networks with four lanes.
    unsafe { _mm256_blend_epi32(even, odd, 0b1111_0000) }
}

impl_avx2_int!(
    Avx2U16, u16, 16, splat_u16, eq16, lt_u16, min_u16, max_u16, compress_not_16, shr32_id,
    rev16_all, rev16_pairs, rev16_quads, rev16_octs, swap16_pairs, swap16_quads,
    blend16_odd, blend16_pairs, blend16_quads, if_then_else_epi16
);
impl_avx2_int!(
    Avx2I16, i16, 16, splat_i16, eq16, lt_i16, min_i16, max_i16, compress_not_16, shr32_id,
    rev16_all, rev16_pairs, rev16_quads, rev16_octs, swap16_pairs, swap16_quads,
    blend16_odd, blend16_pairs, blend16_quads, if_then_else_epi16
);
impl_avx2_int!(
    Avx2U32, u32, 8, splat_u32, eq32, lt_u32, min_u32, max_u32, compress_not_32, shr32_id,
    rev32_all, rev32_pairs, rev32_quads, rev32_all, swap32_pairs, swap32_quads,
    blend32_odd, blend32_pairs, blend32_quads, if_then_else_epi32
);
impl_avx2_int!(
    Avx2I32, i32, 8, splat_i32, eq32, lt_i32, min_i32, max_i32, compress_not_32, shr32_id,
    rev32_all, rev32_pairs, rev32_quads, rev32_all, swap32_pairs, swap32_quads,
    blend32_odd, blend32_pairs, blend32_quads, if_then_else_epi32
);
impl_avx2_int!(
    Avx2U64, u64, 4, splat_u64, eq64, lt_u64, min_u64, max_u64, compress_not_64, shr32_epi64,
    rev64_all, rev64_pairs, rev64_all, rev64_all, swap64_pairs, rev64_all,
    blend64_odd, blend64_pairs, blend64_quads, if_then_else_epi64
);
impl_avx2_int!(
    Avx2I64, i64, 4, splat_i64, eq64, lt_i64, min_i64, max_i64, compress_not_64, shr32_id,
    rev64_all, rev64_pairs, rev64_all, rev64_all, swap64_pairs, rev64_all,
    blend64_odd, blend64_pairs, blend64_quads, if_then_else_epi64
);

unsafe fn compress_not_f32(v: __m256, mask: u64) -> __m256 {
    unsafe { _mm256_castsi256_ps(compress_not_32(_mm256_castps_si256(v), mask)) }
}
unsafe fn compress_not_f64(v: __m256d, mask: u64) -> __m256d {
    unsafe { _mm256_castsi256_pd(compress_not_64(_mm256_castpd_si256(v), mask)) }
}

impl Simd for Avx2F32 {
    type Lane = f32;
    const N: usize = 8;
    const ACCELERATED: bool = true;
    #[inline(always)]
    unsafe fn loadu(ptr: *const f32) -> Self {
        unsafe { Self(_mm256_loadu_ps(ptr)) }
    }
    #[inline(always)]
    unsafe fn storeu(self, ptr: *mut f32) {
        unsafe { _mm256_storeu_ps(ptr, self.0) }
    }
    #[inline(always)]
    fn splat(x: f32) -> Self {
        unsafe { Self(_mm256_set1_ps(x)) }
    }
    #[inline(always)]
    fn lane(self, i: usize) -> f32 {
        let mut tmp = [0f32; 8];
        unsafe { self.storeu(tmp.as_mut_ptr()) };
        tmp[i]
    }
    #[inline(always)]
    fn eq(self, other: Self) -> u64 {
        unsafe { _mm256_movemask_ps(_mm256_cmp_ps(self.0, other.0, _CMP_EQ_OQ)) as u64 }
    }
    #[inline(always)]
    fn lt(self, other: Self) -> u64 {
        unsafe { _mm256_movemask_ps(_mm256_cmp_ps(self.0, other.0, _CMP_LT_OQ)) as u64 }
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        unsafe { Self(_mm256_min_ps(self.0, other.0)) }
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        unsafe { Self(_mm256_max_ps(self.0, other.0)) }
    }
    #[inline(always)]
    fn bitxor(self, other: Self) -> Self {
        unsafe { Self(_mm256_xor_ps(self.0, other.0)) }
    }
    #[inline(always)]
    fn bitor(self, other: Self) -> Self {
        unsafe { Self(_mm256_or_ps(self.0, other.0)) }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe { Self(_mm256_castsi256_ps(rev32_all(_mm256_castps_si256(self.0)))) }
    }
    #[inline(always)]
    fn reverse2(self) -> Self {
        unsafe { Self(_mm256_castsi256_ps(rev32_pairs(_mm256_castps_si256(self.0)))) }
    }
    #[inline(always)]
    fn reverse4(self) -> Self {
        unsafe { Self(_mm256_castsi256_ps(rev32_quads(_mm256_castps_si256(self.0)))) }
    }
    #[inline(always)]
    fn reverse8(self) -> Self {
        self.reverse()
    }
    #[inline(always)]
    fn swap_adjacent_pairs(self) -> Self {
        unsafe { Self(_mm256_castsi256_ps(swap32_pairs(_mm256_castps_si256(self.0)))) }
    }
    #[inline(always)]
    fn swap_adjacent_quads(self) -> Self {
        unsafe { Self(_mm256_castsi256_ps(swap32_quads(_mm256_castps_si256(self.0)))) }
    }
    #[inline(always)]
    fn odd_even(odd: Self, even: Self) -> Self {
        unsafe { Self(_mm256_blend_ps(even.0, odd.0, 0b1010_1010)) }
    }
    #[inline(always)]
    fn odd_even_pairs(odd: Self, even: Self) -> Self {
        unsafe { Self(_mm256_blend_ps(even.0, odd.0, 0b1100_1100)) }
    }
    #[inline(always)]
    fn odd_even_quads(odd: Self, even: Self) -> Self {
        unsafe { Self(_mm256_blend_ps(even.0, odd.0, 0b1111_0000)) }
    }
    #[inline(always)]
    fn if_then_else(mask: u64, yes: Self, no: Self) -> Self {
        unsafe {
            Self(_mm256_castsi256_ps(if_then_else_epi32(
                mask,
                _mm256_castps_si256(yes.0),
                _mm256_castps_si256(no.0),
            )))
        }
    }
    #[inline(always)]
    fn compress_not(self, mask: u64) -> Self {
        unsafe { Self(compress_not_f32(self.0, mask)) }
    }
    #[inline(always)]
    fn shr32(self) -> Self {
        self
    }
    #[inline(always)]
    fn is_nan(self) -> u64 {
        unsafe { _mm256_movemask_ps(_mm256_cmp_ps(self.0, self.0, _CMP_UNORD_Q)) as u64 }
    }
    #[inline(always)]
    fn reverse_blocks(self) -> Self {
        self.reverse()
    }
    #[inline(always)]
    fn swap_adjacent_blocks(self) -> Self {
        self
    }
    #[inline(always)]
    fn odd_even_blocks(odd: Self, even: Self) -> Self {
        Self::odd_even_pairs(odd, even)
    }
    #[inline(always)]
    fn compress_not_blocks(self, _: u64) -> Self {
        self
    }
    #[inline(always)]
    fn concat_upper_lower(hi: Self, lo: Self) -> Self {
        unsafe {
            Self(_mm256_castsi256_ps(_mm256_permute2x128_si256(
                _mm256_castps_si256(lo.0),
                _mm256_castps_si256(hi.0),
                0x20,
            )))
        }
    }
}

impl Simd for Avx2F64 {
    type Lane = f64;
    const N: usize = 4;
    const ACCELERATED: bool = true;
    #[inline(always)]
    unsafe fn loadu(ptr: *const f64) -> Self {
        unsafe { Self(_mm256_loadu_pd(ptr)) }
    }
    #[inline(always)]
    unsafe fn storeu(self, ptr: *mut f64) {
        unsafe { _mm256_storeu_pd(ptr, self.0) }
    }
    #[inline(always)]
    fn splat(x: f64) -> Self {
        unsafe { Self(_mm256_set1_pd(x)) }
    }
    #[inline(always)]
    fn lane(self, i: usize) -> f64 {
        let mut tmp = [0f64; 4];
        unsafe { self.storeu(tmp.as_mut_ptr()) };
        tmp[i]
    }
    #[inline(always)]
    fn eq(self, other: Self) -> u64 {
        unsafe { _mm256_movemask_pd(_mm256_cmp_pd(self.0, other.0, _CMP_EQ_OQ)) as u64 }
    }
    #[inline(always)]
    fn lt(self, other: Self) -> u64 {
        unsafe { _mm256_movemask_pd(_mm256_cmp_pd(self.0, other.0, _CMP_LT_OQ)) as u64 }
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        unsafe { Self(_mm256_min_pd(self.0, other.0)) }
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        unsafe { Self(_mm256_max_pd(self.0, other.0)) }
    }
    #[inline(always)]
    fn bitxor(self, other: Self) -> Self {
        unsafe { Self(_mm256_xor_pd(self.0, other.0)) }
    }
    #[inline(always)]
    fn bitor(self, other: Self) -> Self {
        unsafe { Self(_mm256_or_pd(self.0, other.0)) }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe { Self(_mm256_castsi256_pd(rev64_all(_mm256_castpd_si256(self.0)))) }
    }
    #[inline(always)]
    fn reverse2(self) -> Self {
        unsafe { Self(_mm256_castsi256_pd(rev64_pairs(_mm256_castpd_si256(self.0)))) }
    }
    #[inline(always)]
    fn reverse4(self) -> Self {
        self.reverse()
    }
    #[inline(always)]
    fn reverse8(self) -> Self {
        self.reverse()
    }
    #[inline(always)]
    fn swap_adjacent_pairs(self) -> Self {
        unsafe { Self(_mm256_castsi256_pd(swap64_pairs(_mm256_castpd_si256(self.0)))) }
    }
    #[inline(always)]
    fn swap_adjacent_quads(self) -> Self {
        self.reverse()
    }
    #[inline(always)]
    fn odd_even(odd: Self, even: Self) -> Self {
        unsafe { Self(_mm256_blend_pd(even.0, odd.0, 0b1010)) }
    }
    #[inline(always)]
    fn odd_even_pairs(odd: Self, even: Self) -> Self {
        unsafe { Self(_mm256_blend_pd(even.0, odd.0, 0b1100)) }
    }
    #[inline(always)]
    fn odd_even_quads(odd: Self, even: Self) -> Self {
        unsafe { Self(_mm256_blend_pd(even.0, odd.0, 0b1100)) }
    }
    #[inline(always)]
    fn if_then_else(mask: u64, yes: Self, no: Self) -> Self {
        unsafe {
            Self(_mm256_castsi256_pd(if_then_else_epi64(
                mask,
                _mm256_castpd_si256(yes.0),
                _mm256_castpd_si256(no.0),
            )))
        }
    }
    #[inline(always)]
    fn compress_not(self, mask: u64) -> Self {
        unsafe { Self(compress_not_f64(self.0, mask)) }
    }
    #[inline(always)]
    fn shr32(self) -> Self {
        self
    }
    #[inline(always)]
    fn is_nan(self) -> u64 {
        unsafe { _mm256_movemask_pd(_mm256_cmp_pd(self.0, self.0, _CMP_UNORD_Q)) as u64 }
    }
    #[inline(always)]
    fn reverse_blocks(self) -> Self {
        self.reverse()
    }
    #[inline(always)]
    fn swap_adjacent_blocks(self) -> Self {
        self
    }
    #[inline(always)]
    fn odd_even_blocks(odd: Self, even: Self) -> Self {
        Self::odd_even_pairs(odd, even)
    }
    #[inline(always)]
    fn compress_not_blocks(self, _: u64) -> Self {
        self
    }
    #[inline(always)]
    fn concat_upper_lower(hi: Self, lo: Self) -> Self {
        unsafe {
            Self(_mm256_castsi256_pd(_mm256_permute2x128_si256(
                _mm256_castpd_si256(lo.0),
                _mm256_castpd_si256(hi.0),
                0x20,
            )))
        }
    }
}

pub fn have_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lanes_u32(v: Avx2U32) -> [u32; 8] {
        let mut out = [0u32; 8];
        unsafe { v.storeu(out.as_mut_ptr()) };
        out
    }

    #[test]
    fn u32_shuffles_and_compress() {
        let v = unsafe { Avx2U32::loadu([0, 1, 2, 3, 4, 5, 6, 7].as_ptr()) };
        assert_eq!(lanes_u32(v.reverse()), [7, 6, 5, 4, 3, 2, 1, 0]);
        assert_eq!(lanes_u32(v.reverse2()), [1, 0, 3, 2, 5, 4, 7, 6]);
        assert_eq!(lanes_u32(v.reverse4()), [3, 2, 1, 0, 7, 6, 5, 4]);
        assert_eq!(lanes_u32(v.swap_adjacent_pairs()), [2, 3, 0, 1, 6, 7, 4, 5]);
        assert_eq!(lanes_u32(v.swap_adjacent_quads()), [4, 5, 6, 7, 0, 1, 2, 3]);

        let odd = unsafe { Avx2U32::loadu([10, 11, 12, 13, 14, 15, 16, 17].as_ptr()) };
        assert_eq!(
            lanes_u32(Avx2U32::odd_even(odd, v)),
            [0, 11, 2, 13, 4, 15, 6, 17]
        );

        // mask bit set means the lane goes to the back.
        let c = v.compress_not(0b1010_0101);
        assert_eq!(lanes_u32(c), [1, 3, 4, 6, 0, 2, 5, 7]);
    }

    #[test]
    fn u16_and_u64_compress() {
        let mut src = [0u16; 16];
        for i in 0..16 {
            src[i] = i as u16;
        }
        let v = unsafe { Avx2U16::loadu(src.as_ptr()) };
        let mask = 0b1010_0101_1100_0011u64;
        let mut expect = [0u16; 16];
        let mut w = 0;
        for i in 0..16 {
            if (mask >> i) & 1 == 0 {
                expect[w] = i as u16;
                w += 1;
            }
        }
        for i in 0..16 {
            if (mask >> i) & 1 == 1 {
                expect[w] = i as u16;
                w += 1;
            }
        }
        let mut got = [0u16; 16];
        unsafe { v.compress_not(mask).storeu(got.as_mut_ptr()) };
        assert_eq!(got, expect);

        let q = unsafe { Avx2U64::loadu([0, 1, 2, 3].as_ptr()) };
        let mut qgot = [0u64; 4];
        unsafe { q.compress_not(0b0101).storeu(qgot.as_mut_ptr()) };
        assert_eq!(qgot, [1, 3, 0, 2]);
        let mut qrev = [0u64; 4];
        unsafe { q.reverse().storeu(qrev.as_mut_ptr()) };
        assert_eq!(qrev, [3, 2, 1, 0]);

        for mask in 0..16u64 {
            let mut got = [0u64; 4];
            unsafe { q.compress_not(mask).storeu(got.as_mut_ptr()) };
            let mut expect = [0u64; 4];
            let mut w = 0;
            for i in 0..4 {
                if (mask >> i) & 1 == 0 {
                    expect[w] = i as u64;
                    w += 1;
                }
            }
            for i in 0..4 {
                if (mask >> i) & 1 == 1 {
                    expect[w] = i as u64;
                    w += 1;
                }
            }
            assert_eq!(got, expect, "u64 compress mask {mask:#x}");
        }
    }

    #[test]
    fn u16_compress_all_masks() {
        let mut src = [0u16; 16];
        for i in 0..16 {
            src[i] = i as u16;
        }
        let v = unsafe { Avx2U16::loadu(src.as_ptr()) };
        for mask in 0..=0xffffu64 {
            let mut expect = [0u16; 16];
            let mut w = 0;
            for i in 0..16 {
                if (mask >> i) & 1 == 0 {
                    expect[w] = i as u16;
                    w += 1;
                }
            }
            for i in 0..16 {
                if (mask >> i) & 1 == 1 {
                    expect[w] = i as u16;
                    w += 1;
                }
            }
            let mut got = [0u16; 16];
            unsafe { v.compress_not(mask).storeu(got.as_mut_ptr()) };
            assert_eq!(got, expect, "u16 compress mask {mask:#x}");
        }
    }

    #[test]
    fn if_then_else_u32() {
        let yes = unsafe { Avx2U32::loadu([10, 11, 12, 13, 14, 15, 16, 17].as_ptr()) };
        let no = unsafe { Avx2U32::loadu([0, 1, 2, 3, 4, 5, 6, 7].as_ptr()) };
        let mut got = [0u32; 8];
        unsafe { Avx2U32::if_then_else(0b1010_0101, yes, no).storeu(got.as_mut_ptr()) };
        assert_eq!(got, [10, 1, 12, 3, 4, 15, 6, 17]);
    }
}
