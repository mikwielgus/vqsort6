//! Scalar lane operations used by SIMD backends and key traits.

pub trait Lane: Copy + Default + 'static {
    const IS_FLOAT: bool = false;
    const UNSIGNED: bool = false;

    fn zero() -> Self;
    fn to_bits_eq(self, other: Self) -> bool;
    fn bitxor(self, other: Self) -> Self;
    fn bitor(self, other: Self) -> Self;
}

macro_rules! impl_int_lane {
    ($($t:ty),*) => {$(
        impl Lane for $t {
            const UNSIGNED: bool = <$t>::MIN == 0;
            #[inline(always)]
            fn zero() -> Self { 0 }
            #[inline(always)]
            fn to_bits_eq(self, other: Self) -> bool { self == other }
            #[inline(always)]
            fn bitxor(self, other: Self) -> Self { self ^ other }
            #[inline(always)]
            fn bitor(self, other: Self) -> Self { self | other }
        }
    )*};
}

impl_int_lane!(u16, i16, u32, i32, u64, i64);

impl Lane for f32 {
    const IS_FLOAT: bool = true;
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn to_bits_eq(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
    #[inline(always)]
    fn bitxor(self, other: Self) -> Self {
        Self::from_bits(self.to_bits() ^ other.to_bits())
    }
    #[inline(always)]
    fn bitor(self, other: Self) -> Self {
        Self::from_bits(self.to_bits() | other.to_bits())
    }
}

impl Lane for f64 {
    const IS_FLOAT: bool = true;
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn to_bits_eq(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
    #[inline(always)]
    fn bitxor(self, other: Self) -> Self {
        Self::from_bits(self.to_bits() ^ other.to_bits())
    }
    #[inline(always)]
    fn bitor(self, other: Self) -> Self {
        Self::from_bits(self.to_bits() | other.to_bits())
    }
}

/// Next distinct larger IEEE value. Matches Highway `LargerSortValue`.
#[inline]
pub fn larger_ieee_f32(x: f32) -> f32 {
    f32::from_bits(larger_ieee_bits(
        x.to_bits() as u64,
        32,
        f32::INFINITY.to_bits() as u64,
        f32::MAX.to_bits() as u64,
    ) as u32)
}

#[inline]
pub fn smaller_ieee_f32(x: f32) -> f32 {
    f32::from_bits(smaller_ieee_bits(
        x.to_bits() as u64,
        32,
        f32::INFINITY.to_bits() as u64,
        f32::MAX.to_bits() as u64,
        x > 0.0,
    ) as u32)
}

#[inline]
pub fn larger_ieee_f64(x: f64) -> f64 {
    f64::from_bits(larger_ieee_bits(
        x.to_bits(),
        64,
        f64::INFINITY.to_bits(),
        f64::MAX.to_bits(),
    ))
}

#[inline]
pub fn smaller_ieee_f64(x: f64) -> f64 {
    f64::from_bits(smaller_ieee_bits(
        x.to_bits(),
        64,
        f64::INFINITY.to_bits(),
        f64::MAX.to_bits(),
        x > 0.0,
    ))
}

fn width_mask(width: u32) -> u64 {
    if width == 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

fn is_finite_bits(bits: u64, width: u32) -> bool {
    if width == 32 {
        f32::from_bits(bits as u32).is_finite()
    } else {
        f64::from_bits(bits).is_finite()
    }
}

fn larger_ieee_bits(bits: u64, width: u32, inf: u64, max: u64) -> u64 {
    let mask = width_mask(width);
    let sign = 1u64 << (width - 1);
    let bits = bits & mask;
    // Highway: integer Le against the sign bit, so -0 counts as non-negative.
    let was_pos = bits <= sign;
    let abs = bits & !sign;
    let add = if was_pos { 1 } else { mask };
    let sum = abs.wrapping_add(add) & mask;
    let mut out = sum;
    if !is_finite_bits(sum, width) {
        out = if was_pos { inf } else { max };
    }
    if was_pos {
        out
    } else {
        (out ^ sign) & mask
    }
}

fn smaller_ieee_bits(bits: u64, width: u32, inf: u64, max: u64, was_pos: bool) -> u64 {
    let mask = width_mask(width);
    let sign = 1u64 << (width - 1);
    let bits = bits & mask;
    let abs = bits & !sign;
    let add = if was_pos { mask } else { 1 };
    let sum = abs.wrapping_add(add) & mask;
    let mut out = sum;
    if !is_finite_bits(sum, width) {
        out = if was_pos { max } else { inf };
    }
    if was_pos {
        out
    } else {
        (out ^ sign) & mask
    }
}
