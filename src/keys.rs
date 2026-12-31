//! Key types supported by vqsort.

/// 32-bit key plus 32-bit payload. Sorted by `key` only.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Key32Value32 {
    pub value: u32,
    pub key: u32,
}

/// 64-bit key plus 64-bit payload. Sorted by `key` only.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Key64Value64 {
    pub value: u64,
    pub key: u64,
}

impl Key32Value32 {
    #[inline]
    pub const fn new(key: u32, value: u32) -> Self {
        Self { value, key }
    }

    #[inline]
    pub(crate) const fn packed(self) -> u64 {
        ((self.key as u64) << 32) | (self.value as u64)
    }

    #[inline]
    pub(crate) const fn from_packed(bits: u64) -> Self {
        Self {
            value: bits as u32,
            key: (bits >> 32) as u32,
        }
    }
}

impl Key64Value64 {
    #[inline]
    pub const fn new(key: u64, value: u64) -> Self {
        Self { value, key }
    }
}
