//! Sorting and merging networks from Highway vqsort.
//!
//! Each row is a named vector so the compiler can keep the network in
//! registers, matching Highway's `Sort16` / `Merge16` signatures.

use crate::simd::Simd;
use crate::traits::SortTraits;

macro_rules! cas {
    ($st:expr, $a:expr, $b:expr) => {
        $st.sort2($a, $b)
    };
}

#[inline(always)]
pub fn sort2<T: SortTraits>(st: T, v0: &mut T::S, v1: &mut T::S) {
    st.sort2(v0, v1);
}

#[inline(always)]
pub fn sort4<T: SortTraits>(st: T, v0: &mut T::S, v1: &mut T::S, v2: &mut T::S, v3: &mut T::S) {
    cas!(st, v0, v2);
    cas!(st, v1, v3);
    cas!(st, v0, v1);
    cas!(st, v2, v3);
    cas!(st, v1, v2);
}

#[inline(always)]
pub fn sort8<T: SortTraits>(st: T, v0: &mut T::S, v1: &mut T::S, v2: &mut T::S, v3: &mut T::S, v4: &mut T::S, v5: &mut T::S, v6: &mut T::S, v7: &mut T::S) {
    cas!(st, v0, v2);
    cas!(st, v1, v3);
    cas!(st, v4, v6);
    cas!(st, v5, v7);

    cas!(st, v0, v4);
    cas!(st, v1, v5);
    cas!(st, v2, v6);
    cas!(st, v3, v7);

    cas!(st, v0, v1);
    cas!(st, v2, v3);
    cas!(st, v4, v5);
    cas!(st, v6, v7);

    cas!(st, v2, v4);
    cas!(st, v3, v5);

    cas!(st, v1, v4);
    cas!(st, v3, v6);

    cas!(st, v1, v2);
    cas!(st, v3, v4);
    cas!(st, v5, v6);
}

#[inline(always)]
pub fn sort16<T: SortTraits>(st: T, v0: &mut T::S, v1: &mut T::S, v2: &mut T::S, v3: &mut T::S, v4: &mut T::S, v5: &mut T::S, v6: &mut T::S, v7: &mut T::S, v8: &mut T::S, v9: &mut T::S, va: &mut T::S, vb: &mut T::S, vc: &mut T::S, vd: &mut T::S, ve: &mut T::S, vf: &mut T::S) {
    cas!(st, v0, v1);
    cas!(st, v2, v3);
    cas!(st, v4, v5);
    cas!(st, v6, v7);
    cas!(st, v8, v9);
    cas!(st, va, vb);
    cas!(st, vc, vd);
    cas!(st, ve, vf);
    cas!(st, v0, v2);
    cas!(st, v1, v3);
    cas!(st, v4, v6);
    cas!(st, v5, v7);
    cas!(st, v8, va);
    cas!(st, v9, vb);
    cas!(st, vc, ve);
    cas!(st, vd, vf);
    cas!(st, v0, v4);
    cas!(st, v1, v5);
    cas!(st, v2, v6);
    cas!(st, v3, v7);
    cas!(st, v8, vc);
    cas!(st, v9, vd);
    cas!(st, va, ve);
    cas!(st, vb, vf);
    cas!(st, v0, v8);
    cas!(st, v1, v9);
    cas!(st, v2, va);
    cas!(st, v3, vb);
    cas!(st, v4, vc);
    cas!(st, v5, vd);
    cas!(st, v6, ve);
    cas!(st, v7, vf);
    cas!(st, v5, va);
    cas!(st, v6, v9);
    cas!(st, v3, vc);
    cas!(st, v7, vb);
    cas!(st, vd, ve);
    cas!(st, v4, v8);
    cas!(st, v1, v2);
    cas!(st, v1, v4);
    cas!(st, v7, vd);
    cas!(st, v2, v8);
    cas!(st, vb, ve);
    cas!(st, v2, v4);
    cas!(st, v5, v6);
    cas!(st, v9, va);
    cas!(st, vb, vd);
    cas!(st, v3, v8);
    cas!(st, v7, vc);
    cas!(st, v3, v5);
    cas!(st, v6, v8);
    cas!(st, v7, v9);
    cas!(st, va, vc);
    cas!(st, v3, v4);
    cas!(st, v5, v6);
    cas!(st, v7, v8);
    cas!(st, v9, va);
    cas!(st, vb, vc);
    cas!(st, v6, v7);
    cas!(st, v8, v9);
}

#[inline(always)]
pub fn merge8x2<T: SortTraits>(st: T, v0: &mut T::S, v1: &mut T::S, v2: &mut T::S, v3: &mut T::S, v4: &mut T::S, v5: &mut T::S, v6: &mut T::S, v7: &mut T::S) {
    if T::S::N / T::LANES_PER_KEY < 2 {
        return;
    }
    *v7 = st.reverse_keys2(*v7);
    *v6 = st.reverse_keys2(*v6);
    *v5 = st.reverse_keys2(*v5);
    *v4 = st.reverse_keys2(*v4);
    cas!(st, v0, v7);
    cas!(st, v1, v6);
    cas!(st, v2, v5);
    cas!(st, v3, v4);

    *v3 = st.reverse_keys2(*v3);
    *v2 = st.reverse_keys2(*v2);
    *v7 = st.reverse_keys2(*v7);
    *v6 = st.reverse_keys2(*v6);
    cas!(st, v0, v3);
    cas!(st, v1, v2);
    cas!(st, v4, v7);
    cas!(st, v5, v6);

    *v1 = st.reverse_keys2(*v1);
    *v3 = st.reverse_keys2(*v3);
    *v5 = st.reverse_keys2(*v5);
    *v7 = st.reverse_keys2(*v7);
    cas!(st, v0, v1);
    cas!(st, v2, v3);
    cas!(st, v4, v5);
    cas!(st, v6, v7);

    *v0 = st.sort_pairs_distance1(*v0);
    *v1 = st.sort_pairs_distance1(*v1);
    *v2 = st.sort_pairs_distance1(*v2);
    *v3 = st.sort_pairs_distance1(*v3);
    *v4 = st.sort_pairs_distance1(*v4);
    *v5 = st.sort_pairs_distance1(*v5);
    *v6 = st.sort_pairs_distance1(*v6);
    *v7 = st.sort_pairs_distance1(*v7);
}

#[inline(always)]
pub fn merge8x4<T: SortTraits>(st: T, v0: &mut T::S, v1: &mut T::S, v2: &mut T::S, v3: &mut T::S, v4: &mut T::S, v5: &mut T::S, v6: &mut T::S, v7: &mut T::S) {
    if T::S::N / T::LANES_PER_KEY < 4 {
        return;
    }
    *v7 = st.reverse_keys4(*v7);
    *v6 = st.reverse_keys4(*v6);
    *v5 = st.reverse_keys4(*v5);
    *v4 = st.reverse_keys4(*v4);
    cas!(st, v0, v7);
    cas!(st, v1, v6);
    cas!(st, v2, v5);
    cas!(st, v3, v4);

    *v3 = st.reverse_keys4(*v3);
    *v2 = st.reverse_keys4(*v2);
    *v7 = st.reverse_keys4(*v7);
    *v6 = st.reverse_keys4(*v6);
    cas!(st, v0, v3);
    cas!(st, v1, v2);
    cas!(st, v4, v7);
    cas!(st, v5, v6);

    *v1 = st.reverse_keys4(*v1);
    *v3 = st.reverse_keys4(*v3);
    *v5 = st.reverse_keys4(*v5);
    *v7 = st.reverse_keys4(*v7);
    cas!(st, v0, v1);
    cas!(st, v2, v3);
    cas!(st, v4, v5);
    cas!(st, v6, v7);

    *v0 = st.sort_pairs_reverse4(*v0);
    *v1 = st.sort_pairs_reverse4(*v1);
    *v2 = st.sort_pairs_reverse4(*v2);
    *v3 = st.sort_pairs_reverse4(*v3);
    *v4 = st.sort_pairs_reverse4(*v4);
    *v5 = st.sort_pairs_reverse4(*v5);
    *v6 = st.sort_pairs_reverse4(*v6);
    *v7 = st.sort_pairs_reverse4(*v7);

    *v0 = st.sort_pairs_distance1(*v0);
    *v1 = st.sort_pairs_distance1(*v1);
    *v2 = st.sort_pairs_distance1(*v2);
    *v3 = st.sort_pairs_distance1(*v3);
    *v4 = st.sort_pairs_distance1(*v4);
    *v5 = st.sort_pairs_distance1(*v5);
    *v6 = st.sort_pairs_distance1(*v6);
    *v7 = st.sort_pairs_distance1(*v7);
}

#[inline(always)]
fn merge16_named<T: SortTraits>(st: T, v0: &mut T::S, v1: &mut T::S, v2: &mut T::S, v3: &mut T::S, v4: &mut T::S, v5: &mut T::S, v6: &mut T::S, v7: &mut T::S, v8: &mut T::S, v9: &mut T::S, va: &mut T::S, vb: &mut T::S, vc: &mut T::S, vd: &mut T::S, ve: &mut T::S, vf: &mut T::S, rev: fn(T, T::S) -> T::S) {
    *v8 = rev(st, *v8);
    *v9 = rev(st, *v9);
    *va = rev(st, *va);
    *vb = rev(st, *vb);
    *vc = rev(st, *vc);
    *vd = rev(st, *vd);
    *ve = rev(st, *ve);
    *vf = rev(st, *vf);
    cas!(st, v0, vf);
    cas!(st, v1, ve);
    cas!(st, v2, vd);
    cas!(st, v3, vc);
    cas!(st, v4, vb);
    cas!(st, v5, va);
    cas!(st, v6, v9);
    cas!(st, v7, v8);

    *v4 = rev(st, *v4);
    *v5 = rev(st, *v5);
    *v6 = rev(st, *v6);
    *v7 = rev(st, *v7);
    *vc = rev(st, *vc);
    *vd = rev(st, *vd);
    *ve = rev(st, *ve);
    *vf = rev(st, *vf);
    cas!(st, v0, v7);
    cas!(st, v1, v6);
    cas!(st, v2, v5);
    cas!(st, v3, v4);
    cas!(st, v8, vf);
    cas!(st, v9, ve);
    cas!(st, va, vd);
    cas!(st, vb, vc);

    *v2 = rev(st, *v2);
    *v3 = rev(st, *v3);
    *v6 = rev(st, *v6);
    *v7 = rev(st, *v7);
    *va = rev(st, *va);
    *vb = rev(st, *vb);
    *ve = rev(st, *ve);
    *vf = rev(st, *vf);
    cas!(st, v0, v3);
    cas!(st, v1, v2);
    cas!(st, v4, v7);
    cas!(st, v5, v6);
    cas!(st, v8, vb);
    cas!(st, v9, va);
    cas!(st, vc, vf);
    cas!(st, vd, ve);

    *v1 = rev(st, *v1);
    *v3 = rev(st, *v3);
    *v5 = rev(st, *v5);
    *v7 = rev(st, *v7);
    *v9 = rev(st, *v9);
    *vb = rev(st, *vb);
    *vd = rev(st, *vd);
    *vf = rev(st, *vf);
    cas!(st, v0, v1);
    cas!(st, v2, v3);
    cas!(st, v4, v5);
    cas!(st, v6, v7);
    cas!(st, v8, v9);
    cas!(st, va, vb);
    cas!(st, vc, vd);
    cas!(st, ve, vf);
}

macro_rules! rows16 {
    ($st:expr, $f:expr, $v0:expr, $v1:expr, $v2:expr, $v3:expr, $v4:expr, $v5:expr, $v6:expr, $v7:expr, $v8:expr, $v9:expr, $va:expr, $vb:expr, $vc:expr, $vd:expr, $ve:expr, $vf:expr) => {{
        *$v0 = $f($st, *$v0);
        *$v1 = $f($st, *$v1);
        *$v2 = $f($st, *$v2);
        *$v3 = $f($st, *$v3);
        *$v4 = $f($st, *$v4);
        *$v5 = $f($st, *$v5);
        *$v6 = $f($st, *$v6);
        *$v7 = $f($st, *$v7);
        *$v8 = $f($st, *$v8);
        *$v9 = $f($st, *$v9);
        *$va = $f($st, *$va);
        *$vb = $f($st, *$vb);
        *$vc = $f($st, *$vc);
        *$vd = $f($st, *$vd);
        *$ve = $f($st, *$ve);
        *$vf = $f($st, *$vf);
    }};
}

macro_rules! merge16_fn {
    ($name:ident, $min:expr, $rev:expr, $($pair:expr),+) => {
        #[inline(always)]
        pub fn $name<T: SortTraits>(
            st: T,
            v0: &mut T::S, v1: &mut T::S, v2: &mut T::S, v3: &mut T::S,
            v4: &mut T::S, v5: &mut T::S, v6: &mut T::S, v7: &mut T::S,
            v8: &mut T::S, v9: &mut T::S, va: &mut T::S, vb: &mut T::S,
            vc: &mut T::S, vd: &mut T::S, ve: &mut T::S, vf: &mut T::S,
        ) {
            if T::S::N / T::LANES_PER_KEY < $min {
                return;
            }
            merge16_named(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc, vd, ve, vf, $rev);
            $(rows16!(st, $pair, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc, vd, ve, vf);)+
        }
    };
}

merge16_fn!(merge16x2, 2, T::reverse_keys2, T::sort_pairs_distance1);
merge16_fn!(merge16x4, 4, T::reverse_keys4, T::sort_pairs_reverse4, T::sort_pairs_distance1);
merge16_fn!(
    merge16x8,
    8,
    T::reverse_keys8,
    T::sort_pairs_reverse8,
    T::sort_pairs_distance2,
    T::sort_pairs_distance1
);
merge16_fn!(
    merge16x16,
    16,
    T::reverse_keys,
    T::sort_pairs_reverse16,
    T::sort_pairs_distance4,
    T::sort_pairs_distance2,
    T::sort_pairs_distance1
);

#[inline(always)]
pub fn sort_and_merge8<T: SortTraits>(
    st: T,
    v0: &mut T::S, v1: &mut T::S, v2: &mut T::S, v3: &mut T::S,
    v4: &mut T::S, v5: &mut T::S, v6: &mut T::S, v7: &mut T::S,
) {
    sort8(st, v0, v1, v2, v3, v4, v5, v6, v7);
    merge8x2(st, v0, v1, v2, v3, v4, v5, v6, v7);
    merge8x4(st, v0, v1, v2, v3, v4, v5, v6, v7);
}

#[inline(always)]
pub fn sort_and_merge16<T: SortTraits>(
    st: T,
    v0: &mut T::S, v1: &mut T::S, v2: &mut T::S, v3: &mut T::S,
    v4: &mut T::S, v5: &mut T::S, v6: &mut T::S, v7: &mut T::S,
    v8: &mut T::S, v9: &mut T::S, va: &mut T::S, vb: &mut T::S,
    vc: &mut T::S, vd: &mut T::S, ve: &mut T::S, vf: &mut T::S,
) {
    sort16(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc, vd, ve, vf);
    merge16x2(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc, vd, ve, vf);
    merge16x4(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc, vd, ve, vf);
    merge16x8(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc, vd, ve, vf);
    merge16x16(st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc, vd, ve, vf);
}

#[inline(always)]
pub fn median_of_3<T: SortTraits>(st: T, mut v0: T::S, mut v1: T::S, mut v2: T::S) -> T::S {
    st.sort2(&mut v0, &mut v2);
    v1 = st.last(v0, v1);
    st.first(v1, v2)
}
