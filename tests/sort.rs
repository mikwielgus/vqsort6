use vqsort6::{partial_sort, select, sort, sort_descending, Key32Value32, Key64Value64};

fn check_sorted<T: Ord + std::fmt::Debug>(got: &[T], mut expect: Vec<T>) {
    expect.sort();
    assert_eq!(got, expect.as_slice());
}

#[test]
fn small_i32() {
    let mut keys = [5, 3, 8, 0, -100];
    sort(&mut keys);
    assert_eq!(keys, [-100, 0, 3, 5, 8]);
    sort_descending(&mut keys);
    assert_eq!(keys, [8, 5, 3, 0, -100]);
}

#[test]
fn empty_and_single() {
    let mut empty: [u32; 0] = [];
    sort(&mut empty);
    let mut one = [7u64];
    sort(&mut one);
    assert_eq!(one, [7]);
}

fn lcg(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    *state
}

#[test]
fn random_u32_various_sizes() {
    let mut rng = 1u64;
    for n in [0, 1, 2, 3, 7, 16, 17, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000, 4096] {
        let mut keys: Vec<u32> = (0..n).map(|_| lcg(&mut rng) as u32).collect();
        let expect = keys.clone();
        sort(&mut keys);
        check_sorted(&keys, expect);
    }
}

#[test]
fn random_i64_and_u16() {
    let mut rng = 99u64;
    for n in [50, 200, 800, 3000] {
        let mut a: Vec<i64> = (0..n).map(|_| lcg(&mut rng) as i64).collect();
        let ea = a.clone();
        sort(&mut a);
        check_sorted(&a, ea);

        let mut b: Vec<u16> = (0..n).map(|_| lcg(&mut rng) as u16).collect();
        let eb = b.clone();
        sort(&mut b);
        check_sorted(&b, eb);
    }
}

#[test]
fn already_sorted_and_reversed() {
    let mut a: Vec<i32> = (0..500).collect();
    sort(&mut a);
    assert_eq!(a, (0..500).collect::<Vec<_>>());

    let mut b: Vec<i32> = (0..500).rev().collect();
    sort(&mut b);
    assert_eq!(b, (0..500).collect::<Vec<_>>());
}

#[test]
fn all_equal_and_two_values() {
    let mut a = vec![7u32; 400];
    sort(&mut a);
    assert!(a.iter().all(|&x| x == 7));

    let mut b: Vec<u32> = (0..400).map(|i| if i % 2 == 0 { 1 } else { 9 }).collect();
    sort(&mut b);
    assert!(b[..200].iter().all(|&x| x == 1));
    assert!(b[200..].iter().all(|&x| x == 9));
}

#[test]
fn floats_with_nan_and_zeros() {
    let mut keys = [1.0f32, f32::NAN, -0.0, 0.0, -3.5, f32::INFINITY, f32::NEG_INFINITY, 2.0];
    sort(&mut keys);
    assert!(keys[0].is_infinite() && keys[0].is_sign_negative());
    assert_eq!(keys[1], -3.5);
    assert!(keys[2] == 0.0 && keys[3] == 0.0);
    assert_eq!(keys[4], 1.0);
    assert_eq!(keys[5], 2.0);
    assert!(keys[6].is_infinite() && keys[6].is_sign_positive());
    assert!(keys[7].is_nan());
}

#[test]
fn select_and_partial() {
    let mut keys: Vec<u32> = (0..300).rev().collect();
    select(&mut keys, 10);
    assert_eq!(keys[10], 10);
    assert!(keys[..10].iter().all(|&x| x <= 10));
    assert!(keys[11..].iter().all(|&x| x >= 10));

    let mut keys: Vec<i32> = (0..200).map(|i| 200 - i).collect();
    partial_sort(&mut keys, 15);
    assert_eq!(&keys[..15], &(1..=15).collect::<Vec<_>>());
}

#[test]
fn kv_and_u128() {
    let mut kv = [
        Key32Value32::new(5, 0),
        Key32Value32::new(3, 1),
        Key32Value32::new(8, 2),
        Key32Value32::new(0, 3),
    ];
    sort(&mut kv);
    assert_eq!(
        kv.iter().map(|x| x.key).collect::<Vec<_>>(),
        vec![0, 3, 5, 8]
    );

    let mut wide: Vec<u128> = (0..80).map(|i| ((80 - i) as u128) << 64 | i as u128).collect();
    sort(&mut wide);
    assert!(wide.windows(2).all(|w| w[0] <= w[1]));

    let mut kv64: Vec<Key64Value64> = (0..60)
        .map(|i| Key64Value64::new(60 - i, i))
        .collect();
    sort(&mut kv64);
    assert!(kv64.windows(2).all(|w| w[0].key <= w[1].key));
}

#[test]
fn descending_u64() {
    let mut keys: Vec<u64> = (0..250).collect();
    sort_descending(&mut keys);
    assert_eq!(keys, (0..250).rev().collect::<Vec<_>>());
}

#[test]
fn wider_keys_and_partial() {
    let mut rng = 7u64;
    let mut a: Vec<u128> = (0..300)
        .map(|_| {
            let hi = lcg(&mut rng) as u128;
            let lo = lcg(&mut rng) as u128;
            (hi << 64) | lo
        })
        .collect();
    let mut expect = a.clone();
    expect.sort();
    sort(&mut a);
    assert_eq!(a, expect);

    let mut b: Vec<i128> = (0..200).map(|i| (i as i128) - 100).rev().collect();
    sort(&mut b);
    assert_eq!(b, (-100..100).collect::<Vec<_>>());

    let mut c: Vec<u128> = (0..120).rev().collect();
    partial_sort(&mut c, 10);
    assert_eq!(&c[..10], &(0..10).collect::<Vec<_>>());

    let mut d: Vec<u64> = (0..180).rev().collect();
    select(&mut d, 40);
    assert_eq!(d[40], 40);
    assert!(d[..40].iter().all(|&x| x < 40));
    assert!(d[41..].iter().all(|&x| x > 40));
}

#[test]
fn u128_same_high_half_and_two_values() {
    let mut keys: Vec<u128> = (0..200).map(|i| i as u128).rev().collect();
    sort(&mut keys);
    assert_eq!(keys, (0..200).collect::<Vec<_>>());

    let mut two: Vec<u128> = (0..180).map(|i| if i % 3 == 0 { 1 } else { 9 }).collect();
    sort(&mut two);
    assert!(two.windows(2).all(|w| w[0] <= w[1]));
    assert_eq!(two.iter().filter(|&&x| x == 1).count(), 60);
}

#[test]
fn f64_random() {
    let mut rng = 3u64;
    let mut keys: Vec<f64> = (0..400)
        .map(|_| (lcg(&mut rng) % 10000) as f64 / 10.0 - 500.0)
        .collect();
    let mut expect = keys.clone();
    expect.sort_by(|a, b| a.partial_cmp(b).unwrap());
    sort(&mut keys);
    assert_eq!(keys, expect);
}
