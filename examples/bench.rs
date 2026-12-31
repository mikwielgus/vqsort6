use std::hint::black_box;
use std::time::Instant;

fn lcg(state: &mut u64) -> u32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*state >> 32) as u32
}

fn median(mut xs: Vec<u128>) -> u128 {
    xs.sort_unstable();
    xs[xs.len() / 2]
}

fn main() {
    let n = 1_000_000usize;
    let mut rng = 1u64;
    let base: Vec<u32> = (0..n).map(|_| lcg(&mut rng)).collect();

    let mut vq = Vec::new();
    let mut stds = Vec::new();
    for _ in 0..7 {
        let mut a = base.clone();
        let t = Instant::now();
        vqsort6::sort(black_box(&mut a));
        vq.push(t.elapsed().as_nanos());
        black_box(&a);

        let mut b = base.clone();
        let t = Instant::now();
        b.sort_unstable();
        stds.push(t.elapsed().as_nanos());
        black_box(&b);
        assert_eq!(a, b);
    }

    let vq_ns = median(vq);
    let std_ns = median(stds);
    println!("n={n} u32");
    println!("vqsort:        {:>8.2} ms", vq_ns as f64 / 1e6);
    println!("sort_unstable: {:>8.2} ms", std_ns as f64 / 1e6);
    println!("speedup:       {:>8.2}x", std_ns as f64 / vq_ns as f64);
}
