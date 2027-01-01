use std::hint::black_box;
use std::time::Instant;

unsafe extern "C" {
    fn hwy_vqsort_u32(keys: *mut u32, n: usize);
    fn hwy_vqsort_u64(keys: *mut u64, n: usize);
    fn hwy_vqsort_i32(keys: *mut i32, n: usize);
}

fn lcg(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    *state
}

fn median(mut xs: Vec<u64>) -> u64 {
    xs.sort_unstable();
    xs[xs.len() / 2]
}

fn repeats_for(n: usize) -> usize {
    if n <= 256 {
        8_000
    } else if n <= 4096 {
        800
    } else if n <= 65_536 {
        40
    } else {
        8
    }
}

fn measure<T: Copy>(base: &[T], reps: usize, mut sort: impl FnMut(&mut [T])) -> u64 {
    let mut buf = base.to_vec();
    for _ in 0..reps.min(8).max(2) {
        buf.copy_from_slice(base);
        sort(black_box(&mut buf));
        black_box(&buf);
    }
    let mut samples = Vec::with_capacity(9);
    for _ in 0..9 {
        let mut total = 0u64;
        for _ in 0..reps {
            buf.copy_from_slice(base);
            let start = Instant::now();
            sort(black_box(&mut buf));
            total += start.elapsed().as_nanos() as u64;
            black_box(&buf);
        }
        samples.push(total / reps as u64);
    }
    median(samples)
}

fn verify<T: Copy + PartialEq + std::fmt::Debug>(
    label: &str,
    base: &[T],
    expect: &[T],
    mut sort: impl FnMut(&mut [T]),
) {
    let mut buf = base.to_vec();
    sort(&mut buf);
    assert_eq!(buf, expect, "{label}");
}

fn print_row(ty: &str, n: usize, port: u64, hwy: u64, turbo: u64, stds: u64) {
    let mb = |ns: u64, bytes: usize| (bytes as f64) / (ns as f64 / 1e9) / 1e6;
    let bytes = n * if ty == "u64" { 8 } else { 4 };
    println!(
        "{ty:>3} {n:>8}  port {:>8.3} ms  hwy {:>8.3} ms  turbo {:>8.3} ms  std {:>8.3} ms   MB/s port {:>7.0} hwy {:>7.0} turbo {:>7.0} std {:>7.0}",
        port as f64 / 1e6,
        hwy as f64 / 1e6,
        turbo as f64 / 1e6,
        stds as f64 / 1e6,
        mb(port, bytes),
        mb(hwy, bytes),
        mb(turbo, bytes),
        mb(stds, bytes),
    );
}

fn bench_u32(n: usize) {
    let mut rng = 0x1234_5678_9abc_def0u64 ^ n as u64;
    let base: Vec<u32> = (0..n).map(|_| lcg(&mut rng) as u32).collect();
    let mut expect = base.clone();
    expect.sort_unstable();
    let reps = repeats_for(n);

    let port = measure(&base, reps, |xs| vqsort6::sort(xs));
    verify("port u32", &base, &expect, |xs| vqsort6::sort(xs));

    let hwy = measure(&base, reps, |xs| unsafe {
        hwy_vqsort_u32(xs.as_mut_ptr(), xs.len())
    });
    verify("highway u32", &base, &expect, |xs| unsafe {
        hwy_vqsort_u32(xs.as_mut_ptr(), xs.len())
    });

    let turbo = measure(&base, reps, |xs| turbosort::sort(xs));
    verify("turbosort u32", &base, &expect, |xs| turbosort::sort(xs));

    let stds = measure(&base, reps, |xs| xs.sort_unstable());
    print_row("u32", n, port, hwy, turbo, stds);
}

fn bench_u64(n: usize) {
    let mut rng = 0x0f0e_0d0c_0b0a_0908u64 ^ n as u64;
    let base: Vec<u64> = (0..n).map(|_| lcg(&mut rng)).collect();
    let mut expect = base.clone();
    expect.sort_unstable();
    let reps = repeats_for(n);

    let port = measure(&base, reps, |xs| vqsort6::sort(xs));
    verify("port u64", &base, &expect, |xs| vqsort6::sort(xs));

    let hwy = measure(&base, reps, |xs| unsafe {
        hwy_vqsort_u64(xs.as_mut_ptr(), xs.len())
    });
    verify("highway u64", &base, &expect, |xs| unsafe {
        hwy_vqsort_u64(xs.as_mut_ptr(), xs.len())
    });

    let turbo = measure(&base, reps, |xs| turbosort::sort(xs));
    verify("turbosort u64", &base, &expect, |xs| turbosort::sort(xs));

    let stds = measure(&base, reps, |xs| xs.sort_unstable());
    print_row("u64", n, port, hwy, turbo, stds);
}

fn bench_i32(n: usize) {
    let mut rng = 0x1111_2222_3333_4444u64 ^ n as u64;
    let base: Vec<i32> = (0..n).map(|_| lcg(&mut rng) as i32).collect();
    let mut expect = base.clone();
    expect.sort_unstable();
    let reps = repeats_for(n);

    let port = measure(&base, reps, |xs| vqsort6::sort(xs));
    verify("port i32", &base, &expect, |xs| vqsort6::sort(xs));

    let hwy = measure(&base, reps, |xs| unsafe {
        hwy_vqsort_i32(xs.as_mut_ptr(), xs.len())
    });
    verify("highway i32", &base, &expect, |xs| unsafe {
        hwy_vqsort_i32(xs.as_mut_ptr(), xs.len())
    });

    let turbo = measure(&base, reps, |xs| turbosort::sort(xs));
    verify("turbosort i32", &base, &expect, |xs| turbosort::sort(xs));

    let stds = measure(&base, reps, |xs| xs.sort_unstable());
    print_row("i32", n, port, hwy, turbo, stds);
}

#[derive(Clone, Copy)]
enum Pattern {
    Sorted,
    Reverse,
    MostlySorted,
    FewUnique,
    AllEqual,
    Sawtooth,
    OrganPipe,
}

impl Pattern {
    fn name(self) -> &'static str {
        match self {
            Pattern::Sorted => "sorted",
            Pattern::Reverse => "reverse",
            Pattern::MostlySorted => "mostly_sorted",
            Pattern::FewUnique => "few_unique",
            Pattern::AllEqual => "all_equal",
            Pattern::Sawtooth => "sawtooth",
            Pattern::OrganPipe => "organ_pipe",
        }
    }
}

fn fill_u32(n: usize, pattern: Pattern, seed: u64) -> Vec<u32> {
    let mut rng = seed ^ n as u64;
    match pattern {
        Pattern::Sorted => (0..n as u32).collect(),
        Pattern::Reverse => (0..n as u32).rev().collect(),
        Pattern::MostlySorted => {
            let mut keys: Vec<u32> = (0..n as u32).collect();
            let swaps = (n / 100).max(1);
            for _ in 0..swaps {
                let i = (lcg(&mut rng) as usize) % n;
                let j = (lcg(&mut rng) as usize) % n;
                keys.swap(i, j);
            }
            keys
        }
        Pattern::FewUnique => (0..n).map(|_| (lcg(&mut rng) as u32) & 255).collect(),
        Pattern::AllEqual => vec![7; n],
        Pattern::Sawtooth => (0..n).map(|i| (i % 256) as u32).collect(),
        Pattern::OrganPipe => {
            let mid = n / 2;
            (0..n)
                .map(|i| {
                    if i < mid {
                        i as u32
                    } else {
                        (n - 1 - i) as u32
                    }
                })
                .collect()
        }
    }
}

fn fill_u64(n: usize, pattern: Pattern, seed: u64) -> Vec<u64> {
    fill_u32(n, pattern, seed)
        .into_iter()
        .map(|x| x as u64)
        .collect()
}

fn bench_u32_pattern(n: usize, pattern: Pattern) {
    let base = fill_u32(n, pattern, 0x1234_5678_9abc_def0);
    let mut expect = base.clone();
    expect.sort_unstable();
    let reps = repeats_for(n);

    let port = measure(&base, reps, |xs| vqsort6::sort(xs));
    verify("port u32", &base, &expect, |xs| vqsort6::sort(xs));

    let hwy = measure(&base, reps, |xs| unsafe {
        hwy_vqsort_u32(xs.as_mut_ptr(), xs.len())
    });
    verify("highway u32", &base, &expect, |xs| unsafe {
        hwy_vqsort_u32(xs.as_mut_ptr(), xs.len())
    });

    let turbo = measure(&base, reps, |xs| turbosort::sort(xs));
    verify("turbosort u32", &base, &expect, |xs| turbosort::sort(xs));

    let stds = measure(&base, reps, |xs| xs.sort_unstable());
    print!("{:>13} ", pattern.name());
    print_row("u32", n, port, hwy, turbo, stds);
}

fn bench_u64_pattern(n: usize, pattern: Pattern) {
    let base = fill_u64(n, pattern, 0x0f0e_0d0c_0b0a_0908);
    let mut expect = base.clone();
    expect.sort_unstable();
    let reps = repeats_for(n);

    let port = measure(&base, reps, |xs| vqsort6::sort(xs));
    verify("port u64", &base, &expect, |xs| vqsort6::sort(xs));

    let hwy = measure(&base, reps, |xs| unsafe {
        hwy_vqsort_u64(xs.as_mut_ptr(), xs.len())
    });
    verify("highway u64", &base, &expect, |xs| unsafe {
        hwy_vqsort_u64(xs.as_mut_ptr(), xs.len())
    });

    let turbo = measure(&base, reps, |xs| turbosort::sort(xs));
    verify("turbosort u64", &base, &expect, |xs| turbosort::sort(xs));

    let stds = measure(&base, reps, |xs| xs.sort_unstable());
    print!("{:>13} ", pattern.name());
    print_row("u64", n, port, hwy, turbo, stds);
}

fn run_patterns() {
    println!("pattern inputs, median of 9 batches, copy excluded from the timer");
    println!("CPU: Intel i5-6600, AVX2, no AVX-512");
    println!("mostly_sorted: ascending, then n/100 random swaps");
    println!("few_unique: uniform values in 0..255");
    println!("sawtooth: i % 256");
    println!("organ_pipe: ascending to the midpoint, then descending");
    let patterns = [
        Pattern::Sorted,
        Pattern::Reverse,
        Pattern::MostlySorted,
        Pattern::FewUnique,
        Pattern::AllEqual,
        Pattern::Sawtooth,
        Pattern::OrganPipe,
    ];
    for n in [1024usize, 65536, 1_000_000] {
        for pattern in patterns {
            bench_u32_pattern(n, pattern);
        }
    }
    for n in [65536usize, 1_000_000] {
        for pattern in patterns {
            bench_u64_pattern(n, pattern);
        }
    }
}

fn main() {
    if std::env::args().any(|arg| arg == "patterns") {
        run_patterns();
        return;
    }

    println!("uniform random, median of 9 batches, copy excluded from the timer");
    println!("CPU: Intel i5-6600, AVX2, no AVX-512");
    for n in [64usize, 256, 1024, 4096, 16384, 65536, 262144, 1_000_000] {
        bench_u32(n);
    }
    for n in [256usize, 4096, 65536, 1_000_000] {
        bench_u64(n);
    }
    for n in [4096usize, 1_000_000] {
        bench_i32(n);
    }
}
