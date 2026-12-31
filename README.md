# vqsort

Native Rust port of Google Highway's [vqsort](https://github.com/google/highway/tree/master/hwy/contrib/sort): a vectorized, in-place, unstable quicksort for primitive keys.

On `x86_64` the crate is built with AVX2 enabled (see `.cargo/config.toml`). Partitioning uses 256-bit SIMD and Highway's packed compress table. Full base cases load every row directly, and narrow 128-bit networks keep shuffles and blends in registers. Other targets use the same algorithm with a portable lane-array backend.

## Usage

```rust
let mut keys = [5i32, 3, 8, 0, -100];
vqsort6::sort(&mut keys);
assert_eq!(keys, [-100, 0, 3, 5, 8]);

vqsort6::sort_descending(&mut keys);
assert_eq!(keys, [8, 5, 3, 0, -100]);
```

Supported keys: `u16`, `i16`, `u32`, `i32`, `u64`, `i64`, `u128`, `i128`, `usize`, `isize`, `f32`, `f64`, [`Key32Value32`], [`Key64Value64`].

Also provided: `partial_sort`, `select`, and the descending variants.

This sort is unstable. Equivalent keys may be reordered. Floating-point NaNs are moved to the end of the slice. `-0.0` and `+0.0` compare equal.

## Benchmarks

Measured on an Intel Core i5-6600 (AVX2, no AVX-512), pinned to CPU 2. Inputs are uniform random. Each time is the median of 9 batches; the input copy is outside the timer. `vqsort6` is compared with Highway vqsort (AVX2), the `turbosort` crate, and `slice::sort_unstable`.

Reproduce with:

```bash
taskset -c 2 cargo run --manifest-path bench_compare/Cargo.toml --release --offline
```

Throughput is megabytes of keys per second. Higher is better.

### `u32`

| n | vqsort6 | Highway | turbosort | `sort_unstable` |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 2943 | 2909 | 2462 | 821 |
| 256 | 2260 | 2207 | 1561 | 660 |
| 1024 | 1600 | 1603 | 662 | 537 |
| 4096 | 1168 | 1141 | 613 | 417 |
| 16384 | 1009 | 973 | 519 | 311 |
| 65536 | 891 | 864 | 412 | 273 |
| 262144 | 793 | 771 | 355 | 249 |
| 1,000,000 | 696 | 681 | 430 | 226 |

At 1,000,000 keys that is 5.748 ms for `vqsort6`, 5.876 ms for Highway, 9.308 ms for turbosort, and 17.692 ms for `sort_unstable`.

### `u64`

| n | vqsort6 | Highway | turbosort | `sort_unstable` |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 1720 | 1718 | 1278 | 1285 |
| 4096 | 954 | 950 | 856 | 846 |
| 65536 | 759 | 747 | 499 | 534 |
| 1,000,000 | 596 | 586 | 313 | 410 |

At 1,000,000 keys that is 13.430 ms for `vqsort6`, 13.644 ms for Highway, 25.589 ms for turbosort, and 19.498 ms for `sort_unstable`.

### `i32`

| n | vqsort6 | Highway | turbosort | `sort_unstable` |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 1218 | 1216 | 579 | 376 |
| 1,000,000 | 709 | 699 | 390 | 194 |

At 1,000,000 keys that is 5.645 ms for `vqsort6`, 5.722 ms for Highway, 10.254 ms for turbosort, and 20.626 ms for `sort_unstable`.

Based on:

- Blog: https://opensource.googleblog.com/2022/06/Vectorized%20and%20performance%20portable%20Quicksort.html
- Paper: https://arxiv.org/abs/2205.05982
