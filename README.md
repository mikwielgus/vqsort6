Hi, my name is Mikołaj. This is a native Rust port of Google Highway's
[vqsort](https://github.com/google/highway/tree/master/hwy/contrib/sort) that I
entirely generated, except for this part of the readme, using a Grok 4.7 (500k,
medium) session as an experiment.

The code was initially considerably slower than the original vqsort, so I
prompted the agent to improve and optimize a few times. This worked: the
benchmarks (see below) are now very close, sometimes slightly better, sometimes
slightly worse (this may as well be noise, I haven't investigated any more
deeply). One caveat: it is benchmarked without AVX-512 (which this code doesn't
use at all, unlike vqsort), which I can't test because I don't have this
instruction set on my machine.

In case you are wondering how much this costed. This was all generated between
22:00 and 24:00 on 30 December 2026 (I'm not the kind of person who attends
parties). I only have the cheapest yearly Cursor subscription (16$ per month),
and right now I'm at 55% of monthly included usage for Grok models. This
percentage of course contains some earlier use.

Obviously, kudos go to the authors of vqsort, which was actually developed by
humans, not to me nor to the coding agent.

The name *vqsort6* is because it is the outcome of the sixth prompt.

I hope to clean up and re-type this code by hand one day, preferably using
Rust's portable SIMD. I'd rather not publish something that was entirely
generated with an LLM on [Crates.io](crates.io).

Below is the README that the coding agent generated. If you don't like reading
LLM prose (I myself don't either, but sometimes have to), don't scroll down.

# vqsort (LLM prose starts here!)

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

### Other input patterns

Same machine and timing method. Times are milliseconds. Lower is better.

`mostly_sorted` starts ascending and then applies `n/100` random swaps. `few_unique` draws values from `0..255`. `sawtooth` is `i % 256`. `organ_pipe` rises to the midpoint and then falls.

Reproduce with:

```bash
taskset -c 2 cargo run --manifest-path bench_compare/Cargo.toml --release --offline -- patterns
```

#### `u32`, n = 1,000,000

| pattern | vqsort6 | Highway | turbosort | `sort_unstable` |
| --- | ---: | ---: | ---: | ---: |
| sorted | 5.882 | 5.903 | 0.269 | 0.566 |
| reverse | 5.839 | 6.023 | 0.530 | 0.851 |
| mostly_sorted | 6.249 | 6.432 | 27.107 | 17.806 |
| few_unique | 2.497 | 2.530 | 4.483 | 6.675 |
| all_equal | 0.268 | 0.242 | 0.273 | 0.558 |
| sawtooth | 2.615 | 2.750 | 4.470 | 6.614 |
| organ_pipe | 6.107 | 6.183 | 19.950 | 20.726 |

#### `u64`, n = 1,000,000

| pattern | vqsort6 | Highway | turbosort | `sort_unstable` |
| --- | ---: | ---: | ---: | ---: |
| sorted | 13.621 | 13.728 | 0.604 | 0.748 |
| reverse | 13.104 | 13.404 | 1.254 | 1.447 |
| mostly_sorted | 14.028 | 14.111 | 27.774 | 19.314 |
| few_unique | 5.649 | 5.699 | 7.064 | 8.612 |
| all_equal | 0.555 | 0.540 | 0.571 | 0.724 |
| sawtooth | 5.924 | 6.079 | 6.791 | 8.441 |
| organ_pipe | 13.230 | 13.627 | 27.195 | 22.762 |

On already sorted or reversed input, `vqsort6` and Highway stay near their random-input times. `sort_unstable` and turbosort finish much sooner on those inputs. On mostly sorted, few-unique, sawtooth, and organ-pipe inputs, `vqsort6` stays ahead of `sort_unstable`.

Based on:

- Blog: https://opensource.googleblog.com/2022/06/Vectorized%20and%20performance%20portable%20Quicksort.html
- Paper: https://arxiv.org/abs/2205.05982
