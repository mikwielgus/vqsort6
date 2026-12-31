fn main() {
    println!("cargo:rustc-link-search=native=/tmp/hwy-vqsort-build");
    println!("cargo:rustc-link-lib=static=hwyvqsort");
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rerun-if-changed=/tmp/hwy-vqsort-build/libhwyvqsort.a");
}
