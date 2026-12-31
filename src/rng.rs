//! Tiny thread-local generator used for pivot sampling.
//! Matches Highway's `RandomBits` / TLS seed cache.

use std::cell::Cell;

thread_local! {
    static STATE: Cell<[u64; 3]> = const { Cell::new([0, 0, 0]) };
}

#[inline]
fn fill16(words: &mut [u64; 2]) {
    let mut buf = [0u8; 16];
    if getrandom_fill(&mut buf) {
        words[0] = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        words[1] = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        return;
    }

    let stack = words.as_ptr() as u64;
    let code = fill16 as *const () as u64;
    let time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    words[0] = stack ^ time ^ 0xFEDC_BA98;
    words[1] = code ^ time ^ 0x0123_4567;
}

fn getrandom_fill(buf: &mut [u8; 16]) -> bool {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(buf))
        .is_ok()
}

/// Highway `RandomBits`.
#[inline]
pub(crate) fn random_bits(state: &mut [u64; 3]) -> u64 {
    let a = state[0];
    let b = state[1];
    let w = state[2].wrapping_add(1);
    let next = a ^ w;
    state[0] = (b.wrapping_add(b << 3)) ^ (b >> 11);
    let rot = (b << 24) | (b >> 40);
    state[1] = rot.wrapping_add(next);
    state[2] = w;
    next
}

pub(crate) fn with_state<R>(f: impl FnOnce(&mut [u64; 3]) -> R) -> R {
    STATE.with(|cell| {
        let mut state = cell.get();
        if state[2] == 0 {
            let mut seed = [0u64; 2];
            fill16(&mut seed);
            state[0] = seed[0];
            state[1] = seed[1];
            state[2] = 1;
        }
        let result = f(&mut state);
        cell.set(state);
        result
    })
}
