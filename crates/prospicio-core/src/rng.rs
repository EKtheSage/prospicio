//! Stream-indexed random numbers.
//!
//! Every simulation index draws from its own stream, identified by
//! `(seed, stream)`. Results are therefore bit-identical regardless of how
//! the work is split across threads, and any single simulation can be
//! replayed on its own. See `docs/design/rng.md`.

use rand_chacha::ChaCha20Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};

/// A reproducible random-number stream: ChaCha20 (original 64-bit counter,
/// 64-bit nonce layout) keyed by `seed`, with the stream id as the nonce.
/// Each stream has 2^64 blocks, far more than any simulation needs.
///
/// The output for a given `(seed, stream)` is part of the crate's stability
/// contract; changing it requires a deliberate, documented version bump.
///
/// # Example
///
/// ```
/// use prospicio_core::StreamRng;
///
/// let mut a = StreamRng::new(42, 7);
/// let mut b = StreamRng::new(42, 7);
/// assert_eq!(a.next_u64(), b.next_u64());
/// ```
#[derive(Debug, Clone)]
pub struct StreamRng {
    inner: ChaCha20Rng,
}

impl StreamRng {
    /// Stream `stream` of the generator keyed by `seed`.
    pub fn new(seed: u64, stream: u64) -> Self {
        let mut inner = ChaCha20Rng::from_seed(expand_seed(seed));
        inner.set_stream(stream);
        Self { inner }
    }

    /// Sub-stream `k` of this stream: a new generator with the same key and
    /// stream id that starts at ChaCha block `k * 2^32`.
    ///
    /// The position is absolute: it does not depend on what `self` has
    /// drawn, and `self` is not changed. Sub-stream 0 is the stream's own
    /// start, so `StreamRng::new(seed, stream).substream(0)` draws exactly
    /// what `StreamRng::new(seed, stream)` draws. A model gives each piece
    /// of a simulation its own sub-stream, so that adding draws to one piece
    /// never shifts another (`docs/design/rng.md`, stream allocation,
    /// item 3).
    ///
    /// Each sub-stream holds 2^32 blocks (256 GiB, 2^35 `u64` draws). A
    /// sub-stream that draws past that runs on into the next one (the last,
    /// `k = u32::MAX`, wraps to sub-stream 0, as the 64-bit block counter
    /// cycles); this is not checked, as a check would cost a branch on
    /// every draw. The
    /// `u32` index is the layout's limit of 2^32 sub-streams.
    ///
    /// ```
    /// use prospicio_core::StreamRng;
    ///
    /// let rng = StreamRng::new(42, 7);
    /// let mut counts = rng.substream(0);
    /// let mut sizes = rng.substream(1);
    /// // Sub-stream 0 is the stream itself.
    /// assert_eq!(counts.next_u64(), StreamRng::new(42, 7).next_u64());
    /// // Sub-stream 1 starts at the same place however much 0 has drawn.
    /// assert_eq!(sizes.next_u64(), rng.substream(1).next_u64());
    /// ```
    #[must_use]
    pub fn substream(&self, k: u32) -> StreamRng {
        let mut inner = ChaCha20Rng::from_seed(self.inner.get_seed());
        inner.set_stream(self.inner.get_stream());
        // Block `k * 2^32` at 16 words a block is word `k * 2^36`, below
        // 2^68: the 64-bit block counter holds it for every `k`.
        inner.set_word_pos(u128::from(k) << 36);
        Self { inner }
    }

    /// Next uniformly distributed 64-bit integer.
    pub fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    /// Next uniform draw strictly inside `(0, 1)`, on a grid of spacing
    /// `2^-53`, so it can be passed to any quantile function without
    /// producing an infinite value.
    pub fn next_open01(&mut self) -> f64 {
        let k = self.next_u64() >> 11;
        (k as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
    }

    /// Shuffles `x` in place by Fisher-Yates, from the last position down,
    /// each swap's index `floor(u (i + 1))` from [`next_open01`] (capped at
    /// `i`). The one shuffle of the workspace (#843): the copula reorders,
    /// the rearrangement's random starts, segment dependence, resampling
    /// permutations and the networks' batch orders draw the same sequence
    /// with it as with the loops they wrote before.
    ///
    /// [`next_open01`]: Self::next_open01
    ///
    /// ```
    /// use prospicio_core::StreamRng;
    ///
    /// let mut x: Vec<usize> = (0..6).collect();
    /// StreamRng::new(7, 0).shuffle(&mut x);
    /// let mut sorted = x.clone();
    /// sorted.sort();
    /// assert_eq!(sorted, (0..6).collect::<Vec<_>>());
    /// ```
    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            let j = ((self.next_open01() * (i + 1) as f64) as usize).min(i);
            x.swap(i, j);
        }
    }
}

/// Expands a 64-bit seed to a 256-bit ChaCha key with SplitMix64, so that
/// nearby seeds give unrelated keys. Owned here rather than delegated to
/// `rand_core` so the mapping cannot change with a dependency update.
fn expand_seed(seed: u64) -> [u8; 32] {
    let mut state = seed;
    let mut key = [0u8; 32];
    for chunk in key.as_chunks_mut::<8>().0 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        chunk.copy_from_slice(&z.to_le_bytes());
    }
    key
}

#[cfg(test)]
mod tests {

    #[test]
    fn shuffle_draws_as_the_loops_it_replaces() {
        // The loop each crate wrote before (#843), on the same stream.
        let mut want: Vec<usize> = (0..50).collect();
        let mut rng = StreamRng::new(11, 3);
        for i in (1..want.len()).rev() {
            let j = ((rng.next_open01() * (i + 1) as f64) as usize).min(i);
            want.swap(i, j);
        }
        let mut got: Vec<usize> = (0..50).collect();
        StreamRng::new(11, 3).shuffle(&mut got);
        assert_eq!(got, want);
        let mut empty: [u8; 0] = [];
        StreamRng::new(1, 0).shuffle(&mut empty);
        let mut one = [5];
        StreamRng::new(1, 0).shuffle(&mut one);
        assert_eq!(one, [5]);
    }
    use super::*;
    use rayon::prelude::*;

    fn first_draws(seed: u64, stream: u64, n: usize) -> Vec<u64> {
        let mut rng = StreamRng::new(seed, stream);
        (0..n).map(|_| rng.next_u64()).collect()
    }

    #[test]
    fn same_seed_and_stream_replays() {
        assert_eq!(first_draws(1, 2, 16), first_draws(1, 2, 16));
    }

    #[test]
    fn streams_and_seeds_differ() {
        assert_ne!(first_draws(1, 0, 4), first_draws(1, 1, 4));
        assert_ne!(first_draws(1, 0, 4), first_draws(2, 0, 4));
    }

    #[test]
    fn output_is_pinned() {
        // Golden values, reproduced independently with Python's
        // `cryptography` ChaCha20 (key from the same SplitMix64 expansion,
        // 16-byte nonce = zero counter || stream id, little-endian). If this
        // fails, the stream contract has changed.
        assert_eq!(
            first_draws(42, 0, 3),
            [
                693385945204756564,
                16436763086163553629,
                3187728548114239752
            ]
        );
        assert_eq!(
            first_draws(42, 5, 2),
            [2382546587937276428, 2377724087087505542]
        );
    }

    fn draws_of(rng: &mut StreamRng, n: usize) -> Vec<u64> {
        (0..n).map(|_| rng.next_u64()).collect()
    }

    #[test]
    fn substream_zero_is_the_stream() {
        let fresh = StreamRng::new(3, 9);
        assert_eq!(draws_of(&mut fresh.substream(0), 16), first_draws(3, 9, 16));
        // Absolute, not relative to what the parent has drawn.
        let mut used = StreamRng::new(3, 9);
        draws_of(&mut used, 100);
        assert_eq!(draws_of(&mut used.substream(0), 16), first_draws(3, 9, 16));
    }

    #[test]
    fn substream_is_pinned() {
        // Golden values from `validation/scripts/stream_rng_golden.py`:
        // Python's `cryptography` ChaCha20 with the same SplitMix64 key and
        // the 16-byte nonce = block counter `k * 2^32` || stream id, each
        // little-endian. The same script reproduces `output_is_pinned`.
        assert_eq!(
            draws_of(&mut StreamRng::new(42, 0).substream(1), 3),
            [
                14914096788072456666,
                10117184727267828348,
                6060549549685340240
            ]
        );
        assert_eq!(
            draws_of(&mut StreamRng::new(42, 5).substream(u32::MAX), 3),
            [
                7004339486708218153,
                5312305741460530368,
                6949475710729791397
            ]
        );
    }

    #[test]
    fn substream_starts_at_block_k_times_two_to_the_32() {
        for k in [1u32, 2, 1000, u32::MAX] {
            let mut by_hand = ChaCha20Rng::from_seed(expand_seed(8));
            by_hand.set_stream(4);
            // Block k * 2^32, 16 words a block.
            by_hand.set_word_pos(u128::from(k) * (1u128 << 32) * 16);
            let want: Vec<u64> = (0..8).map(|_| by_hand.next_u64()).collect();
            let mut sub = StreamRng::new(8, 4).substream(k);
            assert_eq!(draws_of(&mut sub, 8), want, "k = {k}");
            assert_eq!(sub.inner.get_stream(), 4);
        }
    }

    #[test]
    fn the_last_substream_runs_on_into_substream_zero() {
        // The last block of sub-stream u32::MAX is block 2^64 - 1; the
        // 64-bit block counter wraps after it to block 0, the start of
        // sub-stream 0.
        let mut last = StreamRng::new(8, 4).substream(u32::MAX);
        last.inner.set_word_pos((u128::from(u64::MAX)) * 16);
        let draws = draws_of(&mut last, 16);
        assert_eq!(draws[8..], first_draws(8, 4, 8)[..]);
    }

    #[test]
    fn substreams_differ() {
        let a = draws_of(&mut StreamRng::new(1, 0).substream(1), 4);
        let b = draws_of(&mut StreamRng::new(1, 0).substream(2), 4);
        let c = draws_of(&mut StreamRng::new(1, 1).substream(1), 4);
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(b, c);
        assert_ne!(a, first_draws(1, 0, 4));
        assert_ne!(c, first_draws(1, 1, 4));
    }

    #[test]
    fn substream_leaves_the_parent_where_it_was() {
        let mut parent = StreamRng::new(5, 2);
        draws_of(&mut parent, 7);
        let mut twin = parent.clone();
        let _ = parent.substream(3);
        let _ = parent.substream(0);
        assert_eq!(draws_of(&mut parent, 16), draws_of(&mut twin, 16));
    }

    #[test]
    fn open01_is_strictly_inside() {
        let mut rng = StreamRng::new(0, 0);
        for _ in 0..10_000 {
            let u = rng.next_open01();
            assert!(u > 0.0 && u < 1.0);
        }
    }

    /// Sum of each simulation's draws, computed on a pool of `threads`.
    fn simulate(threads: usize) -> Vec<f64> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            (0..1_000u64)
                .into_par_iter()
                .map(|sim| {
                    let mut rng = StreamRng::new(7, sim);
                    (0..100).map(|_| rng.next_open01()).sum()
                })
                .collect()
        })
    }

    #[test]
    fn identical_across_thread_counts() {
        let one = simulate(1);
        assert_eq!(one, simulate(4));
        assert_eq!(one, simulate(16));
    }
}
