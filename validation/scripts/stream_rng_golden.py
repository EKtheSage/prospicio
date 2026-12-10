# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "cryptography==46.0.3",
# ]
# [tool.uv]
# exclude-newer = "2026-12-01T00:00:00Z"
# ///
"""Reproduce the pinned draws of `StreamRng` in prospicio-core's `rng` tests
(`output_is_pinned` and `substream_is_pinned`) independently, with the
ChaCha20 of the `cryptography` package.

    uv run validation/scripts/stream_rng_golden.py

The stream is `StreamRng::new(seed, stream)` (docs/design/rng.md): the
original ChaCha20 layout, a 64-bit block counter and the stream id as the
64-bit nonce, keyed by the random number seed expanded with SplitMix64.
Sub-stream `k` (`StreamRng::substream(k)`) starts at block `k * 2^32` of the
same stream.
`cryptography` takes a 16-byte nonce: the 64-bit block counter, then the
64-bit nonce, each little-endian, which is the same state layout, so its
keystream is the generator's output byte for byte. A `u64` draw is the next
eight bytes, little-endian.
"""

import struct

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms

MASK = (1 << 64) - 1


def key(seed):
    """SplitMix64 expansion of a 64-bit random number seed to a 256-bit key."""
    state, out = seed, b""
    for _ in range(4):
        state = (state + 0x9E3779B97F4A7C15) & MASK
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        z ^= z >> 31
        out += struct.pack("<Q", z)
    return out


def draws(seed, stream, k, n):
    """The first `n` u64 draws of sub-stream `k` of `(seed, stream)`."""
    nonce = struct.pack("<Q", k << 32) + struct.pack("<Q", stream)
    keystream = Cipher(algorithms.ChaCha20(key(seed), nonce), mode=None).encryptor()
    data = keystream.update(b"\0" * (8 * n))
    return list(struct.unpack(f"<{n}Q", data))


# `output_is_pinned`: sub-stream 0 is the stream itself.
print("new(42, 0):", draws(42, 0, 0, 3))
print("new(42, 5):", draws(42, 5, 0, 2))
# `substream_is_pinned`.
print("new(42, 0).substream(1):", draws(42, 0, 1, 3))
print("new(42, 5).substream(u32::MAX):", draws(42, 5, (1 << 32) - 1, 3))
