### Distributions and probability

- `StreamRng::substream(k)` in `prospicio_core` returns sub-stream `k` of a
  random number stream, which starts at ChaCha block `k * 2^32`: 2^32
  sub-streams of 2^32 blocks each, so each piece of a simulation can draw
  from its own range and adding draws to one piece never shifts another.
  Sub-stream 0 is the stream itself. No draw changes (#1324).
