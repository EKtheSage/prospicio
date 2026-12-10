### Distributions and probability

- Fixed: `SizeOfLoss::layer_second_moment` and `layer_third_moment` return 0
  for a limit below zero, as `layer` does, where they panicked.
