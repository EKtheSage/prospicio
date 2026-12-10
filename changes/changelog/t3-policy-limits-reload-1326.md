### Distributions and probability

- Fixed: a saved `PolicyLimits` distribution reloads with its weights bit
  for bit. The reader no longer divides weights that already sum to 1 by
  their sum again, which could move the last bit of a weight (for example
  weights of 3, 3, 3 and 1).
