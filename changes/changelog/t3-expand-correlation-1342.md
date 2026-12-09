### Distributions and probability

- A correlation matrix between classes, expanded to the members of each
  class: `expand_correlation` in `prospicio_prob::correlation` takes the
  class matrix, the class of each member and the correlation between two
  members of one class (one value per class), and returns the matrix
  between the members with a unit diagonal. Whether it is positive
  definite is reported and is not an error, with the reason in words when
  it is not (a within-class correlation of 1, one too low for the size of
  its class, or correlations between classes too strong for those within
  them), so that `nearest_correlation` can repair it when the caller
  chooses. Python `risk.expand_correlation` (class indices from zero) and R
  `expand_correlation()` (class indices from one, or class names matched
  against the dimension names of the class matrix) (#1342).
