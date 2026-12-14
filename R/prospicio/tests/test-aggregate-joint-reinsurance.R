library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

twr <- reinsurance_tower(list(xol_layer("occ", 1, 1)))
n <- poisson_count(2)
x <- grid_distribution(1, c(0, 0.5, 0.5))
j <- tower_joint_on_grid(twr, n, x, 64)
one <- tower_on_grid(twr, n, x, 64)
stopifnot(max(abs(j$gross_ceded$marginal_a@probs - one$gross@probs)) < 1e-12,
          max(abs(j$gross_net$marginal_b@probs - one$net@probs)) < 1e-12,
          max(abs(j$ceded_net$marginal_a@probs - one$total_ceded@probs)) < 1e-12,
          abs(j$ceded_net$correlation - 1 / sqrt(2)) < 1e-9,
          joint_mean_above(j$gross_net, 3) > 2,
          joint_mean_above(j$gross_net, 3, axis = 2) > 3,
          max(j$report$aliasing_mass) < 1e-12)
expect_error_like(joint_mean_above(j$gross_net, 63), "no mass")

bounded <- tower_joint_on_grid(twr, binomial_count(2, 0.5), x, 64)$gross_net
stopifnot(abs(joint_mean_above(bounded, 3) - 2) < 1e-12)
expect_error_like(joint_mean_above(bounded, 4), "no mass")
