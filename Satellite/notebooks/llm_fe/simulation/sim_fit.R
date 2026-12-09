# sim_fit.R -- the fixed predictor of LLM-FE on Yujuan's simulated data: her README Section 3 SCM as
# Satellite/data/simulation/mc_evaluation_r.R runs it (plan ~/.claude/plans/llmfe-simulation-donor-choice.md).
# Her solve_w (Synth's ipop QP, custom.v = rep(1, K)) and the standardization of her build_std (each predictor divided
# by its population SD across the units, an SD of 0 set to 1) are copied unchanged. Only the predictors change: the
# raw predictor values come from the program's columns (sim_lib.predictors; with the unchanged input they are her 40
# pre-period outcomes and Z1, Z2 at the last fit period). Called by sim_lib.py; reads one CSV from stdin, writes the
# weights as CSV to stdout.
#
#   stdin  columns: unit, treated (0/1), x1 ... xK (the raw predictors), y1 ... yT (the observed outcome over the fit
#          periods, her Z1 and Z0, which with custom.v enter only Synth's loss report, not the weights)
#   stdout unit, weight
suppressMessages(library(Synth))

# her mc_evaluation_r.R, lines 46 and 50 to 55, unchanged
psd <- function(x) sqrt(mean((x - mean(x))^2))
solve_w <- function(x1, x0, z1, z0) {
  out <- utils::capture.output(suppressWarnings(
    fit <- synth(X1 = x1, X0 = x0, Z1 = z1, Z0 = z0,
                 custom.v = rep(1, nrow(x1)), quadopt = "ipop")))
  as.numeric(fit$solution.w)
}

dat <- read.csv(file("stdin"), stringsAsFactors = FALSE)
units <- dat$unit
xcols <- grep("^x[0-9]+$", names(dat), value = TRUE)
ycols <- grep("^y[0-9]+$", names(dat), value = TRUE)
treated <- units[dat$treated == 1]
donors <- units[dat$treated == 0]
stopifnot(length(treated) == 1, length(xcols) > 0, length(ycols) > 0)

# her build_std, lines 66 to 68, on the raw predictors
raw <- as.matrix(dat[, xcols, drop = FALSE])
sds <- apply(raw, 2, psd); sds[sds == 0] <- 1
std <- sweep(raw, 2, sds, "/")
rownames(std) <- units
Y <- t(as.matrix(dat[, ycols, drop = FALSE])); colnames(Y) <- units

# her evaluate, lines 85 to 90
X1 <- matrix(std[treated, ], ncol = 1)
X0 <- t(std[donors, , drop = FALSE])
Z1 <- matrix(Y[, treated], ncol = 1)
Z0 <- Y[, donors, drop = FALSE]

# Synth stops on a predictor whose SD across the donors is 0 ("At least one predictor in X0 has no variation across
# control units. Please remove this predictor."); such predictors are removed, by Synth's own test. The weights are the
# same as if Synth kept them: every donor has the same value c, the weights sum to one, so the predictor adds the
# constant v (X1 - c)^2 to the loss whatever the weights (plan decision "predictors with no variation across donors")
keep <- apply(X0, 1, sd) != 0
if (!any(keep)) stop("no predictor varies across the donors")
X1 <- X1[keep, , drop = FALSE]
X0 <- X0[keep, , drop = FALSE]
w <- solve_w(X1, X0, Z1, Z0)

write.csv(data.frame(unit = donors, weight = w), stdout(), row.names = FALSE)
