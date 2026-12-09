# smoking_fit.R -- the fixed predictor of LLM-FE on the smoking data: the SCM of Abadie, Diamond and Hainmueller (2010)
# through Synth, the paper's R package (plan ~/.claude/plans/llmfe-smoking-feature.md). Follows
# notebooks/llm_fe/simulation/sim_fit.R, with the paper's choice of V in place of her equal V: synth() with custom.v NULL
# chooses V to minimize the MSPE of California's cigsale over the fit years (paper Section 3.3, p. 500), with Synth's own
# predictor scaling and its default optimizers, as synth(dataprep(...)) runs. Only the predictors change: the raw
# predictor values come from the program's columns (smoking_lib.predictors; with the unchanged input they are cigsale in
# 1975, 1980 and the last fit year). Called by smoking_lib.py; reads one CSV from stdin, writes the weights as CSV to
# stdout.
#
#   stdin  columns: unit, treated (0/1), x1 ... xK (the raw predictors), y<year> ... (cigsale over the fit years, Synth's
#          Z1 and Z0, the years whose MSPE V minimizes)
#   stdout unit, weight
suppressMessages(library(Synth))

dat <- read.csv(file("stdin"), stringsAsFactors = FALSE)
units <- dat$unit
xcols <- grep("^x[0-9]+$", names(dat), value = TRUE)
ycols <- grep("^y[0-9]+$", names(dat), value = TRUE)
treated <- units[dat$treated == 1]
donors <- units[dat$treated == 0]
stopifnot(length(treated) == 1, length(xcols) > 0, length(ycols) > 0)

raw <- as.matrix(dat[, xcols, drop = FALSE]); rownames(raw) <- units
Y <- t(as.matrix(dat[, ycols, drop = FALSE])); colnames(Y) <- units

X1 <- matrix(raw[treated, ], ncol = 1)
X0 <- t(raw[donors, , drop = FALSE])
Z1 <- matrix(Y[, treated], ncol = 1)
Z0 <- Y[, donors, drop = FALSE]

# As sim_fit.R: Synth stops on a predictor whose SD across the donors is 0 ("At least one predictor in X0 has no
# variation across control units. Please remove this predictor."); such predictors are removed, by Synth's own test
keep <- apply(X0, 1, sd) != 0
if (!any(keep)) stop("no predictor varies across the donors")
X1 <- X1[keep, , drop = FALSE]
X0 <- X0[keep, , drop = FALSE]

out <- utils::capture.output(suppressWarnings(fit <- synth(X1 = X1, X0 = X0, Z1 = Z1, Z0 = Z0)))
w <- as.numeric(fit$solution.w)

write.csv(data.frame(unit = donors, weight = w), stdout(), row.names = FALSE)
