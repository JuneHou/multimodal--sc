# hls_fit.R -- the fixed predictor of LLM-FE on the HLS data: Yujuan's SCM call of notebooks/HLS/02_ascm_hls_2y.R
# (fit_unit), augsynth(<series> ~ treated, site, period, sub, t_int = first_post, progfunc = "none", scm = TRUE),
# unchanged (plan of 2026-11-19). Only the series on the left change, the ones an LLM-FE program returns: one series is
# her single-series SCM, several are augsynth's own several-series fit of the same call. Called by hls_lib.py; reads one
# CSV from stdin, writes the weights as CSV to stdout.
#
#   stdin  columns: target, site, period (position on the target's grid), treated (0/1), held (0/1), s1 ... sK
#          (the program's series on the fit's months; 0 on held-out rows, which no program sees)
#   stdout target, site, weight
#   --check-series  also returns augsynth's own predict(att = FALSE) at the held-out periods (one series only), for
#          the test that the prediction is the weighted donor values
args <- commandArgs(trailingOnly = TRUE)
check <- "--check-series" %in% args
suppressMessages({library(augsynth); library(dplyr)})
set.seed(2026)                                   # as her script
dat <- read.csv(file("stdin"), stringsAsFactors = FALSE)
series <- grep("^s[0-9]+$", names(dat), value = TRUE)
out <- list()
for (tg in unique(dat$target)) {
  sub <- dat[dat$target == tg, ] %>% arrange(site, period)
  first_post <- min(sub$period[sub$held == 1])
  form <- as.formula(paste(paste(series, collapse = " + "), "~ treated"))
  fit <- augsynth(form, site, period, sub, t_int = first_post, progfunc = "none", scm = TRUE)
  rows <- data.frame(target = tg, site = rownames(fit$weights), weight = as.numeric(fit$weights), kind = "weight")
  if (check && length(series) == 1) {
    per <- sort(unique(sub$period))
    pr <- as.numeric(predict(fit, att = FALSE))
    rows <- bind_rows(rows, data.frame(target = tg, site = as.character(per[per >= first_post]),
                                       weight = pr[per >= first_post], kind = "prediction"))
  }
  out[[tg]] <- rows
}
write.csv(bind_rows(out), stdout(), row.names = FALSE)
