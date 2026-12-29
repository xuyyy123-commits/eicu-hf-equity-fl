# -*- coding: utf-8 -*-
# Step 34a: One-shot locked-box test evaluation for centralized competing-risk RSF.
# Fits ONLY the two pre-specified locked configurations (zero grid search on test):
#   1) RSF_fixed_ns15  (nodesize=15, mtry=3, ntree=300; Step 26 historical baseline)
#   2) RSF_nested_ns80 (nodesize=80, mtry=3, ntree=300; selected in 11/11 Step 30b folds)
# Invoked by eicu_34a_final_test_eval.py.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
  stop("Usage: Rscript eicu_34a_rsf_test.R <input_csv> <features_txt> <out_dir> [cores]")
}
input_csv <- args[1]
features_txt <- args[2]
out_dir <- args[3]
req_cores <- if (length(args) >= 4) suppressWarnings(as.integer(args[4])) else 4L
if (is.na(req_cores) || req_cores < 1L) req_cores <- 1L

if (!requireNamespace("randomForestSRC", quietly = TRUE) || !requireNamespace("survival", quietly = TRUE)) {
  stop("R packages survival and randomForestSRC are required.")
}

suppressPackageStartupMessages({
  library(survival)
  library(randomForestSRC)
})

avail_cores <- 1L
if (requireNamespace("parallel", quietly = TRUE)) {
  dc <- suppressWarnings(parallel::detectCores(logical = FALSE))
  if (is.na(dc) || dc < 1L) dc <- suppressWarnings(parallel::detectCores(logical = TRUE))
  if (!is.na(dc) && dc >= 1L) avail_cores <- as.integer(dc)
}
use_cores <- max(1L, min(req_cores, avail_cores))
Sys.setenv(OMP_NUM_THREADS = as.character(use_cores))
options(rf.cores = use_cores)

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

cat(sprintf("[RSF-34a] R=%s | randomForestSRC=%s | cores=%d (avail=%d)\n",
            R.version.string, as.character(packageVersion("randomForestSRC")), use_cores, avail_cores))
flush.console()

d <- read.csv(input_csv, check.names = FALSE, stringsAsFactors = FALSE)
features <- readLines(features_txt, warn = FALSE)
features <- features[nzchar(features)]
stopifnot(all(features %in% names(d)), !anyDuplicated(d$patientunitstayid))
stopifnot(all(d$event %in% 0:2), all(d$time_days > 0 & d$time_days <= 7))

configs <- data.frame(
  model_id = c("RSF_fixed_ns15", "RSF_nested_ns80"),
  nodesize = c(15L, 80L),
  mtry = c(3L, 3L),
  ntree_inner = c(200L, 200L),
  ntree_outer = c(300L, 300L),
  nsplit = c(10L, 10L),
  stringsAsFactors = FALSE
)

fill_x <- function(rows, centers) {
  x <- rows[, features, drop = FALSE]
  for (name in features) {
    vals <- x[[name]]
    vals[!is.finite(vals)] <- centers[[name]]
    x[[name]] <- vals
  }
  stopifnot(all(is.finite(as.matrix(x))))
  x
}

compute_centers <- function(rows) {
  vapply(rows[, features, drop = FALSE], function(v) {
    known <- v[is.finite(v)]
    if (length(known)) mean(known) else 0
  }, numeric(1))
}

risk_at_7 <- function(forest, x) {
  pred <- predict(forest, newdata = x, importance = FALSE)
  if (is.null(pred$cif) || length(dim(pred$cif)) != 3 || dim(pred$cif)[3] != 2) {
    stop("Expected a two-event competing-risk CIF, not a single-event survival curve.")
  }
  idx <- which(pred$time.interest <= 7 + 1e-10)
  if (!length(idx)) return(rep(0, nrow(x)))
  p <- as.numeric(pred$cif[, max(idx), 1])
  stopifnot(length(p) == nrow(x), all(is.finite(p)), all(p >= -1e-10 & p <= 1 + 1e-10))
  pmax(0, pmin(1, p))
}

fit_and_predict_rsf <- function(train_df, test_df, ntree, mtry, nodesize, nsplit, seed_val) {
  centers <- compute_centers(train_df)
  tr_x <- fill_x(train_df, centers)
  te_x <- fill_x(test_df, centers)
  fit_data <- data.frame(time_days = train_df$time_days,
                         event = as.integer(train_df$event),
                         tr_x, check.names = FALSE)
  set.seed(seed_val)
  t0 <- proc.time()[["elapsed"]]
  forest <- rfsrc(Surv(time_days, event) ~ ., data = fit_data,
                  ntree = ntree, mtry = mtry, nodesize = nodesize,
                  nsplit = nsplit, splitrule = "logrankCR", cause = 1,
                  bootstrap = "by.root", samptype = "swr", ntime = 50,
                  importance = FALSE, perf.type = "none", forest = TRUE,
                  seed = -abs(seed_val))
  sec <- proc.time()[["elapsed"]] - t0
  if (forest$family != "surv-CR") stop("Forest did not recognize competing-risk outcome.")
  p <- risk_at_7(forest, te_x)
  list(pred = p, seconds = sec)
}

protocols <- c("dev7495_to_test1331", "train6168_to_test1331")
outer_list <- list()
inner_list <- list()
timing_list <- list()

for (p_idx in seq_along(protocols)) {
  proto <- protocols[p_idx]
  inner_col <- paste0("inner_", proto)
  stopifnot(inner_col %in% names(d))

  if (proto == "dev7495_to_test1331") {
    tr_mask <- d$split != "test"
  } else {
    tr_mask <- d$split == "train"
  }
  te_mask <- d$split == "test"

  fit_df <- d[tr_mask, , drop = FALSE]
  test_df <- d[te_mask, , drop = FALSE]
  inner_assign <- fit_df[[inner_col]]
  inner_eval_idx <- which(inner_assign >= 0)
  stopifnot(length(inner_eval_idx) > 0, all(c(1, 2) %in% fit_df$event))

  y_fit_bin <- as.numeric(fit_df$event == 1)
  y_test_bin <- as.numeric(test_df$event == 1)

  oof_preds <- list()
  outer_preds <- list()

  for (c_idx in seq_len(nrow(configs))) {
    mid <- configs$model_id[c_idx]
    oof_vec <- rep(NA_real_, nrow(fit_df))
    in_sec <- 0
    for (inf in 0:2) {
      itr <- inner_assign != inf
      iva <- inner_assign == inf
      if (!any(iva)) next
      res_in <- fit_and_predict_rsf(
        fit_df[itr, , drop = FALSE], fit_df[iva, , drop = FALSE],
        ntree = configs$ntree_inner[c_idx], mtry = configs$mtry[c_idx],
        nodesize = configs$nodesize[c_idx], nsplit = configs$nsplit[c_idx],
        seed_val = 20263401L + p_idx * 1000L + c_idx * 100L + inf
      )
      oof_vec[iva] <- res_in$pred
      in_sec <- in_sec + res_in$seconds
    }
    stopifnot(all(is.finite(oof_vec[inner_eval_idx])))
    in_brier <- mean((oof_vec[inner_eval_idx] - y_fit_bin[inner_eval_idx])^2)

    res_out <- fit_and_predict_rsf(
      fit_df, test_df,
      ntree = configs$ntree_outer[c_idx], mtry = configs$mtry[c_idx],
      nodesize = configs$nodesize[c_idx], nsplit = configs$nsplit[c_idx],
      seed_val = 20263450L + p_idx * 1000L + c_idx * 100L
    )
    out_brier <- mean((res_out$pred - y_test_bin)^2)

    oof_preds[[mid]] <- oof_vec[inner_eval_idx]
    outer_preds[[mid]] <- res_out$pred

    timing_list[[length(timing_list) + 1L]] <- data.frame(
      protocol = proto,
      model_id = mid,
      nodesize = configs$nodesize[c_idx],
      mtry = configs$mtry[c_idx],
      ntree_inner = configs$ntree_inner[c_idx],
      ntree_outer = configs$ntree_outer[c_idx],
      inner_oof_brier = in_brier,
      inner_fit_seconds = in_sec,
      outer_fit_seconds = res_out$seconds,
      outer_raw_brier = out_brier,
      cores_used = use_cores,
      R_version = R.version.string,
      randomForestSRC_version = as.character(packageVersion("randomForestSRC")),
      stringsAsFactors = FALSE
    )

    cat(sprintf("[RSF-34a] [%s | %s] inner_brier=%.6f (%.1fs) | outer_raw_brier=%.6f (%.1fs)\n",
                proto, mid, in_brier, in_sec, out_brier, res_out$seconds))
    flush.console()
  }

  outer_list[[p_idx]] <- data.frame(
    patientunitstayid = test_df$patientunitstayid,
    hospitalid = test_df$hospitalid,
    protocol = proto,
    y_death = as.integer(y_test_bin),
    RSF_fixed_ns15_raw = outer_preds[["RSF_fixed_ns15"]],
    RSF_nested_ns80_raw = outer_preds[["RSF_nested_ns80"]],
    stringsAsFactors = FALSE
  )

  inner_list[[p_idx]] <- data.frame(
    patientunitstayid = fit_df$patientunitstayid[inner_eval_idx],
    protocol = proto,
    y_death = as.integer(y_fit_bin[inner_eval_idx]),
    RSF_fixed_ns15_inner_oof = oof_preds[["RSF_fixed_ns15"]],
    RSF_nested_ns80_inner_oof = oof_preds[["RSF_nested_ns80"]],
    stringsAsFactors = FALSE
  )
}

write.csv(do.call(rbind, outer_list), file.path(out_dir, "rsf_test_outer.csv"), row.names = FALSE)
write.csv(do.call(rbind, inner_list), file.path(out_dir, "rsf_test_inner_oof.csv"), row.names = FALSE)
write.csv(do.call(rbind, timing_list), file.path(out_dir, "rsf_test_timing.csv"), row.names = FALSE)
cat("[RSF-34a] All locked RSF test evaluations finished and exported.\n")
flush.console()
