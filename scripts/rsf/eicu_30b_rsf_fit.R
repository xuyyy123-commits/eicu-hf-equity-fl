# -*- coding: utf-8 -*-
# Step 30b: Nested CV small-grid tuning & inner-OOF generation for competing-risk RSF.
# Strictly aligned with eicu_26_rsf.R (randomForestSRC logrankCR, cause=1, 7-day CIF).
# Invoked by eicu_30b_rsf_nested.py.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
  stop("Usage: Rscript eicu_30b_rsf_fit.R <input_csv> <features_txt> <out_dir> <cache_dir> [cores]")
}
input_csv <- args[1]
features_txt <- args[2]
out_dir <- args[3]
cache_dir <- args[4]
req_cores <- if (length(args) >= 5) suppressWarnings(as.integer(args[5])) else 4L
if (is.na(req_cores) || req_cores < 1L) req_cores <- 1L

if (!requireNamespace("randomForestSRC", quietly = TRUE) || !requireNamespace("survival", quietly = TRUE)) {
  stop("R packages survival and randomForestSRC are required.")
}

suppressPackageStartupMessages({
  library(survival)
  library(randomForestSRC)
})

# Detect available cores safely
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
dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)

cat(sprintf("[RSF-30b] R=%s | randomForestSRC=%s | cores=%d (avail=%d)\n",
            R.version.string, as.character(packageVersion("randomForestSRC")), use_cores, avail_cores))
flush.console()

d <- read.csv(input_csv, check.names = FALSE, stringsAsFactors = FALSE)
features <- readLines(features_txt, warn = FALSE)
features <- features[nzchar(features)]
stopifnot(all(features %in% names(d)), !anyDuplicated(d$patientunitstayid))
stopifnot(all(d$event %in% 0:2), all(d$time_days > 0 & d$time_days <= 7))

# Pre-specified small grid (4 candidates; G1 reproduces Step 26 fixed baseline)
grid <- data.frame(
  grid_id = c("G1_base_ns15_m3_t300", "G2_smooth_ns40_m3_t300",
              "G3_smooth_ns80_m3_t300", "G4_smooth_ns80_m2_t500"),
  nodesize = c(15L, 40L, 80L, 80L),
  mtry = c(3L, 3L, 3L, 2L),
  ntree_inner = c(200L, 200L, 200L, 200L),
  ntree_outer = c(300L, 300L, 300L, 500L),
  nsplit = c(10L, 10L, 10L, 10L),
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

jobs <- data.frame(
  protocol = c(rep("within_cv", 5), rep("hospital_cv", 5), "validation"),
  fold = c(0:4, 0:4, 0),
  stringsAsFactors = FALSE
)

outer_preds_list <- list()
inner_oof_list <- list()
grid_log_list <- list()
timing_list <- list()

for (j in seq_len(nrow(jobs))) {
  proto <- jobs$protocol[j]
  fold_id <- jobs$fold[j]
  inner_col <- sprintf("inner_%s_f%d", proto, fold_id)
  stopifnot(inner_col %in% names(d))

  cache_file <- file.path(cache_dir, sprintf("fold_cache_%s_f%d.rds", proto, fold_id))
  if (file.exists(cache_file)) {
    saved <- readRDS(cache_file)
    outer_preds_list[[j]] <- saved$outer_preds
    inner_oof_list[[j]] <- saved$inner_oof
    grid_log_list[[j]] <- saved$grid_log
    timing_list[[j]] <- saved$timing
    cat(sprintf("[RSF-30b] [%s fold %d] Loaded from cache (best=%s, fixed_Brier=%.6f, nested_Brier=%.6f)\n",
                proto, fold_id, saved$timing$selected_grid_id,
                saved$timing$outer_fixed_brier, saved$timing$outer_nested_brier))
    flush.console()
    next
  }

  if (proto == "validation") {
    tr_mask <- d$original_split == "train"
    te_mask <- d$original_split == "validation"
  } else if (proto == "within_cv") {
    tr_mask <- d$original_split == "train" & d$fold_within != fold_id
    te_mask <- d$original_split == "train" & d$fold_within == fold_id
  } else if (proto == "hospital_cv") {
    tr_mask <- d$original_split == "train" & d$fold_hospital != fold_id
    te_mask <- d$original_split == "train" & d$fold_hospital == fold_id
  } else {
    stop("Unknown protocol")
  }

  fit_df <- d[tr_mask, , drop = FALSE]
  held_df <- d[te_mask, , drop = FALSE]
  inner_assign <- fit_df[[inner_col]]
  inner_eval_idx <- which(inner_assign >= 0)
  stopifnot(length(inner_eval_idx) > 0, all(c(1, 2) %in% fit_df$event))
  if (proto == "hospital_cv") {
    stopifnot(length(intersect(fit_df$hospitalid, held_df$hospitalid)) == 0)
  }

  y_fit_bin <- as.numeric(fit_df$event == 1)
  y_held_bin <- as.numeric(held_df$event == 1)

  # 1. Inner 3-fold CV across 4 grid candidates
  fold_grid_rows <- list()
  oof_by_grid <- list()
  inner_total_sec <- 0
  inner_total_trees <- 0L
  best_g <- 1L
  best_inner_brier <- Inf

  for (g in seq_len(nrow(grid))) {
    oof_vec <- rep(NA_real_, nrow(fit_df))
    g_sec <- 0
    for (inf in 0:2) {
      itr <- inner_assign != inf
      iva <- inner_assign == inf
      if (!any(iva)) next
      res_in <- fit_and_predict_rsf(
        fit_df[itr, , drop = FALSE], fit_df[iva, , drop = FALSE],
        ntree = grid$ntree_inner[g], mtry = grid$mtry[g],
        nodesize = grid$nodesize[g], nsplit = grid$nsplit[g],
        seed_val = 30000L + j * 100L + g * 10L + inf
      )
      oof_vec[iva] <- res_in$pred
      g_sec <- g_sec + res_in$seconds
      inner_total_trees <- inner_total_trees + grid$ntree_inner[g]
    }
    stopifnot(all(is.finite(oof_vec[inner_eval_idx])))
    in_brier <- mean((oof_vec[inner_eval_idx] - y_fit_bin[inner_eval_idx])^2)
    inner_total_sec <- inner_total_sec + g_sec
    oof_by_grid[[g]] <- oof_vec
    fold_grid_rows[[g]] <- data.frame(
      protocol = proto, fold = fold_id,
      grid_id = grid$grid_id[g], nodesize = grid$nodesize[g],
      mtry = grid$mtry[g], ntree_inner = grid$ntree_inner[g],
      ntree_outer = grid$ntree_outer[g],
      inner_oof_brier = in_brier, inner_seconds = g_sec,
      stringsAsFactors = FALSE
    )
    if (in_brier < best_inner_brier - 1e-12) {
      best_inner_brier <- in_brier
      best_g <- g
    }
  }

  # 2. Outer fits: G1 fixed baseline + best_g nested winner (reuse if best_g == 1)
  res_fixed <- fit_and_predict_rsf(
    fit_df, held_df,
    ntree = grid$ntree_outer[1], mtry = grid$mtry[1],
    nodesize = grid$nodesize[1], nsplit = grid$nsplit[1],
    seed_val = 31000L + j * 100L + 1L
  )
  outer_fixed_sec <- res_fixed$seconds
  outer_total_trees <- grid$ntree_outer[1]

  if (best_g == 1L) {
    res_nested <- res_fixed
    outer_nested_sec <- 0
  } else {
    res_nested <- fit_and_predict_rsf(
      fit_df, held_df,
      ntree = grid$ntree_outer[best_g], mtry = grid$mtry[best_g],
      nodesize = grid$nodesize[best_g], nsplit = grid$nsplit[best_g],
      seed_val = 31000L + j * 100L + best_g
    )
    outer_nested_sec <- res_nested$seconds
    outer_total_trees <- outer_total_trees + grid$ntree_outer[best_g]
  }

  fixed_brier <- mean((res_fixed$pred - y_held_bin)^2)
  nested_brier <- mean((res_nested$pred - y_held_bin)^2)

  outer_df <- data.frame(
    patientunitstayid = held_df$patientunitstayid,
    hospitalid = held_df$hospitalid,
    protocol = proto,
    fold = fold_id,
    y_death = as.integer(y_held_bin),
    rsf_fixed_raw = res_fixed$pred,
    rsf_nested_raw = res_nested$pred,
    stringsAsFactors = FALSE
  )

  inner_df <- data.frame(
    patientunitstayid = fit_df$patientunitstayid[inner_eval_idx],
    protocol = proto,
    fold = fold_id,
    y_death = as.integer(y_fit_bin[inner_eval_idx]),
    inner_oof_fixed = oof_by_grid[[1]][inner_eval_idx],
    inner_oof_nested = oof_by_grid[[best_g]][inner_eval_idx],
    stringsAsFactors = FALSE
  )

  grid_log_df <- do.call(rbind, fold_grid_rows)
  grid_log_df$selected <- seq_len(nrow(grid)) == best_g

  timing_df <- data.frame(
    protocol = proto, fold = fold_id,
    selected_grid_id = grid$grid_id[best_g],
    selected_nodesize = grid$nodesize[best_g],
    selected_mtry = grid$mtry[best_g],
    selected_ntree_outer = grid$ntree_outer[best_g],
    best_inner_oof_brier = best_inner_brier,
    outer_fixed_brier = fixed_brier,
    outer_nested_brier = nested_brier,
    inner_tuning_seconds = inner_total_sec,
    outer_fixed_seconds = outer_fixed_sec,
    outer_nested_seconds = outer_nested_sec,
    inner_trees_fitted = inner_total_trees,
    outer_trees_fitted = outer_total_trees,
    cores_used = use_cores,
    R_version = R.version.string,
    randomForestSRC_version = as.character(packageVersion("randomForestSRC")),
    stringsAsFactors = FALSE
  )

  # Save checkpoint atomically
  tmp_rds <- tempfile(tmpdir = cache_dir, fileext = ".rds")
  saveRDS(list(outer_preds = outer_df, inner_oof = inner_df,
               grid_log = grid_log_df, timing = timing_df), tmp_rds)
  if (!file.rename(tmp_rds, cache_file)) stop("Failed to save fold checkpoint.")

  outer_preds_list[[j]] <- outer_df
  inner_oof_list[[j]] <- inner_df
  grid_log_list[[j]] <- grid_log_df
  timing_list[[j]] <- timing_df

  cat(sprintf("[RSF-30b] [%s fold %d] Done (inner=%.1fs, outer=%.1fs) | best=%s | fixed=%.6f | nested=%.6f\n",
              proto, fold_id, inner_total_sec, outer_fixed_sec + outer_nested_sec,
              grid$grid_id[best_g], fixed_brier, nested_brier))
  flush.console()
}

write.csv(do.call(rbind, outer_preds_list), file.path(out_dir, "rsf_outer_raw.csv"), row.names = FALSE)
write.csv(do.call(rbind, inner_oof_list), file.path(out_dir, "rsf_inner_oof.csv"), row.names = FALSE)
write.csv(do.call(rbind, grid_log_list), file.path(out_dir, "rsf_inner_grid_log.csv"), row.names = FALSE)
write.csv(do.call(rbind, timing_list), file.path(out_dir, "rsf_fold_timing.csv"), row.names = FALSE)
cat("[RSF-30b] All 11 folds completed and exported.\n")
flush.console()
