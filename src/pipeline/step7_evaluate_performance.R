# ==============================================================================
# STEP 7 — Statistical & Economic Evaluation of Forecasts
#
# Description:
#     Evaluates the out-of-sample predictive performance of all candidate models: statistical losses, Model Confidence Set, Diebold-Mariano tests, stability over sub-periods, and economic utility of a futures portfolio.
#
# Methodology:
#     1. Loss functions. MSE and R^2 OOS (benchmark AR(12)) compare log-volatility forecasts with the log target. QLIKE compares volatility levels; forecasts are converted to levels with Duan's smearing estimator, computed for each window on cross-validated residuals (leave-one-out for linear models, five contiguous blocks for tree-based models). MSE in levels is reported for information.
#     2. Model Confidence Set (Hansen, Lunde and Nason, 2011) under both losses: Tmax statistic, alpha = 0.10, stationary bootstrap of Politis and Romano (1994), 10,000 replications, mean block length of 6 months (T^(1/3)), fixed seed. Robustness: mean block lengths of 3 and 12 months.
#     3. Diebold-Mariano tests with the Harvey-Leybourne-Newbold small-sample correction, on pairs fixed in advance: every model against the AR(12) benchmark (with Holm-adjusted p-values), and every hybrid model against its own linear component.
#     4. Stability: losses before 2020 and from 2020 onwards, and without the two largest volatility spikes (February 2021 and January 2024).
#     5. Economic utility: monthly mean-variance allocation between nearby natural gas futures and 3-month Treasury bills (gamma = 3 and 6). Futures are fully collateralised, so the portfolio return is Rf + w * r_futures, with w = r_hat / (gamma * sigma2_hat) bounded to [-1, 2]. r_hat is the 168-month rolling mean of past futures returns. sigma2_hat is the spot volatility forecast multiplied by the ratio of futures to spot realized variance over the previous 168 months. Utility gains against AR(12) are tested with the same stationary bootstrap.
#
# Assumptions:
#     - All quantities used at the end of month t-1 (r_hat, Rf, variance ratio, smearing factor) are known at that date.
#     - The mean block length exceeds the dependence of the loss differentials of one-step-ahead forecasts.
#
# Inputs:
#     - Data      : data/interim/cleaned/TB3MS.parquet
#     - Data      : data/interim/computations/NG_Futures_Returns.parquet
#     - Data      : data/final/transformed_variables/target_transformed.parquet
#     - Forecasts : output/models/*/forecasts/*.csv
#     - Residuals : output/models/*/residuals/*_cv_residuals.csv
#
# Outputs:
#     - Metrics: output/tables/metrics/mse.csv
#     - Metrics: output/tables/metrics/qlike.csv
#     - Metrics: output/tables/metrics/r2oos.csv
#     - Metrics: output/tables/metrics/diebold_mariano.csv
#     - Metrics: output/tables/metrics/diebold_mariano_hybrid.csv
#     - Metrics: output/tables/metrics/mcs.csv
#     - Metrics: output/tables/metrics/mcs_block_length.csv
#     - Metrics: output/tables/metrics/subperiod_performance.csv
#     - Metrics: output/tables/metrics/economic_utility.csv
#
# Execution:
#     $ Rscript src/pipeline/step7_evaluate_performance.R
# ==============================================================================

# %% ===========================================================================
# Imports
# ==============================================================================
suppressPackageStartupMessages({
    library(data.table)
    library(arrow)
    library(zoo)
    library(forecast)
})

source("src/core_r/reporting.R")

BENCHMARK <- "ar"
N_BOOT <- 10000
BLOCK_LENGTH <- 6
SEED <- 42

# %% ===========================================================================
# Forecast Transformation — Duan's Smearing Estimator
# ==============================================================================
#' Load forecasts and apply Duan's smearing estimator
#'
#' @param model_name A character string specifying the model name.
#' @param forecast_path A character string specifying the path to the forecast CSV.
#' @param residual_path A character string specifying the path to the cross-validated residual CSV.
#' @return A data.table containing the transformed forecasts and loss metrics.
load_and_smear <- function(model_name, forecast_path, residual_path) {
    fcst_dt <- fread(forecast_path)
    res_dt <- fread(residual_path)
    
    if (nrow(fcst_dt) != ncol(res_dt)) {
        stop(paste("Dimension mismatch for", model_name, "- rows in forecast:", nrow(fcst_dt), "vs cols in residuals:", ncol(res_dt)))
    }
    
    if (anyNA(res_dt)) stop(paste("Missing cross-validated residuals for", model_name))
    
    # Duan's smearing factor C_t = 1/N * sum(exp(eps)), one per window
    c_t <- sapply(res_dt, function(col) mean(exp(col)))
    
    fcst_dt[, Model := model_name]
    fcst_dt[, C_t := c_t]
    
    # RV true (levels)
    fcst_dt[, True_RV := exp(True_Value)]
    
    # Forecast RV (levels)
    fcst_dt[, Forecast_RV := exp(Forecast_Value) * C_t]
    
    # Loss Metrics
    fcst_dt[, MSE := (True_Value - Forecast_Value)^2]
    fcst_dt[, MSE_Level := (True_RV - Forecast_RV)^2]
    fcst_dt[, QLIKE := (True_RV / Forecast_RV) - log(True_RV / Forecast_RV) - 1]
    
    return(fcst_dt)
}

# %% ===========================================================================
# Statistical Significance Tests — Diebold-Mariano & MCS
# ==============================================================================
#' Run Diebold-Mariano test with arbitrary loss function
#'
#' @param loss_bench A numeric vector of losses for the benchmark model.
#' @param loss_model A numeric vector of losses for the candidate model.
#' @return The p-value of the DM test.
run_dm_test <- function(loss_bench, loss_model) {
    # Trick forecast::dm.test to use any pre-computed loss (MSE, QLIKE, etc.)
    # by passing the square root of the loss and setting power=2.
    res <- forecast::dm.test(e1 = sqrt(loss_bench), e2 = sqrt(loss_model), alternative = "two.sided", h = 1, power = 2)
    return(res$p.value)
}

#' Draw stationary bootstrap weights (Politis and Romano, 1994)
#'
#' @param n_obs Number of observations.
#' @param block_length Mean block length.
#' @param n_boot Number of replications.
#' @return A matrix (n_boot x n_obs): how many times each observation is drawn in each replication.
stationary_bootstrap_counts <- function(n_obs, block_length, n_boot = N_BOOT) {
    set.seed(SEED)
    idx <- matrix(0L, n_boot, n_obs)
    idx[, 1] <- sample.int(n_obs, n_boot, replace = TRUE)
    for (t in 2:n_obs) {
        new_block <- runif(n_boot) < 1 / block_length
        idx[, t] <- ifelse(new_block, sample.int(n_obs, n_boot, replace = TRUE), idx[, t - 1] %% n_obs + 1L)
    }
    matrix(tabulate((idx - 1L) * n_boot + row(idx), nbins = n_boot * n_obs), n_boot, n_obs)
}

#' Run the Model Confidence Set procedure (Tmax statistic)
#'
#' @param loss_matrix A numeric matrix of losses (rows = months, named columns = models).
#' @param counts Bootstrap weights from \code{stationary_bootstrap_counts}.
#' @return A named vector of MCS p-values, one per model.
run_mcs <- function(loss_matrix, counts) {
    n_obs <- nrow(loss_matrix)
    loss_mean <- colMeans(loss_matrix)
    # Bootstrapped deviations of the mean losses: replications x models
    boot_dev <- sweep((counts %*% loss_matrix) / n_obs, 2, loss_mean)
    
    alive <- colnames(loss_matrix)
    p_values <- setNames(rep(NA_real_, length(alive)), alive)
    running_p <- 0
    while (length(alive) > 1) {
        d_bar <- loss_mean[alive] - mean(loss_mean[alive])
        d_boot <- boot_dev[, alive, drop = FALSE] - rowMeans(boot_dev[, alive, drop = FALSE])
        se <- sqrt(colMeans(d_boot^2))
        t_stat <- d_bar / se
        t_boot <- apply(sweep(d_boot, 2, se, "/"), 1, max)
        running_p <- max(running_p, mean(t_boot >= max(t_stat)))
        worst <- names(which.max(t_stat))
        p_values[worst] <- running_p
        alive <- setdiff(alive, worst)
    }
    p_values[alive] <- 1
    return(p_values)
}

# %% ===========================================================================
# Economic Utility Evaluation — Dynamic Mean-Variance Portfolio
# ==============================================================================
#' Compute economic utility gains against the benchmark
#'
#' @param dt A data.table with Model, date, Variance_Forecast, r_hat, r_futures and Rf_t.
#' @param counts Bootstrap weights from \code{stationary_bootstrap_counts}.
#' @param gamma A numeric value specifying the risk aversion coefficient.
#' @return A data.table with the annualized gain (basis points) and its two-sided bootstrap p-value.
compute_utility_gain <- function(dt, counts, gamma) {
    dt <- data.table::copy(dt)
    dt[, w_t := pmin(pmax(r_hat / (gamma * Variance_Forecast), -1), 2)]
    dt[, R_p := Rf_t + w_t * r_futures]
    
    wide <- dcast(dt, date ~ Model, value.var = "R_p")
    returns <- as.matrix(wide[, -1, with = FALSE])
    n_obs <- nrow(returns)
    
    utility <- colMeans(returns) - (gamma / 2) * apply(returns, 2, var)
    boot_mean <- (counts %*% returns) / n_obs
    boot_var <- ((counts %*% returns^2) / n_obs - boot_mean^2) * n_obs / (n_obs - 1)
    boot_utility <- boot_mean - (gamma / 2) * boot_var
    
    gain <- 120000 * (utility - utility[BENCHMARK])
    boot_gain <- 120000 * (boot_utility - boot_utility[, BENCHMARK])
    p_value <- sapply(names(gain), function(m) mean(abs(boot_gain[, m] - gain[m]) >= abs(gain[m])))
    p_value[BENCHMARK] <- NA
    data.table(Model = names(gain), Delta_U = gain, p_value = p_value)
}

# %% ===========================================================================
# Orchestrator — run_step7
# ==============================================================================

#' Print the synthesis report for Step 7
#'
#' @param report A LogAccumulator instance.
#' @return None
print_step7_report <- function(report) {
    print_section_header("STEP 7 — Statistical & Economic Evaluation of Forecasts")
    
    log_info("1. Compute Aggregate Loss Metrics (MSE, QLIKE, R2 OOS)")
    log_info("2. Run Model Confidence Set (MCS)")
    log_info("3. Compute Economic Utility (Mean-Variance)")
    log_info("")
    if (!is.null(report$metrics[["metrics_exports"]]) && length(report$metrics[["metrics_exports"]]) > 0) {
        print_table_header(c("Metric", "Output File (output/tables/metrics/)"), c(25, 55))
        for (rec in report$metrics[["metrics_exports"]]) {
            print_table_row(c(rec$metric, basename(rec$file_path)), c(25, 55))
        }
    }
}

#' Orchestrate Step 7 pipeline for statistical and economic evaluation
#'
#' @param data_dir A character string specifying the base data directory.
#' @param output_dir A character string specifying the output directory.
#' @return None. Saves metrics to the output directory.
run_step7 <- function(data_dir, output_dir) {
    options(warn = 1)
    report <- LogAccumulator()
    
    # 1. Output dirs
    out_metrics_dir <- file.path(output_dir, "tables", "metrics")
    dir.create(out_metrics_dir, recursive = TRUE, showWarnings = FALSE)
    
    # 2. List all forecasts
    linear_f <- list.files(file.path(output_dir, "models", "linear_models", "forecasts"), full.names = TRUE, pattern = "*.csv")
    nonlinear_f <- list.files(file.path(output_dir, "models", "nonlinear_models", "forecasts"), full.names = TRUE, pattern = "*.csv")
    hybrid_f <- list.files(file.path(output_dir, "models", "hybrid_models", "forecasts"), full.names = TRUE, pattern = "*.csv")
    
    all_f <- c(linear_f, nonlinear_f, hybrid_f)
    if (length(all_f) != 40) {
        warning(paste("Expected 40 forecast files, found", length(all_f)))
    }
    
    # 3. Load everything
    dt_list <- list()
    for (f_path in all_f) {
        m_name <- gsub("_forecast\\.csv$", "", basename(f_path))
        r_path <- gsub("forecasts", "residuals", gsub("_forecast\\.csv", "_cv_residuals.csv", f_path))
        
        if (!file.exists(r_path)) {
            stop(paste("Residual file missing for", m_name, ":", r_path))
        }
        
        dt_list[[m_name]] <- load_and_smear(m_name, f_path, r_path)
    }
    
    all_dt <- rbindlist(dt_list, fill=TRUE)
    all_dt[, date := as.Date(date)]
    
    # 4. Compute Aggregate Metrics (MSE, QLIKE)
    agg_metrics <- all_dt[, .(
        MSE = mean(MSE),
        MSE_Level = mean(MSE_Level),
        QLIKE = mean(QLIKE)
    ), by = Model]
    
    # R2 OOS
    if (uniqueN(all_dt[, .N, by = Model]$N) != 1 || anyNA(all_dt[, .(MSE, QLIKE)])) {
        stop("Models are not evaluated on the same months, or a loss is missing.")
    }
    bench_mse <- agg_metrics[Model == BENCHMARK, MSE]
    agg_metrics[, R2_OOS := 1 - (MSE / bench_mse)]
    
    # Sort and export
    agg_metrics <- agg_metrics[order(MSE)]
    fwrite(agg_metrics[, .(Model, MSE, MSE_Level)], file.path(out_metrics_dir, "mse.csv"))
    report$add_record("metrics_exports", metric="MSE", file_path="output/tables/metrics/mse.csv")
    
    agg_metrics <- agg_metrics[order(QLIKE)]
    fwrite(agg_metrics[, .(Model, QLIKE)], file.path(out_metrics_dir, "qlike.csv"))
    report$add_record("metrics_exports", metric="QLIKE", file_path="output/tables/metrics/qlike.csv")
    
    agg_metrics <- agg_metrics[order(-R2_OOS)]
    fwrite(agg_metrics[, .(Model, R2_OOS)], file.path(out_metrics_dir, "r2oos.csv"))
    report$add_record("metrics_exports", metric="R^2 OOS", file_path="output/tables/metrics/r2oos.csv")
    
    # 5. MCS Procedure
    # Cast to wide format matrices
    mse_wide <- dcast(all_dt, date ~ Model, value.var = "MSE")
    mse_mat <- as.matrix(mse_wide[, -1, with = FALSE])
    
    qlike_wide <- dcast(all_dt, date ~ Model, value.var = "QLIKE")
    qlike_mat <- as.matrix(qlike_wide[, -1, with = FALSE])
    
    n_months <- nrow(mse_mat)
    counts <- stationary_bootstrap_counts(n_months, BLOCK_LENGTH)
    
    mcs_table <- function(w) {
        merge(
            data.table(Model = colnames(mse_mat), MCS_p_value_MSE = run_mcs(mse_mat, w)),
            data.table(Model = colnames(qlike_mat), MCS_p_value_QLIKE = run_mcs(qlike_mat, w)),
            by = "Model"
        )
    }
    fwrite(mcs_table(counts), file.path(out_metrics_dir, "mcs.csv"))
    report$add_record("metrics_exports", metric="Model Confidence Set", file_path="output/tables/metrics/mcs.csv")
    
    mcs_blocks <- rbindlist(lapply(c(3, 12), function(b) {
        cbind(Block_Length = b, mcs_table(stationary_bootstrap_counts(n_months, b)))
    }))
    fwrite(mcs_blocks, file.path(out_metrics_dir, "mcs_block_length.csv"))
    report$add_record("metrics_exports", metric="MCS (block length)", file_path="output/tables/metrics/mcs_block_length.csv")
    
    # 6. Diebold-Mariano tests on pairs fixed in advance
    # A negative difference means that the model has a lower loss than its reference.
    compare_models <- function(model, reference) {
        data.table(
            Model = model,
            Reference = reference,
            QLIKE_Difference = mean(qlike_wide[[model]] - qlike_wide[[reference]]),
            DM_p_value_QLIKE = run_dm_test(qlike_wide[[reference]], qlike_wide[[model]]),
            MSE_Difference = mean(mse_wide[[model]] - mse_wide[[reference]]),
            DM_p_value_MSE = run_dm_test(mse_wide[[reference]], mse_wide[[model]])
        )
    }
    candidates <- setdiff(colnames(qlike_mat), BENCHMARK)
    dm_res <- rbindlist(lapply(candidates, compare_models, reference = BENCHMARK))
    dm_res[, DM_Holm_p_value_QLIKE := p.adjust(DM_p_value_QLIKE, method = "holm")]
    dm_res[, DM_Holm_p_value_MSE := p.adjust(DM_p_value_MSE, method = "holm")]
    fwrite(dm_res[order(QLIKE_Difference)], file.path(out_metrics_dir, "diebold_mariano.csv"))
    report$add_record("metrics_exports", metric="Diebold-Mariano (AR)", file_path="output/tables/metrics/diebold_mariano.csv")
    
    hybrids <- gsub("_forecast\\.csv$", "", basename(hybrid_f))
    dm_hybrid <- rbindlist(lapply(hybrids, function(h) compare_models(h, sub("_(rf|xgboost)$", "", h))))
    fwrite(dm_hybrid[order(QLIKE_Difference)], file.path(out_metrics_dir, "diebold_mariano_hybrid.csv"))
    report$add_record("metrics_exports", metric="Diebold-Mariano (hybrid)", file_path="output/tables/metrics/diebold_mariano_hybrid.csv")
    
    # 7. Stability over time
    spikes <- as.Date(c("2021-02-28", "2024-01-31"))
    if (!all(spikes %in% all_dt$date)) stop("Spike months not found in the evaluation sample.")
    samples <- list(
        Until_2019 = all_dt[date < as.Date("2020-01-01")],
        From_2020 = all_dt[date >= as.Date("2020-01-01")],
        Without_Spikes = all_dt[!(date %in% spikes)]
    )
    subperiods <- Reduce(function(a, b) merge(a, b, by = "Model"), lapply(names(samples), function(n) {
        out <- samples[[n]][, .(QLIKE = mean(QLIKE), MSE = mean(MSE)), by = Model]
        setnames(out, c("QLIKE", "MSE"), paste0(c("QLIKE_", "MSE_"), n))
        out
    }))
    fwrite(subperiods[order(QLIKE_Without_Spikes)], file.path(out_metrics_dir, "subperiod_performance.csv"))
    report$add_record("metrics_exports", metric="Sub-periods", file_path="output/tables/metrics/subperiod_performance.csv")
    
    # 8. Economic Utility
    lag_roll_mean <- function(x) data.table::shift(frollmean(x, n = 168, align = "right"), n = 1)
    
    rv_spot <- arrow::read_parquet(file.path(data_dir, "final/transformed_variables/target_transformed.parquet"))
    setDT(rv_spot)
    rv_spot <- rv_spot[, .(date = as.Date(date), Spot_RV = exp(HH_Spot_RV_log))]
    
    fut_dt <- arrow::read_parquet(file.path(data_dir, "interim/computations/NG_Futures_Returns.parquet"))
    setDT(fut_dt)
    fut_dt[, date := as.Date(date)]
    fut_dt <- merge(fut_dt, rv_spot, by = "date")[order(date)]
    fut_dt[, r_futures := Futures_Return]
    fut_dt[, r_hat := lag_roll_mean(Futures_Return)]
    fut_dt[, Variance_Ratio := lag_roll_mean(Futures_RV) / lag_roll_mean(Spot_RV)]
    
    rf_dt <- arrow::read_parquet(file.path(data_dir, "interim/cleaned/TB3MS.parquet"))
    setDT(rf_dt)
    rf_dt[, date := as.Date(date)]
    setorder(rf_dt, date)
    rf_dt[, Rf_t := data.table::shift(TB3MS, 1) / 100 / 12] # rate known at the end of the previous month
    
    econ_input <- merge(all_dt, fut_dt[, .(date, r_futures, r_hat, Variance_Ratio)], by = "date", all.x = TRUE)
    econ_input <- merge(econ_input, rf_dt[, .(date, Rf_t)], by = "date", all.x = TRUE)
    econ_input[, Variance_Forecast := Forecast_RV * Variance_Ratio]
    if (anyNA(econ_input[, .(r_futures, r_hat, Variance_Forecast, Rf_t)])) stop("Missing portfolio inputs.")
    
    util_g3 <- compute_utility_gain(econ_input, counts, gamma = 3)
    util_g6 <- compute_utility_gain(econ_input, counts, gamma = 6)
    setnames(util_g3, c("Delta_U", "p_value"), c("Delta_U_gamma3", "p_value_gamma3"))
    setnames(util_g6, c("Delta_U", "p_value"), c("Delta_U_gamma6", "p_value_gamma6"))
    
    util_res <- merge(util_g3, util_g6, by = "Model")[order(-Delta_U_gamma3)]
    fwrite(util_res, file.path(out_metrics_dir, "economic_utility.csv"))
    report$add_record("metrics_exports", metric="Economic Utility", file_path="output/tables/metrics/economic_utility.csv")
    
    print_step7_report(report)
    log_info("STEP 7 complete.")
}

# %% ===========================================================================
# Entry point
# ==============================================================================
if (!interactive()) {
    ROOT_DIR <- getwd()
    DATA_DIR <- file.path(ROOT_DIR, "data")
    OUTPUT_DIR <- file.path(ROOT_DIR, "output")
    
    run_step7(DATA_DIR, OUTPUT_DIR)
}
