# ==============================================================================
# STEP 4 — Exploratory Data Analysis & Statistical Testing
#
# Description:
#     Performs a comprehensive exploratory data analysis (EDA) on the dependent variable (and its variations) and exogenous predictors. Computes descriptive statistics, tests for normality, autocorrelation, conditional heteroscedasticity, and stationarity, and generates correlation matrices and correlograms to validate econometric assumptions prior to predictive modeling.
#
# Methodology:
#     1. Visualize the dependent variable (HH_Spot_RV_log, HH_Spot_RV, and HH_Spot) to inspect time-series dynamics.
#     2. Compute descriptive statistics (mean, median, min, max, variance, skewness, kurtosis).
#     3. Test for normality utilizing the Jarque-Bera test.
#     4. Assess stationarity and unit roots using the Augmented Dickey-Fuller (ADF) optimized by AIC, Phillips-Perron (PP), and KPSS.
#     5. Evaluate autocorrelation and long-memory dependence via the Ljung-Box test (lags 12, 24 for annual seasonality) and Hurst exponent.
#     6. Test for conditional heteroscedasticity using the ARCH-LM test to validate volatility clustering.
#     7. Compute VIF for multivariate multicollinearity, Granger causality (order = 1) for bivariate predictive power, and Spearman rank correlations for robust non-linear associations.
#
# Assumptions:
#     - All input time series have been properly cleaned, temporally aligned, and winsorized at the 1% and 99% levels (Steps 1-3).
#     - The structural integrity of the series is stable over the full sample period (no un-modeled structural breaks that would invalidate full-sample statistical tests).
#     # Limitation: No formal structural break tests (Bai-Perron, CUSUM) are performed. If undetected breaks exist
#     # (e.g., shale revolution, COVID shock), full-sample tests (ADF, KPSS, Ljung-Box) may be biased.
#
# Inputs:
#     - Data   : data/interim/cleaned/HH_Spot.parquet
#     - Data   : data/interim/features/HH_Spot_RV.parquet
#     - Data   : data/interim/variables/monthly.parquet
#     - Target : data/final/transformed_variables/target_transformed.parquet  (dependent variable — HH_Spot_RV_log)
#     - Data   : data/final/transformed_variables/*_transformed.parquet        (exogenous predictors, one file per frequency)
#
# Outputs:
#     # Tables
#     - Statistics : output/tables/statistics/*_descriptive_statistics.csv  (One table per frequency)
#     - Statistics : output/tables/statistics/*_statistical_tests.csv       (One table per frequency)
#     - Statistics : output/tables/statistics/*_correlation_matrix.csv      (One table per frequency, excl. target & weekly)
#     - Statistics : output/tables/statistics/*_vif.csv                     (One table per frequency, excl. target)
#     - Statistics : output/tables/statistics/*_granger_causality.csv       (One table per frequency, excl. target)
#
#     - Statistics : output/tables/statistics/target_monthly_structural_break.csv
#
#     # Figures
#     - Time Series Plots        : output/figures/dynamics/dependent_variables_dynamics.png
#     - Correlograms             : output/figures/correlograms/*_ACF.png  (One figure per variable, excl. HH_Spot)
#     - Correlograms             : output/figures/correlograms/*_PACF.png (One figure per variable, excl. HH_Spot)
#     # Note: ACF/PACF plots are not generated for HH_Spot (raw daily price level — visual inspection only via dynamics plot).
#     - Correlation Matrix Plots : output/figures/correlations/*_correlation_matrix.png (One figure per frequency, excl. target & weekly)
#
# Execution:
#     $ Rscript src/pipeline/step4_compute_statistics.R
# ==============================================================================

# %% ===========================================================================
# Imports
# ==============================================================================
suppressPackageStartupMessages({
    library(data.table)
    library(ggplot2)
    library(tseries)      # PP, KPSS, JB
    library(urca)         # Advanced unit root (ADF optimized with AIC)
    library(FinTS)        # ARCH-LM
    library(forecast)     # ggAcf, ggPacf
    library(ggcorrplot)   # Correlation matrix plot
    library(car)          # VIF computation
    library(lmtest)       # Granger causality test
    library(moments)      # Skewness, Kurtosis
    library(pracma)       # Hurst exponent
    library(purrr)        # Iteration
    library(arrow)        # Reading Parquet files
})

source("src/core_r/reporting.R")

#' Custom ggplot publication theme
#'
#' @param ... Additional arguments passed to \code{theme()}.
#' @return A ggplot2 theme object.
theme_publication <- function(...) {
    theme_minimal() +
    theme(
        text = element_text(family = "sans", size = 12),
        plot.title = element_text(face = "bold", size = 14, hjust = 0.5),
        plot.subtitle = element_text(size = 11, hjust = 0.5, color = "grey40"),
        axis.title = element_text(face = "bold"),
        panel.grid.minor = element_blank(),
        ...
    )
}

#' Extract a numeric series without missing values
#'
#' @param dt A data.table containing the data.
#' @param col_name A character string specifying the column name.
#' @return A numeric vector with NAs removed.
get_numeric_series <- function(dt, col_name) {
    as.numeric(na.omit(dt[[col_name]]))
}

# %% ===========================================================================
# Dependent Variable — Time-Series Dynamics
# ==============================================================================
#' Plot the dynamics of the dependent variables
#'
#' @param dt_list A list of data.tables containing 'date' and the target variable.
#' @param output_dir A character string specifying the output directory path.
#' @return None. Saves a plot to the output directory.
plot_dynamics <- function(dt_list, output_dir) {
    
    dt_melt <- map_dfr(names(dt_list), function(var_name) {
        dt <- dt_list[[var_name]]
        if(is.null(dt)) return(NULL)
        date_col <- if("date" %in% names(dt)) "date" else names(dt)[1]
        
        if(var_name %in% names(dt)) {
            res <- dt[, c(date_col, var_name), with = FALSE]
            setnames(res, c("date", "value"))
            res$variable <- var_name
            return(na.omit(res))
        }
        return(NULL)
    })
    
    if(nrow(dt_melt) == 0) return()
    
    dt_melt$variable <- factor(dt_melt$variable, levels = c("HH_Spot_RV_log", "HH_Spot_RV", "HH_Spot"))
    
    p <- ggplot(dt_melt, aes(x = date, y = value, color = variable)) +
        geom_line(linewidth = 0.5) +
        facet_wrap(~variable, scales = "free_y", ncol = 1) +
        labs(
            title = "Dynamics of Henry Hub Spot Price and Realized Volatility",
            x = "Date",
            y = "Value"
        ) +
        theme_publication() +
        theme(legend.position = "none")
    
    suppressWarnings(ggsave(file.path(output_dir, "figures", "dynamics", "dependent_variables_dynamics.png"), 
           plot = p, width = 10, height = 8, bg = "white"))
}

# %% ===========================================================================
# Descriptive Statistics
# ==============================================================================
#' Compute descriptive statistics and normality tests
#'
#' Calculates mean, median, min, max, variance, skewness, kurtosis, and performs
#' the Jarque-Bera normality test for each numeric column.
#'
#' @param dt A data.table containing the variables.
#' @return A data.table with the computed statistics for each numeric variable.
compute_descriptive_stats <- function(dt) {
    numeric_cols <- names(dt)[sapply(dt, is.numeric)]
    
    stats_list <- map_dfr(numeric_cols, function(col) {
        val <- get_numeric_series(dt, col)
        if(length(val) < 10) return(NULL) # Skip if too few observations
        
        jb <- tryCatch(jarque.bera.test(val), error = function(e) list(statistic = NA, p.value = NA))
        
        data.table(
            Variable = col,
            N = length(val),
            Mean = mean(val),
            Median = median(val),
            Min = min(val),
            Max = max(val),
            Variance = var(val),
            Skewness = skewness(val),
            Kurtosis = kurtosis(val),
            JB_Stat = jb$statistic,
            JB_PValue = jb$p.value
        )
    })
    return(stats_list)
}

# %% ===========================================================================
# Stationarity & Unit Root Tests — ADF, PP, KPSS
# ==============================================================================
#' Perform stationarity and unit root tests
#'
#' Conducts Augmented Dickey-Fuller (ADF), Phillips-Perron (PP), and KPSS tests
#' on all numeric columns.
#'
#' @param dt A data.table containing the time series variables.
#' @return A data.table containing the test statistics and p-values.
test_stationarity <- function(dt) {
    numeric_cols <- names(dt)[sapply(dt, is.numeric)]
    
    tests_list <- map_dfr(numeric_cols, function(col) {
        val <- get_numeric_series(dt, col)
        if(length(val) < 20) return(NULL)
        
        # ADF with a constant; lag order chosen by AIC up to Schwert's (1989) maximum.
        max_lags <- floor(12 * (length(val) / 100)^0.25)
        adf_ur <- suppressWarnings(tryCatch(ur.df(val, type = "drift", lags = max_lags, selectlags = "AIC"), error = function(e) NULL))
        adf_stat <- if(!is.null(adf_ur)) adf_ur@teststat[1] else NA
        # MacKinnon (1996) p-value
        adf_pval <- if(!is.na(adf_stat)) as.numeric(urca::punitroot(adf_stat, N = length(val), trend = "c", statistic = "t")) else NA
        
        pp  <- suppressWarnings(tryCatch(pp.test(val, alternative = "stationary"), error = function(e) list(statistic = NA, p.value = NA)))
        kpss <- suppressWarnings(tryCatch(kpss.test(val, null = "Level"), error = function(e) list(statistic = NA, p.value = NA)))
        
        data.table(
            Variable = col,
            ADF_Stat = adf_stat,
            ADF_PValue = adf_pval,
            PP_Stat = pp$statistic,
            PP_PValue = pp$p.value,
            KPSS_Stat = kpss$statistic,
            KPSS_PValue = kpss$p.value
        )
    })
    return(tests_list)
}

#' Test for a unit root allowing one structural break (Zivot and Andrews, 1992)
#'
#' @param dt A data.table with 'date' and the target column.
#' @param target_col A character string specifying the target variable column name.
#' @param output_dir A character string specifying the output directory path.
#' @return None. Saves the statistic, its critical values and the estimated break date as a CSV.
test_structural_break <- function(dt, target_col, output_dir) {
    dt <- na.omit(dt[, c("date", target_col), with = FALSE])[order(date)]
    max_lags <- floor(12 * (nrow(dt) / 100)^0.25)
    lag_order <- ar(diff(dt[[target_col]]), aic = TRUE, order.max = max_lags)$order
    za <- urca::ur.za(dt[[target_col]], model = "intercept", lag = max(1, lag_order))
    data.table::fwrite(data.table(
        Variable = target_col,
        ZA_Stat = za@teststat,
        Critical_1pct = za@cval[1],
        Critical_5pct = za@cval[2],
        Critical_10pct = za@cval[3],
        Lags = max(1, lag_order),
        Break_Date = dt$date[za@bpoint]
    ), file.path(output_dir, "tables", "statistics", "target_monthly_structural_break.csv"))
}

# %% ===========================================================================
# Autocorrelation & Long-Memory — Ljung-Box (ACF/PACF) & Hurst
# ==============================================================================
#' Test for autocorrelation and long-memory dependence
#'
#' Performs Ljung-Box tests and computes the Hurst exponent. Also generates
#' and saves ACF and PACF plots.
#'
#' @param dt A data.table containing the variables.
#' @param output_dir A character string specifying the output directory path.
#' @param max_lag An integer specifying the maximum lag for ACF/PACF plots (default is 36).
#' @return A data.table containing the Ljung-Box statistics and Hurst exponents.
test_autocorrelation_memory <- function(dt, output_dir, max_lag = 36, save_plots = TRUE) {
    numeric_cols <- names(dt)[sapply(dt, is.numeric)]
    
    acf_pacf_dir <- file.path(output_dir, "figures", "correlograms")
    if(save_plots && !dir.exists(acf_pacf_dir)) dir.create(acf_pacf_dir, recursive = TRUE)
    
    memory_list <- map_dfr(numeric_cols, function(col) {
        val <- get_numeric_series(dt, col)
        if(length(val) < 50) return(NULL)
        
        # Ljung-Box Test for 12 and 24 lags (annual seasonality)
        lb_12 <- tryCatch(Box.test(val, lag = 12, type = "Ljung-Box"), error = function(e) list(statistic = NA, p.value = NA))
        lb_24 <- tryCatch(Box.test(val, lag = 24, type = "Ljung-Box"), error = function(e) list(statistic = NA, p.value = NA))
        
        # Hurst Exponent (using rescaled range approach)
        hurst <- tryCatch(hurstexp(val, display = FALSE)$Hs, error = function(e) NA)
        
        # Plots
        if(save_plots && col != "HH_Spot") {
            p_acf <- ggAcf(val, lag.max = max_lag) + 
                labs(title = paste("ACF of", col)) + theme_publication()
            p_pacf <- ggPacf(val, lag.max = max_lag) + 
                labs(title = paste("PACF of", col)) + theme_publication()
                
            suppressWarnings(ggsave(file.path(acf_pacf_dir, paste0(col, "_ACF.png")), plot = p_acf, width = 6, height = 4, bg = "white"))
            suppressWarnings(ggsave(file.path(acf_pacf_dir, paste0(col, "_PACF.png")), plot = p_pacf, width = 6, height = 4, bg = "white"))
        }
        
        data.table(
            Variable = col,
            LjungBox_Lag12_Stat = lb_12$statistic,
            LjungBox_Lag12_PValue = lb_12$p.value,
            LjungBox_Lag24_Stat = lb_24$statistic,
            LjungBox_Lag24_PValue = lb_24$p.value,
            Hurst_Exponent = hurst
        )
    })
    return(memory_list)
}

# %% ===========================================================================
# Conditional Heteroscedasticity — ARCH-LM
# ==============================================================================
#' Test for conditional heteroscedasticity using ARCH-LM
#'
#' @param dt A data.table containing the variables.
#' @param lags A numeric vector of lags to test (default is \code{c(6, 12)}).
#' @return A data.table containing the ARCH-LM test statistics and p-values for specified lags.
test_arch_lm <- function(dt, lags = c(6, 12)) {
    numeric_cols <- names(dt)[sapply(dt, is.numeric)]
    
    arch_list <- map_dfr(numeric_cols, function(col) {
        val <- get_numeric_series(dt, col)
        if(length(val) < 50) return(NULL)
        
        res <- data.table(Variable = col)
        for(l in lags) {
            arch <- tryCatch(ArchTest(val, lags = l), error = function(e) list(statistic = NA, p.value = NA))
            res[, paste0("ARCH_LM_Lag", l, "_Stat") := arch$statistic]
            res[, paste0("ARCH_LM_Lag", l, "_PValue") := arch$p.value]
        }
        return(res)
    })
    return(arch_list)
}

# %% ===========================================================================
# Multicollinearity — Variance Inflation Factor (VIF)
# ==============================================================================
#' Compute Variance Inflation Factor (VIF)
#'
#' @param dt A data.table containing the variables.
#' @param output_dir A character string specifying the output directory path.
#' @param file_prefix A character string to prefix the saved files.
#' @return None. Saves the VIF table as a CSV.
compute_vif <- function(dt, output_dir, file_prefix) {
    numeric_cols <- names(dt)[sapply(dt, is.numeric)]
    if(length(numeric_cols) < 2) return(NULL)
    
    dt_num <- dt[, ..numeric_cols]
    
    # Remove columns with zero variance
    sds <- sapply(dt_num, sd, na.rm = TRUE)
    valid_cols <- names(sds)[!is.na(sds) & sds > 0]
    if(length(valid_cols) < 2) return(NULL)
    dt_num <- dt_num[, ..valid_cols]
    
    if(ncol(dt_num) < 3) return(NULL)
    
    # Dummy model to extract X matrix for VIF
    model <- lm(rnorm(nrow(dt_num)) ~ ., data = dt_num)
    vif_res <- tryCatch(car::vif(model), error = function(e) NULL)
    
    if(!is.null(vif_res)) {
        tables_dir <- file.path(output_dir, "tables", "statistics")
        if(!dir.exists(tables_dir)) dir.create(tables_dir, recursive = TRUE)
        data.table::fwrite(data.table(Variable = names(vif_res), VIF = as.numeric(vif_res)), 
               file.path(tables_dir, paste0(file_prefix, "_vif.csv")))
    }
}

# %% ===========================================================================
# Bivariate Predictive Power — Granger Causality
# ==============================================================================
#' Compute Granger Causality (X -> Y)
#'
#' @param dt A data.table containing the variables including the target.
#' @param target_col A character string specifying the target variable column name.
#' @param output_dir A character string specifying the output directory path.
#' @param file_prefix A character string to prefix the saved files.
#' @return None. Saves the Granger causality results as a CSV.
compute_granger_causality <- function(dt, target_col, output_dir, file_prefix) {
    if(!target_col %in% names(dt)) return(NULL)
    
    numeric_cols <- names(dt)[sapply(dt, is.numeric)]
    predictor_cols <- setdiff(numeric_cols, target_col)
    if(length(predictor_cols) == 0) return(NULL)
    
    granger_list <- map_dfr(predictor_cols, function(col) {
        # Test if predictor Granger-causes the target (order = 1)
        res <- tryCatch(lmtest::grangertest(dt[[target_col]], dt[[col]], order = 1), error = function(e) NULL)
        if(!is.null(res)) {
            data.table(
                Predictor = col,
                Target = target_col,
                F_Stat = res$F[2],
                PValue = res$`Pr(>F)`[2]
            )
        } else {
            NULL
        }
    })
    
    if(nrow(granger_list) > 0) {
        tables_dir <- file.path(output_dir, "tables", "statistics")
        if(!dir.exists(tables_dir)) dir.create(tables_dir, recursive = TRUE)
        data.table::fwrite(granger_list, file.path(tables_dir, paste0(file_prefix, "_granger_causality.csv")))
    }
}

# %% ===========================================================================
# Robust Non-Linear Association — Spearman
# ==============================================================================
#' Compute and visualize Spearman correlation matrices
#'
#' @param dt A data.table containing the variables.
#' @param output_dir A character string specifying the output directory path.
#' @param file_prefix A character string to prefix the saved files.
#' @return None. Saves the correlation matrix as a CSV and a heatmap as a PNG.
compute_correlations <- function(dt, output_dir, file_prefix) {
    numeric_cols <- names(dt)[sapply(dt, is.numeric)]
    if(length(numeric_cols) < 2) return(NULL)
    
    dt_num <- dt[, ..numeric_cols]
    
    # Remove columns with zero variance (avoids standard deviation is zero warning)
    sds <- sapply(dt_num, sd, na.rm = TRUE)
    valid_cols <- names(sds)[!is.na(sds) & sds > 0]
    if(length(valid_cols) < 2) return(NULL)
    dt_num <- dt_num[, ..valid_cols]
    
    # Compute Spearman correlation
    cor_matrix <- suppressWarnings(cor(dt_num, use = "pairwise.complete.obs", method = "spearman"))
    
    # Save table
    tables_dir <- file.path(output_dir, "tables", "statistics")
    if(!dir.exists(tables_dir)) dir.create(tables_dir, recursive = TRUE)
    data.table::fwrite(data.table::as.data.table(cor_matrix, keep.rownames = "Variable"), 
           file.path(tables_dir, paste0(file_prefix, "_correlation_matrix.csv")))
    
    # Plot Heatmap
    p_corr <- ggcorrplot::ggcorrplot(cor_matrix, 
                         method = "square", 
                         type = "upper",
                         lab = FALSE, 
                         title = paste("Spearman Correlation Matrix -", file_prefix),
                         colors = c("#6D9EC1", "white", "#E46726")) +
              theme(axis.text.x = element_text(angle = 90, vjust = 0.5, hjust=1, size = 10),
                    axis.text.y = element_text(size = 10))
              
    corr_dir <- file.path(output_dir, "figures", "correlations")
    if(!dir.exists(corr_dir)) dir.create(corr_dir, recursive = TRUE)
    suppressWarnings(ggsave(file.path(corr_dir, paste0(file_prefix, "_correlation_matrix.png")), 
           plot = p_corr, width = 12, height = 12, bg = "white"))
}

# %% ===========================================================================
# Orchestrator — run_step4
# ==============================================================================

#' Print the synthesis report for Step 4
#'
#' @param report A LogAccumulator instance.
#' @return None
print_step4_report <- function(report) {
    print_section_header("STEP 4 — Exploratory Data Analysis & Statistical Testing")
    
    if (!is.null(report$metrics[["statistics"]]) && length(report$metrics[["statistics"]]) > 0) {
        print_table_header(c("Frequency", "Stats File", "Tests File"), c(20, 45, 45))
        for (rec in report$metrics[["statistics"]]) {
            print_table_row(c(rec$frequency, rec$stats_file, rec$tests_file), c(20, 45, 45))
        }
    }
}

#' Orchestrate the exploratory data analysis and statistical testing pipeline
#'
#' @param data_dir A character string specifying the base data directory.
#' @param output_dir A character string specifying the output directory.
#' @return None. Saves summary tables and plots to the output directory.
run_step4 <- function(data_dir, output_dir) {
    options(warn = 1)
    report <- LogAccumulator()
    
    # Ensure base output directories exist
    dir.create(file.path(output_dir, "tables", "statistics"), recursive = TRUE, showWarnings = FALSE)
    dir.create(file.path(output_dir, "figures", "dynamics"), recursive = TRUE, showWarnings = FALSE)
    
    # 1. Plot Dynamics for the 3 target variables
    path_spot <- file.path(data_dir, "interim", "cleaned", "HH_Spot.parquet")
    path_rv <- file.path(data_dir, "interim", "features", "HH_Spot_RV.parquet")
    path_rv_log <- file.path(data_dir, "final", "transformed_variables", "target_transformed.parquet")
    
    dt_spot <- if (file.exists(path_spot)) read_parquet(path_spot) |> data.table::as.data.table() else NULL
    dt_rv <- if (file.exists(path_rv)) read_parquet(path_rv) |> data.table::as.data.table() else NULL
    dt_rv_log <- if (file.exists(path_rv_log)) read_parquet(path_rv_log) |> data.table::as.data.table() else NULL
    
    dt_list <- list(
        "HH_Spot" = dt_spot,
        "HH_Spot_RV" = dt_rv,
        "HH_Spot_RV_log" = dt_rv_log
    )
    
    if (!all(sapply(dt_list, is.null))) {
        plot_dynamics(dt_list, output_dir)
    }
    
    # We compute statistics on daily and monthly targets separately
    if (!is.null(dt_spot)) {
        stats_daily <- compute_descriptive_stats(dt_spot)
        stat_tests_daily <- merge(
            test_stationarity(dt_spot),
            test_autocorrelation_memory(dt_spot, output_dir, save_plots = FALSE),
            by = "Variable", all = TRUE
        )
        stat_tests_daily <- merge(stat_tests_daily, test_arch_lm(dt_spot), by = "Variable", all = TRUE)
        data.table::fwrite(stats_daily, file.path(output_dir, "tables", "statistics", "target_daily_descriptive_statistics.csv"))
        data.table::fwrite(stat_tests_daily, file.path(output_dir, "tables", "statistics", "target_daily_statistical_tests.csv"))
        report$add_record("statistics", frequency="Target Daily", stats_file="target_daily_descriptive_statistics.csv", tests_file="target_daily_statistical_tests.csv")
    }
    
    dt_targets_monthly <- NULL
    if (!is.null(dt_rv)) dt_targets_monthly <- dt_rv
    if (!is.null(dt_rv_log)) {
        if (is.null(dt_targets_monthly)) {
            dt_targets_monthly <- dt_rv_log
        } else {
            dt_targets_monthly <- merge(dt_targets_monthly, dt_rv_log, by = "date", all = TRUE)
        }
    }
    
    if (!is.null(dt_targets_monthly)) {
        stats_monthly <- compute_descriptive_stats(dt_targets_monthly)
        stat_tests_monthly <- merge(
            test_stationarity(dt_targets_monthly),
            test_autocorrelation_memory(dt_targets_monthly, output_dir),
            by = "Variable", all = TRUE
        )
        stat_tests_monthly <- merge(stat_tests_monthly, test_arch_lm(dt_targets_monthly), by = "Variable", all = TRUE)
        data.table::fwrite(stats_monthly, file.path(output_dir, "tables", "statistics", "target_monthly_descriptive_statistics.csv"))
        data.table::fwrite(stat_tests_monthly, file.path(output_dir, "tables", "statistics", "target_monthly_statistical_tests.csv"))
        if (!is.null(dt_rv_log)) test_structural_break(dt_rv_log, "HH_Spot_RV_log", output_dir)
        report$add_record("statistics", frequency="Target Monthly", stats_file="target_monthly_descriptive_statistics.csv", tests_file="target_monthly_statistical_tests.csv")
    }
    
    # 2. Process Monthly Interims (if exists)
    monthly_path <- file.path(data_dir, "interim", "variables", "monthly.parquet")
    if(file.exists(monthly_path)) {
        dt_monthly <- read_parquet(monthly_path) |> data.table::as.data.table()
        
        # Merge target for correlation and Granger
        if(!is.null(dt_rv_log)) {
            dt_target_only <- dt_rv_log[, .(date, HH_Spot_RV_log)]
            dt_monthly <- merge(dt_monthly, dt_target_only, by = "date", all = TRUE)
        }
        
        stats <- compute_descriptive_stats(dt_monthly)
        stationarity <- test_stationarity(dt_monthly)
        memory <- test_autocorrelation_memory(dt_monthly, output_dir)
        arch <- test_arch_lm(dt_monthly)
        
        # Merge statistical tests
        stat_tests <- merge(stationarity, memory, by = "Variable", all = TRUE)
        stat_tests <- merge(stat_tests, arch, by = "Variable", all = TRUE)
        
        data.table::fwrite(stats, file.path(output_dir, "tables", "statistics", "monthly_descriptive_statistics.csv"))
        data.table::fwrite(stat_tests, file.path(output_dir, "tables", "statistics", "monthly_statistical_tests.csv"))
        report$add_record("statistics", frequency="Monthly", stats_file="monthly_descriptive_statistics.csv", tests_file="monthly_statistical_tests.csv")
        
        compute_vif(dt_monthly, output_dir, "monthly")
        compute_granger_causality(dt_monthly, "HH_Spot_RV_log", output_dir, "monthly")
        compute_correlations(dt_monthly, output_dir, "monthly")
    } else {
        log_warn(paste("File not found:", monthly_path))
    }
    
    # 2. Process Transformed Variables
    transformed_dir <- file.path(data_dir, "final", "transformed_variables")
    if(dir.exists(transformed_dir)) {
        files <- list.files(transformed_dir, pattern = "_transformed.parquet$", full.names = TRUE)
        for(f in files) {
            prefix <- gsub("_transformed.parquet$", "", basename(f))
            
            dt_trans <- read_parquet(f) |> data.table::as.data.table()
            
            # Merge target for correlation and Granger
            if(!is.null(dt_rv_log)) {
                dt_target_only <- dt_rv_log[, .(date, HH_Spot_RV_log)]
                dt_trans <- merge(dt_trans, dt_target_only, by = "date", all = TRUE)
            }
            
            stats <- compute_descriptive_stats(dt_trans)
            stationarity <- test_stationarity(dt_trans)
            memory <- test_autocorrelation_memory(dt_trans, output_dir)
            arch <- test_arch_lm(dt_trans)
            
            stat_tests <- merge(stationarity, memory, by = "Variable", all = TRUE)
            stat_tests <- merge(stat_tests, arch, by = "Variable", all = TRUE)
            data.table::fwrite(stats, file.path(output_dir, "tables", "statistics", paste0(prefix, "_descriptive_statistics.csv")))
            data.table::fwrite(stat_tests, file.path(output_dir, "tables", "statistics", paste0(prefix, "_statistical_tests.csv")))
            report$add_record("statistics", frequency=prefix, stats_file=paste0(prefix, "_descriptive_statistics.csv"), tests_file=paste0(prefix, "_statistical_tests.csv"))
            
            compute_vif(dt_trans, output_dir, prefix)
            compute_granger_causality(dt_trans, "HH_Spot_RV_log", output_dir, prefix)
            if (!(prefix %in% c("target", "weekly"))) {
                compute_correlations(dt_trans, output_dir, prefix)
            }
        }
    } else {
        log_warn(paste("Directory not found:", transformed_dir))
    }
    
    print_step4_report(report)
    log_info("STEP 4 complete.")
}

# %% ===========================================================================
# Entry point
# ==============================================================================
if (sys.nframe() == 0) {
    # Define paths relative to the project root
    ROOT_DIR <- getwd()
    DATA_DIR <- file.path(ROOT_DIR, "data")
    OUTPUT_DIR <- file.path(ROOT_DIR, "output")
    
    run_step4(DATA_DIR, OUTPUT_DIR)
}
